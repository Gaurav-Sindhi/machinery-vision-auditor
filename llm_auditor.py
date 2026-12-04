import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "openai/gpt-oss-120b"
IMAGES_PER_CHUNK = 3
EPOCHS_PER_CHUNK = 5
TOP_K = 6
MAX_TOOL_ROUNDS = 4
MAX_API_RETRIES = 3
RATE_LIMIT_WAIT_SECONDS = 20

DEMO_QUESTIONS = [
    "Are there suspiciously small bounding boxes that could be labelling "
    "mistakes? List the worst ones with their file names.",
    "Is the dataset class balanced? Which class is under-represented and "
    "what should we do about it?",
    "Which annotations have low confidence scores from the auto-labeller, "
    "and which classes do they belong to?",
    "How did training go? Which epoch had the best validation loss, did "
    "early stopping trigger, and which class does the model handle worst?",
]

SYSTEM_PROMPT = (
    "You are a data-quality auditor for an object detection dataset of "
    "construction machinery (excavator, bulldozer, crane, dump truck). The "
    "boxes were produced automatically by Grounding DINO, and a custom CNN "
    "was trained on them.\n"
    "Rules:\n"
    "1. Ground your answer in the retrieved context and mention the file "
    "names, classes or epochs it contains.\n"
    "2. For any counting, area, size, confidence or class-balance question, "
    "call a tool instead of estimating from the context.\n"
    "3. For questions about training results (best epoch, early stopping, "
    "accuracy, weakest class), call get_training_summary.\n"
    "4. If neither the context nor a tool gives the answer, say so.\n"
    "5. Be short: findings first, then one or two recommendations."
)

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "find_small_boxes",
            "description": "Compute every bounding box area from the COCO JSON "
                           "and return boxes that are suspiciously small, "
                           "relative to their image or in pixels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_relative_area_pct": {
                        "type": "number",
                        "description": "Flag boxes covering less than this "
                                       "percent of the image. Default 1.0.",
                    },
                    "min_side_px": {
                        "type": "number",
                        "description": "Also flag boxes whose shorter side is "
                                       "below this many pixels. Default 32.",
                    },
                    "limit": {"type": "integer",
                              "description": "Maximum boxes to list. Default 10."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "class_distribution",
            "description": "Count boxes and images per class from the COCO JSON "
                           "and measure class imbalance.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_training_summary",
            "description": "Return the final training report: best epoch, best "
                           "validation loss, whether early stopping triggered, "
                           "per-class validation accuracy and IoU, and the "
                           "confusion matrix.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_low_confidence_boxes",
            "description": "Return boxes whose Grounding DINO confidence score "
                           "is below a threshold, with a per-class count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_score": {"type": "number",
                                  "description": "Score threshold. Default 0.4."},
                    "limit": {"type": "integer",
                              "description": "Maximum boxes to list. Default 10."},
                },
            },
        },
    },
]


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def relative_area(annotation, image):
    _, _, w, h = annotation["bbox"]
    return w * h / (image["width"] * image["height"])


def coco_overview_chunk(coco):
    sizes = [(image["width"], image["height"]) for image in coco["images"]]
    per_image = Counter(a["image_id"] for a in coco["annotations"])
    text = (
        f"Dataset overview: {len(coco['images'])} images, "
        f"{len(coco['annotations'])} bounding boxes, "
        f"{len(coco['categories'])} classes "
        f"({', '.join(c['name'] for c in coco['categories'])}). "
        f"Average boxes per image: "
        f"{len(coco['annotations']) / max(len(coco['images']), 1):.2f}. "
        f"Most boxes in one image: {max(per_image.values(), default=0)}. "
        f"Image widths range {min(w for w, _ in sizes)}-{max(w for w, _ in sizes)} "
        f"px and heights {min(h for _, h in sizes)}-{max(h for _, h in sizes)} px. "
        f"Labels were generated by {coco['info'].get('description', 'unknown')}."
    )
    return {"id": "coco-overview", "source": "annotations.json", "text": text}


def category_chunks(coco):
    images = {image["id"]: image for image in coco["images"]}
    chunks = []
    for category in coco["categories"]:
        boxes = [a for a in coco["annotations"]
                 if a["category_id"] == category["id"]]
        if not boxes:
            text = f"Class {category['name']}: no boxes in the dataset."
        else:
            areas = [100 * relative_area(a, images[a["image_id"]]) for a in boxes]
            scores = [a.get("score", 0) for a in boxes]
            text = (
                f"Class {category['name']} (category_id {category['id']}): "
                f"{len(boxes)} boxes in {len({a['image_id'] for a in boxes})} "
                f"images. Box size as percent of image: mean {np.mean(areas):.1f}%, "
                f"min {min(areas):.2f}%, max {max(areas):.1f}%. Detector "
                f"confidence: mean {np.mean(scores):.2f}, min {min(scores):.2f}."
            )
        chunks.append({"id": f"class-{category['name'].replace(' ', '-')}",
                       "source": "annotations.json", "text": text})
    return chunks


def describe_image(image, boxes, names):
    parts = [
        f"{names[a['category_id']]} bbox {[round(v) for v in a['bbox']]} "
        f"covering {100 * relative_area(a, image):.2f}% of the image, "
        f"score {a.get('score', 0):.2f}"
        for a in boxes
    ]
    return (f"{image['file_name']} ({image['width']}x{image['height']}) has "
            f"{len(boxes)} boxes: " + "; ".join(parts) + ".")


def image_chunks(coco):
    names = {c["id"]: c["name"] for c in coco["categories"]}
    grouped = defaultdict(list)
    for annotation in coco["annotations"]:
        grouped[annotation["image_id"]].append(annotation)
    images = sorted(coco["images"], key=lambda image: image["id"])
    chunks = []
    for start in range(0, len(images), IMAGES_PER_CHUNK):
        batch = images[start:start + IMAGES_PER_CHUNK]
        text = " ".join(describe_image(image, grouped[image["id"]], names)
                        for image in batch)
        chunks.append({"id": f"images-{batch[0]['id']}-{batch[-1]['id']}",
                       "source": "annotations.json", "text": text})
    return chunks


def metrics_chunks(history):
    chunks = []
    for start in range(0, len(history), EPOCHS_PER_CHUNK):
        batch = history[start:start + EPOCHS_PER_CHUNK]
        lines = [
            f"Epoch {r['epoch']}: learning rate {r['lr']:.5f}, train loss "
            f"{r['train']['loss']:.4f}, val loss {r['val']['loss']:.4f}, val "
            f"accuracy {r['val']['accuracy']:.3f}, val IoU {r['val']['iou']:.3f}"
            f"{', new best model saved' if r['best_so_far'] else ''}."
            for r in batch
        ]
        chunks.append({"id": f"epochs-{batch[0]['epoch']}-{batch[-1]['epoch']}",
                       "source": "training_metrics.json", "text": " ".join(lines)})
    return chunks


def summary_chunk(summary):
    per_class = "; ".join(
        f"{name}: val accuracy {info['accuracy']}, val mean IoU "
        f"{info['mean_iou']}, {info['train_images']} train images, "
        f"{info['val_images']} val images"
        for name, info in summary["per_class"].items()
    )
    text = (
        f"Training summary: {summary['epochs_run']} epochs run, best epoch "
        f"{summary['best_epoch']} with val loss {summary['best_val_loss']}. "
        f"Early stopping triggered: {summary['stopped_early']}. Per class "
        f"results: {per_class}. Confusion matrix (rows true, columns "
        f"predicted, order {summary['confusion_matrix']['rows_true_cols_pred']}):"
        f" {summary['confusion_matrix']['values']}."
    )
    return {"id": "training-summary", "source": "training_summary.json",
            "text": text}


def build_chunks(coco, metrics_dir):
    chunks = [coco_overview_chunk(coco)] + category_chunks(coco) + image_chunks(coco)
    history_path = metrics_dir / "training_metrics.json"
    summary_path = metrics_dir / "training_summary.json"
    if history_path.exists():
        chunks += metrics_chunks(load_json(history_path))
    else:
        print(f"warning: {history_path} not found, training log not indexed")
    if summary_path.exists():
        chunks.append(summary_chunk(load_json(summary_path)))
    return chunks


class VectorStore:
    def __init__(self, model_name=EMBED_MODEL):
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def embed(self, texts):
        vectors = self.encoder.encode(texts, normalize_embeddings=True,
                                      convert_to_numpy=True)
        return vectors.astype(np.float32)

    def add(self, chunks):
        vectors = self.embed([chunk["text"] for chunk in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = chunks

    def search(self, query, k=TOP_K):
        scores, ids = self.index.search(self.embed([query]),
                                        min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0])]


class DatasetTools:
    def __init__(self, coco, summary=None):
        self.summary = summary
        self.images = {image["id"]: image for image in coco["images"]}
        self.names = {c["id"]: c["name"] for c in coco["categories"]}
        self.annotations = coco["annotations"]
        self.registry = {
            "find_small_boxes": self.find_small_boxes,
            "class_distribution": self.class_distribution,
            "find_low_confidence_boxes": self.find_low_confidence_boxes,
            "get_training_summary": self.get_training_summary,
        }

    def box_record(self, annotation):
        image = self.images[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        return {
            "annotation_id": annotation["id"],
            "file_name": image["file_name"],
            "class": self.names[annotation["category_id"]],
            "bbox_xywh": [round(x), round(y), round(w), round(h)],
            "area_px": round(w * h),
            "relative_area_pct": round(100 * relative_area(annotation, image), 3),
            "shorter_side_px": round(min(w, h)),
            "score": annotation.get("score"),
        }

    def find_small_boxes(self, max_relative_area_pct=1.0, min_side_px=32,
                         limit=10):
        max_relative_area_pct = float(max_relative_area_pct)
        min_side_px = float(min_side_px)
        records = [self.box_record(a) for a in self.annotations]
        flagged = [r for r in records
                   if r["relative_area_pct"] < max_relative_area_pct
                   or r["shorter_side_px"] < min_side_px]
        flagged.sort(key=lambda r: r["relative_area_pct"])
        areas = [r["relative_area_pct"] for r in records]
        return {
            "total_boxes": len(records),
            "flagged_count": len(flagged),
            "flagged_per_class": dict(Counter(r["class"] for r in flagged)),
            "dataset_median_relative_area_pct": round(statistics.median(areas), 2)
            if areas else None,
            "rules": {"max_relative_area_pct": max_relative_area_pct,
                      "min_side_px": min_side_px},
            "smallest_boxes": flagged[:int(limit)],
        }

    def class_distribution(self):
        box_counts = Counter(self.names[a["category_id"]] for a in self.annotations)
        image_sets = defaultdict(set)
        for annotation in self.annotations:
            image_sets[self.names[annotation["category_id"]]].add(
                annotation["image_id"])
        total = sum(box_counts.values())
        counts = {name: box_counts.get(name, 0) for name in self.names.values()}
        mean = total / len(counts) if counts else 0
        smallest = min(counts.values()) if counts else 0
        return {
            "total_boxes": total,
            "per_class": {
                name: {"boxes": count,
                       "images_containing": len(image_sets[name]),
                       "share_pct": round(100 * count / total, 1) if total else 0}
                for name, count in counts.items()
            },
            "imbalance_ratio_max_to_min": round(max(counts.values()) / smallest, 2)
            if smallest else None,
            "under_represented": [n for n, c in counts.items() if c < 0.5 * mean],
            "over_represented": [n for n, c in counts.items() if c > 1.5 * mean],
        }

    def find_low_confidence_boxes(self, max_score=0.4, limit=10):
        max_score = float(max_score)
        flagged = [self.box_record(a) for a in self.annotations
                   if a.get("score", 1.0) < max_score]
        flagged.sort(key=lambda r: r["score"])
        return {
            "threshold": max_score,
            "flagged_count": len(flagged),
            "flagged_per_class": dict(Counter(r["class"] for r in flagged)),
            "lowest_scores": flagged[:int(limit)],
        }

    def get_training_summary(self):
        if self.summary is None:
            return {"error": "training_summary.json not found, run train.py first"}
        report = {key: value for key, value in self.summary.items()
                  if key != "settings"}
        per_class = self.summary["per_class"]
        scored = {name: info["accuracy"] for name, info in per_class.items()
                  if info["accuracy"] is not None}
        if scored:
            report["weakest_class_by_accuracy"] = min(scored, key=scored.get)
            report["strongest_class_by_accuracy"] = max(scored, key=scored.get)
        return report

    def run(self, name, arguments):
        if name not in self.registry:
            return {"error": f"unknown tool {name}"}
        try:
            kwargs = json.loads(arguments) if arguments else {}
            return self.registry[name](**(kwargs or {}))
        except (TypeError, ValueError) as error:
            return {"error": f"bad arguments for {name}: {error}"}


class Auditor:
    def __init__(self, store, tools, client, model, top_k=TOP_K):
        self.store = store
        self.tools = tools
        self.client = client
        self.model = model
        self.top_k = top_k

    def chat(self, messages, use_tools=True):
        options = {"model": self.model, "messages": messages, "temperature": 0.1}
        if use_tools:
            options |= {"tools": TOOL_SCHEMAS, "tool_choice": "auto"}
        for attempt in range(MAX_API_RETRIES):
            try:
                return self.client.chat.completions.create(**options).choices[0].message
            except RateLimitError:
                wait = RATE_LIMIT_WAIT_SECONDS * (attempt + 1)
                print(f"  Groq rate limit reached, waiting {wait}s")
                time.sleep(wait)
            except BadRequestError as error:
                if attempt == MAX_API_RETRIES - 1:
                    raise
                print(f"  Groq rejected the request ({error.status_code}), retrying")
        raise RuntimeError("Groq API kept failing after retries")

    def ask(self, question):
        hits = self.store.search(question, self.top_k)
        context = "\n\n".join(f"[{chunk['id']}] {chunk['text']}"
                              for chunk, _ in hits)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Retrieved context:\n{context}\n\nQuestion: {question}"},
        ]
        tool_log = []
        for _ in range(MAX_TOOL_ROUNDS):
            message = self.chat(messages)
            if not message.tool_calls:
                return {"answer": message.content, "retrieved": hits,
                        "tool_calls": tool_log}
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {"id": call.id, "type": "function",
                     "function": {"name": call.function.name,
                                  "arguments": call.function.arguments}}
                    for call in message.tool_calls
                ],
            })
            for call in message.tool_calls:
                result = self.tools.run(call.function.name, call.function.arguments)
                tool_log.append({"name": call.function.name,
                                 "arguments": call.function.arguments,
                                 "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "name": call.function.name,
                                 "content": json.dumps(result)})
        final = self.chat(messages, use_tools=False)
        return {"answer": final.content, "retrieved": hits, "tool_calls": tool_log}


def format_result(question, result):
    lines = [f"### Q: {question}", "", "**Retrieved chunks:** " + ", ".join(
        f"`{chunk['id']}` ({score:.2f})" for chunk, score in result["retrieved"])]
    if result["tool_calls"]:
        lines.append("")
        lines.append("**Tool calls:**")
        for call in result["tool_calls"]:
            preview = json.dumps(call["result"])
            if len(preview) > 600:
                preview = preview[:600] + " ..."
            lines.append(f"- `{call['name']}({call['arguments']})`")
            lines.append(f"  - result: `{preview}`")
    else:
        lines.append("")
        lines.append("**Tool calls:** none (answered from retrieved context)")
    lines += ["", "**Answer:**", "", result["answer"] or "", ""]
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="RAG + tool-calling data auditor")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--demo", action="store_true",
                        help="run the built-in demo questions")
    parser.add_argument("--question", help="ask a single question")
    parser.add_argument("--model", default=None)
    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is missing. Put it in a .env file: "
                 "GROQ_API_KEY=your_key")
    model = args.model or os.getenv("GROQ_MODEL", DEFAULT_LLM)

    coco = load_json(args.data_dir / "annotations.json")
    chunks = build_chunks(coco, args.metrics_dir)
    store = VectorStore()
    store.add(chunks)
    print(f"indexed {len(chunks)} chunks into FAISS | LLM: {model}")
    summary_path = args.metrics_dir / "training_summary.json"
    summary = load_json(summary_path) if summary_path.exists() else None
    auditor = Auditor(store, DatasetTools(coco, summary), Groq(api_key=api_key),
                      model)

    if args.demo or args.question:
        questions = DEMO_QUESTIONS if args.demo else [args.question]
        report = [f"# Auditor demo run ({datetime.now():%Y-%m-%d %H:%M}, "
                  f"model {model})", ""]
        for question in questions:
            text = format_result(question, auditor.ask(question))
            print(text)
            report.append(text)
        out_path = args.metrics_dir / "auditor_demo.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(report), encoding="utf-8")
        print(f"saved {out_path}")
        return

    print("Ask about the dataset or training (type 'exit' to quit).")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            print(format_result(question, auditor.ask(question)))


if __name__ == "__main__":
    main()