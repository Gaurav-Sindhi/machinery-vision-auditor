import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import quote_plus

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

CATEGORIES = ["excavator", "bulldozer", "crane", "dump truck"]
SEARCH_TERMS = {
    "excavator": "excavator",
    "bulldozer": "bulldozer",
    "crane": "mobile crane",
    "dump truck": "dump truck",
}
SEARCH_URL = (
    "https://commons.wikimedia.org/w/index.php?title=Special:Search"
    "&search={query}&ns6=1&fulltext=1&limit=100&offset={offset}"
)
USER_AGENT = "ConstructionMachineryDataset/1.0 (educational assignment)"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DETECT_SHORT_SIDE = 512
DETECT_LONG_SIDE = 768
TARGET_WIDTH = 1280
MIN_SIDE = 600
MAX_FILE_MB = 15
DOWNLOAD_TIMEOUT_MS = 20000
MAX_OFFSET = 500
REQUIRED_KEYS = {
    "root": ["info", "images", "annotations", "categories"],
    "image": ["id", "file_name", "width", "height"],
    "annotation": ["id", "image_id", "category_id", "bbox", "area", "iscrowd"],
    "category": ["id", "name"],
}


def parse_dimensions(text):
    match = re.search(r"([\d,]+)\s*[×x]\s*([\d,]+)", text or "")
    if match is None:
        return None
    width = int(match.group(1).replace(",", ""))
    height = int(match.group(2).replace(",", ""))
    return width, height


def parse_file_size_mb(text):
    match = re.search(r"\(([\d.,]+)\s*(KB|MB|GB)\)", text or "")
    if match is None:
        return None
    value = float(match.group(1).replace(",", ""))
    return value * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[match.group(2)]


def large_thumbnail_url(src):
    if src.startswith("//"):
        src = "https:" + src
    if "/thumb/" not in src:
        return None
    return re.sub(
        r"/(lossy-page\d+-)?\d+px-",
        lambda match: f"/{match.group(1) or ''}{TARGET_WIDTH}px-",
        src,
    )


def read_search_page(page, query, offset):
    search = quote_plus(f"{query} filetype:bitmap")
    page.goto(
        SEARCH_URL.format(query=search, offset=offset),
        wait_until="domcontentloaded",
        timeout=60000,
    )
    return page.eval_on_selector_all(
        "li.mw-search-result",
        """items => items.map(item => {
            const img = item.querySelector('img');
            const data = item.querySelector('.mw-search-result-data');
            const link = item.querySelector('.mw-search-result-heading a');
            return {
                src: img ? img.getAttribute('src') : null,
                info: data ? data.textContent : '',
                page: link ? link.href : ''
            };
        })""",
    )


def find_candidates(page, query, limit, seen):
    candidates = []
    offset = 0
    while len(candidates) < limit and offset < MAX_OFFSET:
        rows = read_search_page(page, query, offset)
        if not rows:
            break
        for row in rows:
            if not row["src"]:
                continue
            size = parse_dimensions(row["info"])
            if size is not None and size[0] < TARGET_WIDTH:
                continue
            file_mb = parse_file_size_mb(row["info"])
            if file_mb is not None and file_mb > MAX_FILE_MB:
                continue
            url = large_thumbnail_url(row["src"])
            if url is None or url in seen or re.search(r"\.tiff?/", url, re.I):
                continue
            seen.add(url)
            candidates.append({"url": url, "page": row["page"]})
        offset += 100
    return candidates


def download_image(request, url, path):
    for attempt in range(2):
        try:
            response = request.get(url, timeout=DOWNLOAD_TIMEOUT_MS)
        except PlaywrightError:
            return "timeout"
        if response.status == 429:
            time.sleep(10 * (attempt + 1))
            continue
        if not response.ok:
            return f"HTTP {response.status}"
        buffer = np.frombuffer(response.body(), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            return "not an image"
        if min(image.shape[:2]) < MIN_SIDE:
            return "too small"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return "ok"
    return "rate limited (429)"


def file_name_for(category, url):
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{category.replace(' ', '_')}_{digest}.jpg"


def load_manifest(path):
    if path.exists():
        return json.loads(path.read_text())
    return []


def scrape(image_dir, manifest_path, per_class, delay, categories):
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    seen = {entry["image_url"] for entry in manifest}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        for category in categories:
            query = SEARCH_TERMS[category]
            saved = sum(1 for entry in manifest if entry["search_term"] == query)
            if saved >= per_class:
                print(f"{category}: already have {saved} images")
                continue
            candidates = find_candidates(page, query, per_class * 3, set(seen))
            for candidate in candidates:
                if saved >= per_class:
                    break
                file_name = file_name_for(category, candidate["url"])
                started = time.time()
                status = download_image(context.request, candidate["url"],
                                        image_dir / file_name)
                seconds = time.time() - started
                if status != "ok":
                    print(f"  {category}: skipped ({status}, {seconds:.0f}s)")
                    continue
                saved += 1
                seen.add(candidate["url"])
                manifest.append({
                    "file_name": file_name,
                    "search_term": query,
                    "image_url": candidate["url"],
                    "source_page": candidate["page"],
                })
                manifest_path.write_text(json.dumps(manifest, indent=2))
                print(f"  {category}: {saved}/{per_class} saved ({seconds:.1f}s)")
                time.sleep(delay)
            print(f"{category}: saved {saved} images")
        browser.close()
    return manifest


def load_detector(device):
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.size = {"shortest_edge": DETECT_SHORT_SIDE,
                                      "longest_edge": DETECT_LONG_SIDE}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    return processor, model.to(device).eval()


def category_from_file(file_name):
    for name in CATEGORIES:
        if file_name.startswith(name.replace(" ", "_") + "_"):
            return name
    return None


def build_prompt(names):
    return " . ".join(names) + " ."


def phrase_token_spans(tokenizer, input_ids, names):
    ids = input_ids.tolist()
    spans = []
    for name in names:
        piece = tokenizer(name, add_special_tokens=False)["input_ids"]
        starts = [i for i in range(len(ids) - len(piece) + 1)
                  if ids[i:i + len(piece)] == piece]
        if not starts:
            raise ValueError(f"class '{name}' not found in the prompt tokens")
        spans.append((starts[0], starts[0] + len(piece)))
    return spans


def class_scores_per_box(token_probs, spans):
    return torch.stack([token_probs[:, start:end].max(dim=1).values
                        for start, end in spans], dim=1)


def to_pixel_corners(boxes, width, height):
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([(cx - w / 2) * width, (cy - h / 2) * height,
                        (cx + w / 2) * width, (cy + h / 2) * height], dim=-1)


def detect_objects(image, processor, model, device, box_threshold, names):
    inputs = processor(images=image, text=build_prompt(names),
                       return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    token_probs = outputs.logits[0].sigmoid().cpu()
    spans = phrase_token_spans(processor.tokenizer,
                               inputs["input_ids"][0].cpu(), names)
    scores, best = class_scores_per_box(token_probs, spans).max(dim=1)
    keep = scores >= box_threshold
    boxes = to_pixel_corners(outputs.pred_boxes[0].cpu()[keep],
                             image.width, image.height)
    category_ids = torch.tensor([CATEGORIES.index(names[i]) + 1
                                 for i in best[keep].tolist()], dtype=torch.long)
    return boxes, scores[keep], category_ids


def clip_box(box, width, height):
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(width), x2), min(float(height), y2)
    return x1, y1, x2 - x1, y2 - y1


def to_coco_boxes(boxes, scores, category_ids, size, iou_threshold):
    width, height = size
    if len(boxes) == 0:
        return []
    keep = nms(boxes, scores, iou_threshold)
    detections = []
    for index in keep.tolist():
        x, y, w, h = clip_box(boxes[index].tolist(), width, height)
        if w < 1 or h < 1:
            continue
        bbox = [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]
        detections.append({
            "category_id": int(category_ids[index]),
            "bbox": bbox,
            "area": round(bbox[2] * bbox[3], 2),
            "score": round(float(scores[index]), 4),
        })
    return detections


def empty_coco():
    return {
        "info": {
            "description": "Construction machinery dataset, auto-labelled "
                           "with Grounding DINO",
            "version": "1.0",
            "year": date.today().year,
            "date_created": date.today().isoformat(),
        },
        "licenses": [{
            "id": 1,
            "name": "Wikimedia Commons free licences (see source_url)",
            "url": "https://commons.wikimedia.org",
        }],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index + 1, "name": name, "supercategory": "construction_machine"}
            for index, name in enumerate(CATEGORIES)
        ],
    }


def annotate(data_dir, device, box_threshold, iou_threshold, prompt_mode):
    manifest = load_manifest(data_dir / "scrape_manifest.json")
    sources = {entry["file_name"]: entry["source_page"] for entry in manifest}
    files = sorted(path.name for path in (data_dir / "images").glob("*.jpg"))
    processor, model = load_detector(device)
    coco = empty_coco()
    for position, file_name in enumerate(files, start=1):
        image = Image.open(data_dir / "images" / file_name).convert("RGB")
        query = category_from_file(file_name)
        names = [query] if prompt_mode == "query" and query else CATEGORIES
        boxes, scores, labels = detect_objects(
            image, processor, model, device, box_threshold, names
        )
        detections = to_coco_boxes(boxes, scores, labels, image.size, iou_threshold)
        print(f"[{position}/{len(files)}] {file_name}: {len(detections)} boxes")
        if not detections:
            continue
        image_id = len(coco["images"]) + 1
        coco["images"].append({
            "id": image_id,
            "file_name": file_name,
            "width": image.width,
            "height": image.height,
            "license": 1,
            "source_url": sources.get(file_name, "unknown"),
        })
        for detection in detections:
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1,
                "image_id": image_id,
                **detection,
                "iscrowd": 0,
                "segmentation": [],
            })
    return coco


def check_items(items, kind):
    errors = []
    ids = [item.get("id") for item in items]
    if len(ids) != len(set(ids)):
        errors.append(f"duplicate {kind} ids")
    for item in items:
        missing = [key for key in REQUIRED_KEYS[kind] if key not in item]
        if missing:
            errors.append(f"{kind} {item.get('id')} is missing {missing}")
    return errors


def check_annotation(annotation, images, category_ids):
    prefix = f"annotation {annotation['id']}"
    image = images.get(annotation["image_id"])
    if image is None:
        return [f"{prefix}: unknown image_id {annotation['image_id']}"]
    errors = []
    if annotation["category_id"] not in category_ids:
        errors.append(f"{prefix}: unknown category_id {annotation['category_id']}")
    bbox = annotation["bbox"]
    if len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
        return errors + [f"{prefix}: bbox must be 4 numbers"]
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        errors.append(f"{prefix}: bbox width and height must be positive")
    if x < 0 or y < 0 or x + w > image["width"] + 1 or y + h > image["height"] + 1:
        errors.append(f"{prefix}: bbox goes outside the image")
    if abs(annotation["area"] - w * h) > 1:
        errors.append(f"{prefix}: area does not match bbox")
    if annotation["iscrowd"] not in (0, 1):
        errors.append(f"{prefix}: iscrowd must be 0 or 1")
    return errors


def validate_coco(coco, image_dir):
    errors = [f"missing top-level key: {key}"
              for key in REQUIRED_KEYS["root"] if key not in coco]
    if errors:
        return errors
    errors += check_items(coco["images"], "image")
    errors += check_items(coco["annotations"], "annotation")
    errors += check_items(coco["categories"], "category")
    if errors:
        return errors
    images = {image["id"]: image for image in coco["images"]}
    category_ids = {category["id"] for category in coco["categories"]}
    for image in coco["images"]:
        if not (image_dir / image["file_name"]).exists():
            errors.append(f"image file not found: {image['file_name']}")
    for annotation in coco["annotations"]:
        errors += check_annotation(annotation, images, category_ids)
    return errors


def save_previews(coco, image_dir, preview_dir, count=8):
    preview_dir.mkdir(parents=True, exist_ok=True)
    names = {category["id"]: category["name"] for category in coco["categories"]}
    step = max(1, len(coco["images"]) // count)
    for image in coco["images"][::step][:count]:
        picture = cv2.imread(str(image_dir / image["file_name"]))
        for annotation in coco["annotations"]:
            if annotation["image_id"] != image["id"]:
                continue
            x, y, w, h = map(int, annotation["bbox"])
            label = f"{names[annotation['category_id']]} {annotation['score']:.2f}"
            cv2.rectangle(picture, (x, y), (x + w, y + h), (0, 200, 0), 3)
            cv2.putText(picture, label, (x, max(25, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        cv2.imwrite(str(preview_dir / image["file_name"]), picture)


def print_summary(coco):
    counts = Counter(a["category_id"] for a in coco["annotations"])
    print(f"images: {len(coco['images'])}, "
          f"annotations: {len(coco['annotations'])}")
    for category in coco["categories"]:
        print(f"  {category['name']}: {counts.get(category['id'], 0)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scrape construction machinery images and auto-label them"
    )
    parser.add_argument("--stage", choices=["scrape", "annotate", "validate", "all"],
                        default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--classes", nargs="+",
                        choices=[name.replace(" ", "_") for name in CATEGORIES],
                        default=[name.replace(" ", "_") for name in CATEGORIES])
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--prompt-mode", choices=["query", "all"], default="query")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = args.data_dir / "images"
    manifest_path = args.data_dir / "scrape_manifest.json"
    coco_path = args.data_dir / "annotations.json"

    if args.stage in ("scrape", "all"):
        categories = [name.replace("_", " ") for name in args.classes]
        manifest = scrape(image_dir, manifest_path, args.per_class, args.delay,
                          categories)
        print(f"total images saved: {len(manifest)}")

    if args.stage in ("annotate", "all"):
        coco = annotate(args.data_dir, args.device, args.box_threshold,
                        args.iou_threshold, args.prompt_mode)
        coco_path.write_text(json.dumps(coco, indent=2))
        save_previews(coco, image_dir, args.data_dir / "previews")

    if args.stage in ("annotate", "validate", "all"):
        coco = json.loads(coco_path.read_text())
        errors = validate_coco(coco, image_dir)
        if errors:
            print("COCO validation FAILED:")
            for error in errors[:20]:
                print(f"  - {error}")
            sys.exit(1)
        print("COCO validation passed")
        print_summary(coco)


if __name__ == "__main__":
    main()