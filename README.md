# Machinery Vision Auditor

**Built by Gaurav Sindhi** · B.Tech AI & ML (2026)

[gaurav.sindhi2703@gmail.com](mailto:gaurav.sindhi2703@gmail.com) · [LinkedIn](https://www.linkedin.com/in/gaurav-sindhi-bb085b257) · [GitHub](https://github.com/Gaurav-Sindhi)

---

An end-to-end pipeline that builds a labelled dataset of **construction machinery** from the web, trains a custom CNN on it from scratch, and audits both the data and the training run with an LLM agent that uses retrieval (RAG) and tool calling.

**Classes:** `excavator`, `bulldozer`, `crane`, `dump truck`

```
Wikimedia Commons ──Playwright──> 186 raw images
        │
        ▼
Grounding DINO (zero-shot) ──> COCO JSON (164 images, 200 boxes) ──> schema validator
        │
        ▼
dataset.py (OpenCV resize, normalize, affine augment) ──> train.py (custom CNN, TensorBoard)
        │                                                        │
        └──────── annotations.json + training_metrics.json + training_summary.json
                                     │
                                     ▼
              llm_auditor.py (FAISS RAG + Groq tool calling)
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO auto-labelling, COCO export and schema validation |
| `dataset.py` | COCO parser, PyTorch `Dataset` / `DataLoader`, OpenCV preprocessing with box-aware affine transforms |
| `train.py` | Custom residual CNN, custom loss, manual training loop, LR scheduler, early stopping, TensorBoard |
| `llm_auditor.py` | Chunking + embeddings + FAISS retrieval, Groq LLM with four custom Python tools, demo queries |
| `requirements.txt` | Exact pinned versions |
| `data/` | Images, `annotations.json`, scrape manifest, label previews, augmentation check |
| `outputs/` | Training metrics and summary, TensorBoard logs and screenshots, auditor demo transcript |

## Setup

Tested on Windows 11, Python 3.12, CPU only (Intel i5-1035G1, 8 GB RAM).

```bash
python -m venv venv
venv\Scripts\activate            # Linux / macOS: source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

Create a `.env` file for the auditor (free key from https://console.groq.com):

```
GROQ_API_KEY=your_key_here
```

## How to run

```bash
python collect_and_annotate.py --per-class 50
python dataset.py
python train.py
tensorboard --logdir outputs/tensorboard
python llm_auditor.py --demo
python llm_auditor.py
```

`collect_and_annotate.py` can run one stage at a time (`--stage scrape | annotate | validate`) and for selected classes (`--classes crane dump_truck`). Scraping is resumable: the manifest is saved after every image. All random steps use seed 42.

## Phase 1: collection and zero-shot annotation

**Scraping.** Playwright drives headless Chromium through Wikimedia Commons search results (`filetype:bitmap`, files only). Each result's original size and file size are read from the page; originals narrower than 1280 px, larger than 15 MB, or TIFF scans are skipped, and the 1280 px rendition is downloaded. Every image is decoded with OpenCV and rejected if broken or if its short side is under 600 px. Requests use a descriptive User-Agent, a delay between downloads, a 20 s timeout and back-off on HTTP 429.

**Auto-labelling.** `IDEA-Research/grounding-dino-tiny` (input resized to 512–768 px for CPU speed). Instead of the library's decoded text labels, each box's class is read directly from the model's token scores: for every class, the maximum sigmoid score over that class's prompt tokens is taken, and a box is kept if its best class scores at least 0.30. Class-agnostic NMS (IoU 0.5) removes duplicate boxes, and boxes are clipped to the image and converted from corners to COCO `[x, y, width, height]`.

**A finding from this step: Grounding DINO class bias.** With one prompt listing all four classes (`--prompt-mode all`), the model assigned almost every machine to the first phrases of the prompt:

| Prompt | Images labelled | excavator | bulldozer | crane | dump truck |
| --- | --- | --- | --- | --- | --- |
| All four classes in one prompt | 186 | 149 | 112 | 23 | **1** |
| Search-term prompt (final) | 164 | 57 | 49 | 43 | 51 |

The final dataset uses **query-guided prompts** (`--prompt-mode query`, the default): each image is prompted only with the class it was searched for (for example `dump truck .`), so Grounding DINO localises that machine. This is still zero-shot, costs one forward pass per image, and fixed the bias. The trade-off: other machine types in the background of an image are not labelled. The first result is kept in `data/annotations_all_class_prompt.json` for comparison.

**COCO validation.** Before training, the file is checked for required keys, unique ids, valid `image_id` and `category_id` references, positive box sizes, boxes inside image bounds, `area == width × height`, valid `iscrowd`, and that every image file exists. Any failure stops the pipeline.

**Preprocessing (`dataset.py`).** Resize to 224 × 224 (`INTER_AREA`), then, for training, one random affine matrix combining rotation (±10°), scale (0.85–1.15), translation (±5%) and horizontal flip (p = 0.5). The **same matrix** transforms the pixels, all four corners of every box, and any polygon masks. A transformed box is the min/max of its four transformed corners, clipped to the image; it is dropped if under 30% remains visible or a side is under 4 px. A half-pixel correction (`to_pixel_matrix`) aligns OpenCV's pixel-centre convention with COCO's continuous coordinates; it halves the box error compared with using the raw matrix. Normalisation uses per-channel mean and std computed on the training split only.

**Geometry check.** `python dataset.py` warps synthetic images containing a known rectangle with 300 random transforms and compares the transformed box with where the pixels actually landed:

```
geometry test: 300 random transforms, mean box error 0.25 px, max 0.66 px
saved data/augmentation_check.jpg
```

Sub-pixel error on a 224 px image confirms that boxes follow every transform.

![Augmented samples with transformed boxes](data/augmentation_check.jpg)

## Phase 2: custom CNN training

**Task.** For each image the model predicts the class and bounding box of the main (largest) object. The train/validation split (80/20) is stratified by that class: 132 training and 32 validation images.

**Architecture (`MachineryNet`, 1,979,176 parameters, no pretrained backbone):**

| Stage | Output (C × H × W) | Notes |
| --- | --- | --- |
| Stem: Conv 5×5 stride 2 + BN + ReLU + MaxPool | 32 × 56 × 56 | Large first kernel sees more context; early downsampling keeps CPU cost low |
| Residual block + MaxPool | 48 × 28 × 28 | Two 3×3 convs + BN, 1×1 projection skip |
| Residual block + MaxPool | 96 × 14 × 14 | Channels double as resolution halves |
| Residual block + MaxPool | 192 × 7 × 7 | |
| Residual block | 256 × 7 × 7 | 7 × 7 grid keeps spatial layout for the box head |
| Class head | 4 logits | Global average pool → Dropout 0.3 → Linear |
| Box head | 4 values | 1×1 conv → flatten 7×7 map → MLP → sigmoid (cx, cy, w, h) → (x1, y1, x2, y2) |

Design decisions:

- **Depth (9 conv layers):** deep enough to build part-level features (bucket, boom, tracks, dump bed) but small enough to train from scratch on a few hundred images on a CPU.
- **3×3 kernels** in the blocks: two stacked 3×3 convs see 5×5 with fewer parameters and an extra non-linearity. Only the stem uses 5×5.
- **Skip connections:** each block adds its input (through a 1×1 projection when channels change), which keeps gradients flowing and makes the deeper network as easy to optimise as a shallow one.
- **BatchNorm + Dropout + weight decay:** stabilise training and regularise for a small dataset.
- **Separate heads:** classification needs *what* (pooled features); localisation needs *where*, so the box head keeps the 7 × 7 spatial map instead of pooling it away. Predicting (cx, cy, w, h) through a sigmoid guarantees x2 > x1 and keeps boxes inside the image.

**Custom loss (`DetectionLoss`):**

```
loss = CE(class-weighted, label smoothing 0.1) + 5 × SmoothL1(box) + 2 × (1 − GIoU)
```

Class weights are inverse class frequency from the training split (`[0.82, 1.14, 1.27, 0.89]` for excavator, bulldozer, crane, dump truck). GIoU still gives a gradient when the predicted and true boxes do not overlap.

**Training loop.** A manual PyTorch loop (no Trainer) with AdamW (lr 1e-3, weight decay 1e-4), `ReduceLROnPlateau` (factor 0.5, patience 3) on validation loss, gradient clipping (max norm 5), a non-finite-loss guard, and early stopping (patience 8) that keeps the best checkpoint. The model, the inputs and the loss's class weights are placed on one device; `model.train()` / `model.eval()` and `torch.no_grad()` are switched correctly for each phase.

**Tracking.** TensorBoard logs train/validation curves for total loss, each loss part, accuracy, IoU, hit@0.5 and learning rate. At every epoch it also logs a grid of augmented training samples with their boxes, and validation predictions (red) against the ground truth (green). Per-epoch metrics go to `outputs/training_metrics.json` and the final evaluation to `outputs/training_summary.json`.

### Results (CPU, about 28 s per epoch)

Early stopping triggered after 32 epochs; the best model is from **epoch 24**.

| Metric at best epoch | Train | Validation |
| --- | --- | --- |
| Total loss | 1.42 | 2.39 |
| Classification accuracy | 90.9% | 59.4% |
| Mean box IoU | 0.71 | 0.62 |
| Correct class and IoU ≥ 0.5 | 76.5% | 37.5% |

| Class | Train images | Val images | Val accuracy | Val mean IoU |
| --- | --- | --- | --- | --- |
| excavator | 40 | 10 | 60.0% | 0.60 |
| bulldozer | 29 | 7 | 28.6% | 0.66 |
| crane | 26 | 6 | 83.3% | 0.58 |
| dump truck | 37 | 9 | 66.7% | 0.62 |

**Reading the curves.** Training loss falls steadily, while validation loss flattens after about epoch 16–24; training accuracy reaches about 94% while validation stays around 55–60%. The model **overfits**, as expected for a CNN trained from scratch on 132 images. Early stopping and checkpointing select the epoch with the lowest validation loss. Localisation generalises better than classification (validation IoU 0.62 for every class). Bulldozer is the hardest class because bulldozers and excavators share colour, tracks and setting.

Loss (training: lower line, validation: upper line):

![Loss curves](outputs/tensorboard_loss.png)

Accuracy (training: upper line, validation: lower line):

![Accuracy curves](outputs/tensorboard_accuracy.png)

Augmented training samples and validation predictions (red) against ground truth (green):

![TensorBoard images](outputs/tensorboard_images.png)

## Phase 3: agentic RAG auditor

1. **Ingestion and chunking.** The COCO file is turned into text chunks: a dataset overview, one chunk per class (counts, size and confidence statistics), and one chunk per 3 images (file name, every box, its share of the image, its score). The training log becomes one chunk per 5 epochs plus a summary chunk. 68 chunks in total.
2. **Embedding and retrieval.** `all-MiniLM-L6-v2` embeddings (normalised) in a FAISS inner-product index, which is cosine similarity. The top 6 chunks ground every question.
3. **Tool calling.** The Groq-hosted LLM (`openai/gpt-oss-120b`; set `GROQ_MODEL` in `.env` to change it) can call four Python tools that compute directly from the JSON files:
   - `find_small_boxes`: box area as a share of the image and shorter side in pixels; flags suspiciously small boxes.
   - `class_distribution`: boxes and images per class, imbalance ratio, under- and over-represented classes.
   - `find_low_confidence_boxes`: auto-labels below a confidence threshold, grouped by class.
   - `get_training_summary`: best epoch, early stopping, per-class accuracy and IoU, confusion matrix, weakest class.

   The agent loop runs the requested tools, returns their JSON results to the model and repeats (up to 4 rounds) until it gives a final answer. Invalid tool arguments return an error message to the model instead of crashing, and Groq rate limits are retried with back-off.

### Demo run (`python llm_auditor.py --demo`)

Full transcript with retrieved chunks and tool results: [`outputs/auditor_demo.md`](outputs/auditor_demo.md).

**Scenario 1: suspiciously small boxes.** Tool call: `find_small_boxes({"limit":10,"max_relative_area_pct":1,"min_side_px":32})`

```
flagged_count: 2   dataset_median_relative_area_pct: 37.84
bulldozer_033.jpg          bulldozer   bbox [421, 344, 50, 50]  0.23% of image  score 0.33
dump_truck_ab85279b09.jpg  dump truck  bbox [448, 409, 97, 58]  0.52% of image  score 0.45
```

> Two boxes are flagged as suspiciously small (≤ 1% of image area) … Review these two annotations manually; they likely miss the machinery or capture only a tiny fragment.

**Scenario 2: class balance.** The model first passed an invalid argument (`class_distribution({"limit":10})`), received the tool's error message, and corrected itself with `class_distribution({})`:

```
excavator 57 (28.5%)  bulldozer 49 (24.5%)  crane 43 (21.5%)  dump truck 51 (25.5%)
imbalance_ratio_max_to_min: 1.33   under_represented: []   over_represented: []
```

> The dataset is reasonably balanced; no immediate re-sampling is needed … consider modest data augmentation for the bulldozer class if its validation accuracy does not improve.

**Scenario 3: low-confidence auto-labels.** Tool call: `find_low_confidence_boxes({"limit":10,"max_score":0.4})` returned 47 boxes below 0.4 (crane 18, dump truck 16, bulldozer 8, excavator 5), lowest `crane_c73d467b1d.jpg` at 0.31.

**Scenario 4: training audit.** Tool call: `get_training_summary({})`

> Best validation loss: epoch 24 (2.3866). Early stopping: yes, training stopped after 32 epochs. Worst-handled class: bulldozer (lowest validation accuracy ≈ 28.6%).

## Limitations and next steps

- **Auto-labels are not human-verified.** The auditor surfaces the boxes to review first (47 low-confidence and 2 tiny boxes).
- **Query-guided prompts** label only the searched class in each image; other machines in the background stay unlabelled, and a wrong web search result would carry the search label. Running one prompt per class over every image would remove this at four times the cost.
- **Overfitting:** more images, stronger photometric augmentation (colour jitter, blur) or a pretrained backbone (not allowed in this assignment) would narrow the train/validation gap.
- **One object per image:** the model predicts the main object only; a multi-object head (for example anchor-free, CenterNet style) is the natural next step.
- **Boxes after rotation are slightly loose** because only boxes are available; SAM masks would give tight boxes after any transform (the polygon path in `dataset.py` is already implemented).

## Data licence

All images come from Wikimedia Commons under free licences. For crane and dump truck images, the source page is stored in `data/scrape_manifest.json` and in the `source_url` field of `annotations.json`. The excavator and bulldozer images were downloaded by an earlier version of the scraper that did not record source pages; their `source_url` is `unknown`.