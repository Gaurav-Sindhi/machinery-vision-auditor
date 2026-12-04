# Auditor demo run (2026-12-04 18:36, model openai/gpt-oss-120b)

### Q: Are there suspiciously small bounding boxes that could be labelling mistakes? List the worst ones with their file names.

**Retrieved chunks:** `coco-overview` (0.39), `images-133-135` (0.36), `images-127-129` (0.35), `images-130-132` (0.35), `images-151-153` (0.35), `images-163-164` (0.35)

**Tool calls:**
- `find_small_boxes({"limit":10,"max_relative_area_pct":1,"min_side_px":32})`
  - result: `{"total_boxes": 200, "flagged_count": 2, "flagged_per_class": {"bulldozer": 1, "dump truck": 1}, "dataset_median_relative_area_pct": 37.84, "rules": {"max_relative_area_pct": 1.0, "min_side_px": 32.0}, "smallest_boxes": [{"annotation_id": 47, "file_name": "bulldozer_033.jpg", "class": "bulldozer", "bbox_xywh": [421, 344, 50, 50], "area_px": 2507, "relative_area_pct": 0.23, "shorter_side_px": 50, "score": 0.3343}, {"annotation_id": 124, "file_name": "dump_truck_ab85279b09.jpg", "class": "dump truck", "bbox_xywh": [448, 409, 97, 58], "area_px": 5565, "relative_area_pct": 0.515, "shorter_side_px" ...`

**Answer:**

**Findings**  
- Two boxes are flagged as suspiciously small (≤ 1 % of image area).  
- **bulldozer_033.jpg** – bbox [421, 344, 50, 50] (area ≈ 2.5 k px, 0.23 % of image, shorter side = 50 px, confidence 0.33).  
- **dump_truck_ab85279b09.jpg** – bbox [448, 409, 97, 58] (area ≈ 5.6 k px, 0.52 % of image, shorter side = 58 px, confidence ≈ 0.45).

**Recommendations**  
1. Review these two annotations manually; they likely miss the machinery or capture only a tiny fragment.  
2. If confirmed erroneous, delete or correct them and re‑run Grounding DINO on the affected images to improve training data quality.

### Q: Is the dataset class balanced? Which class is under-represented and what should we do about it?

**Retrieved chunks:** `class-dump-truck` (0.32), `class-crane` (0.32), `coco-overview` (0.30), `epochs-1-5` (0.29), `training-summary` (0.28), `epochs-26-30` (0.27)

**Tool calls:**
- `class_distribution({"limit":10})`
  - result: `{"error": "bad arguments for class_distribution: DatasetTools.class_distribution() got an unexpected keyword argument 'limit'"}`
- `class_distribution({})`
  - result: `{"total_boxes": 200, "per_class": {"excavator": {"boxes": 57, "images_containing": 50, "share_pct": 28.5}, "bulldozer": {"boxes": 49, "images_containing": 36, "share_pct": 24.5}, "crane": {"boxes": 43, "images_containing": 32, "share_pct": 21.5}, "dump truck": {"boxes": 51, "images_containing": 46, "share_pct": 25.5}}, "imbalance_ratio_max_to_min": 1.33, "under_represented": [], "over_represented": []}`

**Answer:**

**Findings**  
- The class distribution from the COCO JSON shows: excavator 57 boxes (28.5 %), bulldozer 49 boxes (24.5 %), crane 43 boxes (21.5 %), dump‑truck 51 boxes (25.5 %).  
- The largest‑to‑smallest class ratio is only 1.33 :1, and the tool reports no under‑ or over‑represented class.

**Recommendation**  
- The dataset is reasonably balanced; no immediate re‑sampling is needed.  
- Continue monitoring class‑specific validation performance (e.g., crane already has high accuracy, bulldozer is lower) and consider modest data‑augmentation for the bulldozer class if its validation accuracy does not improve.

### Q: Which annotations have low confidence scores from the auto-labeller, and which classes do they belong to?

**Retrieved chunks:** `class-bulldozer` (0.36), `epochs-26-30` (0.34), `epochs-21-25` (0.33), `epochs-31-32` (0.33), `epochs-1-5` (0.33), `epochs-16-20` (0.31)

**Tool calls:**
- `find_low_confidence_boxes({"limit":10,"max_score":0.4})`
  - result: `{"threshold": 0.4, "flagged_count": 47, "flagged_per_class": {"crane": 18, "dump truck": 16, "excavator": 5, "bulldozer": 8}, "lowest_scores": [{"annotation_id": 79, "file_name": "crane_c73d467b1d.jpg", "class": "crane", "bbox_xywh": [394, 14, 425, 922], "area_px": 392296, "relative_area_pct": 31.958, "shorter_side_px": 425, "score": 0.3101}, {"annotation_id": 59, "file_name": "crane_2f82e3847f.jpg", "class": "crane", "bbox_xywh": [142, 216, 572, 213], "area_px": 122022, "relative_area_pct": 11.176, "shorter_side_px": 213, "score": 0.3143}, {"annotation_id": 58, "file_name": "crane_238753d5ca. ...`

**Answer:**

**Findings**  
- The auto‑labeller produced **47 low‑confidence boxes** (score < 0.4).  
- **Class distribution of these low‑confidence annotations:**  

| Class | Count |
|-------|-------|
| crane | 18 |
| dump truck | 16 |
| bulldozer | 8 |
| excavator | 5 |

- The lowest‑scoring examples (score ≈ 0.31‑0.33) include:  

| annotation_id | file_name | class | score |
|---------------|-----------|-------|-------|
| 79 | crane_c73d467b1d.jpg | crane | 0.3101 |
| 59 | crane_2f82e3847f.jpg | crane | 0.3143 |
| 58 | crane_238753d5ca.jpg | crane | 0.3148 |
| 119 | dump_truck_9d33004da4.jpg | dump truck | 0.3155 |
| 76 | crane_b9f3c315d3.jpg | crane | 0.3184 |
| 157 | excavator_010.jpg | excavator | 0.3201 |
| 118 | dump_truck_8c3a2674c7.jpg | dump truck | 0.3257 |
| 86 | crane_f30abe1afd.jpg | crane | 0.3285 |
| 108 | dump_truck_48590ba134.jpg | dump truck | 0.3311 |
| 102 | dump_truck_287b82b8db.jpg | dump truck | 0.3324 |

**Recommendations**  
1. **Review and correct the 47 flagged boxes**, focusing first on the crane and dump‑truck classes where the majority of low‑confidence detections occur.  
2. **Retrain or fine‑tune the detector** with the corrected annotations; consider increasing the confidence threshold for pseudo‑label acceptance (e.g., ≥ 0.5) to reduce noisy training data.

### Q: How did training go? Which epoch had the best validation loss, did early stopping trigger, and which class does the model handle worst?

**Retrieved chunks:** `epochs-6-10` (0.56), `epochs-11-15` (0.56), `epochs-31-32` (0.53), `epochs-1-5` (0.53), `epochs-21-25` (0.53), `epochs-16-20` (0.52)

**Tool calls:**
- `get_training_summary({})`
  - result: `{"best_epoch": 24, "best_val_loss": 2.3866, "epochs_run": 32, "stopped_early": true, "best_epoch_metrics": {"epoch": 24, "lr": 0.00025, "seconds": 27.8, "train": {"loss": 1.4246, "cls": 0.613, "l1": 0.0417, "giou": 0.3015, "accuracy": 0.9091, "iou": 0.7061, "hit50": 0.7652}, "val": {"loss": 2.3866, "cls": 1.2384, "l1": 0.0678, "giou": 0.4046, "accuracy": 0.5938, "iou": 0.6159, "hit50": 0.375}, "best_so_far": true}, "per_class": {"excavator": {"val_images": 10, "train_images": 40, "accuracy": 0.6, "mean_iou": 0.604}, "bulldozer": {"val_images": 7, "train_images": 29, "accuracy": 0.2857, "mean_i ...`

**Answer:**

**Findings**  
- **Best validation loss:** Epoch 24 (val loss = 2.3866).  
- **Early stopping:** Yes – training stopped early after 32 epochs (early‑stopping flag true).  
- **Worst‑handled class:** *bulldozer* (lowest validation accuracy ≈ 28.6 %).  

**Recommendations**  
1. Augment or re‑label bulldozer samples to improve class balance and representation.  
2. Consider lowering the confidence threshold or adding harder‑negative mining for bulldozer instances to boost its detection accuracy.
