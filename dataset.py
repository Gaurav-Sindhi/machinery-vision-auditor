import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGE_SIZE = 224
PAD_VALUE = (114, 114, 114)
MIN_BOX_SIDE = 4.0
MIN_VISIBLE_RATIO = 0.3
MAX_AUGMENT_TRIES = 10


def load_coco(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def index_annotations(coco):
    grouped = {image["id"]: [] for image in coco["images"]}
    for annotation in coco["annotations"]:
        grouped[annotation["image_id"]].append(annotation)
    return grouped


def main_category(annotations):
    return max(annotations, key=lambda a: a["area"])["category_id"]


def split_image_ids(coco, val_ratio=0.2, seed=42):
    by_class = {}
    for image_id, annotations in index_annotations(coco).items():
        if annotations:
            by_class.setdefault(main_category(annotations), []).append(image_id)
    rng = random.Random(seed)
    train_ids, val_ids = [], []
    for category_id in sorted(by_class):
        ids = sorted(by_class[category_id])
        rng.shuffle(ids)
        cut = max(1, round(len(ids) * val_ratio))
        val_ids += ids[:cut]
        train_ids += ids[cut:]
    return sorted(train_ids), sorted(val_ids)


def coco_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def box_areas(boxes):
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def transform_points(points, matrix):
    ones = np.ones((len(points), 1), dtype=np.float32)
    return (np.hstack([points, ones]) @ matrix.T).astype(np.float32)


def transform_boxes(boxes, matrix, width, height):
    moved, keep = [], []
    for x1, y1, x2, y2 in boxes:
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        points = transform_points(corners, matrix)
        raw = np.concatenate([points.min(axis=0), points.max(axis=0)])
        clipped = np.clip(raw, 0, [width, height, width, height])
        raw_area = (raw[2] - raw[0]) * (raw[3] - raw[1])
        new_w, new_h = clipped[2] - clipped[0], clipped[3] - clipped[1]
        visible = (new_w * new_h) / raw_area if raw_area > 0 else 0.0
        keep.append(bool(min(new_w, new_h) >= MIN_BOX_SIDE
                         and visible >= MIN_VISIBLE_RATIO))
        moved.append(clipped)
    return np.array(moved, dtype=np.float32).reshape(-1, 4), np.array(keep, dtype=bool)


def transform_polygons(polygons, matrix, width, height):
    result = []
    for parts in polygons:
        moved = [transform_points(part, matrix) for part in parts]
        result.append([np.clip(part, 0, [width, height]) for part in moved])
    return result


def to_pixel_matrix(matrix):
    linear = matrix[:, :2]
    shift = matrix[:, 2] + linear @ np.array([0.5, 0.5]) - 0.5
    return np.hstack([linear, shift[:, None]]).astype(np.float32)


def resize_matrix(width, height, size):
    return np.array([[size / width, 0, 0], [0, size / height, 0]], dtype=np.float32)


def random_affine_matrix(size, rng):
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.85, 1.15)
    shift = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)]) * size
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    matrix[:, 2] += shift
    if rng.random() < 0.5:
        flip = np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        matrix = (np.vstack([matrix, [0, 0, 1]]) @ flip)[:2]
    return matrix.astype(np.float32)


def resize_sample(image, boxes, polygons, size):
    height, width = image.shape[:2]
    matrix = resize_matrix(width, height, size)
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    boxes, _ = transform_boxes(boxes, matrix, size, size)
    polygons = transform_polygons(polygons, matrix, size, size)
    return resized, boxes, polygons


def affine_sample(image, boxes, polygons, matrix, size):
    warped = cv2.warpAffine(image, to_pixel_matrix(matrix), (size, size),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=PAD_VALUE)
    boxes, keep = transform_boxes(boxes, matrix, size, size)
    polygons = transform_polygons(polygons, matrix, size, size)
    return warped, boxes, polygons, keep


def normalize(image, mean, std):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (rgb - mean) / std


def denormalize(tensor, mean, std):
    image = tensor.permute(1, 2, 0).cpu().numpy() * std + mean
    return np.clip(image * 255, 0, 255).astype(np.uint8)


class MachineryDataset(Dataset):
    def __init__(self, coco_path, image_dir, image_ids, mean, std,
                 augment=False, size=IMAGE_SIZE, seed=None):
        coco = load_coco(coco_path)
        self.image_dir = Path(image_dir)
        self.images = {image["id"]: image for image in coco["images"]}
        self.annotations = index_annotations(coco)
        self.image_ids = [i for i in image_ids if self.annotations.get(i)]
        categories = sorted(coco["categories"], key=lambda c: c["id"])
        self.class_names = [category["name"] for category in categories]
        self.label_of = {category["id"]: index
                         for index, category in enumerate(categories)}
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.augment = augment
        self.size = size
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.image_ids)

    def read_image(self, image_id):
        path = self.image_dir / self.images[image_id]["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        return image

    def read_targets(self, image_id):
        boxes, labels, polygons = [], [], []
        for annotation in self.annotations[image_id]:
            boxes.append(coco_to_xyxy(annotation["bbox"]))
            labels.append(self.label_of[annotation["category_id"]])
            segmentation = annotation.get("segmentation") or []
            polygons.append([np.array(part, dtype=np.float32).reshape(-1, 2)
                             for part in segmentation if isinstance(part, list)])
        return np.array(boxes, dtype=np.float32), labels, polygons

    def random_augment(self, image, boxes, labels, polygons):
        for _ in range(MAX_AUGMENT_TRIES):
            matrix = random_affine_matrix(self.size, self.rng)
            warped, new_boxes, new_polygons, keep = affine_sample(
                image, boxes, polygons, matrix, self.size)
            if keep.any():
                kept_labels = [label for label, ok in zip(labels, keep) if ok]
                kept_polygons = [p for p, ok in zip(new_polygons, keep) if ok]
                return warped, new_boxes[keep], kept_labels, kept_polygons
        return image, boxes, labels, polygons

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = self.read_image(image_id)
        boxes, labels, polygons = self.read_targets(image_id)
        image, boxes, polygons = resize_sample(image, boxes, polygons, self.size)
        if self.augment:
            image, boxes, labels, polygons = self.random_augment(
                image, boxes, labels, polygons)
        tensor = torch.from_numpy(
            normalize(image, self.mean, self.std).transpose(2, 0, 1).copy())
        main = int(np.argmax(box_areas(boxes)))
        scaled = torch.from_numpy(boxes) / self.size
        target = {
            "image_id": image_id,
            "boxes": scaled,
            "labels": torch.tensor(labels, dtype=torch.long),
            "polygons": polygons,
            "main_box": scaled[main],
            "main_label": torch.tensor(labels[main], dtype=torch.long),
        }
        return tensor, target


def collate_samples(batch):
    images = torch.stack([image for image, _ in batch])
    targets = [target for _, target in batch]
    main_boxes = torch.stack([target["main_box"] for target in targets])
    main_labels = torch.stack([target["main_label"] for target in targets])
    return images, main_boxes, main_labels, targets


def compute_channel_stats(coco_path, image_dir, image_ids, size=64):
    coco = load_coco(coco_path)
    files = {image["id"]: image["file_name"] for image in coco["images"]}
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for image_id in image_ids:
        image = cv2.imread(str(Path(image_dir) / files[image_id]))
        small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0
        total += rgb.sum(axis=0)
        total_sq += (rgb ** 2).sum(axis=0)
        count += len(rgb)
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    return mean.astype(np.float32).tolist(), std.astype(np.float32).tolist()


def build_loaders(coco_path, image_dir, batch_size=16, val_ratio=0.2, seed=42):
    coco = load_coco(coco_path)
    train_ids, val_ids = split_image_ids(coco, val_ratio, seed)
    mean, std = compute_channel_stats(coco_path, image_dir, train_ids)
    train_set = MachineryDataset(coco_path, image_dir, train_ids, mean, std,
                                 augment=True, seed=seed)
    val_set = MachineryDataset(coco_path, image_dir, val_ids, mean, std)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_samples, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_samples)
    return train_loader, val_loader, train_set.class_names, (mean, std)


def draw_boxes(image, boxes, labels, class_names, color=(0, 200, 0)):
    canvas = np.ascontiguousarray(image.copy())
    size = canvas.shape[0]
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = (np.asarray(box) * size).astype(int).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, class_names[int(label)], (x1 + 2, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return canvas


def geometry_self_test(trials=300, size=IMAGE_SIZE, seed=0):
    rng = random.Random(seed)
    errors = []
    for _ in range(trials):
        x1, y1 = rng.randint(10, 120), rng.randint(10, 120)
        x2, y2 = x1 + rng.randint(20, 90), y1 + rng.randint(20, 90)
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 255
        box = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        matrix = random_affine_matrix(size, rng)
        warped = cv2.warpAffine(mask, to_pixel_matrix(matrix), (size, size),
                                flags=cv2.INTER_LINEAR)
        moved, keep = transform_boxes(box, matrix, size, size)
        ys, xs = np.nonzero(warped >= 128)
        if not keep[0] or len(xs) == 0:
            continue
        pixel_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        errors.append(np.abs(pixel_box - moved[0]))
    errors = np.array(errors)
    return len(errors), float(errors.mean()), float(errors.max())


def save_augmentation_grid(coco_path, image_dir, out_path, count=6, seed=7):
    coco = load_coco(coco_path)
    train_ids, _ = split_image_ids(coco)
    step = max(1, len(train_ids) // count)
    dataset = MachineryDataset(coco_path, image_dir, train_ids[::step][:count],
                               mean=[0.5] * 3, std=[0.5] * 3,
                               augment=True, seed=seed)
    tiles = []
    for index in range(len(dataset)):
        tensor, target = dataset[index]
        image = denormalize(tensor, dataset.mean, dataset.std)
        tiles.append(draw_boxes(image, target["boxes"], target["labels"],
                                dataset.class_names))
    grid = np.hstack(tiles)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    tested, mean_error, max_error = geometry_self_test()
    print(f"geometry test: {tested} random transforms, "
          f"mean box error {mean_error:.2f} px, max {max_error:.2f} px")
    data_dir = Path("data")
    coco_file = data_dir / "annotations.json"
    if coco_file.exists():
        save_augmentation_grid(coco_file, data_dir / "images",
                               data_dir / "augmentation_check.jpg")
        print("saved data/augmentation_check.jpg")