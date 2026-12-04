import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import build_loaders, denormalize, draw_boxes, main_category


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class MachineryNet(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.features = nn.Sequential(
            ResidualBlock(32, 48),
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            nn.MaxPool2d(2),
            ResidualBlock(96, 192),
            nn.MaxPool2d(2),
            ResidualBlock(192, 256),
        )
        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.box_head = nn.Sequential(
            nn.Conv2d(256, 32, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        features = self.features(self.stem(x))
        logits = self.class_head(features)
        box = cxcywh_to_xyxy(torch.sigmoid(self.box_head(features)))
        return logits, box


def cxcywh_to_xyxy(box):
    cx, cy, w, h = box.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def box_iou_and_giou(pred, target, eps=1e-7):
    x1 = torch.max(pred[:, 0], target[:, 0])
    y1 = torch.max(pred[:, 1], target[:, 1])
    x2 = torch.min(pred[:, 2], target[:, 2])
    y2 = torch.min(pred[:, 3], target[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_pred = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_target = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = area_pred + area_target - inter
    iou = inter / (union + eps)
    enclose_w = torch.max(pred[:, 2], target[:, 2]) - torch.min(pred[:, 0], target[:, 0])
    enclose_h = torch.max(pred[:, 3], target[:, 3]) - torch.min(pred[:, 1], target[:, 1])
    enclose = enclose_w * enclose_h
    giou = iou - (enclose - union) / (enclose + eps)
    return iou, giou


class DetectionLoss(nn.Module):
    def __init__(self, class_weights, box_weight=5.0, giou_weight=2.0,
                 label_smoothing=0.1):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.box_weight = box_weight
        self.giou_weight = giou_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, pred_box, labels, target_box):
        cls_loss = F.cross_entropy(logits, labels, weight=self.class_weights,
                                   label_smoothing=self.label_smoothing)
        l1_loss = F.smooth_l1_loss(pred_box, target_box, beta=0.05)
        _, giou = box_iou_and_giou(pred_box, target_box)
        giou_loss = (1 - giou).mean()
        total = cls_loss + self.box_weight * l1_loss + self.giou_weight * giou_loss
        parts = {"cls": cls_loss.item(), "l1": l1_loss.item(),
                 "giou": giou_loss.item()}
        return total, parts


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def step(self, value, epoch):
        if value < self.best - self.min_delta:
            self.best = value
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def class_weights_for(dataset, num_classes):
    labels = [dataset.label_of[main_category(dataset.annotations[i])]
              for i in dataset.image_ids]
    counts = Counter(labels)
    total = len(labels)
    weights = [total / (num_classes * max(counts.get(c, 0), 1))
               for c in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32), counts


def run_epoch(model, loader, loss_fn, device, optimizer=None, clip_norm=5.0):
    training = optimizer is not None
    model.train(training)
    totals = Counter()
    samples = 0
    with torch.set_grad_enabled(training):
        for images, boxes, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            boxes = boxes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, pred_box = model(images)
            loss, parts = loss_fn(logits, pred_box, labels, boxes)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()}, stopping")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
            iou, _ = box_iou_and_giou(pred_box.detach(), boxes)
            correct = (logits.argmax(dim=1) == labels)
            size = images.size(0)
            totals["loss"] += loss.item() * size
            for name, value in parts.items():
                totals[name] += value * size
            totals["accuracy"] += correct.float().sum().item()
            totals["iou"] += iou.sum().item()
            totals["hit50"] += (correct & (iou >= 0.5)).float().sum().item()
            samples += size
    return {name: value / samples for name, value in totals.items()}


def render_batch(images, targets, class_names, stats, predictions=None, limit=8):
    mean, std = (np.array(value, dtype=np.float32) for value in stats)
    tiles = []
    for index in range(min(limit, len(images))):
        picture = denormalize(images[index], mean, std)
        target = targets[index]
        picture = draw_boxes(picture, target["boxes"], target["labels"],
                             class_names, color=(0, 200, 0))
        if predictions is not None:
            logits, boxes = predictions
            label = logits[index].argmax().item()
            picture = draw_boxes(picture, boxes[index:index + 1].cpu(), [label],
                                 class_names, color=(230, 40, 40))
        tiles.append(picture)
    return np.stack(tiles)


def log_images(writer, model, train_loader, val_loader, device, class_names,
               stats, epoch):
    images, _, _, targets = next(iter(train_loader))
    writer.add_images("augmented_train_samples",
                      render_batch(images, targets, class_names, stats),
                      epoch, dataformats="NHWC")
    images, _, _, targets = next(iter(val_loader))
    model.eval()
    with torch.no_grad():
        logits, boxes = model(images.to(device))
    writer.add_images("val_predictions_red_vs_truth_green",
                      render_batch(images, targets, class_names, stats,
                                   (logits.cpu(), boxes.cpu())),
                      epoch, dataformats="NHWC")


def log_scalars(writer, train_metrics, val_metrics, lr, epoch):
    for name in train_metrics:
        writer.add_scalars(name, {"train": train_metrics[name],
                                  "val": val_metrics[name]}, epoch)
    writer.add_scalar("learning_rate", lr, epoch)


def evaluate_per_class(model, loader, device, num_classes):
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    ious = [[] for _ in range(num_classes)]
    model.eval()
    with torch.no_grad():
        for images, boxes, labels, _ in loader:
            logits, pred_box = model(images.to(device))
            iou, _ = box_iou_and_giou(pred_box.cpu(), boxes)
            for truth, guess, value in zip(labels.tolist(),
                                           logits.argmax(1).cpu().tolist(),
                                           iou.tolist()):
                confusion[truth, guess] += 1
                ious[truth].append(value)
    return confusion, ious


def save_summary(path, history, stopper, confusion, ious, class_names,
                 train_counts, args, stopped_early):
    per_class = {}
    for index, name in enumerate(class_names):
        support = int(confusion[index].sum())
        per_class[name] = {
            "val_images": support,
            "train_images": int(train_counts.get(index, 0)),
            "accuracy": round(float(confusion[index, index] / support), 4)
            if support else None,
            "mean_iou": round(float(np.mean(ious[index])), 4)
            if ious[index] else None,
        }
    summary = {
        "best_epoch": stopper.best_epoch,
        "best_val_loss": round(stopper.best, 4),
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_epoch_metrics": history[stopper.best_epoch - 1],
        "per_class": per_class,
        "confusion_matrix": {"rows_true_cols_pred": class_names,
                             "values": confusion.tolist()},
        "settings": vars(args) | {"data_dir": str(args.data_dir),
                                  "out_dir": str(args.out_dir)},
    }
    path.write_text(json.dumps(summary, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train MachineryNet from scratch")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.out_dir / "tensorboard" / run_name))

    train_loader, val_loader, class_names, stats = build_loaders(
        args.data_dir / "annotations.json", args.data_dir / "images",
        batch_size=args.batch_size, seed=args.seed)
    num_classes = len(class_names)
    weights, train_counts = class_weights_for(train_loader.dataset, num_classes)
    print(f"device: {device} | train images: {len(train_loader.dataset)} | "
          f"val images: {len(val_loader.dataset)}")
    print(f"classes: {class_names} | class weights: "
          f"{[round(w, 2) for w in weights.tolist()]}")

    model = MachineryNet(num_classes).to(device)
    print(f"trainable parameters: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    loss_fn = DetectionLoss(weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    stopper = EarlyStopping(patience=args.patience)
    checkpoint_path = args.out_dir / "best_model.pt"
    history = []
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_metrics = run_epoch(model, val_loader, loss_fn, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["loss"])
        improved = stopper.step(val_metrics["loss"], epoch)
        if improved:
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "class_names": class_names, "mean": stats[0],
                        "std": stats[1]}, checkpoint_path)
        log_scalars(writer, train_metrics, val_metrics, lr, epoch)
        log_images(writer, model, train_loader, val_loader, device,
                   class_names, stats, epoch)
        record = {"epoch": epoch, "lr": lr,
                  "seconds": round(time.time() - start, 1),
                  "train": {k: round(v, 4) for k, v in train_metrics.items()},
                  "val": {k: round(v, 4) for k, v in val_metrics.items()},
                  "best_so_far": improved}
        history.append(record)
        print(f"epoch {epoch:02d} | lr {lr:.5f} | "
              f"train loss {train_metrics['loss']:.4f} | "
              f"val loss {val_metrics['loss']:.4f} | "
              f"val acc {val_metrics['accuracy']:.3f} | "
              f"val IoU {val_metrics['iou']:.3f} | "
              f"{record['seconds']}s{' | saved best' if improved else ''}")
        if stopper.should_stop:
            stopped_early = True
            print(f"early stopping: no improvement for {args.patience} epochs")
            break

    writer.close()
    (args.out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2))
    best = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state"])
    confusion, ious = evaluate_per_class(model, val_loader, device, num_classes)
    summary = save_summary(args.out_dir / "training_summary.json", history,
                           stopper, confusion, ious, class_names, train_counts,
                           args, stopped_early)
    print(f"best epoch {summary['best_epoch']} | "
          f"val loss {summary['best_val_loss']}")
    print(json.dumps(summary["per_class"], indent=2))


if __name__ == "__main__":
    main()
