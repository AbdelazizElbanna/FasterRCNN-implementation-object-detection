"""
Failure-mode analysis for a trained VOC Faster R-CNN checkpoint.

Runs the project's own inference path (``src.dataset`` + ``src.model`` through
``src.inference.load_trained_model``) over the PASCAL VOC 2007 test split, then
matches detections to ground truth with the PASCAL VOC devkit rule at IoU 0.5
(difficult objects excluded from scoring) and assigns every ground-truth object
and every retained detection to exactly one bucket:

    correct        matched at IoU >= 0.5 with the right class
    localization   right class, best IoU between 0.1 and 0.5
    class_confusion matched at IoU >= 0.5 but under the wrong class name
    missed         no detection with IoU >= 0.1 at any class (ground truth only)
    background     kept detection whose best IoU with any ground truth is < 0.1
    duplicate      extra detection on an object that was already detected correctly

Outputs ``stats.json``, ``stats.csv`` and one annotated PNG per example failure
under ``reports/error_analysis/``. Run from the repository root:

    python -m scripts.error_analysis --limit 1200 --seed 0

The split is sampled deterministically: the official image list is shuffled with
``--seed`` and the first ``--limit`` ids are used, so any prefix of that list is
still a uniform random subset. Every sampled number is labelled with the sample
size and seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor

from src.constants import IDX_TO_CLASS, VOC_ROOT
from src.dataset import VOCDetectionDataset
from src.inference import load_trained_model
from src.metrics import _voc_ap_11pt
from src.transforms import get_transforms

IOU_MATCH = 0.5          # VOC devkit matching threshold
IOU_PARTIAL = 0.1        # below this a detection is treated as background
SCORE_KEEP = 0.5         # operating point for precision / recall / buckets
EXAMPLES_PER_TYPE = 5

FAILURE_TYPES = ("missed", "localization", "class_confusion", "background", "duplicate")

COLOR_GT = (0, 190, 60)
COLOR_DET = (225, 30, 40)
COLOR_DET_WEAK = (150, 20, 25)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of XYXY boxes, shape (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype="float32")
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def area_bin(area: float) -> str:
    """Coarse object-size bin in pixels, following the small/medium/large split."""
    if area < 32 * 32:
        return "small(<32^2)"
    if area < 96 * 96:
        return "medium(32^2-96^2)"
    return "large(>96^2)"


def read_extra_annotation(image_id: str, ann_dir: Path) -> dict[str, list]:
    """Read the per-object ``truncated`` flag and image size from a VOC XML file.

    Boxes and labels come from ``src.dataset``; this only adds the two attributes
    the error analysis needs for interpretation.
    """
    root = ET.parse(ann_dir / f"{image_id}.xml").getroot()
    size = root.find("size")
    width, height = int(size.findtext("width")), int(size.findtext("height"))
    truncated, difficult = [], []
    for obj in root.findall("object"):
        if obj.find("bndbox") is None:
            continue
        truncated.append(int(obj.findtext("truncated", default="0")))
        difficult.append(int(obj.findtext("difficult", default="0")))
    return {"truncated": truncated, "difficult": difficult, "width": width, "height": height}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def deterministic_ids(image_ids: list[str], limit: int, seed: int) -> list[str]:
    """Shuffle the official list with a fixed seed and keep the first ``limit``."""
    shuffled = list(image_ids)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:limit]


def run_inference(
    model,
    dataset: VOCDetectionDataset,
    ids: list[str],
    device: str,
    cache_dir: Path | None,
) -> dict[str, dict[str, np.ndarray]]:
    """Run the project inference path on each id, returning raw detections."""
    index_of = {img_id: i for i, img_id in enumerate(dataset.image_ids)}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, dict[str, np.ndarray]] = {}
    started = time.time()
    for n, image_id in enumerate(ids, start=1):
        cache_file = cache_dir / f"{image_id}.npz" if cache_dir is not None else None
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file) as cached:
                predictions[image_id] = {k: cached[k] for k in cached.files}
            continue

        image, _ = dataset[index_of[image_id]]
        with torch.inference_mode():
            output = model([image.to(device)])[0]
        record = {
            "boxes": output["boxes"].cpu().numpy().astype("float32"),
            "scores": output["scores"].cpu().numpy().astype("float32"),
            "labels": output["labels"].cpu().numpy().astype("int32"),
        }
        predictions[image_id] = record
        if cache_file is not None:
            tmp = cache_dir / f"{image_id}.tmp.npz"
            np.savez_compressed(tmp, **record)
            tmp.replace(cache_file)

        if n % 25 == 0:
            rate = (time.time() - started) / max(n, 1)
            print(f"  {n}/{len(ids)} images ({rate:.2f}s/img)", flush=True)
    return predictions


# ---------------------------------------------------------------------------
# VOC matching and bucket assignment
# ---------------------------------------------------------------------------
def match_detections(targets: dict, predictions: dict, iou_match: float = IOU_MATCH) -> dict:
    """Greedy per-class VOC matching in descending confidence order.

    Returns, for every image, the state of every detection
    (``tp`` / ``fp`` / ``ignored_difficult``) and which ground-truth index each
    true positive claimed.
    """
    states: dict[str, dict] = {}
    for image_id, target in targets.items():
        pred = predictions[image_id]
        states[image_id] = {
            "det_state": np.zeros(len(pred["boxes"]), dtype="int8"),   # 0 fp, 1 tp, 2 ignored
            "det_gt": np.full(len(pred["boxes"]), -1, dtype="int32"),
            "gt_taken": np.full(len(target["boxes"]), -1, dtype="int32"),
        }

    all_labels = sorted({int(v) for p in predictions.values() for v in p["labels"]})
    for label in all_labels:
        flat = []
        for image_id, pred in predictions.items():
            mask = pred["labels"] == label
            for j in np.nonzero(mask)[0]:
                flat.append((float(pred["scores"][j]), image_id, int(j)))
        flat.sort(key=lambda t: -t[0])

        for _, image_id, j in flat:
            target = targets[image_id]
            state = states[image_id]
            gt_mask = target["labels"] == label
            gt_idx = np.nonzero(gt_mask)[0]
            if len(gt_idx) == 0:
                state["det_state"][j] = 0
                continue
            ious = box_iou(predictions[image_id]["boxes"][j][None, :], target["boxes"][gt_idx])[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_match:
                gt = int(gt_idx[best])
                if target["difficult"][gt] == 1:
                    state["det_state"][j] = 2          # ignored: matches a difficult object
                elif state["gt_taken"][gt] < 0:
                    state["det_state"][j] = 1
                    state["det_gt"][j] = gt
                    state["gt_taken"][gt] = j
                else:
                    state["det_state"][j] = 0          # duplicate
            else:
                state["det_state"][j] = 0
    return states


def classify_detection(pred, target, j: int, state) -> tuple[str, float, int]:
    """Bucket one retained detection, returning (bucket, best_iou, best_gt_index)."""
    label = int(pred["labels"][j])
    ious = box_iou(pred["boxes"][j][None, :], target["boxes"])[0]
    best_gt = int(np.argmax(ious)) if len(ious) else -1
    best_iou = float(ious[best_gt]) if len(ious) else 0.0

    same = np.nonzero(target["labels"] == label)[0]
    same_iou = ious[same] if len(same) else np.zeros(0, dtype="float32")
    best_same = float(same_iou.max()) if len(same_iou) else 0.0

    if state["det_state"][j] == 1:
        return "correct", best_same, int(same[int(np.argmax(same_iou))]) if len(same) else -1
    if best_iou >= IOU_MATCH and target["labels"][best_gt] != label:
        return "class_confusion", best_iou, best_gt
    if best_same >= IOU_MATCH:
        return "duplicate", best_same, int(same[int(np.argmax(same_iou))])
    if IOU_PARTIAL <= best_same < IOU_MATCH:
        return "localization", best_same, int(same[int(np.argmax(same_iou))])
    if best_iou < IOU_PARTIAL:
        return "background", best_iou, best_gt
    return "other", best_iou, best_gt


def classify_ground_truth(target, pred, gt: int, state) -> tuple[str, float, int]:
    """Bucket one ground-truth object, returning (bucket, best_iou, matched_det_index)."""
    if state["gt_taken"][gt] >= 0:
        return "correct", 1.0, int(state["gt_taken"][gt])
    if len(pred["boxes"]) == 0:
        return "missed", 0.0, -1
    ious = box_iou(target["boxes"][gt][None, :], pred["boxes"])[0]
    same = np.nonzero(pred["labels"] == target["labels"][gt])[0]
    best_same = float(ious[same].max()) if len(same) else 0.0
    best_any = int(np.argmax(ious))
    if best_same >= IOU_PARTIAL:
        return "localization", best_same, int(same[int(np.argmax(ious[same]))])
    if ious[best_any] >= IOU_MATCH:
        return "class_confusion", float(ious[best_any]), int(best_any)
    if float(ious[best_any]) >= IOU_PARTIAL:
        return "other", float(ious[best_any]), int(best_any)
    return "missed", float(ious[best_any]), int(best_any)


def average_precision(targets, predictions, states, num_classes: int = 21) -> dict[str, float]:
    """VOC 2007 11-point AP@0.5 per class, using the matching computed above."""
    per_class: dict[str, float] = {}
    for label in range(1, num_classes):
        scores, hits = [], []
        npos = 0
        for image_id, target in targets.items():
            mask = target["labels"] == label
            npos += int(((mask) & (target["difficult"] == 0)).sum())
            pred = predictions[image_id]
            for j in np.nonzero(pred["labels"] == label)[0]:
                if states[image_id]["det_state"][j] == 2:
                    continue
                scores.append(float(pred["scores"][j]))
                hits.append(1.0 if states[image_id]["det_state"][j] == 1 else 0.0)
        if npos == 0:
            continue
        if not scores:
            per_class[IDX_TO_CLASS[label]] = 0.0
            continue
        order = np.argsort(-np.asarray(scores))
        hits = np.asarray(hits)[order]
        tp = np.cumsum(hits)
        fp = np.cumsum(1.0 - hits)
        rec = tp / npos
        prec = tp / np.maximum(tp + fp, 1e-8)
        per_class[IDX_TO_CLASS[label]] = float(
            _voc_ap_11pt(torch.from_numpy(rec), torch.from_numpy(prec))
        )
    return per_class


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _wrap(text: str, font, max_width: int, draw) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_example(
    image_path: Path,
    caption: str,
    gt_boxes: list[tuple[list[float], str]],
    det_boxes: list[tuple[list[float], str, float]],
    focus_gt: int | None,
    focus_det: int | None,
    focus_tag: str = "GT",
    max_dets: int = 12,
) -> Image.Image:
    """Render one full-size annotated image with a caption bar across the top.

    Ground truth is drawn in green and predictions in red with their confidence
    and class name. The object the caption is about is drawn with a thicker
    outline and a filled tag so the eye lands on it first.
    """
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    font = _font(max(15, min(width, height) // 30))
    caption_font = _font(max(20, min(width, height) // 22))

    probe = ImageDraw.Draw(image)
    lines = _wrap(caption, caption_font, width - 24, probe)
    line_height = caption_font.size + 7
    bar = line_height * len(lines) + 16

    canvas = Image.new("RGB", (width, height + bar), (16, 16, 18))
    canvas.paste(image, (0, bar))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((12, 8 + i * line_height), line, font=caption_font, fill=(255, 255, 255))
    draw.line([(0, bar - 1), (width, bar - 1)], fill=(90, 90, 96), width=2)

    placed: list[tuple[float, float, float, float]] = []

    def tag(x: float, y: float, text: str, fill, fg=(255, 255, 255)) -> None:
        box = draw.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        w, h = tw + 9, th + 7
        x = max(2, min(x, width - w - 2))
        y = max(bar + 2, min(y, height + bar - h - 2))
        for _ in range(18):
            clash = [r for r in placed
                     if not (x + w < r[0] or r[0] + r[2] < x or y + h < r[1] or r[1] + r[3] < y)]
            if not clash:
                break
            y += h + 2
            if y + h > height + bar - 2:
                y = bar + 2
                x += w + 5
            if x + w > width - 2:
                break
        placed.append((x, y, w, h))
        draw.rectangle([x, y, x + w, y + h], fill=fill)
        draw.text((x + 5, y + 3), text, font=font, fill=fg)

    for i, (box, name) in enumerate(gt_boxes):
        x1, y1, x2, y2 = box
        is_focus = i == focus_gt
        draw.rectangle([x1, y1 + bar, x2, y2 + bar], outline=COLOR_GT, width=7 if is_focus else 2)
        if is_focus:
            tag(x1, y1 + bar - font.size - 12, f"{focus_tag} {name}", COLOR_GT, (255, 255, 255))

    shown = 0
    for idx, (box, name, score) in enumerate(det_boxes):
        if shown >= max_dets:
            break
        is_focus = idx == focus_det
        solid = score >= SCORE_KEEP
        if not solid and not is_focus and shown >= 8:
            continue
        color = COLOR_DET if solid else COLOR_DET_WEAK
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1 + bar, x2, y2 + bar], outline=color, width=7 if is_focus else (4 if solid else 2))
        tag(x1, y1 + bar - font.size - 12, f"{name} {score:.2f}", color)
        shown += 1
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--backbone", default="resnet50", choices=["resnet50", "mobilenet_v3"])
    parser.add_argument("--split", default="test", choices=["train", "val", "trainval", "test"])
    parser.add_argument("--limit", type=int, default=1200, help="Number of images to sample from the split")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the deterministic sample")
    parser.add_argument("--voc-root", type=Path, default=VOC_ROOT)
    parser.add_argument("--score-thresh", type=float, default=SCORE_KEEP)
    parser.add_argument("--iou-thresh", type=float, default=IOU_MATCH)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/error_analysis"))
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Optional directory of cached per-image detections")
    parser.add_argument("--reported-map", type=float, default=None,
                        help="Published mAP@0.5 to compare the measured value against")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = VOCDetectionDataset(
        split=args.split,
        images_dir=args.voc_root / "JPEGImages",
        annotations_dir=args.voc_root / "Annotations",
        splits_dir=args.voc_root / "ImageSets" / "Main",
        transforms=get_transforms(train=False),
    )
    ids = deterministic_ids(dataset.image_ids, args.limit, args.seed)
    index_of = {img_id: i for i, img_id in enumerate(dataset.image_ids)}
    print(f"Sampling {len(ids)}/{len(dataset)} images from split '{args.split}' (seed {args.seed})")

    targets = {}
    extra = {}
    for image_id in ids:
        _, target = dataset[index_of[image_id]]
        targets[image_id] = {k: v.numpy() if torch.is_tensor(v) else v for k, v in target.items()}
        targets[image_id]["boxes"] = np.asarray(targets[image_id]["boxes"], dtype="float32")
        extra[image_id] = read_extra_annotation(image_id, args.voc_root / "Annotations")

    model, meta = load_trained_model(args.backbone, device=device)
    predictions = run_inference(model, dataset, ids, device, args.cache_dir)

    states = match_detections(targets, predictions, args.iou_thresh)
    per_class_ap = average_precision(targets, predictions, states)
    measured_map = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0

    # ---- bucket assignment -------------------------------------------------
    det_buckets = {b: 0 for b in FAILURE_TYPES + ("correct", "other")}
    gt_buckets = {b: 0 for b in FAILURE_TYPES + ("correct", "other")}
    ignored_difficult = 0
    per_class = {
        IDX_TO_CLASS[c]: {
            "gt": 0, "gt_difficult": 0, "kept": 0,
            "gt_correct": 0, "gt_localization": 0, "gt_class_confusion": 0,
            "gt_missed": 0, "gt_other": 0,
            "det_correct": 0, "det_localization": 0, "det_class_confusion": 0,
            "det_background": 0, "det_duplicate": 0, "det_other": 0,
        }
        for c in range(1, 21)
    }
    confusion: dict[tuple[str, str], int] = {}
    size_stats: dict[str, dict[str, int]] = {}
    trunc_stats: dict[str, dict[str, int]] = {}
    examples: list[dict] = []

    for image_id in ids:
        target, pred, state = targets[image_id], predictions[image_id], states[image_id]
        kept = np.nonzero(pred["scores"] >= args.score_thresh)[0]

        for j in kept:
            if state["det_state"][j] == 2:
                ignored_difficult += 1
                continue
            bucket, best_iou, gt_idx = classify_detection(pred, target, j, state)
            name = IDX_TO_CLASS[int(pred["labels"][j])]
            det_buckets[bucket] += 1
            per_class[name]["kept"] += 1
            per_class[name][f"det_{bucket}"] += 1
            if bucket == "class_confusion":
                pair = (IDX_TO_CLASS[int(target["labels"][gt_idx])], name)
                confusion[pair] = confusion.get(pair, 0) + 1
            if bucket != "correct":
                examples.append({
                    "type": bucket, "image_id": image_id, "det_index": int(j),
                    "gt_index": int(gt_idx), "iou": round(best_iou, 4),
                    "score": round(float(pred["scores"][j]), 4),
                    "pred": name,
                    "truth": IDX_TO_CLASS[int(target["labels"][gt_idx])] if gt_idx >= 0 else None,
                })

        for gt in range(len(target["boxes"])):
            truth = IDX_TO_CLASS[int(target["labels"][gt])]
            if target["difficult"][gt] == 1:
                per_class[truth]["gt_difficult"] += 1
                continue
            bucket, best_iou, det_idx = classify_ground_truth(target, pred, gt, state)
            gt_buckets[bucket] += 1
            per_class[truth]["gt"] += 1
            per_class[truth][f"gt_{bucket}"] += 1
            area = float((target["boxes"][gt][2] - target["boxes"][gt][0]) *
                         (target["boxes"][gt][3] - target["boxes"][gt][1]))
            truncated = int(extra[image_id]["truncated"][gt]) if gt < len(extra[image_id]["truncated"]) else 0
            for table, key in ((size_stats, area_bin(area)), (trunc_stats, "truncated" if truncated else "whole")):
                slot = table.setdefault(key, {"gt": 0, "correct": 0, "localization": 0,
                                              "class_confusion": 0, "missed": 0, "other": 0})
                slot["gt"] += 1
                if bucket in slot:
                    slot[bucket] += 1
            if bucket != "correct":
                examples.append({
                    "type": bucket, "image_id": image_id, "det_index": int(det_idx),
                    "gt_index": int(gt), "iou": round(best_iou, 4),
                    "score": round(float(pred["scores"][det_idx]), 4) if det_idx >= 0 else 0.0,
                    "pred": IDX_TO_CLASS[int(pred["labels"][det_idx])] if det_idx >= 0 else None,
                    "truth": truth, "area": round(area, 1), "truncated": truncated,
                })

    total_gt = sum(gt_buckets.values())
    total_kept = sum(det_buckets.values())
    tp = det_buckets["correct"]
    precision = tp / total_kept if total_kept else 0.0
    recall = tp / total_gt if total_gt else 0.0

    for name, row in per_class.items():
        row["precision"] = round(row["det_correct"] / row["kept"], 4) if row["kept"] else None
        row["recall"] = round(row["gt_correct"] / row["gt"], 4) if row["gt"] else None
        row["ap"] = round(per_class_ap.get(name, 0.0), 4)

    stats = {
        "split": args.split,
        "backbone": args.backbone,
        "num_images_in_split": len(dataset),
        "num_images_evaluated": len(ids),
        "seed": args.seed,
        "score_threshold": args.score_thresh,
        "iou_threshold": args.iou_thresh,
        "checkpoint_epoch": meta.get("epoch"),
        "checkpoint_val_map": meta.get("mAP@0.5"),
        "measured_map_at_0_5": round(measured_map, 6),
        "reported_map_at_0_5": args.reported_map,
        "per_class_ap": {k: round(v, 6) for k, v in per_class_ap.items()},
        "totals": {
            "ground_truth_objects": total_gt,
            "ground_truth_difficult_excluded": sum(r["gt_difficult"] for r in per_class.values()),
            "kept_detections": total_kept,
            "detections_ignored_difficult_match": ignored_difficult,
            "precision_at_score_threshold": round(precision, 6),
            "recall_at_score_threshold": round(recall, 6),
        },
        "detection_buckets": det_buckets,
        "detection_bucket_pct": {k: round(100.0 * v / total_kept, 3) if total_kept else 0.0
                                 for k, v in det_buckets.items()},
        "ground_truth_buckets": gt_buckets,
        "ground_truth_bucket_pct": {k: round(100.0 * v / total_gt, 3) if total_gt else 0.0
                                    for k, v in gt_buckets.items()},
        "per_class": per_class,
        "confusion_pairs": [{"truth": t, "predicted": p, "count": c}
                            for (t, p), c in sorted(confusion.items(), key=lambda kv: -kv[1])],
        "by_object_size": size_stats,
        "by_truncation": trunc_stats,
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    with (args.output_dir / "stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "key", "class", "value"])
        writer.writerow(["run", "num_images_evaluated", "", len(ids)])
        writer.writerow(["run", "seed", "", args.seed])
        writer.writerow(["run", "measured_map_at_0_5", "", round(measured_map, 6)])
        for key, value in stats["totals"].items():
            writer.writerow(["totals", key, "", value])
        for bucket, count in det_buckets.items():
            writer.writerow(["detection_buckets", bucket, "", count])
        for bucket, count in gt_buckets.items():
            writer.writerow(["ground_truth_buckets", bucket, "", count])
        for name, row in per_class.items():
            for key, value in row.items():
                if key != "precision" and key != "recall" and value is not None:
                    writer.writerow(["per_class", key, name, value])
        for pair in stats["confusion_pairs"]:
            writer.writerow(["confusion", pair["predicted"], pair["truth"], pair["count"]])
        for table_name, table in (("by_object_size", size_stats), ("by_truncation", trunc_stats)):
            for key, row in table.items():
                for field, value in row.items():
                    writer.writerow([table_name, field, key, value])

    # ---- annotated examples ------------------------------------------------
    written = write_examples(args, ids, targets, predictions, states, examples, extra)

    print(f"\nmAP@0.5 measured: {measured_map:.4f}  (reported {args.reported_map})")
    print(f"images={len(ids)} seed={args.seed} gt={total_gt} kept={total_kept} "
          f"precision={precision:.3f} recall={recall:.3f}")
    print(f"detection buckets: {det_buckets}")
    print(f"ground-truth buckets: {gt_buckets}")
    print(f"examples written: {written}")


def write_examples(args, ids, targets, predictions, states, examples, extra) -> int:
    """Pick a spread of representative failures and render them full size."""
    by_type: dict[str, list[dict]] = {t: [e for e in examples if e["type"] == t] for t in FAILURE_TYPES}
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for failure, items in by_type.items():
        if failure == "missed":
            items = [e for e in items if e.get("area", 0) >= 32 * 32 and e.get("truncated", 0) == 0]
            items.sort(key=lambda e: (-e.get("area", 0), e["image_id"]))
        elif failure == "class_confusion":
            items.sort(key=lambda e: (-e["score"], e["image_id"]))
        else:
            items.sort(key=lambda e: (-e["score"], e["image_id"]))

        chosen, seen_classes, used_images = [], set(), set()
        for entry in items:
            key = entry.get("truth") or entry.get("pred")
            if key in seen_classes or entry["image_id"] in used_images:
                continue
            chosen.append(entry)
            seen_classes.add(key)
            used_images.add(entry["image_id"])
            if len(chosen) == EXAMPLES_PER_TYPE:
                break
        for entry in items:
            if len(chosen) == EXAMPLES_PER_TYPE:
                break
            if entry["image_id"] not in used_images:
                chosen.append(entry)
                used_images.add(entry["image_id"])

        for entry in chosen:
            image_id = entry["image_id"]
            target, pred, state = targets[image_id], predictions[image_id], states[image_id]
            gt_boxes = [(target["boxes"][g].tolist(), IDX_TO_CLASS[int(target["labels"][g])])
                        for g in range(len(target["boxes"]))]
            kept = [j for j in np.nonzero(pred["scores"] >= IOU_PARTIAL)[0]]
            det_boxes = [(pred["boxes"][j].tolist(), IDX_TO_CLASS[int(pred["labels"][j])],
                          float(pred["scores"][j])) for j in kept]
            focus_det = kept.index(entry["det_index"]) if entry["det_index"] in kept else None

            caption = build_caption(failure, entry, target, extra[image_id])
            image = draw_example(
                args.voc_root / "JPEGImages" / f"{image_id}.jpg",
                caption, gt_boxes, det_boxes, entry["gt_index"], focus_det,
                focus_tag="MISSED" if failure == "missed" else "GT",
            )
            image.save(image_dir / f"{failure}_{image_id}.png")
            entry["caption"] = caption
            written += 1

    (args.output_dir / "examples.json").write_text(
        json.dumps([e for e in examples if "caption" in e], indent=2), encoding="utf-8")
    return written


def build_caption(failure: str, entry: dict, target, extra_ann) -> str:
    """One short, image-specific sentence naming the failure and its cause."""
    size = f"{extra_ann['width']}x{extra_ann['height']}"
    truncated = entry.get("truncated", 0) == 1
    others = len(target["boxes"])
    if failure == "missed":
        area = entry.get("area", 0)
        shape = f"{int(round(area ** 0.5))}px"
        note = ", truncated" if truncated else ""
        return (f"MISSED: no detection above 0.5 for this {entry['truth']} "
                f"(GT {shape} box{note}, {others} objects in frame)")
    if failure == "localization":
        return (f"LOCALIZATION: right class {entry['pred']} at {entry['score']:.2f}, "
                f"but IoU only {entry['iou']:.2f} with the {entry['truth']}")
    if failure == "class_confusion":
        return (f"CONFUSION: predicted {entry['pred']} {entry['score']:.2f}, "
                f"truth {entry['truth']} (IoU {entry['iou']:.2f})")
    if failure == "background":
        return (f"BACKGROUND: {entry['pred']} kept at {entry['score']:.2f} "
                f"with no object under it (best IoU {entry['iou']:.2f})")
    return (f"DUPLICATE: second {entry['pred']} at {entry['score']:.2f} "
            f"on an already detected object (IoU {entry['iou']:.2f})")


if __name__ == "__main__":
    main()
