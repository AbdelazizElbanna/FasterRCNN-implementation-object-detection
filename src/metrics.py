"""
PASCAL VOC 2007 11-point interpolated mAP@0.5 evaluation.
"""

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from src.constants import IDX_TO_CLASS, NUM_CLASSES


def _voc_ap_11pt(rec: torch.Tensor, prec: torch.Tensor) -> float:
    """Compute VOC 2007 11-point interpolated Average Precision."""
    ap = 0.0
    for t in torch.linspace(0.0, 1.0, steps=11):
        mask = rec >= t
        p = prec[mask].max().item() if mask.any() else 0.0
        ap += p / 11.0
    return ap


@torch.no_grad()
def evaluate_voc_map(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    iou_thresh: float = 0.5,
) -> dict:
    """Evaluate Faster R-CNN predictions using official VOC 2007 mAP@0.5 rules."""
    model.eval()
    all_preds, all_targets = [], []

    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        all_preds.extend([{k: v.cpu() for k, v in p.items()} for p in preds])
        all_targets.extend([{k: v.cpu() for k, v in t.items()} for t in targets])

    per_class_ap: dict[str, float] = {}

    for cls_id in range(1, NUM_CLASSES):
        # 1. Collect ground-truth boxes per image for this class
        gt_by_img = {}
        npos = 0
        for img_idx, tgt in enumerate(all_targets):
            mask = tgt["labels"] == cls_id
            boxes = tgt["boxes"][mask]
            diff = tgt["difficult"][mask]
            gt_by_img[img_idx] = {
                "boxes": boxes,
                "difficult": diff,
                "matched": torch.zeros(len(boxes), dtype=torch.bool),
            }
            npos += int((diff == 0).sum().item())

        if npos == 0:
            continue

        # 2. Gather all predictions for this class
        det_img_ids, det_scores, det_boxes = [], [], []
        for img_idx, pred in enumerate(all_preds):
            mask = pred["labels"] == cls_id
            if mask.any():
                det_img_ids.extend([img_idx] * int(mask.sum().item()))
                det_scores.append(pred["scores"][mask])
                det_boxes.append(pred["boxes"][mask])

        if not det_scores:
            per_class_ap[IDX_TO_CLASS[cls_id]] = 0.0
            continue

        det_scores = torch.cat(det_scores)
        det_boxes = torch.cat(det_boxes)

        order = torch.argsort(det_scores, descending=True)
        tp = torch.zeros(len(order))
        fp = torch.zeros(len(order))

        # 3. Match highest-confidence detections against GT boxes
        for i, idx in enumerate(order.tolist()):
            gt = gt_by_img[det_img_ids[idx]]
            if len(gt["boxes"]) == 0:
                fp[i] = 1.0
                continue

            ious = box_iou(det_boxes[idx].unsqueeze(0), gt["boxes"])[0]
            best_iou, best_gt = ious.max(dim=0)

            if best_iou.item() >= iou_thresh:
                if gt["difficult"][best_gt].item() == 1:
                    continue  # Official VOC rule: ignore matches to difficult=1
                if not gt["matched"][best_gt]:
                    gt["matched"][best_gt] = True
                    tp[i] = 1.0
                else:
                    fp[i] = 1.0
            else:
                fp[i] = 1.0

        tp_cum = torch.cumsum(tp, dim=0)
        fp_cum = torch.cumsum(fp, dim=0)
        rec = tp_cum / npos
        prec = tp_cum / (tp_cum + fp_cum + 1e-8)

        per_class_ap[IDX_TO_CLASS[cls_id]] = _voc_ap_11pt(rec, prec)

    mean_ap = sum(per_class_ap.values()) / len(per_class_ap) if per_class_ap else 0.0
    return {"mAP@0.5": mean_ap, "per_class_ap": per_class_ap}