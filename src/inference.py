"""
Inference utilities and smart weight loader (Local -> Hugging Face Hub fallback).
"""

import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor

from src.constants import HF_REPO_ID, IDX_TO_CLASS, WEIGHTS_DIR
from src.model import VOCFasterRCNN

# Distinct readable colors cycled across the 20 VOC classes
_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9a6324", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#0082c8",
]


def resolve_weights_path(backbone: str, force_hub: bool = False) -> tuple[Path, str]:
    """Return local weights path if available, otherwise download from HF Hub."""
    filename = f"{backbone}_best.pth"
    local_path = WEIGHTS_DIR / backbone / filename
    if local_path.exists() and not force_hub:
        return local_path, "local"

    hub_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"{backbone}/{filename}",
        repo_type="model",
    )
    return Path(hub_path), "huggingface"


def load_trained_model(
    backbone: str,
    device: str | None = None,
    force_hub: bool = False,
) -> tuple[VOCFasterRCNN, dict]:
    """Load a fine-tuned VOCFasterRCNN model along with its checkpoint metadata."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights_path, source = resolve_weights_path(backbone, force_hub=force_hub)

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model = VOCFasterRCNN(backbone=backbone, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    meta = {
        "backbone": backbone,
        "epoch": ckpt.get("epoch"),
        "mAP@0.5": ckpt.get("mAP@0.5"),
        "per_class_ap": ckpt.get("per_class_ap", {}),
        "source": source,
        "device": device,
        "weights_path": str(weights_path),
    }
    return model, meta


@torch.no_grad()
def predict_image(
    model: VOCFasterRCNN,
    image: Image.Image,
    device: str,
    score_thresh: float = 0.5,
) -> tuple[list[dict], float]:
    """Run detection on a PIL image and return filtered detections + latency (ms)."""
    img_tensor = to_tensor(image.convert("RGB")).to(device)

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    output = model([img_tensor])[0]

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    keep = output["scores"] >= score_thresh
    boxes = output["boxes"][keep].cpu().tolist()
    labels = output["labels"][keep].cpu().tolist()
    scores = output["scores"][keep].cpu().tolist()

    detections = [
        {
            "class_id": int(lbl),
            "label": IDX_TO_CLASS[int(lbl)],
            "score": float(sc),
            "box": [round(coord, 1) for coord in box],
        }
        for box, lbl, sc in zip(boxes, labels, scores)
    ]
    return detections, latency_ms


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Draw bounding boxes and confidence labels onto a copy of the PIL image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    line_w = max(2, min(annotated.size) // 220)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = _PALETTE[(det["class_id"] - 1) % len(_PALETTE)]
        text = f"{det['label']} {det['score']:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        tb = draw.textbbox((0, 0), text)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 6)
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
        draw.text((x1 + 4, ty + 2), text, fill="white")

    return annotated