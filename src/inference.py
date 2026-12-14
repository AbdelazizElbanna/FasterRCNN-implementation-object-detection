"""
Inference utilities and smart weight loader (Local -> Hugging Face Hub fallback).
"""

import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor

from src.constants import HF_REPO_ID, IDX_TO_CLASS, WEIGHTS_DIR
from src.model import VOCFasterRCNN

# 20 fixed, bold, high-contrast colors mapped deterministically to VOC classes 1..20
_PALETTE = [
    "#E6194B", "#16A34A", "#2563EB", "#FACC15", "#F97316",
    "#06B6D4", "#D946EF", "#84CC16", "#7C3AED", "#EC4899",
    "#0D9488", "#DC2626", "#1D4ED8", "#EA580C", "#00E5FF",
    "#22C55E", "#A855F7", "#EAB308", "#0284C7", "#9333EA",
]


def _contrast_text_color(hex_color: str) -> str:
    """Return black or white text color based on background perceived luminance."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return "#000000" if luminance > 0.52 else "#FFFFFF"


def _get_font(image_size: tuple[int, int]) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a readable scaled font with system DejaVuSans -> default fallback."""
    font_size = max(14, min(image_size) // 32)
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=font_size)
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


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
    image: Image.Image | np.ndarray,
    device: str,
    score_thresh: float = 0.5,
) -> tuple[list[dict], float]:
    """Run detection on a PIL image or RGB uint8 ndarray and return detections + latency (ms)."""
    if isinstance(image, np.ndarray):
        rgb_input = image if image.flags.writeable else image.copy()
    else:
        rgb_input = image.convert("RGB")
    img_tensor = to_tensor(rgb_input).to(device)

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


def draw_detections(
    image: Image.Image | np.ndarray,
    detections: list[dict],
) -> Image.Image | np.ndarray:
    """Draw bold bounding boxes and auto-contrast labels onto a PIL image or RGB ndarray."""
    is_numpy = isinstance(image, np.ndarray)
    annotated = Image.fromarray(image) if is_numpy else image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    line_w = max(3, min(annotated.size) // 160)
    font = _get_font(annotated.size)
    font_size = getattr(font, "size", 14)
    pad_x = max(5, font_size // 3)
    pad_y = max(3, font_size // 5)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = _PALETTE[(det["class_id"] - 1) % len(_PALETTE)]
        text_color = _contrast_text_color(color)
        text = f"{det['label']} {det['score']:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        px = max(0.0, min(x1, annotated.width - pill_w))
        py = max(0.0, y1 - pill_h)
        draw.rectangle([px, py, px + pill_w, py + pill_h], fill=color)
        draw.text((px + pad_x - tb[0], py + pad_y - tb[1]), text, fill=text_color, font=font)

    return np.asarray(annotated) if is_numpy else annotated