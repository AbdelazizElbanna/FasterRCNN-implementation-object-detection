"""Gradio web app for PASCAL VOC 2007 Faster R-CNN (CPU default + optional ZeroGPU)."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration=15):
            def decorator(fn):
                return fn
            return decorator

    spaces = _DummySpaces()

# Ensure repo root is on sys.path whether invoked as `python app/gradio_app.py` or `gradio ...`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import IDX_TO_CLASS
from src.inference import draw_detections, load_trained_model, predict_image

ON_HF_SPACE = bool(os.environ.get("SPACE_ID"))
DEVICE = "cpu" if ON_HF_SPACE else ("cuda" if torch.cuda.is_available() else "cpu")

MODEL_OPTIONS: dict[str, str] = {
    "ResNet50-FPN": "resnet50",
    "MobileNetV3-FPN": "mobilenet_v3",
}

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLE_IMAGES = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))
VOC_CLASS_LIST = [IDX_TO_CLASS[idx] for idx in sorted(IDX_TO_CLASS) if idx != 0]

DETECTION_HEADERS = ["Class", "Confidence", "Box [x1, y1, x2, y2]"]
AP_HEADERS = ["Class", "AP@0.5"]

CUSTOM_CSS = """
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.25rem 0 0.75rem 0;
}
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.3);
    background: rgba(128, 128, 128, 0.08);
}
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 0.6rem;
    margin: 0.5rem 0;
}
.kpi-card {
    padding: 0.6rem 0.85rem;
    border-radius: 0.55rem;
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: rgba(128, 128, 128, 0.05);
}
.kpi-label {
    font-size: 0.75rem;
    opacity: 0.78;
}
.kpi-val {
    font-size: 1.15rem;
    font-weight: 700;
}
"""

_MODEL_CACHE: dict[str, tuple] = {}
_MODEL_LOCK = threading.Lock()


def get_model(backbone: str):
    """Load and cache model once on its target device."""
    if backbone not in _MODEL_CACHE:
        _MODEL_CACHE[backbone] = load_trained_model(backbone, device=DEVICE)
    return _MODEL_CACHE[backbone]


def _infer(backbone: str, image: Image.Image | np.ndarray, score_thresh: float):
    """Run inference on the cached model under torch.inference_mode()."""
    with _MODEL_LOCK:
        model, meta = get_model(backbone)
        with torch.inference_mode():
            detections, latency_ms = predict_image(
                model,
                image,
                device=DEVICE,
                score_thresh=score_thresh,
            )
    return detections, latency_ms, meta, DEVICE


def _resize_max_side(frame_rgb: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Proportionally downscale an RGB ndarray so its longest side <= max_side."""
    h, w = frame_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_rgb
    scale = max_side / longest
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = Image.fromarray(frame_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
    return np.asarray(resized)


def _format_detections_rows(detections: list[dict]) -> list[list[str]]:
    """Format detections for Gradio Dataframe."""
    return [
        [
            det["label"],
            f"{det['score']:.3f}",
            f"[{det['box'][0]:.1f}, {det['box'][1]:.1f}, {det['box'][2]:.1f}, {det['box'][3]:.1f}]",
        ]
        for det in detections
    ]


def _format_per_class_ap(meta: dict) -> list[list[str]]:
    """Format per-class validation AP@0.5 rows sorted descending."""
    per_class_ap = meta.get("per_class_ap") or {}
    return [
        [cls_name, f"{ap * 100:.2f}%"]
        for cls_name, ap in sorted(
            per_class_ap.items(), key=lambda item: item[1], reverse=True
        )
    ]


def _format_map(map_val: float | None) -> str:
    return "N/A" if map_val is None else f"{map_val * 100:.2f}%"


def _render_kpi_html(items: list[tuple[str, str]]) -> str:
    cards = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{val}</div></div>'
        for label, val in items
    )
    return f'<div class="kpi-strip">{cards}</div>'


def _overlay_fps_badge(frame_rgb: np.ndarray, fps: float, det_count: int) -> np.ndarray:
    """Draw a compact live FPS & object count badge on the top-left corner."""
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=16
        )
    except OSError:
        font = ImageFont.load_default()

    text = f"FPS: {fps:.1f}  |  Objects: {det_count}"
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 10, 6
    draw.rectangle(
        [10, 10, 10 + tw + 2 * pad_x, 10 + th + 2 * pad_y],
        fill="#111827",
        outline="#22C55E",
        width=2,
    )
    draw.text(
        (10 + pad_x - tb[0], 10 + pad_y - tb[1]),
        text,
        fill="#FFFFFF",
        font=font,
    )
    return np.asarray(img)


def _format_single_outputs(
    image: Image.Image,
    detections: list[dict],
    latency_ms: float,
    meta: dict,
    run_device: str,
):
    """Format annotated image, KPI cards, detections table, and AP table."""
    annotated = draw_detections(image, detections)
    kpis = _render_kpi_html([
        ("Objects Detected", str(len(detections))),
        ("Inference Latency", f"{latency_ms:.1f} ms"),
        ("Val mAP@0.5", _format_map(meta.get("mAP@0.5"))),
        ("Device / Source", f"{run_device} · {meta['source']}"),
    ])
    return (
        annotated,
        kpis,
        _format_detections_rows(detections),
        _format_per_class_ap(meta),
    )


def run_single(image: Image.Image | None, model_label: str, score_thresh: float):
    """Run Single Model detection on default DEVICE (CPU on HF Spaces, CUDA locally)."""
    if image is None:
        return None, _render_kpi_html([("Status", "Upload or select an image")]), [], []

    backbone = MODEL_OPTIONS[model_label]
    detections, latency_ms, meta, run_device = _infer(backbone, image, score_thresh)
    return _format_single_outputs(image, detections, latency_ms, meta, run_device)


@spaces.GPU(duration=15)
def run_single_gpu(image: Image.Image | None, model_label: str, score_thresh: float):
    """Run Single Model detection on ZeroGPU (or local CUDA) on demand."""
    if image is None:
        return None, _render_kpi_html([("Status", "Upload or select an image")]), [], []

    backbone = MODEL_OPTIONS[model_label]
    with _MODEL_LOCK:
        model, meta = get_model(backbone)
        gpu_device = "cuda" if torch.cuda.is_available() else "cpu"
        if gpu_device != DEVICE:
            model.to(gpu_device)
        try:
            with torch.inference_mode():
                detections, latency_ms = predict_image(
                    model,
                    image,
                    device=gpu_device,
                    score_thresh=score_thresh,
                )
        finally:
            if gpu_device != DEVICE:
                model.to(DEVICE)
            if gpu_device == "cuda":
                torch.cuda.empty_cache()

    return _format_single_outputs(image, detections, latency_ms, meta, gpu_device)


def run_compare(image: Image.Image | None, score_thresh: float):
    """Run both ResNet50-FPN and MobileNetV3-FPN side-by-side on the same image."""
    if image is None:
        empty_kpi = _render_kpi_html([("Status", "Upload or select an image")])
        return None, empty_kpi, [], None, empty_kpi, []

    results = []
    for label in ("ResNet50-FPN", "MobileNetV3-FPN"):
        backbone = MODEL_OPTIONS[label]
        detections, latency_ms, meta, _ = _infer(backbone, image, score_thresh)
        annotated = draw_detections(image, detections)
        kpis = _render_kpi_html([
            ("Objects", str(len(detections))),
            ("Latency", f"{latency_ms:.1f} ms"),
            ("Val mAP@0.5", _format_map(meta.get("mAP@0.5"))),
        ])
        results.extend([annotated, kpis, _format_detections_rows(detections)])

    return tuple(results)


def run_live_frame(
    frame_rgb: np.ndarray | None,
    model_label: str,
    score_thresh: float,
    fps_state: dict,
):
    """Process one streaming webcam frame and overlay FPS + object count."""
    if frame_rgb is None:
        return None, fps_state

    backbone = MODEL_OPTIONS[model_label]
    if DEVICE == "cpu":
        frame_rgb = _resize_max_side(frame_rgb, max_side=640)

    detections, latency_ms, _, _ = _infer(backbone, frame_rgb, score_thresh)

    now = time.perf_counter()
    last_ts = fps_state.get("last_ts")
    ema_fps = fps_state.get("ema_fps", 0.0)
    if last_ts is not None:
        inst_fps = 1.0 / max(now - last_ts, 1e-4)
        ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
    else:
        ema_fps = 1000.0 / max(latency_ms, 1.0)
    new_state = {"last_ts": now, "ema_fps": ema_fps}

    annotated = draw_detections(frame_rgb, detections)
    annotated = _overlay_fps_badge(annotated, ema_fps, len(detections))
    return annotated, new_state


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Faster R-CNN — PASCAL VOC 2007") as demo:
        gr.Markdown("# Faster R-CNN — PASCAL VOC 2007 Object Detection")
        gr.HTML(
            """
            <div class="badge-row">
                <span class="model-badge">🔵 ResNet50-FPN · 79.9% Val mAP@0.5</span>
                <span class="model-badge">🟢 MobileNetV3-FPN · 74.8% Val mAP@0.5</span>
                <span class="model-badge">20 PASCAL VOC Classes</span>
            </div>
            """
        )

        with gr.Tabs():
            # 1. Image Detection (Single Model)
            with gr.Tab("Image Detection (Single Model)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_input = gr.Image(type="pil", label="Input Image")
                        s_backbone = gr.Radio(
                            choices=list(MODEL_OPTIONS.keys()),
                            value="ResNet50-FPN",
                            label="Model Backbone",
                        )
                        s_thresh = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=0.50,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        with gr.Row():
                            s_btn = gr.Button("Detect Objects", variant="primary")
                            s_gpu_btn = gr.Button("⚡ Run on ZeroGPU", variant="secondary")
                        if EXAMPLE_IMAGES:
                            gr.Examples(
                                examples=EXAMPLE_IMAGES,
                                inputs=s_input,
                                label="Curated VOC 2007 Test Samples",
                            )
                    with gr.Column(scale=1):
                        s_output = gr.Image(type="pil", label="Annotated Detections")
                        s_kpis = gr.HTML()
                        s_table = gr.Dataframe(
                            headers=DETECTION_HEADERS,
                            datatype=["str", "str", "str"],
                            interactive=False,
                            label="Detections",
                        )
                        with gr.Accordion(
                            "Per-Class AP@0.5 & Supported VOC Classes", open=False
                        ):
                            gr.Markdown(
                                f"**20 Supported VOC Classes:** `{'`, `'.join(VOC_CLASS_LIST)}`"
                            )
                            s_ap_table = gr.Dataframe(
                                headers=AP_HEADERS,
                                datatype=["str", "str"],
                                interactive=False,
                                label="Checkpoint Validation AP@0.5",
                            )

                s_inputs = [s_input, s_backbone, s_thresh]
                s_outputs = [s_output, s_kpis, s_table, s_ap_table]
                s_btn.click(run_single, inputs=s_inputs, outputs=s_outputs)
                s_gpu_btn.click(run_single_gpu, inputs=s_inputs, outputs=s_outputs)
                s_input.change(run_single, inputs=s_inputs, outputs=s_outputs)
                s_backbone.change(run_single, inputs=s_inputs, outputs=s_outputs)
                s_thresh.change(run_single, inputs=s_inputs, outputs=s_outputs)

            # 2. Compare Both Models (Side-by-Side)
            with gr.Tab("Compare Both Models"):
                with gr.Row():
                    with gr.Column(scale=1):
                        c_input = gr.Image(type="pil", label="Input Image")
                    with gr.Column(scale=1):
                        c_thresh = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=0.50,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        c_btn = gr.Button("Compare Both Models", variant="primary")
                        if EXAMPLE_IMAGES:
                            gr.Examples(
                                examples=EXAMPLE_IMAGES,
                                inputs=c_input,
                                label="Curated VOC 2007 Test Samples",
                            )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### ResNet50-FPN")
                        c_r50_out = gr.Image(type="pil", label="ResNet50-FPN Detections")
                        c_r50_kpi = gr.HTML()
                        c_r50_tbl = gr.Dataframe(
                            headers=DETECTION_HEADERS,
                            datatype=["str", "str", "str"],
                            interactive=False,
                            label="ResNet50-FPN Table",
                        )
                    with gr.Column():
                        gr.Markdown("### MobileNetV3-FPN")
                        c_mv3_out = gr.Image(type="pil", label="MobileNetV3-FPN Detections")
                        c_mv3_kpi = gr.HTML()
                        c_mv3_tbl = gr.Dataframe(
                            headers=DETECTION_HEADERS,
                            datatype=["str", "str", "str"],
                            interactive=False,
                            label="MobileNetV3-FPN Table",
                        )

                c_inputs = [c_input, c_thresh]
                c_outputs = [
                    c_r50_out,
                    c_r50_kpi,
                    c_r50_tbl,
                    c_mv3_out,
                    c_mv3_kpi,
                    c_mv3_tbl,
                ]
                c_btn.click(run_compare, inputs=c_inputs, outputs=c_outputs)
                c_input.change(run_compare, inputs=c_inputs, outputs=c_outputs)
                c_thresh.change(run_compare, inputs=c_inputs, outputs=c_outputs)

            # 3. Live Camera Demo
            with gr.Tab("Live Camera Demo"):
                gr.Markdown(
                    "**Easy indoor VOC classes to test live:** "
                    "`person`, `chair`, `bottle`, `tvmonitor`, `diningtable`, `pottedplant`, `sofa`  \n"
                    "*Tip: `MobileNetV3-FPN` is recommended for live webcam inference on CPU.*"
                )
                with gr.Row():
                    l_backbone = gr.Radio(
                        choices=["MobileNetV3-FPN", "ResNet50-FPN"],
                        value="MobileNetV3-FPN",
                        label="Live Backbone",
                    )
                    l_thresh = gr.Slider(
                        minimum=0.10,
                        maximum=0.95,
                        value=0.50,
                        step=0.05,
                        label="Confidence Threshold",
                    )

                l_fps_state = gr.State({"last_ts": None, "ema_fps": 0.0})
                with gr.Row():
                    l_cam = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Webcam Input",
                    )
                    l_out = gr.Image(
                        type="numpy",
                        label="Live Detections",
                    )

                l_cam.stream(
                    fn=run_live_frame,
                    inputs=[l_cam, l_backbone, l_thresh, l_fps_state],
                    outputs=[l_out, l_fps_state],
                    stream_every=0.5 if DEVICE == "cpu" else 0.1,
                )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
