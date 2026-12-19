"""Streamlit UI for PASCAL VOC 2007 Faster R-CNN object detection."""

from __future__ import annotations

import io
import random
import sys
import threading
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# Ensure repo root is on sys.path so `streamlit run app/app.py` works from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import IDX_TO_CLASS, VOC_ROOT
from src.inference import draw_detections, load_trained_model, predict_image

MODEL_OPTIONS: dict[str, str] = {
    "ResNet50-FPN": "resnet50",
    "MobileNetV3-FPN": "mobilenet_v3",
}

RTC_CONFIGURATION = {
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
}

INDOOR_VOC_HINT = (
    "person, chair, bottle, tvmonitor, diningtable, pottedplant, sofa"
)


@st.cache_resource(show_spinner="Loading model weights...")
def get_model(backbone: str):
    """Load and cache a trained VOCFasterRCNN model and its metadata."""
    return load_trained_model(backbone)


@st.cache_data
def list_local_voc_samples() -> list[Path]:
    """Return sorted local VOC 2007 JPEG paths if available."""
    jpeg_dir = VOC_ROOT / "JPEGImages"
    if not jpeg_dir.is_dir():
        return []
    return sorted(jpeg_dir.glob("*.jpg"))


def _inject_styles() -> None:
    """Apply minimal, presentation-ready CSS polish."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.0rem;
            padding-bottom: 1.2rem;
        }
        h1 {
            font-size: 1.85rem !important;
            padding-bottom: 0.15rem !important;
            margin-bottom: 0.1rem !important;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.15rem 0 0.55rem 0;
        }
        .model-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: rgba(128, 128, 128, 0.08);
        }
        .model-badge .accent-r50 {
            color: #2563EB;
        }
        .model-badge .accent-mv3 {
            color: #16A34A;
        }
        div[data-testid="stMetric"] {
            padding: 0.45rem 0.75rem;
            border-radius: 0.55rem;
            border: 1px solid rgba(128, 128, 128, 0.2);
            background: rgba(128, 128, 128, 0.04);
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
        .panel-title {
            font-size: 1rem;
            font-weight: 700;
            margin: 0.15rem 0 0.1rem 0;
            text-align: center;
        }
        .panel-meta {
            font-size: 0.8rem;
            opacity: 0.8;
            text-align: center;
            margin: 0 0 0.4rem 0;
        }
        /* Shrink-wrap image box tightly around the image, center it, and keep it responsive */
        div[data-testid="stImage"],
        div[data-testid="stImageContainer"] {
            width: fit-content !important;
            max-width: 100% !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
        div[data-testid="stImage"] img,
        div[data-testid="stImageContainer"] img {
            max-height: 44vh !important;
            width: auto !important;
            max-width: 100% !important;
            height: auto !important;
            object-fit: contain !important;
            display: block;
            border-radius: 0.45rem;
            border: 1px solid rgba(128, 128, 128, 0.22);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    """Render clean title and concise model benchmark badges."""
    st.title("Faster R-CNN — PASCAL VOC 2007")
    st.markdown(
        """
        <div class="badge-row">
            <span class="model-badge"><span class="accent-r50">●</span> ResNet50-FPN · 79.9% mAP@0.5</span>
            <span class="model-badge"><span class="accent-mv3">●</span> MobileNetV3-FPN · 74.8% mAP@0.5</span>
            <span class="model-badge">20 PASCAL VOC Classes</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


class VOCVideoProcessor(VideoProcessorBase):
    """WebRTC video processor running live VOC Faster R-CNN detection."""

    def __init__(self, model, device: str, score_thresh: float = 0.5) -> None:
        self._lock = threading.Lock()
        self.model = model
        self.device = device
        self.score_thresh = score_thresh
        self._last_ts: float | None = None
        self._ema_fps: float = 0.0

    def update_settings(self, model, device: str, score_thresh: float) -> None:
        """Update inference settings live without restarting the stream."""
        with self._lock:
            self.model = model
            self.device = device
            self.score_thresh = score_thresh

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_rgb = frame.to_ndarray(format="rgb24")

        with self._lock:
            model = self.model
            device = self.device
            score_thresh = self.score_thresh

        detections, latency_ms = predict_image(
            model,
            img_rgb,
            device=device,
            score_thresh=score_thresh,
        )

        now = time.perf_counter()
        if self._last_ts is not None:
            inst_fps = 1.0 / max(now - self._last_ts, 1e-4)
            self._ema_fps = inst_fps if self._ema_fps == 0.0 else (0.8 * self._ema_fps + 0.2 * inst_fps)
        else:
            self._ema_fps = 1000.0 / max(latency_ms, 1.0)
        self._last_ts = now

        annotated_rgb = draw_detections(img_rgb, detections)
        annotated_rgb = _overlay_fps_badge(annotated_rgb, self._ema_fps, len(detections))
        return av.VideoFrame.from_ndarray(annotated_rgb, format="rgb24")


def _image_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image to PNG bytes for download."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _format_detections_rows(detections: list[dict]) -> list[dict]:
    """Format detection dicts for tabular display."""
    return [
        {
            "Class": det["label"],
            "Confidence": f"{det['score']:.3f}",
            "Box [x1, y1, x2, y2]": (
                f"[{det['box'][0]:.1f}, {det['box'][1]:.1f}, "
                f"{det['box'][2]:.1f}, {det['box'][3]:.1f}]"
            ),
        }
        for det in detections
    ]


def _format_map(map_val: float | None) -> str:
    """Format Val mAP@0.5 as a percentage or N/A."""
    if map_val is None:
        return "N/A"
    return f"{map_val * 100:.2f}%"


def _render_runtime_info(label: str, meta: dict) -> None:
    """Display runtime and checkpoint metadata in the sidebar."""
    epoch_str = meta["epoch"] if meta.get("epoch") is not None else "N/A"
    st.markdown(
        f"**{label}**  \n"
        f"- Device: `{meta['device']}`  \n"
        f"- Source: `{meta['source']}`  \n"
        f"- Val mAP@0.5: `{_format_map(meta.get('mAP@0.5'))}` (epoch `{epoch_str}`)"
    )


def _render_detections_table(detections: list[dict]) -> None:
    """Render the detections table or an empty-state message."""
    if detections:
        st.dataframe(
            _format_detections_rows(detections),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No objects detected above the current confidence threshold.")


def _render_live_camera_tab(score_thresh: float) -> tuple[str, tuple]:
    """Render the real-time WebRTC webcam detection tab."""
    col_sel, col_info = st.columns([1, 2])
    with col_sel:
        live_label = st.selectbox(
            "Live Backbone",
            options=["MobileNetV3-FPN", "ResNet50-FPN"],
            index=0,
            help="MobileNetV3-FPN is recommended for smooth real-time FPS.",
        )
    with col_info:
        st.info(
            f"**Easy indoor VOC classes to test live:** `{INDOOR_VOC_HINT}`"
        )

    live_backbone = MODEL_OPTIONS[live_label]
    live_model, live_meta = get_model(live_backbone)

    _, col_cam, _ = st.columns([1, 2.4, 1])
    with col_cam:
        ctx = webrtc_streamer(
            key="voc-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            video_html_attrs={
                "autoPlay": True,
                "controls": True,
                "style": {
                    "width": "100%",
                    "maxWidth": "640px",
                    "maxHeight": "440px",
                    "objectFit": "contain",
                    "display": "block",
                    "margin": "0 auto",
                    "borderRadius": "0.5rem",
                },
            },
            video_processor_factory=lambda: VOCVideoProcessor(
                model=live_model,
                device=live_meta["device"],
                score_thresh=score_thresh,
            ),
            async_processing=True,
        )

    if ctx.video_processor:
        ctx.video_processor.update_settings(
            model=live_model,
            device=live_meta["device"],
            score_thresh=score_thresh,
        )

    st.caption(
        "Adjust the Confidence Threshold in the sidebar or switch backbones "
        "without restarting the camera stream."
    )
    return live_label, (live_model, live_meta)


def _pick_next_sample(local_samples: list[Path]) -> None:
    """Select a different random local VOC sample before the script rerenders."""
    current = st.session_state.get("voc_sample_path")
    candidates = [p for p in local_samples if p != current] or local_samples
    st.session_state["voc_sample_path"] = random.choice(candidates)


def _render_original_panel(
    image: Image.Image,
    sample_label: str,
    local_samples: list[Path] | None,
    key_suffix: str,
) -> None:
    """Render a compact centered original image panel with optional sample button underneath."""
    st.markdown('<div class="panel-title">Original Image</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="panel-meta">{sample_label} · {image.width}×{image.height}</div>',
        unsafe_allow_html=True,
    )
    st.image(image, width="content")
    if local_samples:
        _, btn_col, _ = st.columns([1, 2, 1])
        with btn_col:
            st.button(
                "Pick Another Sample",
                key=f"pick_sample_{key_suffix}",
                on_click=_pick_next_sample,
                args=(local_samples,),
                width="stretch",
            )


def _render_single_mode(
    image: Image.Image,
    model_label: str,
    model,
    meta: dict,
    score_thresh: float,
    image_stem: str,
    sample_label: str,
    local_samples: list[Path] | None,
) -> None:
    """Run and render Single Model inference results in a compact viewport-friendly layout."""
    detections, latency_ms = predict_image(
        model,
        image,
        device=meta["device"],
        score_thresh=score_thresh,
    )
    annotated = draw_detections(image, detections)

    col_orig, col_ann = st.columns(2, gap="medium")
    with col_orig:
        _render_original_panel(
            image=image,
            sample_label=sample_label,
            local_samples=local_samples,
            key_suffix="single",
        )
    with col_ann:
        st.markdown(
            f'<div class="panel-title">Detections — {model_label}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="panel-meta">'
            f'Objects: <b>{len(detections)}</b> · '
            f'Latency: <b>{latency_ms:.1f} ms</b> · '
            f'Val mAP@0.5: <b>{_format_map(meta.get("mAP@0.5"))}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.image(annotated, width="content")
        _, dl_col, _ = st.columns([1, 2, 1])
        with dl_col:
            st.download_button(
                label="Download Annotated PNG",
                data=_image_to_png_bytes(annotated),
                file_name=f"{image_stem}_{meta['backbone']}_annotated.png",
                mime="image/png",
                width="stretch",
            )

    st.divider()
    tbl_col, ap_col = st.columns([1.4, 1], gap="medium")
    with tbl_col:
        st.markdown(f"**Detections ({len(detections)})**")
        _render_detections_table(detections)
    with ap_col:
        per_class_ap = meta.get("per_class_ap") or {}
        if per_class_ap:
            with st.expander("Per-Class AP@0.5 (Validation Checkpoint)", expanded=False):
                ap_rows = [
                    {"Class": cls_name, "AP@0.5": f"{ap * 100:.2f}%"}
                    for cls_name, ap in sorted(
                        per_class_ap.items(), key=lambda item: item[1], reverse=True
                    )
                ]
                st.dataframe(ap_rows, width="stretch", hide_index=True)


def _render_compare_mode(
    image: Image.Image,
    loaded_models: dict[str, tuple],
    score_thresh: float,
    image_stem: str,
    sample_label: str,
    local_samples: list[Path] | None,
) -> None:
    """Run and render 3-column comparison: Original | ResNet50-FPN | MobileNetV3-FPN."""
    col_orig, col_r50, col_mv3 = st.columns(3, gap="medium")

    with col_orig:
        _render_original_panel(
            image=image,
            sample_label=sample_label,
            local_samples=local_samples,
            key_suffix="compare",
        )

    table_results: list[tuple[str, list[dict]]] = []
    for col, (model_label, (model, meta)) in zip(
        (col_r50, col_mv3), loaded_models.items()
    ):
        with col:
            detections, latency_ms = predict_image(
                model,
                image,
                device=meta["device"],
                score_thresh=score_thresh,
            )
            annotated = draw_detections(image, detections)
            table_results.append((model_label, detections))

            st.markdown(
                f'<div class="panel-title">{model_label}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="panel-meta">'
                f'Objects: <b>{len(detections)}</b> · '
                f'<b>{latency_ms:.1f} ms</b> · '
                f'mAP@0.5: <b>{_format_map(meta.get("mAP@0.5"))}</b>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.image(annotated, width="content")
            _, dl_col, _ = st.columns([0.6, 2.8, 0.6])
            with dl_col:
                st.download_button(
                    label=f"Download {model_label} PNG",
                    data=_image_to_png_bytes(annotated),
                    file_name=f"{image_stem}_{meta['backbone']}_annotated.png",
                    mime="image/png",
                    key=f"download_{meta['backbone']}",
                    width="stretch",
                )

    st.divider()
    tbl_cols = st.columns(2, gap="medium")
    for col, (model_label, detections) in zip(tbl_cols, table_results):
        with col:
            st.markdown(f"**{model_label} Detections ({len(detections)})**")
            _render_detections_table(detections)


def _render_image_detection_tab(score_thresh: float) -> dict[str, tuple]:
    """Render the static image detection & model comparison tab."""
    local_samples = list_local_voc_samples()

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.35, 1.0])
    with ctrl_col1:
        inference_mode = st.radio(
            "Inference Mode",
            options=["Single Model", "Compare Both Models"],
            horizontal=True,
        )

    if local_samples:
        with ctrl_col2:
            input_source = st.radio(
                "Image Input",
                options=["Upload Image", "Random Local VOC Sample"],
                horizontal=True,
            )
    else:
        input_source = "Upload Image"

    selected_model_label = "ResNet50-FPN"
    if inference_mode == "Single Model":
        with ctrl_col3:
            selected_model_label = st.selectbox(
                "Model Backbone",
                options=list(MODEL_OPTIONS.keys()),
            )

    loaded_models: dict[str, tuple] = {}
    if inference_mode == "Single Model":
        backbone = MODEL_OPTIONS[selected_model_label]
        loaded_models[selected_model_label] = get_model(backbone)
    else:
        for label, backbone in MODEL_OPTIONS.items():
            loaded_models[label] = get_model(backbone)

    input_image: Image.Image | None = None
    image_stem = "uploaded_image"
    sample_label = "Uploaded"
    active_local_samples: list[Path] | None = None

    if input_source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload an image (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            image_stem = Path(uploaded_file.name).stem
            sample_label = uploaded_file.name
    else:
        if (
            "voc_sample_path" not in st.session_state
            or st.session_state["voc_sample_path"] not in local_samples
        ):
            st.session_state["voc_sample_path"] = random.choice(local_samples)
        sample_path: Path = st.session_state["voc_sample_path"]
        input_image = Image.open(sample_path).convert("RGB")
        image_stem = sample_path.stem
        sample_label = f"VOC sample: <code>{sample_path.name}</code>"
        active_local_samples = local_samples

    if input_image is None:
        st.info("Upload a JPG or PNG image to run object detection.")
        return loaded_models

    if inference_mode == "Single Model":
        model, meta = loaded_models[selected_model_label]
        _render_single_mode(
            image=input_image,
            model_label=selected_model_label,
            model=model,
            meta=meta,
            score_thresh=score_thresh,
            image_stem=image_stem,
            sample_label=sample_label,
            local_samples=active_local_samples,
        )
    else:
        _render_compare_mode(
            image=input_image,
            loaded_models=loaded_models,
            score_thresh=score_thresh,
            image_stem=image_stem,
            sample_label=sample_label,
            local_samples=active_local_samples,
        )

    return loaded_models


def main() -> None:
    st.set_page_config(
        page_title="VOC 2007 Faster R-CNN Detector",
        layout="wide",
    )
    _inject_styles()
    _render_header()

    with st.sidebar:
        st.header("Controls")
        score_thresh = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )
        runtime_container = st.container()
        st.divider()
        voc_classes = [
            IDX_TO_CLASS[idx] for idx in sorted(IDX_TO_CLASS) if idx != 0
        ]
        with st.expander(f"Supported VOC Classes ({len(voc_classes)})"):
            st.write(", ".join(voc_classes))

    tab_live, tab_image = st.tabs(["Live Camera Demo", "Image Detection"])

    with tab_live:
        live_label, live_bundle = _render_live_camera_tab(score_thresh)

    with tab_image:
        image_models = _render_image_detection_tab(score_thresh)

    # Show deduplicated runtime info for active models in the sidebar.
    active_models: dict[str, tuple] = {live_label: live_bundle, **image_models}
    with runtime_container:
        st.divider()
        st.subheader("Runtime Info")
        for label, (_, meta) in active_models.items():
            _render_runtime_info(label, meta)


if __name__ == "__main__":
    main()
