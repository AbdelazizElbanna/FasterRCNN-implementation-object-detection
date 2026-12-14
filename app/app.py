"""Streamlit UI for PASCAL VOC 2007 Faster R-CNN object detection."""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

from PIL import Image
import streamlit as st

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
            "Box [x1, y1, x2, y2]": f"[{det['box'][0]:.1f}, {det['box'][1]:.1f}, {det['box'][2]:.1f}, {det['box'][3]:.1f}]",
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
        f"- Weights source: `{meta['source']}`  \n"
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


def _render_single_mode(
    image: Image.Image,
    model_label: str,
    model,
    meta: dict,
    score_thresh: float,
    image_stem: str,
) -> None:
    """Run and render Single Model inference results."""
    detections, latency_ms = predict_image(
        model,
        image,
        device=meta["device"],
        score_thresh=score_thresh,
    )
    annotated = draw_detections(image, detections)

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Objects Detected", len(detections))
    kpi2.metric("Inference Latency", f"{latency_ms:.1f} ms")
    kpi3.metric("Val mAP@0.5", _format_map(meta.get("mAP@0.5")))

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(image, width="stretch")
    with col_ann:
        st.subheader(f"Detections ({model_label})")
        st.image(annotated, width="stretch")

    st.download_button(
        label="Download Annotated PNG",
        data=_image_to_png_bytes(annotated),
        file_name=f"{image_stem}_{meta['backbone']}_annotated.png",
        mime="image/png",
    )

    st.subheader("Detections")
    _render_detections_table(detections)

    per_class_ap = meta.get("per_class_ap") or {}
    if per_class_ap:
        with st.expander("Per-Class AP@0.5 Breakdown (Validation Checkpoint)"):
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
) -> None:
    """Run and render side-by-side comparison of ResNet50-FPN and MobileNetV3-FPN."""
    with st.expander("Original Image", expanded=False):
        st.image(image, width="stretch")

    cols = st.columns(2)
    for col, (model_label, (model, meta)) in zip(cols, loaded_models.items()):
        with col:
            st.subheader(model_label)
            detections, latency_ms = predict_image(
                model,
                image,
                device=meta["device"],
                score_thresh=score_thresh,
            )
            annotated = draw_detections(image, detections)

            m1, m2, m3 = st.columns(3)
            m1.metric("Objects", len(detections))
            m2.metric("Latency", f"{latency_ms:.1f} ms")
            m3.metric("Val mAP@0.5", _format_map(meta.get("mAP@0.5")))

            st.image(annotated, width="stretch")
            st.download_button(
                label=f"Download {model_label} PNG",
                data=_image_to_png_bytes(annotated),
                file_name=f"{image_stem}_{meta['backbone']}_annotated.png",
                mime="image/png",
                key=f"download_{meta['backbone']}",
            )
            _render_detections_table(detections)


def main() -> None:
    st.set_page_config(
        page_title="VOC 2007 Faster R-CNN Detector",
        layout="wide",
    )

    st.title("Faster R-CNN — PASCAL VOC 2007 Object Detection")
    st.caption(
        "Fine-tuned ResNet50-FPN and MobileNetV3-Large-FPN detectors across 20 VOC classes."
    )

    with st.sidebar:
        st.header("Controls")
        inference_mode = st.radio(
            "Inference Mode",
            options=["Single Model", "Compare Both Models"],
        )

        selected_model_label = "ResNet50-FPN"
        if inference_mode == "Single Model":
            selected_model_label = st.selectbox(
                "Model Backbone",
                options=list(MODEL_OPTIONS.keys()),
            )

        score_thresh = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )

        st.divider()
        st.subheader("Runtime Info")
        loaded_models: dict[str, tuple] = {}
        if inference_mode == "Single Model":
            backbone = MODEL_OPTIONS[selected_model_label]
            model, meta = get_model(backbone)
            loaded_models[selected_model_label] = (model, meta)
            _render_runtime_info(selected_model_label, meta)
        else:
            for label, backbone in MODEL_OPTIONS.items():
                model, meta = get_model(backbone)
                loaded_models[label] = (model, meta)
                _render_runtime_info(label, meta)

        st.divider()
        voc_classes = [
            IDX_TO_CLASS[idx] for idx in sorted(IDX_TO_CLASS) if idx != 0
        ]
        with st.expander(f"Supported VOC Classes ({len(voc_classes)})"):
            st.write(", ".join(voc_classes))

    local_samples = list_local_voc_samples()
    input_image: Image.Image | None = None
    image_stem = "uploaded_image"

    if local_samples:
        input_source = st.radio(
            "Image Input",
            options=["Upload Image", "Random Local VOC Sample"],
            horizontal=True,
        )
    else:
        input_source = "Upload Image"

    if input_source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload an image (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            image_stem = Path(uploaded_file.name).stem
    else:
        if (
            "voc_sample_path" not in st.session_state
            or st.session_state["voc_sample_path"] not in local_samples
        ):
            st.session_state["voc_sample_path"] = random.choice(local_samples)

        col_btn, col_name = st.columns([1, 3])
        with col_btn:
            if st.button("Pick Another Sample"):
                current = st.session_state["voc_sample_path"]
                candidates = [p for p in local_samples if p != current] or local_samples
                st.session_state["voc_sample_path"] = random.choice(candidates)
        sample_path: Path = st.session_state["voc_sample_path"]
        with col_name:
            st.caption(f"Current VOC sample: `{sample_path.name}`")

        input_image = Image.open(sample_path).convert("RGB")
        image_stem = sample_path.stem

    if input_image is None:
        st.info("Upload a JPG or PNG image to run object detection.")
        return

    if inference_mode == "Single Model":
        model, meta = loaded_models[selected_model_label]
        _render_single_mode(
            image=input_image,
            model_label=selected_model_label,
            model=model,
            meta=meta,
            score_thresh=score_thresh,
            image_stem=image_stem,
        )
    else:
        _render_compare_mode(
            image=input_image,
            loaded_models=loaded_models,
            score_thresh=score_thresh,
            image_stem=image_stem,
        )


if __name__ == "__main__":
    main()
