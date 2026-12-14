"""
Evaluate a trained VOCFasterRCNN model on PASCAL VOC 2007 and export reports.

Run from the repository root:
    python -m src.evaluate --backbone resnet50 --split test --force-hub
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader

from src.constants import HF_REPO_ID, VOC_ROOT, WEIGHTS_DIR
from src.dataset import VOCDetectionDataset, collate_fn
from src.inference import draw_detections, load_trained_model, predict_image
from src.metrics import evaluate_voc_map
from src.transforms import get_transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN on PASCAL VOC 2007")
    parser.add_argument("--backbone", choices=["resnet50", "mobilenet_v3"], required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "trainval", "test"])
    parser.add_argument("--voc-root", type=Path, default=VOC_ROOT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--force-hub", action="store_true")
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_history(backbone: str, force_hub: bool, output_dir: Path) -> Path:
    local_hist = WEIGHTS_DIR / backbone / "history.json"
    try:
        hist_src = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=f"{backbone}/history.json",
                repo_type="model",
            )
        )
    except Exception:
        if force_hub or not local_hist.exists():
            raise
        hist_src = local_hist

    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    hist_dst = logs_dir / f"{backbone}_history.json"
    shutil.copy2(hist_src, hist_dst)
    return hist_dst


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load model and prove exact weight provenance
    model, meta = load_trained_model(args.backbone, force_hub=args.force_hub)
    device = meta["device"]
    weights_sha256 = _sha256_file(Path(meta["weights_path"]))

    # 2. Build VOC DataLoader matching src/train.py
    dataset = VOCDetectionDataset(
        split=args.split,
        images_dir=args.voc_root / "JPEGImages",
        annotations_dir=args.voc_root / "Annotations",
        splits_dir=args.voc_root / "ImageSets" / "Main",
        transforms=get_transforms(train=False),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    # 3. Run VOC 2007 11-point mAP@0.5 evaluation
    t0 = time.perf_counter()
    eval_res = evaluate_voc_map(model, loader, device)
    eval_time_sec = time.perf_counter() - t0

    # 4. Save evaluation report JSON
    report = {
        "backbone": args.backbone,
        "split": args.split,
        "num_images": len(dataset),
        "mAP@0.5": eval_res["mAP@0.5"],
        "per_class_ap": eval_res["per_class_ap"],
        "eval_time_sec": round(eval_time_sec, 2),
        "hf_repo_id": HF_REPO_ID,
        "weights_source": meta["source"],
        "weights_sha256": weights_sha256,
        "checkpoint_epoch": meta["epoch"],
        "checkpoint_val_map": meta["mAP@0.5"],
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.cuda.is_available(),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    report_path = args.output_dir / f"eval_{args.split}_{args.backbone}.json"
    report_path.write_text(json.dumps(report, indent=2))

    # 5. Export training history log and deterministic sample visualizations
    hist_path = _export_history(args.backbone, args.force_hub, args.output_dir)

    sample_dir = args.output_dir / "demo_samples" / args.backbone
    if args.num_samples > 0 and len(dataset) > 0:
        sample_dir.mkdir(parents=True, exist_ok=True)
        n = min(args.num_samples, len(dataset))
        indices = random.Random(42).sample(range(len(dataset)), n)
        for idx in indices:
            image_id = dataset.image_ids[idx]
            img_path = dataset.images_dir / f"{image_id}.jpg"
            with Image.open(img_path) as pil_img:
                img = pil_img.convert("RGB")
            detections, _ = predict_image(model, img, device=device, score_thresh=args.score_thresh)
            annotated = draw_detections(img, detections)
            annotated.save(sample_dir / f"{image_id}.png")

    # 6. Print clean console summary
    sorted_aps = sorted(
        eval_res["per_class_ap"].items(), key=lambda item: item[1], reverse=True
    )
    print(f"\n=== Evaluation Summary: {args.backbone} ({args.split}, {len(dataset)} images) ===")
    print(f"mAP@0.5        : {eval_res['mAP@0.5']:.4f} ({eval_res['mAP@0.5'] * 100:.2f}%)")
    print(f"Weights Source : {meta['source']} | SHA-256: {weights_sha256[:12]}...")
    print(f"Elapsed Time   : {eval_time_sec:.2f}s")
    print("Top-5 Classes  :", ", ".join(f"{k}={v:.3f}" for k, v in sorted_aps[:5]))
    print("Bottom-5 Classes:", ", ".join(f"{k}={v:.3f}" for k, v in sorted_aps[-5:]))
    print(f"Saved Report   : {report_path}")
    print(f"Saved History  : {hist_path}")
    if args.num_samples > 0 and len(dataset) > 0:
        print(f"Saved Samples  : {sample_dir} ({min(args.num_samples, len(dataset))} PNGs)")


if __name__ == "__main__":
    main()
