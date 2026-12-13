"""
Minimal training entry point for VOCFasterRCNN.

Run from the repository root:
    python -m src.train --backbone resnet50 --epochs 12 --batch-size 4
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.constants import VOC_ROOT, WEIGHTS_DIR
from src.dataset import VOCDetectionDataset, collate_fn
from src.engine import train_one_epoch
from src.metrics import evaluate_voc_map
from src.model import VOCFasterRCNN
from src.transforms import get_transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on PASCAL VOC 2007")
    parser.add_argument("--backbone", choices=["resnet50", "mobilenet_v3"], default="resnet50")
    parser.add_argument("--train-split", default="train", choices=["train", "trainval"])
    parser.add_argument("--val-split", default="val", choices=["val", "test"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--voc-root", type=Path, default=VOC_ROOT)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for quick smoke tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = args.save_dir or (WEIGHTS_DIR / args.backbone)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Datasets & DataLoaders
    voc_dirs = dict(
        images_dir=args.voc_root / "JPEGImages",
        annotations_dir=args.voc_root / "Annotations",
        splits_dir=args.voc_root / "ImageSets" / "Main",
    )
    train_ds = VOCDetectionDataset(split=args.train_split, transforms=get_transforms(train=True), **voc_dirs)
    val_ds = VOCDetectionDataset(split=args.val_split, transforms=get_transforms(train=False), **voc_dirs)

    if args.max_samples:
        train_ds = Subset(train_ds, range(min(args.max_samples, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.max_samples, len(val_ds))))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    # 2. Model, Optimizer, Scheduler & AMP Scaler
    model = VOCFasterRCNN(backbone=args.backbone).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, int(args.epochs * 0.7)), gamma=0.1
    )
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    start_epoch = 1
    best_map = 0.0
    history: list[dict] = []

    # 3. Optional Resume
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_map = ckpt["best_map"]
        history = ckpt["history"]
        print(f"Resumed from {args.resume} (epoch {ckpt['epoch']}, best mAP@0.5={best_map:.4f})")

    print(
        f"Training {args.backbone} on {device} | "
        f"train={len(train_ds)} ({args.train_split}), val={len(val_ds)} ({args.val_split}) | "
        f"epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}"
    )

    # 4. Main Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler)
        eval_res = evaluate_voc_map(model, val_loader, device)
        val_map = eval_res["mAP@0.5"]
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | Val mAP@0.5: {val_map:.4f} | "
            f"LR: {current_lr:.5f} | Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_map": round(val_map, 4),
            "lr": current_lr,
        })

        # Save full checkpoint every epoch for safe resuming
        torch.save(
            {
                "epoch": epoch,
                "backbone": args.backbone,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "best_map": max(best_map, val_map),
                "history": history,
            },
            save_dir / "last.pth",
        )

        # Save lightweight inference-ready weights on new best mAP
        if val_map >= best_map:
            best_map = val_map
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": args.backbone,
                    "mAP@0.5": best_map,
                    "per_class_ap": eval_res["per_class_ap"],
                    "model": model.state_dict(),
                },
                save_dir / "best.pth",
            )
            print(f"  -> New best model saved ({best_map:.4f})")

        (save_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"\nDone. Best Val mAP@0.5: {best_map:.4f} | Artifacts saved to: {save_dir}")


if __name__ == "__main__":
    main()