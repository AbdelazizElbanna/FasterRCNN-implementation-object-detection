"""
Minimal training entry point for VOCFasterRCNN.

Run from the repository root:
    python -m src.train --backbone resnet50 --epochs 12 --batch-size 4

Settings come from `configs/fasterrcnn_voc.yaml`. A command-line flag always
wins over the file, and the file is optional: when it is missing the script uses
exactly the values it used before the file existed.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.constants import PROJECT_ROOT, VOC_ROOT, WEIGHTS_DIR
from src.dataset import VOCDetectionDataset, collate_fn
from src.engine import train_one_epoch
from src.metrics import evaluate_voc_map
from src.model import VOCFasterRCNN
from src.transforms import get_transforms

DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "fasterrcnn_voc.yaml"

# Settings that have no command-line flag. The values are the ones this script
# used inline before the settings file existed.
MOMENTUM: float = 0.9
WEIGHT_DECAY: float = 5e-4
LR_STEP_SIZE_FRACTION: float = 0.7
LR_GAMMA: float = 0.1
MIN_SIZE: int = 600
MAX_SIZE: int = 1000
DEVICE: str = "auto"
SEED: int = 42

SETTING_KEYS: tuple[str, ...] = (
    "backbone",
    "train_split",
    "val_split",
    "epochs",
    "batch_size",
    "lr",
    "num_workers",
    "momentum",
    "weight_decay",
    "optimizer",
    "scheduler",
    "lr_step_size_fraction",
    "lr_gamma",
    "min_size",
    "max_size",
    "device",
    "voc_root",
    "weights_dir",
    "seed",
)


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, set[str]]:
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on PASCAL VOC 2007")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML file with the training settings")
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
    parser.add_argument("--seed", type=int, default=SEED, help="Seed for random, numpy and torch")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for quick smoke tests")

    tokens = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(tokens)
    explicit = {
        token[2:].split("=", 1)[0].replace("-", "_")
        for token in tokens
        if token.startswith("--")
    }
    return args, explicit


def load_config(path: Path) -> dict:
    """Read the YAML settings file, returning an empty mapping when it is absent."""
    path = Path(path)
    if not path.is_file():
        return {}

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of settings, got {type(data).__name__}")

    unknown = sorted(set(data) - set(SETTING_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown settings {unknown}. Known settings: {list(SETTING_KEYS)}")
    return data


def resolve_settings(args: argparse.Namespace, explicit: set[str], file_settings: dict) -> dict:
    """Merge command-line flags, the settings file and the built-in defaults."""

    def pick(key: str, fallback):
        if key in explicit and hasattr(args, key):
            return getattr(args, key)
        if key in file_settings:
            return file_settings[key]
        return getattr(args, key, fallback)

    settings = {
        "backbone": str(pick("backbone", "resnet50")),
        "train_split": str(pick("train_split", "train")),
        "val_split": str(pick("val_split", "val")),
        "epochs": int(pick("epochs", 12)),
        "batch_size": int(pick("batch_size", 4)),
        "lr": float(pick("lr", 0.005)),
        "num_workers": int(pick("num_workers", 2)),
        "momentum": float(pick("momentum", MOMENTUM)),
        "weight_decay": float(pick("weight_decay", WEIGHT_DECAY)),
        "optimizer": str(pick("optimizer", "SGD")),
        "scheduler": str(pick("scheduler", "StepLR")),
        "lr_step_size_fraction": float(pick("lr_step_size_fraction", LR_STEP_SIZE_FRACTION)),
        "lr_gamma": float(pick("lr_gamma", LR_GAMMA)),
        "min_size": int(pick("min_size", MIN_SIZE)),
        "max_size": int(pick("max_size", MAX_SIZE)),
        "device": str(pick("device", DEVICE)),
        "voc_root": pick("voc_root", VOC_ROOT),
        "weights_dir": pick("weights_dir", WEIGHTS_DIR),
        "seed": int(pick("seed", SEED)),
    }

    # Relative paths in the settings file are resolved against the repository root.
    voc_root = Path(settings["voc_root"])
    settings["voc_root"] = voc_root if voc_root.is_absolute() else PROJECT_ROOT / voc_root
    weights_dir = Path(settings["weights_dir"])
    settings["weights_dir"] = weights_dir if weights_dir.is_absolute() else PROJECT_ROOT / weights_dir

    if settings["device"] == "auto":
        settings["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if settings["device"] not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {settings['device']!r}")
    if settings["optimizer"] != "SGD":
        raise ValueError(f"only the SGD optimiser is implemented, got {settings['optimizer']!r}")
    if settings["scheduler"] != "StepLR":
        raise ValueError(f"only the StepLR scheduler is implemented, got {settings['scheduler']!r}")
    return settings


def set_seed(seed: int) -> None:
    """Seed every random source the training loop draws from."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args, explicit = parse_args()
    settings = resolve_settings(args, explicit, load_config(args.config))
    set_seed(settings["seed"])

    device = settings["device"]
    save_dir = args.save_dir or (settings["weights_dir"] / settings["backbone"])
    save_dir.mkdir(parents=True, exist_ok=True)

    print("Resolved training settings:")
    for key in SETTING_KEYS:
        print(f"  {key}: {settings[key]}")
    print(f"  save_dir: {save_dir}")
    (save_dir / "run_config.json").write_text(
        json.dumps(
            {**settings, "save_dir": str(save_dir), "command": " ".join(sys.argv)},
            indent=2,
            default=str,
        )
    )

    # 1. Datasets & DataLoaders
    voc_root = settings["voc_root"]
    voc_dirs = dict(
        images_dir=voc_root / "JPEGImages",
        annotations_dir=voc_root / "Annotations",
        splits_dir=voc_root / "ImageSets" / "Main",
    )
    train_ds = VOCDetectionDataset(split=settings["train_split"], transforms=get_transforms(train=True), **voc_dirs)
    val_ds = VOCDetectionDataset(split=settings["val_split"], transforms=get_transforms(train=False), **voc_dirs)

    if args.max_samples:
        train_ds = Subset(train_ds, range(min(args.max_samples, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.max_samples, len(val_ds))))

    train_loader = DataLoader(
        train_ds, batch_size=settings["batch_size"], shuffle=True,
        num_workers=settings["num_workers"], collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=settings["batch_size"], shuffle=False,
        num_workers=settings["num_workers"], collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    # 2. Model, Optimizer, Scheduler & AMP Scaler
    model = VOCFasterRCNN(
        backbone=settings["backbone"],
        min_size=settings["min_size"],
        max_size=settings["max_size"],
    ).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=settings["lr"],
        momentum=settings["momentum"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(settings["epochs"] * settings["lr_step_size_fraction"])),
        gamma=settings["lr_gamma"],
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
        f"Training {settings['backbone']} on {device} | "
        f"train={len(train_ds)} ({settings['train_split']}), val={len(val_ds)} ({settings['val_split']}) | "
        f"epochs={settings['epochs']}, bs={settings['batch_size']}, lr={settings['lr']}, seed={settings['seed']}"
    )

    # 4. Main Training Loop
    for epoch in range(start_epoch, settings["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler)
        eval_res = evaluate_voc_map(model, val_loader, device)
        val_map = eval_res["mAP@0.5"]
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{settings['epochs']} | "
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
                "backbone": settings["backbone"],
                "seed": settings["seed"],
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
                    "backbone": settings["backbone"],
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
