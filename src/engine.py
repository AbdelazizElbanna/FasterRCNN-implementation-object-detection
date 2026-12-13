"""
Minimal training loop utilities for VOCFasterRCNN.
"""

import torch
from torch.utils.data import DataLoader


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Run one training epoch and return the average total loss."""
    model.train()
    total_loss = 0.0

    # Works whether `device` is "cuda", "cuda:0", "cpu", or torch.device(...)
    device_type = torch.device(device).type
    use_amp = scaler is not None and device_type == "cuda"

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device_type, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)