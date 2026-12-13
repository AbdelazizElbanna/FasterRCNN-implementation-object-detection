"""
Synchronized image and bounding-box transforms for PASCAL VOC 2007 detection.

Uses `torchvision.transforms.v2` with explicit `tv_tensors` wrapping so spatial
augmentations (e.g., horizontal flips) update images and `XYXY` bounding boxes
together, then converts outputs back to pure `torch.Tensor` objects.
"""

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

TargetDict = dict[str, torch.Tensor]


class DetectionTransform:
    """
    Adapter that bridges plain `(image, target)` tensors with `transforms.v2`.

    Notes
    -----
    `torchvision.transforms.v2` only transforms bounding boxes spatially when
    they are wrapped in `tv_tensors.BoundingBoxes` with an explicit
    `canvas_size=(H, W)`. This wrapper handles wrapping on entry, while
    `v2.ToPureTensor()` in the pipeline strips `TVTensor` subclasses on exit.
    """

    def __init__(self, pipeline: v2.Transform) -> None:
        self.pipeline = pipeline

    def __call__(
        self,
        image: torch.Tensor,
        target: TargetDict,
    ) -> tuple[torch.Tensor, TargetDict]:
        _, height, width = image.shape

        # Shallow copy avoids mutating the caller's target dict in-place
        wrapped_target: dict = dict(target)
        wrapped_image = tv_tensors.Image(image)
        wrapped_target["boxes"] = tv_tensors.BoundingBoxes(
            target["boxes"],
            format="XYXY",
            canvas_size=(height, width),  # Strictly (H, W), not (W, H)
        )

        out_image, out_target = self.pipeline(wrapped_image, wrapped_target)
        return out_image, out_target

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(pipeline={self.pipeline!r})"


def get_transforms(
    train: bool = True,
    hflip_prob: float = 0.5,
) -> DetectionTransform | None:
    """
    Build detection transforms for training or evaluation.

    Parameters
    ----------
    train : bool, default=True
        If `True`, returns synchronized training augmentations (matching the
        Faster R-CNN paper's horizontal flip augmentation on VOC 2007).
        If `False`, returns `None` because `VOCDetectionDataset` already yields
        `float32` tensors in `[0.0, 1.0]` and `torchvision`'s Faster R-CNN
        performs aspect-ratio-preserving resizing and ImageNet normalization
        internally via `GeneralizedRCNNTransform`.
    hflip_prob : float, default=0.5
        Probability of applying synchronized horizontal flip during training.

    Returns
    -------
    DetectionTransform | None
        Callable `(image, target) -> (image, target)` for training, or `None`
        for validation/testing.
    """
    if not (0.0 <= hflip_prob <= 1.0):
        raise ValueError(
            f"hflip_prob must be in [0.0, 1.0], got {hflip_prob}."
        )

    if not train:
        return None

    pipeline = v2.Compose([
        v2.RandomHorizontalFlip(p=hflip_prob),
        v2.ToPureTensor(),
    ])
    return DetectionTransform(pipeline)