"""
PyTorch Dataset implementation for PASCAL VOC 2007 Object Detection.

Produces `(image, target)` pairs that strictly conform to the
`torchvision.models.detection.FasterRCNN` input contract.
"""

"""
PyTorch Dataset implementation for PASCAL VOC 2007 Object Detection.

Produces `(image, target)` pairs that strictly conform to the
`torchvision.models.detection.FasterRCNN` input contract.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from src.constants import (
    VOC_ANNOTATIONS_DIR,
    VOC_IMAGES_DIR,
    VOC_SPLITS_DIR,
)
from src.voc_utils import load_split_ids, parse_voc_xml

# ---------------------------------------------------------------------------
# Type Aliases & Valid Splits
# ---------------------------------------------------------------------------
TargetDict = dict[str, torch.Tensor]
TransformFn = Callable[
    [torch.Tensor, TargetDict],
    tuple[torch.Tensor, TargetDict],
]

VALID_SPLITS: tuple[str, ...] = ("train", "val", "trainval", "test")


class VOCDetectionDataset(Dataset):
    """
    PASCAL VOC 2007 Dataset formatted for `torchvision` Faster R-CNN.

    Parameters
    ----------
    split : str, default="train"
        Official VOC split name: `'train'`, `'val'`, `'trainval'`, or `'test'`.
    images_dir : Path | str, default=VOC_IMAGES_DIR
        Directory containing VOC `.jpg` images (`JPEGImages/`).
    annotations_dir : Path | str, default=VOC_ANNOTATIONS_DIR
        Directory containing per-image `.xml` files (`Annotations/`).
    splits_dir : Path | str, default=VOC_SPLITS_DIR
        Directory containing split `.txt` files (`ImageSets/Main/`).
    keep_difficult : bool, default=True
        Whether to retain objects flagged with `<difficult>1</difficult>`.
    zero_indexed : bool, default=True
        Subtract `1.0` from VOC 1-indexed bounding-box coordinates to align
        with 0-indexed pixel grids.
    transforms : TransformFn | None, default=None
        Optional callable taking `(image, target)` and returning transformed
        `(image, target)`. Must transform image and bounding boxes jointly.
    """

    def __init__(
        self,
        split: str = "train",
        images_dir: Path | str = VOC_IMAGES_DIR,
        annotations_dir: Path | str = VOC_ANNOTATIONS_DIR,
        splits_dir: Path | str = VOC_SPLITS_DIR,
        keep_difficult: bool = True,
        zero_indexed: bool = True,
        transforms: TransformFn | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. Expected one of {VALID_SPLITS}."
            )

        self.split = split
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.splits_dir = Path(splits_dir)
        self.keep_difficult = keep_difficult
        self.zero_indexed = zero_indexed
        self.transforms = transforms

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.annotations_dir.exists():
            raise FileNotFoundError(
                f"Annotations directory not found: {self.annotations_dir}"
            )

        self.image_ids: list[str] = load_split_ids(
            split_name=self.split,
            splits_dir=self.splits_dir,
        )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, TargetDict]:
        """Load one RGB image tensor and its matching Faster R-CNN target dict."""
        img_id = self.image_ids[idx]
        img_path = self.images_dir / f"{img_id}.jpg"
        xml_path = self.annotations_dir / f"{img_id}.xml"

        # Load as RGB and convert to FloatTensor[3, H, W] in [0.0, 1.0]
        with Image.open(img_path) as pil_img:
            image = to_tensor(pil_img.convert("RGB"))

        ann = parse_voc_xml(
            xml_path=xml_path,
            keep_difficult=self.keep_difficult,
            zero_indexed=self.zero_indexed,
        )

        boxes = torch.from_numpy(ann["boxes"])          # FloatTensor[N, 4]
        labels = torch.from_numpy(ann["labels"])        # Int64Tensor[N]
        difficult = torch.from_numpy(ann["difficult"])  # Int64Tensor[N]

        # Derived fields expected by torchvision detection models & evaluators
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((boxes.shape[0],), dtype=torch.int64)

        # Keep all values as Tensors so `{k: v.to(device) ...}` never breaks
        target: TargetDict = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
            "difficult": difficult,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"split='{self.split}', "
            f"num_images={len(self)}, "
            f"keep_difficult={self.keep_difficult}, "
            f"zero_indexed={self.zero_indexed}, "
            f"transforms={self.transforms is not None})"
        )

def collate_fn(
    batch: Sequence[tuple[torch.Tensor, TargetDict]],
) -> tuple[tuple[torch.Tensor, ...], tuple[TargetDict, ...]]:
    """
    Custom `DataLoader` collate function for object detection batches.

    PyTorch's default collation attempts `torch.stack()`, which fails on VOC
    because images have varying `(H, W)` resolutions and varying object counts
    `N`. Returning tuples of images and target dicts matches the exact input
    signature expected by `torchvision`'s Faster R-CNN.
    """
    if not batch:
        return (), ()
    images, targets = zip(*batch)
    return images, targets
