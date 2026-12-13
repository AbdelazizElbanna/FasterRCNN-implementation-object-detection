"""
Low-level PASCAL VOC 2007 I/O utilities for reading split files and XML annotations.

Kept framework-agnostic (Python stdlib + NumPy only) so EDA notebooks,
PyTorch Datasets, and mAP evaluation scripts can share a single source of truth.
"""

from pathlib import Path 
from typing import TypedDict
import xml.etree.ElementTree as ET

import numpy as np 

from src.constants import CLASS_TO_IDX, VOC_SPLITS_DIR

class VOCAnnotation(TypedDict):
    """Structured output returned by `parse_voc_xml`."""

    boxes: np.ndarray       # Shape: (N, 4), dtype: float32, format: [xmin, ymin, xmax, ymax]
    labels: np.ndarray      # Shape: (N,),   dtype: int64,   range: [1, 20]
    difficult: np.ndarray   # Shape: (N,),   dtype: int64,   values: {0, 1}
    image_size: tuple[int, int]  # (width, height) in pixels

def load_split_ids(
    split_name:str,
    splits_dir:Path=VOC_SPLITS_DIR
) -> list[str]:
    """
    Load zero-padded image IDs from a VOC `ImageSets/Main/<split>.txt` file.

    Parameters
    ----------
    split_name : str
        One of `'train'`, `'val'`, `'trainval'`, or `'test'`.
    splits_dir : Path, optional
        Directory containing the VOC split `.txt` files.

    Returns
    -------
    list[str]
        List of bare image IDs without extensions (e.g., `['000005', '000007', ...]`).
    """

    split_path = Path(splits_dir) / f"{split_name}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"VOC split file not found: {split_path}")

    return [line.strip() for line in split_path.read_text(encoding='utf-8').splitlines() if line.strip()]

def parse_voc_xml(
    xml_path:Path | str, 
    keep_difficult:bool=True,
    zero_indexed:bool=True
) -> VOCAnnotation:
    """
    Parse a single PASCAL VOC `.xml` annotation file.

    Parameters
    ----------
    xml_path : Path | str
        Path to the `.xml` annotation file.
    keep_difficult : bool, default=True
        If `False`, objects flagged with `<difficult>1</difficult>` are excluded.
        Keep `True` for EDA and official VOC evaluation; configure per experiment
        during training.
    zero_indexed : bool, default=True
        PASCAL VOC XML coordinates are 1-indexed (minimum coordinate is `1`).
        When `True`, subtracts `1.0` from `(xmin, ymin, xmax, ymax)` to align
        with 0-indexed pixel grids (standard Faster R-CNN / VOC devkit convention).

    Returns
    -------
    VOCAnnotation
        Dictionary with keys `'boxes'`, `'labels'`, `'difficult'`, and `'image_size'`.
        Even when an image has zero retained objects (e.g., all objects were difficult
        and `keep_difficult=False`), array shapes remain strictly `(0, 4)` and `(0,)`.
    """

    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"Annotation XML not found: {xml_path}")

    root = ET.parse(xml_path).getroot()

    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> tag in {xml_path}")

    img_w = int(size_node.findtext("width"))
    img_h = int(size_node.findtext("height"))

    offset = 1.0 if zero_indexed else 0.0

    boxes: list[list[float]] = []
    labels: list[int] = []
    difficult_flags: list[int] = []

    for obj in root.findall("object"):
        is_difficult = int(obj.findtext("difficult", default="0"))
        if not keep_difficult and is_difficult == 1:
            continue

        class_name = obj.findtext("name")
        if class_name not in CLASS_TO_IDX:
            raise ValueError(f"Unknown VOC class '{class_name}' in {xml_path}")

        # Direct child lookup avoids nested <part><bndbox> sub-tags inside 'person'
        bbox_node = obj.find("bndbox")
        if bbox_node is None:
            continue

        xmin = float(bbox_node.findtext("xmin")) - offset
        ymin = float(bbox_node.findtext("ymin")) - offset
        xmax = float(bbox_node.findtext("xmax")) - offset
        ymax = float(bbox_node.findtext("ymax")) - offset

        # Defensive clamping to valid image bounds
        xmin = max(0.0, min(xmin, float(img_w)))
        ymin = max(0.0, min(ymin, float(img_h)))
        xmax = max(0.0, min(xmax, float(img_w)))
        ymax = max(0.0, min(ymax, float(img_h)))

        # Guard against degenerate/zero-area boxes that crash Faster R-CNN loss
        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(CLASS_TO_IDX[class_name])
        difficult_flags.append(is_difficult)

    # Guarantee consistent tensor-ready shapes even when N == 0
    if boxes:
        boxes_arr = np.asarray(boxes, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.int64)
        difficult_arr = np.asarray(difficult_flags, dtype=np.int64)
    else:
        boxes_arr = np.zeros((0, 4), dtype=np.float32)
        labels_arr = np.zeros((0,), dtype=np.int64)
        difficult_arr = np.zeros((0,), dtype=np.int64)

    return {
        "boxes": boxes_arr,
        "labels": labels_arr,
        "difficult": difficult_arr,
        "image_size": (img_w, img_h),
    }

        