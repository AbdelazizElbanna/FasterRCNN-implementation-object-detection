"""
Immutable project paths and PASCAL VOC 2007 taxonomy constants.

Notes
-----
- Paths are resolved relative to this file (`src/constants.py`), so imports work
  identically whether invoked from the repo root, `notebooks/`, or `app/`.
- Class ID `0` is strictly reserved for `__background__` to match
  `torchvision.models.detection.fasterrcnn_*` conventions.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Dataset Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"

VOC_ROOT: Path = DATA_DIR / "VOCdevkit" / "VOC2007"
VOC_IMAGES_DIR: Path = VOC_ROOT / "JPEGImages"
VOC_ANNOTATIONS_DIR: Path = VOC_ROOT / "Annotations"
VOC_SPLITS_DIR: Path = VOC_ROOT / "ImageSets" / "Main"

# ---------------------------------------------------------------------------
# PASCAL VOC 2007 Class Taxonomy (20 foreground classes + 1 background)
# ---------------------------------------------------------------------------
VOC_CLASSES: tuple[str, ...] = (
    "__background__",  # 0 (reserved by torchvision Faster R-CNN)
    "aeroplane",       # 1
    "bicycle",         # 2
    "bird",            # 3
    "boat",            # 4
    "bottle",          # 5
    "bus",             # 6
    "car",             # 7
    "cat",             # 8
    "chair",           # 9
    "cow",             # 10
    "diningtable",     # 11
    "dog",             # 12
    "horse",           # 13
    "motorbike",       # 14
    "person",          # 15
    "pottedplant",     # 16
    "sheep",           # 17
    "sofa",            # 18
    "train",           # 19
    "tvmonitor",       # 20
)

NUM_CLASSES: int = len(VOC_CLASSES)  # 21

# Fast bidirectional lookups
CLASS_TO_IDX: dict[str, int] = {
    cls_name: idx for idx, cls_name in enumerate(VOC_CLASSES)
}
IDX_TO_CLASS: dict[int, str] = {
    idx: cls_name for idx, cls_name in enumerate(VOC_CLASSES)
}

HF_REPO_ID = "AbdelzizElbanna/fasterrcnn-voc2007"