"""
Faster R-CNN wrapper for PASCAL VOC 2007 (20 classes + background).
"""

import torch
import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.constants import NUM_CLASSES


class VOCFasterRCNN(nn.Module):
    """Thin nn.Module wrapper around torchvision Faster R-CNN with a 21-class VOC head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        backbone: str = "resnet50",
        pretrained: bool = True,
        min_size: int = 600,
        max_size: int = 1000,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone

        if backbone == "resnet50":
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
            self.model = fasterrcnn_resnet50_fpn(
                weights=weights,
                weights_backbone=None if not pretrained else "DEFAULT",
                min_size=min_size,
                max_size=max_size,
            )
        elif backbone == "mobilenet_v3":
            weights = (
                FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
                if pretrained
                else None
            )
            self.model = fasterrcnn_mobilenet_v3_large_fpn(
                weights=weights,
                weights_backbone=None if not pretrained else "DEFAULT",
                min_size=min_size,
                max_size=max_size,
            )
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Use 'resnet50' or 'mobilenet_v3'."
            )

        # Replace the COCO 91-class box predictor with a 21-class VOC head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ):
        """
        - Train mode (`model.train()`): requires `targets`, returns dict of 4 losses.
        - Eval mode (`model.eval()`): ignores `targets`, returns list of prediction dicts.
        """
        return self.model(images, targets)