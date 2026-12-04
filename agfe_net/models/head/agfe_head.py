"""RetinaNet-style dense prediction head used by AGFE-Net.

Each of the three fused levels P5/P6/P7 owns one classification branch and one
bounding-box regression branch, each with four 3x3 convolutions followed by a
final 3x3 convolution producing ``num_anchors * (num_classes | 4)`` channels.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn

from ..utils.common import ConvBNAct, init_weights


class AGFEHead(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_classes: int = 8,
        num_anchors: int = 9,
        stacked_convs: int = 4,
        prior_prob: float = 0.01,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        cls_tower = [
            ConvBNAct(in_channels if i == 0 else feat_channels, feat_channels, 3)
            for i in range(stacked_convs)
        ]
        bbox_tower = [
            ConvBNAct(in_channels if i == 0 else feat_channels, feat_channels, 3)
            for i in range(stacked_convs)
        ]
        self.cls_tower = nn.Sequential(*cls_tower)
        self.bbox_tower = nn.Sequential(*bbox_tower)
        self.cls_out = nn.Conv2d(
            feat_channels, num_anchors * num_classes, 3, padding=1
        )
        self.bbox_out = nn.Conv2d(feat_channels, num_anchors * 4, 3, padding=1)

        init_weights(self)
        # Small weights on the final layers keep the initial sigmoid near the
        # foreground prior, which is important for stable focal-loss training.
        nn.init.normal_(self.cls_out.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.bbox_out.weight, mean=0.0, std=0.01)
        # Focal-loss initialization: a small prior probability for foreground.
        nn.init.constant_(self.cls_out.bias, -math.log((1 - prior_prob) / prior_prob))
        nn.init.zeros_(self.bbox_out.bias)

    def forward(
        self, features: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cls_scores: List[torch.Tensor] = []
        bbox_preds: List[torch.Tensor] = []
        for feat in features:
            b, _, h, w = feat.shape
            cls = self.cls_out(self.cls_tower(feat))
            bbox = self.bbox_out(self.bbox_tower(feat))
            cls_scores.append(cls.permute(0, 2, 3, 1).reshape(b, -1, self.num_classes))
            bbox_preds.append(bbox.permute(0, 2, 3, 1).reshape(b, -1, 4))
        return cls_scores, bbox_preds
