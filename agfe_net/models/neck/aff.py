"""Adaptive Feature Fusion block (AFF-Block / FAF-Block), paper Sec. III-E.

FAF-Block (Fig. 6, Eq. 7-9) is a channel-attention module that replaces the
fully connected layers of SE-Net with 1-D convolutions (no channel reduction):

    omega = sigmoid( f_{w1,w2}( GAP(x) ) )
          = sigmoid( w2 * ReLU(w1 * GAP(x)) )

The fine (location-rich) feature and the up-sampled coarse (semantic-rich)
feature are fused with the learned weights.  Stacking FAF blocks top-down
produces the three detection maps P5 / P6 / P7 (strides 8 / 16 / 32).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FAFBlock(nn.Module):
    """Feature Adaptive Fusion with 1-D convolution channel attention."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        # No dimension reduction: Conv1d(C, C, k) replaces the FC layers.
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.relu = nn.ReLU(inplace=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        coarse_up = F.interpolate(
            coarse, size=fine.shape[2:], mode="bilinear", align_corners=False
        )
        x = fine + coarse_up
        z = self.gap(x).squeeze(-1)  # (B, C, 1)
        z = self.conv2(self.relu(self.conv1(z)))
        omega = self.sigmoid(z).unsqueeze(-1)  # (B, C, 1, 1)
        return omega * fine + (1.0 - omega) * coarse_up


class AFFBlock(nn.Module):
    """Top-down adaptive fusion of four pyramid levels into P5/P6/P7."""

    def __init__(self, channels: int):
        super().__init__()
        self.faf = nn.ModuleList([FAFBlock(channels) for _ in range(2)])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """Args: four Bi-FPN features ordered shallow -> deep."""
        p7 = features[3]
        p6 = self.faf[1](features[2], p7)
        p5 = self.faf[0](features[1], p6)
        return [p5, p6, p7]
