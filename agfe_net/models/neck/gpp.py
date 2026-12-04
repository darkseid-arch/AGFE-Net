"""Global Pyramid Pooling block (GPP-Block), paper Sec. III-D.

The Bi-FPN feature map is pooled into 1x1, 2x2, 4x4 and 6x6 sub-regions via
adaptive average pooling.  Each scale is processed by a 1x1, 3x3, 5x5 and 7x7
convolution respectively (also adjusting the channel count), then restored to
the input resolution with bilinear interpolation.  All scales are concatenated,
projected and added to the input through a skip connection.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.common import ConvBNAct, init_weights


class GPPBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        pool_sizes: Sequence[int] = (1, 2, 4, 6),
        kernel_sizes: Sequence[int] = (1, 3, 5, 7),
        reduction: int = 4,
    ):
        super().__init__()
        if len(pool_sizes) != len(kernel_sizes):
            raise ValueError("pool_sizes and kernel_sizes must have the same length")
        reduced = channels // reduction

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool),
                    # GroupNorm works even for the 1x1 pooled branch with
                    # batch_size=1, unlike BatchNorm.
                    ConvBNAct(channels, reduced, kernel, norm="gn", act="relu"),
                )
                for pool, kernel in zip(pool_sizes, kernel_sizes)
            ]
        )
        self.fusion = ConvBNAct(len(pool_sizes) * reduced, channels, 1, act=None)
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        pooled = [
            F.interpolate(branch(x), size=size, mode="bilinear", align_corners=False)
            for branch in self.branches
        ]
        return x + self.fusion(torch.cat(pooled, dim=1))
