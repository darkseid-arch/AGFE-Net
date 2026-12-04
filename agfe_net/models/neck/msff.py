"""Multi-Scale receptive field Feature extraction block (MSFF-Block).

Paper Sec. III-A, Eq. (1)-(2):

    x' = f[ F(W1 x (+) W2 x (+) W3 x + W4 x) ]

Three parallel dilated convolutions (dilation 2/3/4, effective receptive fields
5x5 / 7x7 / 9x9) extract multi-scale context.  Each branch first compresses the
channels to C/16 with a 1x1 convolution, keeping W and H unchanged.  A fourth
1x1 convolution on the input acts as a residual branch.  The stacked features
are fused by three consecutive convolutions and activated by LeakyReLU.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..utils.common import ConvBNAct, init_weights


class MSFFBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        dilations: Tuple[int, int, int] = (2, 3, 4),
    ):
        super().__init__()
        if channels % reduction != 0:
            raise ValueError(
                f"MSFFBlock requires channels ({channels}) divisible by "
                f"reduction ({reduction})."
            )
        reduced = channels // reduction

        # 1x1 channel compression + dilated 3x3 convolution per branch.
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNAct(channels, reduced, 1),
                    ConvBNAct(reduced, reduced, 3, dilation=d),
                )
                for d in dilations
            ]
        )
        # W4 x: residual branch (paper Eq. 1).
        self.residual = ConvBNAct(channels, reduced, 1)
        # F: three consecutive convolution operations.
        self.fusion = nn.Sequential(
            ConvBNAct(reduced * (len(dilations) + 1), channels, 1),
            ConvBNAct(channels, channels, 3),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=False),
        )
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [branch(x) for branch in self.branches]
        parts.append(self.residual(x))
        return self.fusion(torch.cat(parts, dim=1))
