"""Bidirectional Feature Pyramid Network (Bi-FPN), paper Sec. III-C.

Two symmetric paths are built from the four residual features R1..R4:

* Target path Q: the classic top-down FPN. Deep semantic features are
  up-sampled and merged with lateral (residual) features.
    Q_n = Conv3x3(R_n + Upsample(Q_{n+1}))
* Background path B: a bottom-up path with dilated convolutions that mines
  global positional / contextual information from shallow features.
    B_1 = R_1
    B_n = f(B_{n-1} + R_n),  n = 2, 3, 4                (Eq. 6)

The two paths are concatenated and projected back to ``out_channels``.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

from ..utils.common import ConvBNAct, init_weights


class BiFPN(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int] = (256, 512, 1024, 2048),
        out_channels: int = 256,
        background_dilations: Tuple[int, int, int] = (2, 2, 2),
    ):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("BiFPN expects exactly four input feature levels.")
        self.laterals = nn.ModuleList(
            [ConvBNAct(c, out_channels, 1) for c in in_channels]
        )
        # Top-down target path: Q3, Q2, Q1 (Q4 is the deepest lateral).
        self.target_convs = nn.ModuleList(
            [ConvBNAct(out_channels, out_channels, 3) for _ in range(3)]
        )
        # Bottom-up background path: f(B_{n-1} + R_n) for n = 2, 3, 4.
        self.background_convs = nn.ModuleList(
            [
                ConvBNAct(out_channels, out_channels, 3, dilation=d)
                for d in background_dilations
            ]
        )
        self.fusion = nn.ModuleList(
            [ConvBNAct(2 * out_channels, out_channels, 1) for _ in range(4)]
        )
        init_weights(self)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """Args: features ordered shallow -> deep (C4, C5, C6, C7)."""
        lateral = [layer(x) for layer, x in zip(self.laterals, features)]

        # Target region: deep -> shallow.
        target: List[torch.Tensor | None] = [None] * 4
        target[3] = lateral[3]
        for i in (2, 1, 0):
            up = torch.nn.functional.interpolate(
                target[i + 1], size=lateral[i].shape[2:], mode="nearest"
            )
            target[i] = self.target_convs[i](lateral[i] + up)

        # Background region: shallow -> deep (Eq. 6).
        background: List[torch.Tensor | None] = [None] * 4
        background[0] = lateral[0]
        for i in (1, 2, 3):
            previous = torch.nn.functional.interpolate(
                background[i - 1], size=lateral[i].shape[2:], mode="nearest"
            )
            background[i] = self.background_convs[i - 1](previous + lateral[i])

        return [
            self.fusion[i](torch.cat([target[i], background[i]], dim=1))
            for i in range(4)
        ]
