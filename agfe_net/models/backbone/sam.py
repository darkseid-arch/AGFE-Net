"""Self-Attention Mechanism block (SAM-Block), paper Sec. III-B, Eq. (3)-(5).

The block follows the non-local formulation:

    S_ij = f(x_i)^T g(x_j)              (Eq. 3, before softmax)
    B_ij = exp(S_ij) / sum_j exp(S_ij)  (softmax along the column direction)
    O_i  = sum_j B_ij h(x_j)            (Eq. 4)
    y_i  = gamma * O_i + x_i            (Eq. 5)

``gamma`` is initialized to zero so that the block starts as an identity
mapping and gradually learns how much global context to inject.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        if channels % reduction != 0:
            raise ValueError(
                f"SAMBlock requires channels ({channels}) divisible by "
                f"reduction ({reduction})."
            )
        self.channels = channels
        self.f = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.g = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        # h(x) keeps the original number of channels (paper Sec. III-B).
        self.h = nn.Conv2d(channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

        for m in (self.f, self.g, self.h):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        f = self.f(x).reshape(b, -1, n)  # (B, C/r, N)
        g = self.g(x).reshape(b, -1, n)  # (B, C/r, N)
        value = self.h(x).reshape(b, -1, n)  # (B, C, N)

        # S_ij = f(x_i)^T g(x_j), shape (B, N, N)
        sim = torch.bmm(f.transpose(1, 2), g)
        attn = torch.softmax(sim, dim=-1)

        # O_i = sum_j B_ij h(x_j)
        out = torch.bmm(attn, value.transpose(1, 2))  # (B, N, C)
        out = out.transpose(1, 2).reshape(b, c, h, w)

        return self.gamma * out + x
