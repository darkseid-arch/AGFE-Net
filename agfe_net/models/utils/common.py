"""Shared convolution / normalization building blocks for AGFE-Net.

Reference: Wang et al., "Sonar Image Target Detection Based on Adaptive Global
Feature Enhancement Network", IEEE Sensors Journal, 22(2), 2022.
"""

from __future__ import annotations

import torch.nn as nn


class ConvBNAct(nn.Sequential):
    """Conv2d -> Normalization -> Activation, with automatic ``same`` padding.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        kernel_size: Convolution kernel size (int or tuple).
        stride: Convolution stride.
        padding: Explicit padding; ``None`` keeps spatial size when stride == 1.
        dilation: Convolution dilation rate.
        groups: Group count for depthwise / grouped convolution.
        norm: ``'bn'``, ``'gn'`` or ``None``.
        act: ``'relu'``, ``'leaky_relu'`` or ``None``.
        bias: Whether the convolution uses a bias term.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        dilation: int = 1,
        groups: int = 1,
        norm: str | None = "bn",
        act: str | None = "leaky_relu",
        bias: bool = False,
    ):
        k = kernel_size if isinstance(kernel_size, int) else max(kernel_size)
        if padding is None:
            padding = (k - 1) // 2 * dilation
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                bias,
            )
        ]
        if norm == "bn":
            layers.append(nn.BatchNorm2d(out_channels))
        elif norm == "gn":
            groups = 32 if out_channels % 32 == 0 else 1
            layers.append(nn.GroupNorm(groups, out_channels))
        elif norm not in (None, "none"):
            raise ValueError(f"Unsupported normalization: {norm}")

        if act == "leaky_relu":
            # LeakyReLU keeps a non-zero gradient for x < 0 (paper Eq. 2).
            layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=False))
        elif act == "relu":
            layers.append(nn.ReLU(inplace=False))
        elif act not in (None, "none"):
            raise ValueError(f"Unsupported activation: {act}")

        super().__init__(*layers)


def init_weights(module: nn.Module, std: float = 0.01, bias: float = 0.0) -> None:
    """Kaiming initialization for conv/linear layers, constants for normalization."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, a=0.2, mode="fan_out", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
