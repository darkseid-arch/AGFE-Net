"""ResNet backbone with SAM-Block inserted after selected residual stages.

The fourFeature maps are named C4/C5/C6/C7 to match the paper (Sec. III-E),
corresponding to strides 4/8/16/32 respectively:

    C4 -> layer1 (256 channels, stride 4)
    C5 -> layer2 (512 channels, stride 8)
    C6 -> layer3 (1024 channels, stride 16)
    C7 -> layer4 (2048 channels, stride 32)

Layer names deliberately mirror torchvision's ResNet so that the official
pretrained weights can be loaded with ``load_state_dict(..., strict=False)``;
SAM parameters are the only extra keys.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn

from ..utils.common import init_weights
from .sam import SAMBlock


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        dilation: int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


class ResNetWithSAM(nn.Module):
    """ResNet-50/101 backbone with optional SAM after stages 3 and 4."""

    def __init__(
        self,
        layers: Iterable[int] = (3, 4, 6, 3),
        sam_stages: Tuple[int, ...] = (3, 4),
        sam_reduction: int = 8,
        frozen_stages: int = -1,
        norm_eval: bool = False,
        pretrained: bool = False,
        pretrained_path: str | None = None,
    ):
        super().__init__()
        layers = tuple(layers)
        if any(s not in (1, 2, 3, 4) for s in sam_stages):
            raise ValueError("sam_stages values must be in 1..4")
        self.inplanes = 64
        self.norm_eval = norm_eval
        self.sam_stages = tuple(sam_stages)

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        # SAM on deep stages keeps the attention matrix affordable
        # (38x38 and 19x19 for a 608x608 input).
        self.sam = nn.ModuleDict(
            {
                f"stage{s}": SAMBlock(256 * 2 ** (s - 1), sam_reduction)
                for s in self.sam_stages
            }
        )

        self._out_channels = (256, 512, 1024, 2048)
        init_weights(self)

        if frozen_stages >= 0:
            self._freeze(frozen_stages)
        if pretrained_path:
            self.load_pretrained(pretrained_path)
        elif pretrained:
            self.load_from_torchvision("resnet50")

    @property
    def out_channels(self) -> Tuple[int, ...]:
        return self._out_channels

    def _make_layer(
        self, planes: int, blocks: int, stride: int = 1, dilation: int = 1
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * Bottleneck.expansion,
                    1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )
        layers = [Bottleneck(self.inplanes, planes, stride, downsample, dilation)]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def _freeze(self, frozen_stages: int) -> None:
        def _set(m: nn.Module, mode: bool) -> None:
            for p in m.parameters():
                p.requires_grad_(mode)

        _set(self.conv1, False)
        _set(self.bn1, False)
        for idx, stage in enumerate((self.layer1, self.layer2, self.layer3, self.layer4), start=1):
            if idx <= frozen_stages:
                _set(stage, False)

    def load_pretrained(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace("backbone.", ""): v for k, v in state.items()}
        missing, unexpected = self.load_state_dict(state, strict=False)
        print(f"[backbone] loaded {path}; missing={len(missing)} unexpected={len(unexpected)}")

    def load_from_torchvision(self, arch: str = "resnet50") -> None:
        try:
            import torchvision.models as tv_models
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "torchvision is required for `--backbone.pretrained true`. "
                "Install it or pass a checkpoint via --backbone.pretrained-path."
            ) from exc
        model = getattr(tv_models, arch)(weights="DEFAULT")
        missing, unexpected = self.load_state_dict(model.state_dict(), strict=False)
        print(f"[backbone] loaded torchvision {arch}; missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        out: Dict[str, torch.Tensor] = {}
        stages = (self.layer1, self.layer2, self.layer3, self.layer4)
        for idx, stage in enumerate(stages, start=1):
            x = stage(x)
            if idx in self.sam_stages:
                x = self.sam[f"stage{idx}"](x)
            out[f"C{idx + 3}"] = x
        return out

    def train(self, mode: bool = True) -> "ResNetWithSAM":
        super().train(mode)
        if self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self
