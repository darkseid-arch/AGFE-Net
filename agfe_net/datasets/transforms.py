"""Sonar image preprocessing and augmentation (paper Sec. IV-A).

The paper applies Gaussian filtering for denoising, linear-interpolation
resizing, histogram equalization for visualization/enhancement, and
augmentations including inversion, panning, random scaling and color-channel
changes.  Implemented with Pillow + NumPy only, so no OpenCV is required.
"""

from __future__ import annotations

import random
from typing import Callable, List, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

_RESAMPLE = getattr(Image, "Resampling", Image)


def _to_3ch(img: Image.Image) -> Image.Image:
    return img.convert("RGB")


class Compose:
    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, img, bboxes, labels):
        for t in self.transforms:
            img, bboxes, labels = t(img, bboxes, labels)
        return img, bboxes, labels

    def __repr__(self):
        return "Compose(" + ", ".join(repr(t) for t in self.transforms) + ")"


class GaussianDenoise:
    """Gaussian filtering to suppress sonar speckle noise."""

    def __init__(self, radius: float = 1.0):
        self.radius = radius

    def __call__(self, img, bboxes, labels):
        return img.filter(ImageFilter.GaussianBlur(self.radius)), bboxes, labels


class HistogramEqualize:
    """Histogram equalization, applied to the luminance channel."""

    def __call__(self, img, bboxes, labels):
        return ImageOps.equalize(_to_3ch(img)), bboxes, labels


class Resize:
    """Resize with bilinear (linear) interpolation and scale the boxes."""

    def __init__(self, size: Sequence[int] = (608, 608), keep_ratio: bool = False):
        self.size = tuple(int(v) for v in size)  # (h, w)
        self.keep_ratio = keep_ratio

    def __call__(self, img, bboxes, labels):
        src_w, src_h = img.size
        dst_h, dst_w = self.size
        if self.keep_ratio:
            scale = min(dst_w / src_w, dst_h / src_h)
            new_w, new_h = int(src_w * scale), int(src_h * scale)
            img = img.resize((new_w, new_h), resample=_RESAMPLE.BILINEAR)
            canvas = Image.new("RGB", (dst_w, dst_h), (0, 0, 0))
            canvas.paste(img, ((dst_w - new_w) // 2, (dst_h - new_h) // 2))
            sx = sy = scale
            img = canvas
        else:
            sx, sy = dst_w / src_w, dst_h / src_h
            img = img.resize((dst_w, dst_h), resample=_RESAMPLE.BILINEAR)

        if len(bboxes) > 0:
            scaled = bboxes.copy().astype(np.float32)
            scaled[:, 0::2] *= sx
            scaled[:, 1::2] *= sy
            bboxes = scaled
        return img, bboxes, labels


class RandomInvert:
    """Image inversion augmentation (paper Sec. IV-A)."""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, img, bboxes, labels):
        if random.random() < self.prob:
            img = ImageOps.invert(_to_3ch(img))
        return img, bboxes, labels


class RandomTranslate:
    """Panning augmentation; boxes are clipped to the image border."""

    def __init__(self, max_ratio: float = 0.1, prob: float = 0.5):
        self.max_ratio = max_ratio
        self.prob = prob

    def __call__(self, img, bboxes, labels):
        if random.random() >= self.prob:
            return img, bboxes, labels
        w, h = img.size
        dx = random.uniform(-self.max_ratio, self.max_ratio) * w
        dy = random.uniform(-self.max_ratio, self.max_ratio) * h
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(_to_3ch(img), (int(dx), int(dy)))
        if len(bboxes) > 0:
            shifted = bboxes.copy().astype(np.float32)
            shifted[:, 0::2] += dx
            shifted[:, 1::2] += dy
            shifted[:, 0::2] = shifted[:, 0::2].clip(0, w)
            shifted[:, 1::2] = shifted[:, 1::2].clip(0, h)
            keep = (shifted[:, 2] > shifted[:, 0]) & (shifted[:, 3] > shifted[:, 1])
            bboxes, labels = shifted[keep], labels[keep]
        return canvas, bboxes, labels


class RandomScale:
    """Random scaling augmentation around the image centre."""

    def __init__(self, scale_range=(0.9, 1.1), prob: float = 0.5):
        self.scale_range = scale_range
        self.prob = prob

    def __call__(self, img, bboxes, labels):
        if random.random() >= self.prob:
            return img, bboxes, labels
        factor = random.uniform(*self.scale_range)
        w, h = img.size
        new_w, new_h = max(1, int(w * factor)), max(1, int(h * factor))
        scaled = _to_3ch(img).resize((new_w, new_h), resample=_RESAMPLE.BILINEAR)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(scaled, ((w - new_w) // 2, (h - new_h) // 2))
        if len(bboxes) > 0:
            boxes = bboxes.copy().astype(np.float32)
            boxes[:, 0::2] = (boxes[:, 0::2] - w / 2) * factor + w / 2
            boxes[:, 1::2] = (boxes[:, 1::2] - h / 2) * factor + h / 2
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
            bboxes = boxes
        return canvas, bboxes, labels


class ColorChannelChange:
    """Random brightness / contrast / colour perturbations."""

    def __init__(self, brightness=0.2, contrast=0.2, color=0.2, prob: float = 0.5):
        self.brightness, self.contrast, self.color, self.prob = brightness, contrast, color, prob

    def __call__(self, img, bboxes, labels):
        if random.random() >= self.prob:
            return img, bboxes, labels
        out = _to_3ch(img)
        for enhancer, rng in (
            (ImageEnhance.Brightness, self.brightness),
            (ImageEnhance.Contrast, self.contrast),
            (ImageEnhance.Color, self.color),
        ):
            out = enhancer(out).enhance(random.uniform(max(0.0, 1 - rng), 1 + rng))
        return out, bboxes, labels


class Normalize:
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def __call__(self, img, bboxes, labels):
        arr = np.asarray(_to_3ch(img), dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return arr, bboxes, labels


class ToTensor:
    def __call__(self, img, bboxes, labels):
        tensor = np.ascontiguousarray(img.transpose(2, 0, 1))
        import torch

        return (
            torch.from_numpy(tensor).float(),
            torch.from_numpy(np.asarray(bboxes, dtype=np.float32)).reshape(-1, 4),
            torch.from_numpy(np.asarray(labels, dtype=np.int64)).reshape(-1),
        )


def build_transforms(cfg) -> Compose:
    """Build a preprocessing pipeline from a config ``data.train_pipeline`` list."""
    registry = {
        "GaussianDenoise": GaussianDenoise,
        "HistogramEqualize": HistogramEqualize,
        "Resize": Resize,
        "RandomInvert": RandomInvert,
        "RandomTranslate": RandomTranslate,
        "RandomScale": RandomScale,
        "ColorChannelChange": ColorChannelChange,
        "Normalize": Normalize,
        "ToTensor": ToTensor,
    }
    transforms: List[Callable] = []
    for item in cfg:
        item = dict(item)
        name = item.pop("type")
        transforms.append(registry[name](**item))
    return Compose(transforms)
