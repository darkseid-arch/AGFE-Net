"""Draw detection boxes on sonar images."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PALETTE = [
    (255, 64, 64), (64, 180, 255), (80, 220, 120), (255, 190, 40),
    (190, 110, 255), (60, 220, 220), (255, 120, 200), (140, 160, 90),
]


def visualize_detections(
    image,
    result: Dict,
    class_names: Sequence[str],
    score_thr: float = 0.05,
    out_path: str | None = None,
    line_width: int = 2,
):
    """Return a PIL image with predicted boxes and labels drawn on it."""
    if isinstance(image, np.ndarray):
        canvas = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    elif isinstance(image, (str, Path)):
        canvas = Image.open(image).convert("RGB")
    else:
        canvas = image.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover
        font = None

    boxes = np.asarray(result.get("boxes", []), dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(result.get("scores", []), dtype=np.float32).reshape(-1)
    labels = np.asarray(result.get("labels", []), dtype=np.int64).reshape(-1)

    for box, score, label in zip(boxes, scores, labels):
        if score < score_thr:
            continue
        color = _PALETTE[(int(label) - 1) % len(_PALETTE)]
        x1, y1, x2, y2 = [float(v) for v in box]
        for i in range(line_width):
            draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color)
        name = class_names[int(label) - 1] if 0 < int(label) <= len(class_names) else str(label)
        caption = f"{name} {score:.2f}"
        text_y = max(0, y1 - 12)
        if font:
            draw.text((x1, text_y), caption, fill=color, font=font)
        else:  # pragma: no cover
            draw.text((x1, text_y), caption, fill=color)

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path)
    return canvas
