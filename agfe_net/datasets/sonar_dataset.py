"""Sonar detection datasets (COCO-style JSON or YOLO-format labels).

WH-Dataset (forward-looking sonar) and QD-Dataset (side-scan sonar) can both be
converted to either format with ``scripts/prepare_dataset.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _yolo_to_xyxy(line: str, width: int, height: int) -> Tuple[np.ndarray, int]:
    parts = line.strip().split()
    cls = int(float(parts[0]))
    cx, cy, bw, bh = (float(v) for v in parts[1:5])
    x1 = (cx - bw / 2) * width
    y1 = (cy - bh / 2) * height
    x2 = (cx + bw / 2) * width
    y2 = (cy + bh / 2) * height
    return np.array([x1, y1, x2, y2], dtype=np.float32), cls


class SonarDataset(Dataset):
    """Read images and annotations from a directory.

    Args:
        img_dir: directory containing images.
        ann_file: COCO JSON file path, or a directory of YOLO ``.txt`` labels.
        pipeline: callable applying preprocessing / augmentation.
        class_names: ordered class names; category ids are mapped to 1..C.
        label_format: ``'coco'`` or ``'yolo'``.
        test_mode: if True, ground-truth boxes are returned empty.
    """

    def __init__(
        self,
        img_dir: str,
        ann_file: str | None = None,
        pipeline: Callable | None = None,
        class_names: Sequence[str] = (),
        label_format: str = "coco",
        test_mode: bool = False,
        img_ext: str = ".bmp",
    ):
        self.img_dir = Path(img_dir)
        self.ann_file = Path(ann_file) if ann_file else None
        self.pipeline = pipeline
        self.class_names = list(class_names)
        self.label_format = label_format
        self.test_mode = test_mode
        self.img_ext = img_ext
        self.img_infos: List[Dict] = []
        self.cat_to_label: Dict[int, int] = {}

        if label_format == "coco":
            self._load_coco()
        elif label_format == "yolo":
            self._load_yolo()
        else:
            raise ValueError(f"Unsupported label_format: {label_format}")

    # ------------------------------------------------------------------
    def _load_coco(self) -> None:
        with self.ann_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        categories = data.get("categories", [])
        if self.class_names:
            name_to_label = {n: i + 1 for i, n in enumerate(self.class_names)}
        else:
            self.class_names = [c["name"] for c in categories]
            name_to_label = {c["name"]: i + 1 for i, c in enumerate(categories)}
        id_to_name = {c["id"]: c["name"] for c in categories}
        self.cat_to_label = {cid: name_to_label[name] for cid, name in id_to_name.items()}

        ann_by_img: Dict[int, List[Dict]] = {}
        for ann in data.get("annotations", []):
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        for info in data["images"]:
            boxes, labels = [], []
            for ann in ann_by_img.get(info["id"], []):
                x, y, w, h = ann["bbox"]
                boxes.append([x, y, x + w, y + h])
                labels.append(self.cat_to_label[ann["category_id"]])
            self.img_infos.append(
                {
                    "filename": info["file_name"],
                    "width": info["width"],
                    "height": info["height"],
                    "id": info["id"],
                    "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    "labels": np.asarray(labels, dtype=np.int64),
                }
            )

    def _load_yolo(self) -> None:
        label_dir = self.ann_file
        if not self.class_names:
            raise ValueError("class_names must be provided for YOLO-format labels")
        files = sorted(
            [p for p in self.img_dir.iterdir() if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif"}]
        )
        for img_path in files:
            with Image.open(img_path) as im:
                w, h = im.size
            label_path = label_dir / f"{img_path.stem}.txt"
            boxes, labels = [], []
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    box, cls = _yolo_to_xyxy(line, w, h)
                    boxes.append(box)
                    labels.append(cls + 1)  # 0 is background
            self.img_infos.append(
                {
                    "filename": img_path.name,
                    "width": w,
                    "height": h,
                    "id": len(self.img_infos),
                    "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    "labels": np.asarray(labels, dtype=np.int64),
                }
            )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.img_infos)

    def __getitem__(self, index: int):
        info = self.img_infos[index]
        path = self.img_dir / info["filename"]
        with Image.open(path) as im:
            img = im.convert("RGB")
        orig_h, orig_w = info["height"], info["width"]

        if self.test_mode:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        else:
            boxes = info["boxes"].copy()
            labels = info["labels"].copy()

        if self.pipeline is not None:
            img, boxes, labels = self.pipeline(img, boxes, labels)

        if isinstance(img, (np.ndarray, torch.Tensor)):
            height, width = img.shape[-2], img.shape[-1]
        else:
            width, height = img.size
        meta = {
            "filename": info["filename"],
            "image_id": info["id"],
            "orig_shape": (orig_h, orig_w),
            "scale_factor": (width / orig_w, height / orig_h),
        }
        return img, boxes, labels, meta


def collate_fn(batch):
    imgs, boxes, labels, metas = zip(*batch)
    return torch.stack(imgs, 0), list(boxes), list(labels), list(metas)
