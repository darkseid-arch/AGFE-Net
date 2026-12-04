#!/usr/bin/env python3
"""Convert sonar dataset labels to COCO-style JSON.

Supports YOLO ``.txt`` labels (``cls cx cy w h``, normalized) and Pascal VOC
``.xml`` annotations.  The generated file can be consumed directly by
``agfe_net.datasets.SonarDataset``.

Example:
    python scripts/prepare_dataset.py --img-dir data/WH-Dataset/train/images \
        --label-dir data/WH-Dataset/train/labels --format yolo \
        --classes cube sphere cylinder human_body tire circle_cage square_cage metal_bucket \
        --out data/WH-Dataset/train/annotations.json
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare COCO annotations for sonar datasets")
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--format", choices=("yolo", "voc"), default="yolo")
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    classes = args.classes
    img_dir, label_dir = Path(args.img_dir), Path(args.label_dir)
    images, annotations = [], []
    ann_id = 1

    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        with Image.open(img_path) as im:
            width, height = im.size
        image_id = len(images)
        images.append(
            {"id": image_id, "file_name": img_path.name, "width": width, "height": height}
        )

        if args.format == "yolo":
            label_path = label_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                w, h = bw * width, bh * height
                x, y = (cx - bw / 2) * width, (cy - bh / 2) * height
                annotations.append(
                    {
                        "id": ann_id, "image_id": image_id, "category_id": cls + 1,
                        "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                    }
                )
                ann_id += 1
        else:
            label_path = label_dir / f"{img_path.stem}.xml"
            if not label_path.exists():
                continue
            root = ET.parse(label_path).getroot()
            for obj in root.findall("object"):
                name = obj.findtext("name")
                if name not in classes:
                    continue
                box = obj.find("bbox")
                x1 = float(box.findtext("xmin"))
                y1 = float(box.findtext("ymin"))
                x2 = float(box.findtext("xmax"))
                y2 = float(box.findtext("ymax"))
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": classes.index(name) + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i + 1, "name": name, "supercategory": "sonar_target"}
            for i, name in enumerate(classes)
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(images)} images, {len(annotations)} boxes")


if __name__ == "__main__":
    main()
