#!/usr/bin/env python3
"""Run AGFE-Net on a single sonar image and save the visualized result.

Example:
    python tools/demo.py --config configs/agfe_net_wh.yaml \
        --checkpoint work_dirs/agfe_net_wh/best.pth --image test.bmp --out result.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from agfe_net.datasets import build_transforms
from agfe_net.models import build_model
from agfe_net.utils import Config, visualize_detections


def parse_args():
    parser = argparse.ArgumentParser(description="Single-image sonar target detection")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="demo_result.png")
    parser.add_argument("--device", default=None)
    parser.add_argument("--use-ada-nms", action="store_true")
    parser.add_argument("--ada-nms-path", default=None)
    parser.add_argument("--score-thr", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.from_file(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    model.to(device).eval()
    if args.use_ada_nms and args.ada_nms_path:
        model.ada_nms.load(args.ada_nms_path)

    pipeline = build_transforms(cfg.data.val_pipeline)
    with Image.open(args.image) as im:
        original = im.convert("RGB")
    orig_w, orig_h = original.size
    img, _, _ = pipeline(
        original, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    )
    meta = {
        "filename": Path(args.image).name,
        "image_id": 0,
        "orig_shape": (orig_h, orig_w),
        "scale_factor": (img.shape[2] / orig_w, img.shape[1] / orig_h),
    }
    with torch.no_grad():
        result = model.simple_test(
            img.unsqueeze(0).to(device), [meta], use_ada_nms=args.use_ada_nms
        )[0]

    canvas = visualize_detections(
        original,
        {
            "boxes": result["boxes"].cpu().numpy(),
            "scores": result["scores"].cpu().numpy(),
            "labels": result["labels"].cpu().numpy(),
        },
        cfg.data.class_names,
        score_thr=args.score_thr,
        out_path=args.out,
    )
    print(f"saved {args.out}; detected {len(result['boxes'])} targets")


if __name__ == "__main__":
    main()
