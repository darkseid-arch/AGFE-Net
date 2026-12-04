#!/usr/bin/env python3
"""Calibrate Ada-NMS thresholds on a validation set (paper Sec. III-F).

Example:
    python tools/calibrate_ada_nms.py --config configs/agfe_net_wh.yaml \
        --checkpoint work_dirs/agfe_net_wh/best.pth --out ada_nms_wh.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from agfe_net.datasets import SonarDataset, build_transforms, collate_fn
from agfe_net.models import build_model
from agfe_net.utils import Config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate Ada-NMS")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="ada_nms.pth")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(42)
    cfg = Config.from_file(args.config)
    class_names = cfg.data.class_names

    dataset = SonarDataset(
        cfg.data.val_img_dir,
        cfg.data.val_ann_file,
        build_transforms(cfg.data.val_pipeline),
        class_names,
        cfg.data.label_format,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = build_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    records = []
    with torch.no_grad():
        for imgs, gt_bboxes, gt_labels, metas in loader:
            raw = model.simple_test(imgs.to(device), metas, pre_nms=True)[0]
            sx, sy = metas[0]["scale_factor"]
            gt = gt_bboxes[0].numpy().copy()
            if gt.shape[0]:
                gt[:, 0::2] /= sx
                gt[:, 1::2] /= sy
            records.append(
                {
                    "boxes": raw["boxes"].cpu().numpy(),
                    "scores": raw["scores"].cpu().numpy(),
                    "labels": raw["labels"].cpu().numpy(),
                    "gt_boxes": gt,
                    "gt_labels": gt_labels[0].numpy(),
                }
            )

    model.ada_nms.fit(records)
    model.ada_nms.save(args.out)
    print(f"saved Ada-NMS calibration to {args.out}")


if __name__ == "__main__":
    main()
