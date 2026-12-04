#!/usr/bin/env python3
"""Evaluate a trained AGFE-Net checkpoint.

Example:
    python tools/test.py --config configs/agfe_net_wh.yaml \
        --checkpoint work_dirs/agfe_net_wh/best.pth --benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from agfe_net.datasets import SonarDataset, build_transforms, collate_fn
from agfe_net.engine.evaluator import Evaluator
from agfe_net.models import build_model
from agfe_net.utils import Config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate AGFE-Net")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--use-ada-nms", action="store_true")
    parser.add_argument("--ada-nms-path", default=None)
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--benchmark", action="store_true", help="Also measure FPS")
    parser.add_argument("--save-results", default=None)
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
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=cfg.train.num_workers,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(),
    )

    model = build_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    if args.use_ada_nms and args.ada_nms_path:
        model.ada_nms.load(args.ada_nms_path)

    evaluator = Evaluator(model, loader, class_names, device, args.use_ada_nms)
    metrics = evaluator.evaluate(iou_thr=args.iou_thr)
    if args.benchmark:
        metrics["fps"] = evaluator.benchmark()
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    if args.save_results:
        Path(args.save_results).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_results).write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
