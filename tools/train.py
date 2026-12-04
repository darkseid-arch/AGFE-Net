#!/usr/bin/env python3
"""Train AGFE-Net on WH-Dataset or QD-Dataset.

Example:
    python tools/train.py --config configs/agfe_net_wh.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from agfe_net.datasets import SonarDataset, build_transforms, collate_fn
from agfe_net.engine.trainer import Trainer
from agfe_net.models import build_model
from agfe_net.utils import Config, seed_everything, setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train AGFE-Net")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--work-dir", default=None, help="Override output directory")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def make_loader(dataset, batch_size: int, num_workers: int, shuffle: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def main():
    args = parse_args()
    cfg = Config.from_file(args.config)
    if args.work_dir:
        cfg._data["train"]["work_dir"] = args.work_dir
    if args.epochs:
        cfg._data["train"]["epochs"] = args.epochs

    seed_everything(cfg.train.seed)
    logger = setup_logger(log_file=f"{cfg.train.work_dir}/train.log")
    logger.info(f"config: {args.config}")

    class_names = cfg.data.class_names
    train_dataset = SonarDataset(
        cfg.data.img_dir,
        cfg.data.ann_file,
        build_transforms(cfg.data.train_pipeline),
        class_names,
        cfg.data.label_format,
    )
    val_dataset = SonarDataset(
        cfg.data.val_img_dir,
        cfg.data.val_ann_file,
        build_transforms(cfg.data.val_pipeline),
        class_names,
        cfg.data.label_format,
    )
    logger.info(f"train={len(train_dataset)} val={len(val_dataset)} classes={class_names}")

    train_loader = make_loader(
        train_dataset, cfg.train.batch_size, cfg.train.num_workers, True
    )
    val_loader = make_loader(val_dataset, 1, cfg.train.num_workers, False)

    model = build_model(cfg)
    trainer = Trainer(
        model,
        cfg,
        train_loader,
        val_loader,
        class_names,
        work_dir=cfg.train.work_dir,
        device=args.device,
    )
    trainer.run(cfg.train.epochs, args.resume or cfg.train.get("resume"))


if __name__ == "__main__":
    main()
