"""Training loop for AGFE-Net."""

from __future__ import annotations

import torch
from gpu_runtime import Precision, floats, require_device
import torch.nn as nn

from ..utils.misc import AverageMeter, save_checkpoint, setup_logger
from .evaluator import Evaluator


def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    name = cfg.pop("type", "SGD").lower()
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.get("lr", 0.01),
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 1e-4),
            nesterov=cfg.get("nesterov", True),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.get("lr", 1e-4),
            weight_decay=cfg.get("weight_decay", 1e-4),
        )
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-4))
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(optimizer, cfg):
    cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    name = cfg.pop("type", "MultiStepLR")
    if name == "MultiStepLR":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=cfg.get("milestones", [60, 90]), gamma=cfg.get("gamma", 0.1)
        )
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.get("t_max", 100), eta_min=cfg.get("eta_min", 1e-6)
        )
    raise ValueError(f"Unsupported scheduler: {name}")


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        cfg,
        train_loader,
        val_loader=None,
        class_names=(),
        work_dir: str = "./work_dirs/agfe_net",
        device: str | None = None,
    ):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = list(class_names)
        self.work_dir = work_dir
        self.device = require_device(device or "auto")
        self.model.to(self.device)

        train_cfg = cfg.train
        self.optimizer = build_optimizer(model, train_cfg.optimizer)
        self.scheduler = build_scheduler(self.optimizer, train_cfg.scheduler)
        self.max_grad_norm = train_cfg.get("grad_clip", 5.0)
        self.amp = bool(train_cfg.get("amp", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.logger = setup_logger(log_file=f"{work_dir}/train.log")
        self.best_map = -float("inf")

    def _batch_to_device(self, batch):
        imgs, gt_bboxes, gt_labels, metas = batch
        return imgs.to(self.device, non_blocking=True), gt_bboxes, gt_labels, metas

    def train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        losses = AverageMeter()
        cls_meter = AverageMeter()
        box_meter = AverageMeter()
        for step, batch in enumerate(self.train_loader):
            imgs, gt_bboxes, gt_labels, metas = self._batch_to_device(batch)
            with torch.autocast(
                device_type=self.device.type, enabled=self.amp
            ):
                loss_dict = self.model.forward_train(imgs, gt_bboxes, gt_labels, metas)
                loss = loss_dict["loss"]

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            b = imgs.shape[0]
            losses.update(float(loss.detach()), b)
            cls_meter.update(float(loss_dict["loss_cls"]), b)
            box_meter.update(float(loss_dict["loss_bbox"]), b)
            if step % 50 == 0:
                self.logger.info(
                    f"epoch {epoch} step {step}/{len(self.train_loader)} "
                    f"loss={losses.avg:.4f} cls={cls_meter.avg:.4f} box={box_meter.avg:.4f}"
                )
        self.scheduler.step()
        return {"loss": losses.avg, "loss_cls": cls_meter.avg, "loss_bbox": box_meter.avg}

    def validate(self, epoch: int) -> dict:
        if self.val_loader is None:
            return {}
        evaluator = Evaluator(
            self.model,
            self.val_loader,
            self.class_names,
            device=str(self.device),
            use_ada_nms=bool(self.cfg.get("test", {}).get("use_ada_nms", False)),
        )
        metrics = evaluator.evaluate()
        self.logger.info(
            f"epoch {epoch} validation: "
            + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        return metrics

    def run(self, epochs: int, resume: str | None = None):
        if resume:
            from ..utils.misc import load_checkpoint

            ckpt = load_checkpoint(self.model, self.optimizer, resume)
            self.start_epoch = ckpt.get("epoch", 0) + 1
            if "scheduler" in ckpt:self.scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt.get("scaler") and self.amp:self.scaler.load_state_dict(ckpt["scaler"])
            self.best_map = ckpt.get("best_map", self.best_map)
        else:
            self.start_epoch = 1

        for epoch in range(self.start_epoch, epochs + 1):
            from ..utils.misc import seed_everything
            seed_everything(self.cfg.train.seed + epoch)
            stats = self.train_one_epoch(epoch)
            metrics = self.validate(epoch)
            checkpoint = {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "metrics": metrics,
                "config": self.cfg.to_dict(),
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "best_map": max(self.best_map, metrics.get("map", -float("inf"))),
            }
            save_checkpoint(checkpoint, self.work_dir, "latest.pth")
            if metrics.get("map", 0.0) > self.best_map:
                self.best_map = metrics["map"]
                save_checkpoint(checkpoint, self.work_dir, "best.pth", best=True)
            self.logger.info(
                f"epoch {epoch} done: loss={stats['loss']:.4f} "
                f"lr={self.optimizer.param_groups[0]['lr']:.6f} best_mAP={self.best_map:.4f}"
            )
