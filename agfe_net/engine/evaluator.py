"""Dataset-level evaluation and speed benchmarking."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence

import torch

from ..utils.metrics import evaluate as compute_metrics


class Evaluator:
    def __init__(self, model, data_loader, class_names: Sequence[str], device="cuda", use_ada_nms=False):
        self.model = model
        self.data_loader = data_loader
        self.class_names = list(class_names)
        self.device = torch.device(device)
        self.use_ada_nms = use_ada_nms

    def evaluate(self, iou_thr: float = 0.5) -> Dict[str, float]:
        self.model.eval()
        results, gts = [], []
        with torch.no_grad():
            for imgs, gt_bboxes, gt_labels, metas in self.data_loader:
                outputs = self.model.simple_test(
                    imgs.to(self.device), metas, use_ada_nms=self.use_ada_nms
                )
                for b, meta in enumerate(metas):
                    sx, sy = meta["scale_factor"]
                    boxes = gt_bboxes[b].numpy().copy()
                    if boxes.shape[0]:
                        boxes[:, 0::2] /= sx
                        boxes[:, 1::2] /= sy
                    gts.append(
                        {
                            "boxes": boxes,
                            "labels": gt_labels[b].numpy(),
                        }
                    )
                    out = outputs[b]
                    results.append(
                        {
                            "boxes": out["boxes"].float().cpu().numpy(),
                            "scores": out["scores"].float().cpu().numpy(),
                            "labels": out["labels"].cpu().numpy(),
                        }
                    )
        return compute_metrics(results, gts, self.class_names, iou_thr=iou_thr)

    @torch.no_grad()
    def benchmark(self, num_images: int = 100, warmup: int = 10) -> float:
        """Return frames per second (paper Sec. IV-B, Eq. FPS)."""
        self.model.eval()
        elapsed, count = 0.0, 0
        for images, _, _, metas in self.data_loader:
            for i in range(images.shape[0]):
                img = images[i : i + 1].to(self.device)
                meta = [metas[i]]
                if count < warmup:
                    self.model.simple_test(img, meta, use_ada_nms=self.use_ada_nms)
                    count += 1
                    continue
                torch.cuda.synchronize() if self.device.type == "cuda" else None
                start = time.perf_counter()
                self.model.simple_test(img, meta, use_ada_nms=self.use_ada_nms)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
                count += 1
                if count - warmup >= num_images:
                    return float(num_images / max(elapsed, 1e-6))
        return float((count - warmup) / max(elapsed, 1e-6))
