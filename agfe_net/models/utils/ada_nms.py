"""Adaptive Non-Maximum Suppression (Ada-NMS), paper Sec. III-F, Eq. (10)-(11).

Instead of a hand-picked IoU threshold, Ada-NMS estimates

    P(best_t | num_b) = P(best_t) P(num_b | best_t) / P(num_b)

where ``num_b`` is the number of predicted boxes of a class in an image, and
``best_t`` is the IoU threshold that maximizes F1 on a calibration set.  The
threshold range is 0.3 - 0.7 as specified in the paper.

Usage:
    ada_nms = AdaNMS()
    ada_nms.fit(records)          # records from the validation set
    boxes, scores, labels = ada_nms(boxes, scores, labels)

If no calibration data has been fitted, a density-based heuristic is used as a
fallback so that inference works out of the box.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .nms import nms


def _iou_numpy(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
    if boxes.size == 0 or gt.size == 0:
        return np.zeros((len(boxes), len(gt)), dtype=np.float32)
    lt = np.maximum(boxes[:, None, :2], gt[None, :, :2])
    rb = np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0, None
    )
    area_g = np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(
        gt[:, 3] - gt[:, 1], 0, None
    )
    return inter / (area_b[:, None] + area_g[None, :] - inter + 1e-6)


class AdaNMS:
    def __init__(
        self,
        iou_range: Sequence[float] = (0.3, 0.7),
        step: float = 0.05,
        num_bins: int = 8,
        score_thr: float = 0.05,
        max_per_img: int = 100,
        smooth: float = 1.0,
    ):
        self.thresholds = np.arange(iou_range[0], iou_range[1] + 1e-6, step)
        self.num_bins = num_bins
        self.score_thr = score_thr
        self.max_per_img = max_per_img
        self.smooth = smooth
        self.table: Dict[int, Dict] = {}
        self._counts: Dict[int, np.ndarray] = {}

    @property
    def fitted(self) -> bool:
        return len(self.table) > 0

    def _bin_index(self, count: int, edges: np.ndarray) -> int:
        return int(np.clip(np.searchsorted(edges, count, side="right") - 1, 0, len(edges) - 1))

    def fit(self, records: List[Dict], match_iou: float = 0.5) -> "AdaNMS":
        """Calibrate the threshold table on validation records.

        Each record is a dict with numpy arrays:
            boxes (N,4), scores (N,), labels (N,),
            gt_boxes (K,4), gt_labels (K,)
        Predicted boxes are pre-NMS detections in network output coordinates.
        """
        by_class: Dict[int, List[tuple[int, int]]] = {}
        all_classes = set()
        for rec in records:
            all_classes.update(np.unique(rec["gt_labels"]).tolist())
            all_classes.update(np.unique(rec["labels"]).tolist())

        for cls in all_classes:
            if cls == 0:
                continue
            samples: List[tuple[int, int]] = []
            for rec in records:
                sel = (rec["labels"] == cls) & (rec["scores"] >= self.score_thr)
                boxes = rec["boxes"][sel]
                scores = rec["scores"][sel]
                gsel = rec["gt_labels"] == cls
                gt = rec["gt_boxes"][gsel]
                num_b = int(boxes.shape[0])
                if num_b == 0 or gt.shape[0] == 0:
                    continue

                best_t, best_f1 = 0, -1.0
                for t_idx, thr in enumerate(self.thresholds):
                    keep = nms(_to_tensor(boxes), _to_tensor(scores), float(thr))
                    dets = boxes[keep.cpu().numpy()]
                    ious = _iou_numpy(dets, gt)
                    tp = float((ious.max(axis=1) >= match_iou).sum()) if ious.size else 0.0
                    precision = tp / max(len(dets), 1)
                    recall = tp / max(len(gt), 1)
                    f1 = (
                        2 * precision * recall / (precision + recall + 1e-6)
                        if precision + recall > 0
                        else 0.0
                    )
                    if f1 > best_f1:
                        best_f1, best_t = f1, t_idx
                samples.append((num_b, best_t))

            if not samples:
                continue
            counts_arr = np.array(samples, dtype=np.int64)
            counts = np.zeros((self.num_bins, len(self.thresholds)), dtype=np.float64)
            counts_global = np.zeros(len(self.thresholds), dtype=np.float64)
            counts_global[counts_arr[:, 1]] += 1

            values = np.sort(counts_arr[:, 0])
            edges = np.unique(
                np.quantile(values, np.linspace(0, 1, self.num_bins + 1)[1:-1])
            ).astype(np.float64)
            if edges.size == 0:
                edges = np.array([float(values.max())])

            for num_b, t_idx in samples:
                counts[self._bin_index(num_b, edges), t_idx] += 1

            # Naive Bayes posterior P(best_t | num_b) with Laplace smoothing.
            prior = counts_global / max(counts_global.sum(), 1)
            likelihood = (counts + self.smooth) / (
                counts.sum(axis=1, keepdims=True) + self.smooth * len(self.thresholds)
            )
            posterior = likelihood * prior[None, :]
            self._counts[cls] = counts
            self.table[cls] = {
                "edges": edges,
                "best": posterior.argmax(axis=1).astype(np.int64),
            }
        return self

    def get_threshold(self, cls: int, num_b: int) -> float:
        if cls not in self.table:
            # Fallback: denser predictions -> higher threshold to remove
            # duplicates but keep neighbouring targets from being suppressed.
            return float(np.clip(0.3 + 0.4 * min(num_b / 30.0, 1.0), 0.3, 0.7))
        info = self.table[cls]
        idx = self._bin_index(num_b, info["edges"])
        return float(self.thresholds[info["best"][idx]])

    def __call__(self, boxes, scores, labels):
        import torch

        boxes = _to_tensor(boxes).float()
        scores = _to_tensor(scores).float()
        labels = _to_tensor(labels).long()
        if boxes.numel() == 0:
            empty = boxes.new_empty((0, 4))
            return empty, empty.new_empty((0,), dtype=torch.long), empty.new_empty((0,))

        valid = scores >= self.score_thr
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        out_boxes, out_scores, out_labels = [], [], []
        for cls in labels.unique():
            sel = labels == cls
            cls_boxes, cls_scores = boxes[sel], scores[sel]
            num_b = int(cls_boxes.shape[0])
            thr = self.get_threshold(int(cls.item()), num_b)
            keep = nms(cls_boxes, cls_scores, thr)
            out_boxes.append(cls_boxes[keep])
            out_scores.append(cls_scores[keep])
            out_labels.append(torch.full_like(keep, int(cls.item())))
        if not out_boxes:
            empty = boxes.new_empty((0, 4))
            return empty, empty.new_empty((0,), dtype=torch.long), empty.new_empty((0,))
        out_boxes = torch.cat(out_boxes)
        out_scores = torch.cat(out_scores)
        out_labels = torch.cat(out_labels)
        order = out_scores.argsort(descending=True)[: self.max_per_img]
        return out_boxes[order], out_scores[order], out_labels[order]

    def save(self, path: str) -> None:
        import torch

        torch.save(
            {
                "thresholds": self.thresholds,
                "num_bins": self.num_bins,
                "table": self.table,
                "score_thr": self.score_thr,
                "max_per_img": self.max_per_img,
            },
            path,
        )

    def load(self, path: str) -> "AdaNMS":
        import torch

        state = torch.load(path, map_location="cpu", weights_only=False)
        self.thresholds = state["thresholds"]
        self.num_bins = state["num_bins"]
        self.table = state["table"]
        self.score_thr = state.get("score_thr", self.score_thr)
        self.max_per_img = state.get("max_per_img", self.max_per_img)
        return self


def _to_tensor(x):
    import torch

    return torch.as_tensor(x)
