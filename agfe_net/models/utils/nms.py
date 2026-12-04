"""Standard single-class and multi-class non-maximum suppression."""

from __future__ import annotations

from typing import List, Tuple

import torch

from .anchors import bbox_iou


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Return indices of boxes to keep (single class)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: List[int] = []
    while order.numel() > 0:
        current = order[0].item()
        keep.append(current)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = bbox_iou(boxes[current].unsqueeze(0), boxes[rest])[0]
        order = rest[ious < iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def multiclass_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
    max_per_img: int = 100,
    score_thr: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Class-wise NMS. Inputs are flat ``(N, 4) / (N,)`` tensors."""
    if boxes.numel() == 0:
        empty = boxes.new_empty((0, 4))
        return empty, empty.new_empty((0,), dtype=torch.long), empty.new_empty((0,))

    mask = scores >= score_thr
    boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
    keep_boxes: List[torch.Tensor] = []
    keep_scores: List[torch.Tensor] = []
    keep_labels: List[torch.Tensor] = []
    for cls in labels.unique():
        cls_mask = labels == cls
        index = nms(boxes[cls_mask], scores[cls_mask], iou_threshold)
        keep_boxes.append(boxes[cls_mask][index])
        keep_scores.append(scores[cls_mask][index])
        keep_labels.append(torch.full_like(index, cls.item()))

    if not keep_boxes:
        empty = boxes.new_empty((0, 4))
        return empty, empty.new_empty((0,), dtype=torch.long), empty.new_empty((0,))

    out_boxes = torch.cat(keep_boxes)
    out_scores = torch.cat(keep_scores)
    out_labels = torch.cat(keep_labels)
    order = out_scores.argsort(descending=True)[:max_per_img]
    return out_boxes[order], out_scores[order], out_labels[order]
