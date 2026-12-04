"""Anchor generation, IoU computation and anchor-target assignment.

The detector follows a RetinaNet-like dense prediction design: three feature
levels, nine anchors per location (3 scales x 3 aspect ratios), positive IoU
threshold 0.5 and background IoU threshold 0.4.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch


def gen_anchor_grid(
    height: int,
    width: int,
    stride: int,
    octave_base_scale: float = 4.0,
    scales: Sequence[float] = (1.0, 2.0 ** (1 / 3), 2.0 ** (2 / 3)),
    ratios: Sequence[float] = (0.5, 1.0, 2.0),
) -> torch.Tensor:
    """Generate anchors for one feature level, shape ``(H*W*9, 4)`` in xyxy."""
    base = octave_base_scale * stride
    sizes = np.asarray(scales, dtype=np.float32) * base  # (n_scale,)
    ratio_arr = np.asarray(ratios, dtype=np.float32)  # (n_ratio,)
    # Width / height of each (scale, ratio) combination.
    ws = (sizes[:, None] * np.sqrt(ratio_arr)[None, :]).reshape(-1)
    hs = (sizes[:, None] / np.sqrt(ratio_arr)[None, :]).reshape(-1)
    n = len(ws)

    shifts_x = (np.arange(width, dtype=np.float32) + 0.5) * stride
    shifts_y = (np.arange(height, dtype=np.float32) + 0.5) * stride
    shift_y, shift_x = np.meshgrid(shifts_y, shifts_x, indexing="ij")
    shifts = np.stack([shift_x.ravel(), shift_y.ravel(), shift_x.ravel(), shift_y.ravel()], 1)

    anchor = np.concatenate(
        [
            shifts[:, None, :] + np.stack([-ws / 2, -hs / 2, ws / 2, hs / 2], 1)[None, :, :],
        ],
        axis=1,
    ).reshape(-1, 4)
    assert anchor.shape[0] == height * width * n
    return torch.as_tensor(anchor, dtype=torch.float32)


def gen_anchors_for_levels(
    feat_shapes: Sequence[Tuple[int, int]],
    strides: Sequence[int],
    **kwargs,
) -> List[torch.Tensor]:
    return [
        gen_anchor_grid(h, w, s, **kwargs)
        for (h, w), s in zip(feat_shapes, strides)
    ]


def bbox_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU, returns a tensor of shape ``(N, M)``."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (
        boxes1[:, 3] - boxes1[:, 1]
    ).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (
        boxes2[:, 3] - boxes2[:, 1]
    ).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-6)


def encode_bboxes(
    gt: torch.Tensor, anchors: torch.Tensor, stds: Tuple[float, float, float, float] = (0.1, 0.1, 0.2, 0.2)
) -> torch.Tensor:
    gw = (gt[:, 2] - gt[:, 0]).clamp(min=1e-6)
    gh = (gt[:, 3] - gt[:, 1]).clamp(min=1e-6)
    gx = (gt[:, 0] + gt[:, 2]) / 2
    gy = (gt[:, 1] + gt[:, 3]) / 2
    aw = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-6)
    ah = (anchors[:, 3] - anchors[:, 1]).clamp(min=1e-6)
    ax = (anchors[:, 0] + anchors[:, 2]) / 2
    ay = (anchors[:, 1] + anchors[:, 3]) / 2
    return torch.stack(
        [
            (gx - ax) / aw / stds[0],
            (gy - ay) / ah / stds[1],
            (gw / aw).log() / stds[2],
            (gh / ah).log() / stds[3],
        ],
        dim=1,
    )


def decode_bboxes(
    deltas: torch.Tensor,
    anchors: torch.Tensor,
    stds: Tuple[float, float, float, float] = (0.1, 0.1, 0.2, 0.2),
    max_log_scale: float = np.log(1000.0 / 16.0),
) -> torch.Tensor:
    """Decode regression deltas to xyxy boxes (supports (B, N, 4) tensors)."""
    wx = (anchors[..., 2] - anchors[..., 0]).clamp(min=1e-6)
    hy = (anchors[..., 3] - anchors[..., 1]).clamp(min=1e-6)
    cx = (anchors[..., 0] + anchors[..., 2]) / 2
    cy = (anchors[..., 1] + anchors[..., 3]) / 2

    dx = deltas[..., 0] * stds[0]
    dy = deltas[..., 1] * stds[1]
    dw = (deltas[..., 2] * stds[2]).clamp(max=max_log_scale)
    dh = (deltas[..., 3] * stds[3]).clamp(max=max_log_scale)

    pred_x = dx * wx + cx
    pred_y = dy * hy + cy
    pred_w = dw.exp() * wx
    pred_h = dh.exp() * hy
    return torch.stack(
        [pred_x - pred_w / 2, pred_y - pred_h / 2, pred_x + pred_w / 2, pred_y + pred_h / 2],
        dim=-1,
    )


def assign_targets(
    anchors_list: Sequence[torch.Tensor],
    gt_bboxes: Sequence[torch.Tensor],
    gt_labels: Sequence[torch.Tensor],
    pos_iou_thr: float = 0.5,
    neg_iou_thr: float = 0.4,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Assign a class label (-1 = ignore, 0 = background) to each anchor.

    Returns:
        labels: list of ``(N,)`` int64 tensors.
        bbox_targets: list of ``(N, 4)`` float tensors (encoded deltas).
    """
    anchors = torch.cat(anchors_list, dim=0)
    n = anchors.shape[0]
    all_labels: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    for bboxes, labels in zip(gt_bboxes, gt_labels):
        labels_out = torch.zeros(n, dtype=torch.long)
        targets_out = torch.zeros(n, 4, dtype=torch.float32)
        if bboxes.numel() == 0:
            all_labels.append(labels_out)
            all_targets.append(targets_out)
            continue

        ious = bbox_iou(anchors, bboxes)  # (N, K)
        max_iou, best_gt = ious.max(dim=1)

        # Every ground-truth box assigns all anchors above the positive IoU.
        for k in range(bboxes.shape[0]):
            matched = ious[:, k] >= pos_iou_thr
            if not matched.any():  # guarantee at least one positive per GT
                matched[best_gt == k] = True
            labels_out[matched] = labels[k]
            targets_out[matched] = encode_bboxes(
                bboxes[k].unsqueeze(0).expand(matched.sum(), -1), anchors[matched]
            )

        # Ambiguous anchors between the two thresholds are ignored.
        labels_out[(max_iou >= neg_iou_thr) & (max_iou < pos_iou_thr)] = -1
        all_labels.append(labels_out)
        all_targets.append(targets_out)

    return all_labels, all_targets
