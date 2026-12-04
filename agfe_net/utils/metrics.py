"""Detection metrics: Precision, Recall, F1, AP, mAP, IoU and FPS.

Definitions follow paper Sec. IV-B, Eq. (16)-(19).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def bbox_iou_numpy(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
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


def _compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """11-point interpolated average precision (VOC style)."""
    if recall.size == 0:
        return 0.0
    # Enforce a monotonically decreasing precision envelope.
    m = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 11)
    ap = 0.0
    for r in points:
        idx = np.where(recall >= r)[0]
        ap += m[idx[-1]] if idx.size else 0.0
    return float(ap / 11.0)


def match_detections(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    det_labels: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_thr: float = 0.5,
):
    """Greedily match detections to ground truth, highest score first.

    Returns:
        tp, fp, scores, cls arrays (one entry per detection) and n_gt per class.
    """
    tps, fps, scores_out, cls_out = [], [], [], []
    classes = sorted(set(det_labels.tolist()) | set(gt_labels.tolist()))
    n_gt = {c: int((gt_labels == c).sum()) for c in classes}

    for cls in classes:
        dsel = det_labels == cls
        gsel = gt_labels == cls
        dboxes = det_boxes[dsel]
        dscores = det_scores[dsel]
        gboxes = gt_boxes[gsel]
        matched = np.zeros(len(gboxes), dtype=bool)
        order = np.argsort(-dscores)
        for i in order:
            if len(gboxes) == 0:
                matched_i = False
            else:
                ious = bbox_iou_numpy(dboxes[i : i + 1], gboxes)[0]
                candidates = np.where((ious >= iou_thr) & ~matched)[0]
                matched_i = len(candidates) > 0
                if matched_i:
                    matched[candidates[ious[candidates].argmax()]] = True
            tps.append(float(matched_i))
            fps.append(float(not matched_i))
            scores_out.append(float(dscores[i]))
            cls_out.append(cls)
    return (
        np.asarray(tps, dtype=np.float32),
        np.asarray(fps, dtype=np.float32),
        np.asarray(scores_out, dtype=np.float32),
        np.asarray(cls_out, dtype=np.int64),
        n_gt,
    )


def evaluate(
    results: Sequence[Dict],
    gts: Sequence[Dict],
    class_names: Sequence[str],
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    """Evaluate all images.

    ``results[i]`` and ``gts[i]`` are dicts with ``boxes`` (N,4), ``scores`` (N,)
    and ``labels`` (N,), with class ids starting at 1.
    """
    all_tp, all_fp, all_scores, all_cls = [], [], [], []
    total_gt = {c + 1: 0 for c in range(len(class_names))}
    for result, gt in zip(results, gts):
        gboxes = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
        glabels = np.asarray(gt["labels"], dtype=np.int64).reshape(-1)
        dboxes = np.asarray(result["boxes"], dtype=np.float32).reshape(-1, 4)
        dscores = np.asarray(result["scores"], dtype=np.float32).reshape(-1)
        dlabels = np.asarray(result["labels"], dtype=np.int64).reshape(-1)
        tp, fp, scores, cls, n_gt = match_detections(
            dboxes, dscores, dlabels, gboxes, glabels, iou_thr
        )
        all_tp.append(tp)
        all_fp.append(fp)
        all_scores.append(scores)
        all_cls.append(cls)
        for c, n in n_gt.items():
            total_gt[c] = total_gt.get(c, 0) + n

    tp = np.concatenate(all_tp) if all_tp else np.array([])
    fp = np.concatenate(all_fp) if all_fp else np.array([])
    scores = np.concatenate(all_scores) if all_scores else np.array([])
    cls = np.concatenate(all_cls) if all_cls else np.array([])

    if tp.size:
        order = np.argsort(-scores)
        tp, fp, cls = tp[order], fp[order], cls[order]
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recall = cum_tp / max(sum(total_gt.values()), 1)
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
        precision_all = float(tp.sum() / max(tp.sum() + fp.sum(), 1))
        recall_all = float(tp.sum() / max(sum(total_gt.values()), 1))
    else:
        cum_tp = cum_fp = recall = precision = np.array([])
        precision_all = recall_all = 0.0

    f1 = (
        2 * precision_all * recall_all / (precision_all + recall_all + 1e-6)
        if precision_all + recall_all > 0
        else 0.0
    )

    aps = []
    for c in range(1, len(class_names) + 1):
        if total_gt.get(c, 0) == 0:
            continue
        sel = cls == c
        if not sel.any():
            aps.append(0.0)
            continue
        # Rebuild this class's PR curve from its own score-sorted detections.
        tp_c = np.cumsum(tp[sel])
        fp_c = np.cumsum(fp[sel])
        r = tp_c / max(total_gt[c], 1)
        p = tp_c / np.maximum(tp_c + fp_c, 1)
        aps.append(_compute_ap(r, p))

    avg_iou = _average_iou(results, gts)
    return {
        "precision": precision_all,
        "recall": recall_all,
        "f1": f1,
        "ap": float(aps[0]) if len(aps) == 1 else float(np.mean(aps)) if aps else 0.0,
        "map": float(np.mean(aps)) if aps else 0.0,
        "avg_iou": avg_iou,
    }


def _average_iou(results: Sequence[Dict], gts: Sequence[Dict]) -> float:
    ious = []
    for result, gt in zip(results, gts):
        db = np.asarray(result["boxes"], dtype=np.float32).reshape(-1, 4)
        gb = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
        dl = np.asarray(result["labels"], dtype=np.int64).reshape(-1)
        gl = np.asarray(gt["labels"], dtype=np.int64).reshape(-1)
        if db.size == 0 or gb.size == 0:
            continue
        matrix = bbox_iou_numpy(db, gb)
        for c in np.unique(gl):
            dsel, gsel = dl == c, gl == c
            if dsel.any() and gsel.any():
                ious.extend(matrix[np.ix_(dsel, gsel)].max(axis=0).tolist())
    return float(np.mean(ious)) if ious else 0.0
