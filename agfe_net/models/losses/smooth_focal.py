"""Smooth Focal Loss (paper Sec. III-G, Eq. 12-15) and regression loss.

Label smoothing turns a hard one-hot target into

    q'(k) = (1 - eps) * delta(k, y) + eps * u(k)

and the smoothed focal loss is

    S_FL = - sum_k alpha_t (1 - q'(k))^beta log(p(k)) q'(k)

where alpha_t = alpha for k == y and 1 - alpha otherwise.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothFocalLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.25,
        gamma: float = 2.0,
        epsilon: float = 0.1,
        neg_pos_ratio: int = 0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.neg_pos_ratio = neg_pos_ratio

    def forward(self, cls_score: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Args:
            cls_score: (N, C) raw classification logits (already concatenated).
            labels:    (N,) int64 labels; -1 = ignored, 0 = background.
        """
        # Labels are 1-based (0 = background, -1 = ignore); the head has
        # ``num_classes`` output channels for foreground classes 1..C.
        valid = labels >= 0
        if not valid.any():
            return cls_score.sum() * 0.0
        score = cls_score[valid].float()
        label = labels[valid]
        positive = label > 0
        n_positive = max(int(positive.sum()), 1)

        index = torch.where(positive, label - 1, torch.zeros_like(label))
        onehot = F.one_hot(index, self.num_classes).float()
        onehot = onehot * positive.float().unsqueeze(1)

        # Per-class sigmoid probabilities (RetinaNet style), consistent with
        # the sigmoid used at inference in ``AGFENet.simple_test``.
        log_p = F.logsigmoid(score)
        prob = torch.sigmoid(score).clamp(1e-6, 1 - 1e-6)

        # Foreground anchors use the paper's smoothed focal term (Eq. 12-15).
        q = (1.0 - self.epsilon) * onehot + self.epsilon / self.num_classes
        alpha_t = torch.where(onehot > 0, self.alpha, 1.0 - self.alpha)
        fg_loss = -(alpha_t * (1.0 - q).pow(self.gamma) * q * log_p).sum(dim=1)

        # Background anchors have no true class; use the standard focal
        # background term so that abundant negatives stay down-weighted.
        bg_loss = (
            -(1.0 - self.alpha) * prob.pow(self.gamma) * (1.0 - prob).log()
        ).sum(dim=1)
        loss = torch.where(positive, fg_loss, bg_loss)

        if self.neg_pos_ratio > 0:
            negative = ~positive
            budget = n_positive * self.neg_pos_ratio
            if budget > 0 and int(negative.sum()) > budget:
                neg_loss, _ = loss[negative].topk(budget)
                loss = torch.cat([loss[positive], neg_loss])

        return loss.sum() / n_positive


class SmoothL1Loss(nn.Module):
    """Huber loss with the standard delta = 1/9 used by RetinaNet."""

    def __init__(self, beta: float = 1.0 / 9.0):
        super().__init__()
        self.beta = beta

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        positive = labels > 0
        if positive.sum() == 0:
            return pred.sum() * 0.0
        loss = F.smooth_l1_loss(
            pred[positive], target[positive], beta=self.beta, reduction="sum"
        )
        return loss / max(int(positive.sum()), 1)
