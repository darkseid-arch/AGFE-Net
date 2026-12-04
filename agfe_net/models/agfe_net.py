"""Top-level AGFE-Net detector.

Pipeline (paper Fig. 1):
    ResNet+SAM backbone -> MSFF-Block -> Bi-FPN -> GPP-Block -> AFF-Block
    -> dense detection head -> (Ada-)NMS
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .backbone.resnet import ResNetWithSAM
from .head.agfe_head import AGFEHead
from .losses.smooth_focal import SmoothFocalLoss, SmoothL1Loss
from .neck.aff import AFFBlock
from .neck.bifpn import BiFPN
from .neck.gpp import GPPBlock
from .neck.msff import MSFFBlock
from .utils.anchors import assign_targets, decode_bboxes, gen_anchors_for_levels
from .utils.ada_nms import AdaNMS
from .utils.nms import multiclass_nms


class AGFENet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model_cfg = cfg.model
        backbone_cfg = model_cfg.backbone
        neck_cfg = model_cfg.neck
        head_cfg = model_cfg.head
        test_cfg = cfg.get("test", {})

        self.backbone = ResNetWithSAM(
            layers=tuple(backbone_cfg.get("layers", (3, 4, 6, 3))),
            sam_stages=tuple(backbone_cfg.get("sam_stages", (3, 4))),
            sam_reduction=backbone_cfg.get("sam_reduction", 8),
            norm_eval=backbone_cfg.get("norm_eval", False),
            pretrained=backbone_cfg.get("pretrained", False),
            pretrained_path=backbone_cfg.get("pretrained_path", None),
        )
        out_ch = neck_cfg.get("out_channels", 256)

        # MSFF is applied to the deepest backbone feature (C7).
        self.msff = MSFFBlock(
            self.backbone.out_channels[-1],
            reduction=neck_cfg.get("msff_reduction", 16),
            dilations=tuple(neck_cfg.get("msff_dilations", (2, 3, 4))),
        )
        self.bifpn = BiFPN(
            in_channels=self.backbone.out_channels,
            out_channels=out_ch,
            background_dilations=tuple(
                neck_cfg.get("background_dilations", (2, 2, 2))
            ),
        )
        self.gpp = nn.ModuleList([GPPBlock(out_ch) for _ in range(4)])
        self.aff = AFFBlock(out_ch)

        self.head = AGFEHead(
            in_channels=out_ch,
            feat_channels=head_cfg.get("feat_channels", 256),
            num_classes=head_cfg.num_classes,
            num_anchors=head_cfg.get("num_anchors", 9),
            stacked_convs=head_cfg.get("stacked_convs", 4),
            prior_prob=head_cfg.get("prior_prob", 0.01),
        )

        self.strides = tuple(head_cfg.get("strides", (8, 16, 32)))
        self.anchor_kwargs = dict(
            octave_base_scale=head_cfg.get("octave_base_scale", 4.0),
            scales=tuple(head_cfg.get("anchor_scales", (1.0, 2.0 ** (1 / 3), 2.0 ** (2 / 3)))),
            ratios=tuple(head_cfg.get("anchor_ratios", (0.5, 1.0, 2.0))),
        )
        self.pos_iou_thr = head_cfg.get("pos_iou_thr", 0.5)
        self.neg_iou_thr = head_cfg.get("neg_iou_thr", 0.4)
        self.num_classes = head_cfg.num_classes

        loss_cfg = cfg.get("loss", {})
        self.loss_cls = SmoothFocalLoss(
            self.num_classes,
            alpha=loss_cfg.get("alpha", 0.25),
            gamma=loss_cfg.get("gamma", 2.0),
            epsilon=loss_cfg.get("epsilon", 0.1),
            neg_pos_ratio=loss_cfg.get("neg_pos_ratio", 0),
        )
        self.loss_bbox = SmoothL1Loss(beta=loss_cfg.get("bbox_beta", 1.0 / 9.0))

        self.test_cfg = test_cfg
        self.ada_nms = AdaNMS(
            iou_range=tuple(test_cfg.get("ada_iou_range", (0.3, 0.7))),
            step=test_cfg.get("ada_iou_step", 0.05),
            score_thr=test_cfg.get("score_thr", 0.05),
            max_per_img=test_cfg.get("max_per_img", 100),
        )

    def forward(self, imgs: torch.Tensor) -> List[torch.Tensor]:
        return self.extract_feat(imgs)

    def extract_feat(self, imgs: torch.Tensor) -> List[torch.Tensor]:
        feats = self.backbone(imgs)
        feats["C7"] = self.msff(feats["C7"])
        pyramid = [feats[f"C{i}"] for i in (4, 5, 6, 7)]
        pyramid = self.bifpn(pyramid)
        pyramid = [gpp(feat) for gpp, feat in zip(self.gpp, pyramid)]
        return self.aff(pyramid)  # P5, P6, P7

    def _anchors(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        return gen_anchors_for_levels(
            [(f.shape[2], f.shape[3]) for f in feats], self.strides, **self.anchor_kwargs
        )

    def forward_train(
        self,
        imgs: torch.Tensor,
        gt_bboxes: List[torch.Tensor],
        gt_labels: List[torch.Tensor],
        img_metas: List[dict] | None = None,
    ) -> Dict[str, torch.Tensor]:
        feats = self.extract_feat(imgs)
        anchor_list = self._anchors(feats)
        cls_scores, bbox_preds = self.head(feats)

        batch = imgs.shape[0]
        cls_flat = torch.cat([s.reshape(batch, -1, self.num_classes) for s in cls_scores], 1)
        bbox_flat = torch.cat([p.reshape(batch, -1, 4) for p in bbox_preds], 1)

        labels, targets = assign_targets(
            anchor_list, gt_bboxes, gt_labels, self.pos_iou_thr, self.neg_iou_thr
        )
        labels_flat = torch.cat(labels, 0).to(imgs.device)
        targets_flat = torch.cat(targets, 0).to(imgs.device)

        loss_cls = self.loss_cls(cls_flat.reshape(-1, self.num_classes), labels_flat)
        loss_bbox = self.loss_bbox(
            bbox_flat.reshape(-1, 4), targets_flat, labels_flat
        )
        return {
            "loss": loss_cls + loss_bbox,
            "loss_cls": loss_cls.detach(),
            "loss_bbox": loss_bbox.detach(),
        }

    @torch.no_grad()
    def simple_test(
        self,
        imgs: torch.Tensor,
        img_metas: List[dict],
        use_ada_nms: bool = False,
        pre_nms: bool = False,
    ) -> List[Dict[str, torch.Tensor]]:
        feats = self.extract_feat(imgs)
        anchor_list = self._anchors(feats)
        anchor_list = [a.to(imgs.device) for a in anchor_list]
        cls_scores, bbox_preds = self.head(feats)

        pre_nms_topk = self.test_cfg.get("pre_nms_topk", 1000)
        score_thr = self.test_cfg.get("score_thr", 0.05)
        max_per_img = self.test_cfg.get("max_per_img", 100)
        iou_thr = self.test_cfg.get("iou_thr", 0.5)

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(imgs.shape[0]):
            all_boxes, all_scores, all_labels = [], [], []
            for cls, reg, anchors in zip(cls_scores, bbox_preds, anchor_list):
                scores = cls[b].sigmoid()  # (N, C)
                obj, cls_id = scores.max(dim=1)
                topk = min(pre_nms_topk, obj.numel())
                selected = obj.topk(topk).indices
                boxes = decode_bboxes(reg[b][selected], anchors[selected])
                all_boxes.append(boxes)
                all_scores.append(obj[selected])
                all_labels.append(cls_id[selected] + 1)  # 0 is background

            boxes = torch.cat(all_boxes)
            scores = torch.cat(all_scores)
            labels = torch.cat(all_labels)

            if not pre_nms:
                if use_ada_nms:
                    boxes, scores, labels = self.ada_nms(boxes, scores, labels)
                else:
                    boxes, scores, labels = multiclass_nms(
                        boxes, scores, labels, iou_thr, max_per_img, score_thr
                    )

            # Map boxes back to the original image resolution.
            scale = img_metas[b].get("scale_factor", (1.0, 1.0))
            if boxes.numel() > 0:
                boxes = boxes * boxes.new_tensor(
                    [scale[0], scale[1], scale[0], scale[1]]
                )
                shape = img_metas[b].get("orig_shape", None)
                if shape is not None:
                    h, w = shape[:2]
                    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
                    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
            results.append({"boxes": boxes, "scores": scores, "labels": labels})
        return results
