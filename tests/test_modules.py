"""Shape and behaviour checks for the core AGFE-Net modules.

Run with:  python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from agfe_net.models.backbone.sam import SAMBlock
from agfe_net.models.head import AGFEHead
from agfe_net.models.neck import AFFBlock, BiFPN, GPPBlock, MSFFBlock
from agfe_net.models.utils import gen_anchor_grid, multiclass_nms


class TestBlocks(unittest.TestCase):
    def test_msff_shape(self):
        block = MSFFBlock(64, reduction=16)
        x = torch.randn(2, 64, 16, 16)
        self.assertEqual(tuple(block(x).shape), (2, 64, 16, 16))

    def test_sam_identity_init(self):
        block = SAMBlock(64, reduction=8).eval()
        x = torch.randn(1, 64, 8, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(block(x), x))

    def test_bifpn_shape(self):
        block = BiFPN(in_channels=(16, 32, 64, 128), out_channels=16)
        feats = [
            torch.randn(2, 16, 32, 32),
            torch.randn(2, 32, 16, 16),
            torch.randn(2, 64, 8, 8),
            torch.randn(2, 128, 4, 4),
        ]
        outs = block(feats)
        self.assertEqual([tuple(o.shape) for o in outs], [
            (2, 16, 32, 32), (2, 16, 16, 16), (2, 16, 8, 8), (2, 16, 4, 4)
        ])

    def test_gpp_shape(self):
        block = GPPBlock(16).eval()
        x = torch.randn(1, 16, 12, 12)
        with torch.no_grad():
            self.assertEqual(tuple(block(x).shape), (1, 16, 12, 12))

    def test_aff_shape(self):
        block = AFFBlock(16)
        feats = [torch.randn(1, 16, s, s) for s in (32, 16, 8, 4)]
        out = block(feats)
        self.assertEqual([tuple(o.shape) for o in out], [
            (1, 16, 16, 16), (1, 16, 8, 8), (1, 16, 4, 4)
        ])

    def test_head_output(self):
        head = AGFEHead(in_channels=16, num_classes=3).eval()
        feats = [torch.randn(1, 16, s, s) for s in (16, 8, 4)]
        with torch.no_grad():
            cls, reg = head(feats)
        self.assertEqual(tuple(cls[0].shape), (1, 16 * 16 * 9, 3))
        self.assertEqual(tuple(reg[0].shape), (1, 16 * 16 * 9, 4))

    def test_anchor_count(self):
        anchors = gen_anchor_grid(5, 6, 8)
        self.assertEqual(tuple(anchors.shape), (5 * 6 * 9, 4))

    def test_nms(self):
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        labels = torch.tensor([1, 1, 1])
        out_boxes, out_scores, out_labels = multiclass_nms(boxes, scores, labels, 0.5)
        self.assertEqual(len(out_boxes), 2)


if __name__ == "__main__":
    unittest.main()
