# AGFE-Net: Adaptive Global Feature Enhancement

Official PyTorch implementation of **AGFE-Net** for sonar image target detection.

> Zhen Wang, Shanwen Zhang, Wenzhun Huang, Jianxin Guo and Leya Zeng. **Sonar Image Target Detection Based on Adaptive Global Feature Enhancement Network**. IEEE Sensors Journal, 22(2), 1509-1530, 2022.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

AGFE-Net combines multi-scale feature fusion, self-attention, bidirectional feature aggregation and adaptive suppression for sonar target detection.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![AGFE-Net synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

```mermaid
flowchart TB
    A[Sonar image] --> B[ResNet-50 + SAM-Block<br/>C4 / C5 / C6 / C7]
    B --> C[MSFF-Block<br/>dilated 2,3,4]
    C --> D[Bi-FPN]
    D --> D1[Target path: top-down FPN]
    D --> D2[Background path: bottom-up dilated]
    D1 --> E[GPP-Block<br/>1x1, 2x2, 4x4, 6x6 pooling]
    D2 --> E
    E --> F[AFF / FAF-Block<br/>1-D conv channel attention]
    F --> G[P5 / P6 / P7<br/>76x76 / 38x38 / 19x19]
    G --> H[Dense detection head<br/>cls + bbox]
    H --> I[(Ada-)NMS]
    I --> J[Detection boxes + classes]
```

### Where each paper block lives

| Paper section        | Module                  | File                                     | Key idea                                                                       |
| -------------------- | ----------------------- | ---------------------------------------- | ------------------------------------------------------------------------------ |
| III-A, Eq. (1)–(2)   | `MSFFBlock`             | `agfe_net/models/neck/msff.py`           | 3 parallel dilated convs (RF 5×5/7×7/9×9), C/16 bottleneck residual, LeakyReLU |
| III-B, Eq. (3)–(5)   | `SAMBlock`              | `agfe_net/models/backbone/sam.py`        | non-local self-attention, `gamma` initialized to 0                             |
| III-C, Eq. (6)       | `BiFPN`                 | `agfe_net/models/neck/bifpn.py`          | top-down target path + bottom-up dilated background path                       |
| III-D                | `GPPBlock`              | `agfe_net/models/neck/gpp.py`            | adaptive pyramid pooling + bilinear upsampling + skip                          |
| III-E, Eq. (7)–(9)   | `AFFBlock` / `FAFBlock` | `agfe_net/models/neck/aff.py`            | 1-D conv channel attention, no channel reduction                               |
| III-F, Eq. (10)–(11) | `AdaNMS`                | `agfe_net/models/utils/ada_nms.py`       | Naive-Bayes IoU threshold selected from 0.3–0.7 by box density                 |
| III-G, Eq. (12)–(15) | `SmoothFocalLoss`       | `agfe_net/models/losses/smooth_focal.py` | label-smoothed focal loss                                                      |
| IV-A                 | transforms              | `agfe_net/datasets/transforms.py`        | Gaussian denoise, linear resize, inversion, panning, scaling, colour changes   |

Detailed formulas and design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Configuration notes

- The backbone expects 3-channel input; single-channel sonar images are converted to RGB by the dataset pipeline.
- SAM-Block is applied after C6/C7 by default. Its attention matrix is `N×N` in the spatial resolution, so enabling it on C5 (76×76) is possible but memory-hungry; adjust `sam_stages` in the config if needed.
- Ada-NMS needs calibration on the target dataset; without a calibration file it falls back to a density-based 0.3–0.7 heuristic.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

```bash
git clone https://github.com/darkseid-arch/AGFE-Net.git
cd AGFE-Net
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

This maintained release targets Python 3.10+ and PyTorch 2.4+. The historical paper environment was PyTorch 1.7.1 / CUDA 11.0 / MMDetection. See GPU.md for the current software profile and validation limits.

## Data Preparation

Both sonar datasets are expected as images + labels in one of two formats:

```
data/WH-Dataset/train/
├── images/  *.bmp
└── labels/  *.txt          # YOLO: cls cx cy w h (normalized)
```

Convert labels to COCO JSON consumed by the training script:

```bash
python scripts/prepare_dataset.py \
  --img-dir data/WH-Dataset/train/images \
  --label-dir data/WH-Dataset/train/labels \
  --format yolo \
  --classes cube sphere cylinder human_body tire circle_cage square_cage metal_bucket \
  --out data/WH-Dataset/train/annotations.json
```

`--format voc` (Pascal VOC XML) is also supported. See [`docs/DATASET.md`](docs/DATASET.md) for class lists, dataset statistics and the YOLO-label alternative that skips conversion.

## Training

```bash
python tools/train.py --config configs/agfe_net_wh.yaml
# QD-Dataset
python tools/train.py --config configs/agfe_net_qd.yaml
```

Key hyperparameters can be overridden in the YAML files: input size (608×608), batch size, optimizer (SGD, lr 0.01), milestones, anchor settings, and loss weights. Checkpoints are written to `work_dirs/agfe_net_wh/` (`latest.pth`, `best.pth`).

Resume training with `--resume work_dirs/agfe_net_wh/latest.pth`.

## Evaluation

```bash
python tools/test.py \
  --config configs/agfe_net_wh.yaml \
  --checkpoint work_dirs/agfe_net_wh/best.pth \
  --benchmark
```

Prints Precision, Recall, F1, AP, mAP, Average IoU and FPS. Use `--use-ada-nms` to enable Ada-NMS; calibrate it first on the validation set:

```bash
python tools/calibrate_ada_nms.py \
  --config configs/agfe_net_wh.yaml \
  --checkpoint work_dirs/agfe_net_wh/best.pth \
  --out work_dirs/agfe_net_wh/ada_nms.pth

python tools/test.py --config configs/agfe_net_wh.yaml \
  --checkpoint work_dirs/agfe_net_wh/best.pth \
  --use-ada-nms --ada-nms-path work_dirs/agfe_net_wh/ada_nms.pth
```

## Inference

```bash
python tools/demo.py \
  --config configs/agfe_net_wh.yaml \
  --checkpoint work_dirs/agfe_net_wh/best.pth \
  --image data/WH-Dataset/test/00001.bmp \
  --out demo_result.png
```

## Repository Structure

```
AGFE-Net/
├── agfe_net/
│   ├── models/
│   │   ├── backbone/       # ResNet-50 + SAM-Block
│   │   ├── neck/           # MSFF, Bi-FPN, GPP, AFF
│   │   ├── head/           # dense detection head
│   │   ├── losses/         # Smooth Focal Loss + Smooth L1
│   │   ├── utils/          # anchors, IoU, NMS, Ada-NMS
│   │   └── agfe_net.py     # top-level model
│   ├── datasets/           # COCO / YOLO loaders and sonar transforms
│   ├── engine/             # trainer and evaluator
│   └── utils/              # config, metrics, visualization, misc
├── configs/                # WH / QD experiment configs
├── tools/                  # train, test, demo, calibrate_ada_nms
├── scripts/                # label conversion
├── docs/                   # architecture and dataset notes
└── requirements.txt
```

## Validation

```bash
python -m unittest discover -s tests -v
```

Checks tensor shapes for every network block, anchor generation, NMS and the SAM identity initialization.

## Reported Results

| Method       |  Precision |     Recall |         F1 |   Avg. IoU |         AP |        mAP |       FPS |
| ------------ | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | --------: |
| Faster R-CNN |          – |          – |          – |          – |          – |     0.8153 |         – |
| SSD          |          – |          – |          – |          – |          – |     0.8456 |         – |
| YOLOv5       |          – |          – |          – |          – |          – |     0.8715 |         – |
| **AGFE-Net** | **0.9615** | **0.9532** | **0.9567** | **0.9574** | **0.9604** | **0.9683** | **67.28** |

These are paper-reported results, not measurements from this documentation update.

## Citation

```bibtex
@article{wang2022sonar,
  title  = {Sonar Image Target Detection Based on Adaptive Global Feature Enhancement Network},
  author = {Wang, Zhen and Zhang, Shanwen and Huang, Wenzhun and Guo, Jianxin and Zeng, Leya},
  journal = {IEEE Sensors Journal},
  volume = {22},
  number = {2},
  pages  = {1509--1530},
  year   = {2022},
  doi    = {10.1109/JSEN.2021.3131645}
}
```

## License

This project is released under the [MIT License](LICENSE).
