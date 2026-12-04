# Sonar datasets

The paper evaluates AGFE-Net on two self-collected datasets. The datasets are not redistributed in this repository; place them under `data/` following the layout below.

## WH-Dataset (forward-looking sonar)

* Sensor: Tritech Gemini 1200i forward-looking sonar, collected in Weihai, China.
* Format: BMP, 1025×1328, raw echo intensity matrix.
* Classes (8): cube, sphere, cylinder, human body, tire, circle cage, square cage, metal bucket.
* Split: 4,120 training images, 1,210 test images. Most images contain at least two targets.
* Histogram equalization is used in the paper for visualization of the target region; the training pipeline can optionally enable `HistogramEqualize`.

## QD-Dataset (side-scan sonar)

* Sensor: Imagenex 852 digital imaging side-scan sonar, collected in Qingdao, China.
* Format: BMP, 1025×1328.
* Classes (3): airplane, ship, human body.
* Split: 2,180 training images, 526 test images.
* Preprocessing in the paper: Gaussian filtering for denoising and linear interpolation to enhance the target region.

## Augmentations (paper Sec. IV-A)

* image inversion
* panning (translation)
* random scaling
* colour-channel change

These are implemented in `agfe_net/datasets/transforms.py` and enabled in `configs/base.yaml`.

## Expected directory layout

COCO-style JSON (default):

```
data/WH-Dataset/
├── train/
│   ├── images/  *.bmp
│   └── annotations.json
└── test/
    ├── images/  *.bmp
    └── annotations.json
```

YOLO-style labels (set `data.label_format: yolo` in the config):

```
data/WH-Dataset/train/
├── *.bmp
└── labels/*.txt        # one line per object: "cls cx cy w h" in [0,1]
```

When using YOLO labels, set `data.img_dir` to the image folder and `data.ann_file` to the label folder, and list the classes in `data.class_names`. Class ids in labels are 0-based; they are internally shifted to 1-based because class 0 is background.

## Converting labels

```bash
python scripts/prepare_dataset.py \
  --img-dir data/WH-Dataset/train/images \
  --label-dir data/WH-Dataset/train/labels \
  --format yolo \
  --classes cube sphere cylinder human_body tire circle_cage square_cage metal_bucket \
  --out data/WH-Dataset/train/annotations.json
```

Pascal VOC XML is supported with `--format voc`.
