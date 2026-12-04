# AGFE-Net architecture and implementation notes

This document maps the notation in the paper (IEEE Sensors Journal, 22(2), 2022) to this codebase.

## 1. Overall data flow

For a 608×608 input image the tensors flow as follows:

| Stage | Output name | Spatial size | Channels |
| --- | --- | --- | --- |
| ResNet stem + layer1 | C4 | 152×152 | 256 |
| layer2 (+ optional SAM) | C5 | 76×76 | 512 |
| layer3 + SAM | C6 | 38×38 | 1024 |
| layer4 + SAM + MSFF | C7 | 19×19 | 2048 |
| Bi-FPN lateral + fusion | F4/F5/F6/F7 | 152/76/38/19 | 256 |
| GPP on each level | — | unchanged | 256 |
| AFF top-down fusion | P5/P6/P7 | 76/38/19 | 256 |
| Detection head | cls/reg | 76/38/19 | 9×C / 9×4 |

The paper names the backbone outputs C4–C7 and the final detection maps P5–P7 (76×76, 38×38, 19×19). The naming is preserved here.

## 2. MSFF-Block (Sec. III-A)

Input `x ∈ R^(W×H×C)` (the deepest feature C7) is sent through three branches:

* Branch `i ∈ {1,2,3}`: `1×1` conv to `C/16`, then a `3×3` dilated conv with rate `τ_i ∈ {2,3,4}`, giving effective receptive fields 5×5, 7×7 and 9×9. Each branch is normalized and activated by LeakyReLU (Eq. 2).
* Residual branch: `1×1` conv on `x` producing `C/16` channels (the `W4 x` term of Eq. 1).
* All four branches are stacked (total `C/4` channels) and passed through three consecutive convolutions to restore `C` channels.

Config: `model.neck.msff_reduction`, `model.neck.msff_dilations`.

## 3. SAM-Block (Sec. III-B)

Given `x ∈ R^(C×H×W)`:

1. `f = Conv1x1(x)` and `g = Conv1x1(x)` reduce channels to `C/8`; `h = Conv1x1(x)` keeps `C` channels.
2. Spatial dimensions of `f`, `g`, `h` are flattened to `N = H×W`.
3. `S_ij = f(x_i)^T g(x_j)` (Eq. 3), `B_ij = softmax_j(S_ij)`.
4. `O_i = Σ_j B_ij h(x_j)` (Eq. 4).
5. `y_i = γ O_i + x_i` (Eq. 5), with `γ` initialized to zero.

The attention matrix is `N×N`; this is why SAM is applied only to deep levels by default (`sam_stages: [3, 4]`).

## 4. Bi-FPN (Sec. III-C)

* **Target path (Q)**: original top-down FPN. `Q4 = lateral(R4)`, `Q_n = Conv3x3(R_n + Upsample(Q_{n+1}))` for `n = 3,2,1`.
* **Background path (B)**: bottom-up, using dilated convolution to enlarge the receptive field:

  `B_1 = R_1`, `B_n = f(B_{n-1} + R_n)` for `n = 2,3,4` (Eq. 6).

* The two branches are concatenated per level and projected to `out_channels` with a `1×1` convolution.

Config: `model.neck.background_dilations`.

## 5. GPP-Block (Sec. III-D)

Adaptive average pooling divides the input into `1×1`, `2×2`, `4×4`, `6×6` grids. Each pooled map is processed by a `1×1`, `3×3`, `5×5`, `7×7` convolution respectively (also reducing channels to `C/4`), upsampled bilinearly to the original size, concatenated, projected back to `C`, and added to the input through a skip connection. This gives the detector global receptive field and suppresses background interference.

## 6. AFF / FAF-Block (Sec. III-E)

FAF replaces the FC layers of channel attention with 1-D convolutions (no channel reduction):

```
omega = sigmoid( Conv1d_2( ReLU( Conv1d_1( GAP(x) ) ) ) )   # Eq. 7-9
```

A fine level (location-rich) is fused with the upsampled coarse level (semantic-rich) as `omega * fine + (1 - omega) * coarse`. Three stacked FAF blocks produce P5/P6/P7, each with its own prediction head.

## 7. Ada-NMS (Sec. III-F)

For each class, the calibration stage counts the number of pre-NMS boxes `num_b` per image and finds the IoU threshold `best_t ∈ [0.3, 0.7]` that maximizes F1. The posterior

```
P(best_t | num_b) = P(best_t) P(num_b | best_t) / P(num_b)
```

is estimated with Laplace smoothing over 8 density bins, and the argmax threshold is stored per class and bin. At inference the threshold is looked up by `num_b`; without calibration a monotone 0.3→0.7 heuristic is used.

## 8. Smooth Focal Loss (Sec. III-G)

For class probability `p(k)` and smoothed target `q'(k) = (1-ε)δ(k,y) + ε/K` (Eq. 12):

```
S_FL = -Σ_k α_t (1 - q'(k))^β log(p(k)) q'(k)      (Eq. 14)
α_t  = α if k == y else 1 - α                      (Eq. 15)
```

Box regression uses SmoothL1 with `β = 1/9` after RetinaNet-style delta encoding with std `(0.1, 0.1, 0.2, 0.2)`.

Implementation note: classification uses per-class sigmoid probabilities (as at inference), and background anchors use the standard focal background term `-α (p)^γ log(1-p)`. This keeps the smoothed foreground term of Eq. 14 while avoiding the instability that a softmax denominator otherwise causes with tens of thousands of background anchors. The final classification convolution is initialized with `std=0.01` and bias `-log((1-π)/π)`, `π=0.01`.

## 9. Differences from the original paper's framework

The paper built AGFE-Net on MMDetection. This implementation is standalone PyTorch, so:

* anchor assignment follows the standard RetinaNet rule (`IoU ≥ 0.5` positive, `< 0.4` background, ambiguous ignored);
* SAM uses the standard non-local formulation with softmax over `j` (column direction as stated in the paper);
* pre-NMS top-K (`1000`) is applied before NMS to keep inference fast.

These choices are configurable in `configs/base.yaml`.
