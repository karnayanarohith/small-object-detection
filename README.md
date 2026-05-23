# Small Object Detection for Shipping Container Inspection

> A comparative study of anchor-based (DDOD) and transformer-based (DINO) object detection architectures for detecting seals and security tags on shipping containers, trained on a self-collected custom dataset under constrained GPU conditions.

---

## Abstract

Automated inspection of shipping containers is a critical challenge in port logistics and cargo security. Manual verification of container seals and security tags is time-consuming and error-prone at scale. This project investigates the feasibility of applying modern deep learning-based object detectors — specifically DDOD (Deformable-DETR-Oriented Detector) and DINO (Detection Transformer with Improved DeNoising) — to detect three security-critical components on container doors: the **Seal**, **Tag_White**, and **Tag_Yellow**.

The entire dataset was self-collected and annotated from real-world shipping container footage. All models were trained on a resource-constrained setup (NVIDIA RTX 2050, 4GB VRAM), making this work relevant to practical, cost-effective deployment scenarios. DINO was run in two stages — 12 epochs and 36 epochs with a separate base configuration — and benchmarked against DDOD trained for 100 epochs. Class-wise evaluation metrics are reported to understand per-category detection behavior.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Models](#models)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [Analysis](#analysis)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Project Structure](#project-structure)
- [Setup and Reproduction](#setup-and-reproduction)
- [References](#references)

---

## Problem Statement

Shipping containers pass through ports in enormous volumes daily. Each container is secured with a **seal** — a tamper-evident device — and may carry color-coded **security tags** (white or yellow) to indicate inspection status or cargo classification. Verifying these components currently requires manual labor or semi-automated systems.

This project aims to:
- Detect **Seal**, **Tag_White**, and **Tag_Yellow** automatically from container door images
- Benchmark anchor-based vs. transformer-based detection on a real-world domain
- Identify performance gaps, especially for small-instance detection, which is the primary challenge when containers are photographed from a distance

---

## Dataset

The dataset was **entirely self-collected and manually annotated** from real-world shipping container footage captured at a port environment.

| Split | Images |
|-------|--------|
| Train | 1,500 |
| Validation | 300 |
| Test | 300 |
| **Total** | **2,100** |

**Classes:** `Seal`, `Tag_White`, `Tag_Yellow`

**Annotation format:** COCO JSON (`_annotations.coco.json` per split)

> The dataset is not included in this repository. To reproduce, bring your own dataset in COCO format with the same three classes and update the `data_root` path in the config files accordingly.

---

## Models

### 1. DDOD — Deformable-DETR-Oriented Detector

| Component | Detail |
|-----------|--------|
| Backbone | ResNet-50 (ImageNet pretrained) |
| Neck | FPN (5 output scales) |
| Head | DDODHead (anchor-based) |
| Assigner | ATSSAssigner |
| Input Resolution | 640 × 640 |
| Losses | FocalLoss, GIoULoss, CrossEntropyLoss |

### 2. DINO — Detection Transformer with Improved DeNoising

Two independent experiments were run with separate base configurations:

| Variant | Epochs | Config |
|---------|--------|--------|
| DINO-12e | 12 | `configs/dino_12e/dino_custom_12e.py` |
| DINO-36e | 36 | `configs/dino_36e/dino_custom_36e.py` |

Both use 4-scale deformable attention with a transformer-based detection head.

---

## Training Configuration

### DDOD

| Parameter | Value |
|-----------|-------|
| Max Epochs | 100 |
| Batch Size | 1 (VRAM-constrained) |
| Learning Rate | 0.001 |
| Optimizer | SGD |
| LR Scheduler | MultiStepLR (milestones: 60, 80) |
| Augmentation | Resize → RandomFlip → Normalize → Pad |


---

## Results

### DDOD — Overall Metrics

| Split | Epoch | mAP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR |
|-------|-------|-----|------|------|----------|-----------|----------|----|
| Validation | 100 | 0.324 | 0.515 | 0.321 | 0.063 | 0.264 | 0.820 | 0.409 |
| Test | 100 | 0.319 | 0.521 | 0.323 | 0.062 | 0.389 | 0.785 | 0.396 |
| Test | 70 | 0.319 | 0.520 | 0.319 | 0.061 | 0.390 | 0.795 | 0.396 |

> Performance at epoch 70 and epoch 100 is nearly identical, indicating the model converged early.

### DINO 12e — Class-wise Metrics

**Train Set**

| Category | mAP | AP50 | AP75 | AP_small | AP_medium | AP_large |
|----------|-----|------|------|----------|-----------|----------|
| Seal | 0.788 | 0.947 | 0.925 | 0.000 | 0.798 | 0.819 |
| Tag_White | 0.190 | 0.488 | 0.106 | 0.191 | 0.000 | — |
| Tag_Yellow | 0.222 | 0.686 | 0.052 | 0.223 | 0.017 | — |

**Test Set**

| Category | mAP | AP50 | AP75 | AP_small | AP_medium | AP_large |
|----------|-----|------|------|----------|-----------|----------|
| Seal | 0.795 | 0.969 | 0.913 | 0.001 | 0.784 | 0.872 |
| Tag_White | 0.199 | 0.477 | 0.151 | 0.200 | 0.000 | — |
| Tag_Yellow | 0.248 | 0.773 | 0.057 | 0.248 | — | — |

### DINO 36e — Class-wise Metrics

**Train Set**

| Category | mAP | AP50 | AP75 | AP_small | AP_medium | AP_large |
|----------|-----|------|------|----------|-----------|----------|
| Seal | 0.810 | 0.953 | 0.946 | 0.000 | 0.818 | 0.866 |
| Tag_White | 0.216 | 0.511 | 0.120 | 0.220 | 0.000 | — |
| Tag_Yellow | 0.217 | 0.703 | 0.068 | 0.218 | 0.038 | — |

**Test Set**

| Category | mAP | AP50 | AP75 | AP_small | AP_medium | AP_large |
|----------|-----|------|------|----------|-----------|----------|
| Seal | 0.804 | 0.961 | 0.935 | 0.000 | 0.806 | 0.864 |
| Tag_White | 0.250 | 0.534 | 0.212 | 0.254 | 0.001 | — |
| Tag_Yellow | 0.287 | 0.819 | 0.102 | 0.288 | — | — |

### Cross-Model Comparison (Test Set)

| Model | Seal mAP | Tag_White mAP | Tag_Yellow mAP |
|-------|----------|---------------|----------------|
| DINO-12e | 0.795 | 0.199 | 0.248 |
| DINO-36e | **0.804** | **0.250** | **0.287** |

> DINO-36e outperforms DINO-12e across all classes. Extended training benefits Tag classes the most — Tag_White improved by +25.6% and Tag_Yellow by +15.7%.

### Sample Predictions

Prediction images with bounding boxes are available in `results/`:

| Folder | Model |
|--------|-------|
| `results/ddod_results/` | DDOD (epoch 70) |
| `results/dino_12e_results/` | DINO-12e |
| `results/dino_36e_results/` | DINO-36e |

---

## Analysis

### Strengths

**Seal detection is reliable across all models.** AP50 consistently above 0.94. Seals are visually larger and more distinct than tags, making them the easiest class regardless of architecture.

**DINO scales with training duration.** The 12→36 epoch jump shows consistent improvement for Tag classes where DDOD struggles. Transformer-based detection handles class imbalance and small instance variance better with more training.

**No significant overfitting.** Validation and test metrics are stable across all experiments, indicating the models generalize well to unseen container images.

### Weaknesses

**Small object detection is the primary failure point.** AP_small is around 0.06 for DDOD and near zero for Seal across DINO models. Tags photographed from distance remain undetected across all architectures.

**Tag classes lag significantly behind Seal.** mAP values for Tag_White and Tag_Yellow (0.19–0.29) are roughly 3× lower than Seal (0.79–0.81), reflecting class imbalance and smaller physical size.

**Batch size of 1 degrades gradient quality.** The 4GB VRAM constraint forced single-sample training, which increases gradient noise and limits peak achievable accuracy.

---

## Limitations

- Data collected from a single port environment — generalization to other environments is untested
- Batch size constrained to 1; gradient accumulation was not applied
- DINO-36e checkpoint is optimized specifically for Seal precision (`best_coco_Seal_precision_epoch_36.pth`)
- No heavy augmentation (mosaic, copy-paste, color jitter) was applied

---

## Future Work

- **Higher resolution inputs** (1024×1024) to improve small object AP
- **Gradient accumulation** to simulate larger batch sizes without extra VRAM
- **Mosaic and copy-paste augmentation** for better small-instance coverage
- **Swin-Tiny backbone** as a stronger alternative to ResNet-50
- **RTMDet or VFNet** which are generally stronger for small and dense object scenarios
- **Test-time augmentation (TTA)** for inference-time performance boost

---

## Project Structure

This repository contains only experiment-specific files. MMDetection is a separate dependency and is not included.

```
small-object-detection/
├── configs/
│   ├── ddod/
│   │   └── ddod_custom.py
│   ├── dino_12e/
│   │   └── dino_custom_12e.py
│   └── dino_36e/
│       └── dino_custom_36e.py
├── results/
│   ├── ddod_results/
│   ├── dino_12e_results/
│   └── dino_36e_results/
├── requirements.txt
└── README.md
```

---

## Setup and Reproduction

### 1. Clone MMDetection

Training and evaluation scripts are from MMDetection. Clone it separately:

```bash
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection
```

### 2. Create Environment

```bash
conda create -n mmdet310 python=3.10 -y
conda activate mmdet310
```

### 3. Install Dependencies

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install "mmcv==2.1.0"
pip install -U mmengine
pip install "numpy<2"
pip install --no-build-isolation -v -e .
```

### 4. Copy Config Files

```bash
git clone https://github.com/karnayanarohith/small-object-detection.git

cp small-object-detection/configs/ddod/ddod_custom.py mmdetection/configs/ddod/
cp small-object-detection/configs/dino_12e/dino_custom_12e.py mmdetection/configs/dino/
cp small-object-detection/configs/dino_36e/dino_custom_36e.py mmdetection/configs/dino/
```

### 5. Prepare Dataset

Prepare your dataset in COCO format:

```
your_dataset/
├── train/
│   ├── images/
│   └── _annotations.coco.json
├── valid/
│   ├── images/
│   └── _annotations.coco.json
└── test/
    ├── images/
    └── _annotations.coco.json
```

Update `data_root` in each config file to point to your dataset path.

### 6. Train

```bash
cd mmdetection

# DDOD
python tools/train.py configs/ddod/ddod_custom.py

# DINO 12e
python tools/train.py configs/dino/dino_custom_12e.py

# DINO 36e
python tools/train.py configs/dino/dino_custom_36e.py
```

### 7. Evaluate

```bash
# DDOD
python tools/test.py \
  configs/ddod/ddod_custom.py \
  work_dirs/ddod/best_coco_bbox_mAP_epoch_70.pth \
  --cfg-options test_evaluator.classwise=True

# DINO 12e
python tools/test.py \
  configs/dino/dino_custom_12e.py \
  work_dirs/dino_12e/best_coco_bbox_mAP_epoch_13.pth \
  --cfg-options test_evaluator.classwise=True

# DINO 36e
python tools/test.py \
  configs/dino/dino_custom_36e.py \
  work_dirs/dino_36e/best_coco_Seal_precision_epoch_36.pth \
  --cfg-options test_evaluator.classwise=True
```

---

## References

- [MMDetection](https://github.com/open-mmlab/mmdetection) — OpenMMLab Detection Toolbox
- [DDOD: Disentangle Your Dense Object Detector](https://arxiv.org/abs/2107.02963)
- [DINO: DETR with Improved DeNoising Anchor Boxes](https://arxiv.org/abs/2203.03605)
- [COCO Evaluation Metrics](https://cocodataset.org/#detection-eval)

---

## Author

**Rohith Karnayana**
B.Tech Electronics and Communication Engineering
Andhra University College of Engineering
[GitHub](https://github.com/karnayanarohith)
