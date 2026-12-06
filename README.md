# Oral Lesion Classification — Self-Supervised Pretraining

Label-efficient classification of oral cavity photographs using DINO self-supervised pretraining on a Vision Transformer.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-ViT--S%2F16-0f766e)
![Method](https://img.shields.io/badge/Method-DINO-7c3aed)
![GPU](https://img.shields.io/badge/GPU-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research-lightgrey)

---

## Table of contents

- [Overview](#overview)
- [Key results](#key-results)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Data](#data)
- [Model](#model)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Team](#team)
- [References](#references)
- [License](#license)

---

## Overview

Labelling oral photographs requires clinical experts and is expensive. This project evaluates whether an image encoder
pretrained on **unlabelled** oral photographs needs fewer labelled photographs to classify lesions into four classes:

| Class | Description |
|---|---|
| `normal` | Healthy oral mucosa |
| `variation` | Normal anatomical variation |
| `OPMD` | Oral potentially malignant disorder |
| `cancer` | Oral cancer |

The pipeline has two stages:

| Stage | Description | Data | Learning type |
|---|---|---|---|
| **A. Pretraining** | Continue DINO self-supervised training of a ViT-S/16 encoder | Set 1: 6,934 unlabelled images | Self-supervised |
| **B. Evaluation** | Train a linear classifier on frozen features with 1%, 10%, 25% and 100% of labels | Set 2: SMART-OM | Supervised |

```mermaid
flowchart LR
    A[CODE · BMIOCD · PhotoMOCI]:::data --> B[Data preparation<br/>and leakage check]:::prep
    B --> C[Set 1<br/>6,934 images]:::data
    C -->|DINO| D[Encoder<br/>ViT-S/16]:::model
    E[SMART-OM]:::data --> F[Patient-level<br/>80/20 split]:::prep
    D -->|frozen features| G[Linear probe<br/>1 · 10 · 25 · 100%]:::eval
    F --> G
    G --> H[Metrics]:::eval

    classDef data fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef prep fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef eval fill:#dcfce7,stroke:#16a34a,color:#14532d
```

Four encoders are compared under identical conditions:

| Encoder | Pretraining data | Labels used in pretraining |
|---|---|---|
| ImageNet supervised ViT-S/16 | ImageNet | Yes |
| DINO ViT-S/16 | ImageNet | No |
| DINOv2 ViT-S/14 | Large web dataset | No |
| **Ours** | DINO ViT-S/16 + Set 1 (oral images) | No |

---

## Key results

| Metric | Our encoder | Baselines |
|---|---|---|
| Balanced accuracy (20 labelled images) | **0.57** | 0.26 – 0.30 |
| Balanced accuracy (all label fractions) | **Best at every fraction** | — |
| Error AUROC (confidence quality) | **0.90** | 0.78 – 0.81 |
| Errors caught by referring the 20% least confident images | **56%** | — |

> [!WARNING]
> All OPMD test images show the cheek, and the encoder clusters images by anatomical site more than by diagnosis.
> Part of the gain may come from this site shortcut. The test set contains only 4 cancer images.
> See [Limitations](#limitations).

---

## Getting started

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10 or later |
| pip | latest |
| GPU (pretraining only) | NVIDIA T4 or better (Kaggle free tier is sufficient) |

### Installation

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies: `torch`, `torchvision`, `timm`, `numpy`, `pandas`, `pillow`, `imagehash`, `scikit-learn`, `matplotlib`.

### Data setup

> [!NOTE]
> Datasets are not included in this repository because of their size and licences. Download them from the sources
> listed in [Data](#data) and place the archives in `data/raw/`.

---

## Usage

All commands are run from the repository root. Every script supports `--help`.

### 1. Data preparation

```bash
python src/data_prep/extract_datasets.py     # Unzip downloads into data/raw/
python src/data_prep/explore_smart_om.py     # Optional: inspect SMART-OM (read only)
python src/data_prep/prepare_photomoci.py    # Select raw PhotoMOCI images
python src/data_prep/prepare_bmiocd.py       # Select raw BMIOCD images
python src/data_prep/prepare_code.py         # Select raw CODE images (latest version)
python src/data_prep/deduplicate_pool.py     # Remove duplicates and SMART-OM look-alikes
python src/data_prep/make_pool_zip.py        # Package the pool for Kaggle
```

| Output | Description |
|---|---|
| `data/pool/` | Cleaned pretraining images (max 512 px, JPEG) |
| `data/metadata/photomoci_images.csv` | PhotoMOCI images kept |
| `data/metadata/bmiocd_images.csv` | BMIOCD images kept |
| `data/metadata/code_oral_mucosa_images.csv` | CODE images kept |
| `data/metadata/pool.csv` | Final pretraining pool (6,934 images) |
| `data/metadata/removed.csv` | Removed images with reason |
| `data/set1_pool.zip` | Packaged pool for Kaggle |

### 2. Pretraining

Pretraining runs on a Kaggle GPU:

1. Upload `data/set1_pool.zip` as a private Kaggle dataset.
2. Import `src/pretraining/dino_kaggle.ipynb`, enable **GPU (T4)** and **Internet**, and attach the dataset.
3. Run using **Save Version → Save & Run All (Commit)** to persist outputs.

| Output | Description |
|---|---|
| `encoder.pth` | Final teacher backbone (used for evaluation) |
| `checkpoint.pth` | Full training state (to resume) |
| `encoder_epochN.pth` | Intermediate encoders, every 10 epochs |
| `loss_history.csv` | Loss, learning rate and time per epoch |
| `config.json` | Training settings |

To plot training curves locally:

```bash
python src/pretraining/plot_training.py --csv results/loss_history.csv
```

> [!TIP]
> Kaggle sessions can stop. Use `--resume` with `checkpoint.pth` to continue training, and `--max-images` for a quick test run.

### 3. Evaluation split

```bash
python dataSplit.py
```

Generates a patient-level, class-stratified 80/20 split of SMART-OM (`StratifiedGroupKFold`, seed 42). All images of a
patient stay in the same set. The test set is identical for every experiment.

| Output | Description |
|---|---|
| `splits/train.csv` | Training set (100% of labels) |
| `splits/train_25pct.csv` | 25% of the training set |
| `splits/train_10pct.csv` | 10% of the training set |
| `splits/train_1pct.csv` | 1% of the training set |
| `splits/test.csv` | Fixed test set |
| `splits/exam_list.txt` | All SMART-OM file names (used by the leakage check) |

---

## Project structure

```
.
├── data/
│   ├── raw/                             # Source datasets (not tracked)
│   ├── pool/                            # Cleaned pretraining images (not tracked)
│   └── metadata/
│       ├── bmiocd_images.csv
│       ├── code_oral_mucosa_images.csv
│       ├── photomoci_images.csv
│       ├── pool.csv
│       └── removed.csv
├── results/                             # Metrics, logs and figures
├── splits/
│   ├── exam_list.txt
│   ├── test.csv
│   ├── train.csv
│   ├── train_10pct.csv
│   ├── train_1pct.csv
│   └── train_25pct.csv
├── src/
│   ├── data_prep/
│   │   ├── common.py
│   │   ├── deduplicate_pool.py
│   │   ├── explore_smart_om.py
│   │   ├── extract_datasets.py
│   │   ├── make_pool_zip.py
│   │   ├── prepare_bmiocd.py
│   │   ├── prepare_code.py
│   │   └── prepare_photomoci.py
│   └── pretraining/
│       ├── dino_kaggle.ipynb
│       ├── dino_pretrain.py
│       └── plot_training.py
├── .gitignore
├── dataSplit.py
├── README.md
└── requirements.txt
```

| File | Responsibility |
|---|---|
| `src/data_prep/common.py` | Shared paths, image resizing (max 512 px) and archive reading |
| `src/data_prep/extract_datasets.py` | Extracts downloaded archives into `data/raw/` |
| `src/data_prep/explore_smart_om.py` | Prints SMART-OM structure and class counts |
| `src/data_prep/prepare_photomoci.py` | Keeps the raw `oral1` images of PhotoMOCI |
| `src/data_prep/prepare_bmiocd.py` | Keeps raw BMIOCD images, skips augmented copies and masks |
| `src/data_prep/prepare_code.py` | Keeps unannotated CODE images from the latest dataset version |
| `src/data_prep/deduplicate_pool.py` | Perceptual-hash deduplication and SMART-OM leakage check |
| `src/data_prep/make_pool_zip.py` | Packs the pool and `pool.csv` into one zip |
| `src/pretraining/dino_pretrain.py` | DINO training: multi-crop, student/teacher, EMA, checkpointing |
| `src/pretraining/dino_kaggle.ipynb` | Runs `dino_pretrain.py` on Kaggle |
| `src/pretraining/plot_training.py` | Loss curve and training summary figures |
| `dataSplit.py` | Patient-level split and label subsets |

---

## Data

| Dataset | Country | Role | Images used | Source |
|---|---|---|---|---|
| CODE Oral Mucosa v5 | India | Pretraining | 5,471 | [Figshare](https://doi.org/10.6084/m9.figshare.30550889.v5) |
| BMIOCD | Bangladesh | Pretraining | 784 | [Mendeley Data](https://doi.org/10.17632/x4rkbb9zbk.1) |
| PhotoMOCI | Italy | Pretraining | 679 | [Kaggle](https://doi.org/10.34740/KAGGLE/DS/6080111) |
| SMART-OM | — | Evaluation | 2,469 (331 patients) | [Figshare](https://doi.org/10.6084/m9.figshare.31341790) |

### Pool cleaning

| Stage | Images |
|---|---|
| Checked | 7,098 |
| Duplicates within the pool | −156 |
| SMART-OM look-alikes | −8 |
| **Final pretraining pool** | **6,934** |

> [!IMPORTANT]
> **No evaluation image is present in the pretraining pool.** Each pool image is compared with every SMART-OM image
> using a perceptual hash (Hamming distance ≤ 6), and participant IDs shared between CODE and SMART-OM are excluded.

---

## Model

| Property | Value |
|---|---|
| Architecture | ViT-S/16 — 12 blocks, 196 patches, 384-dim output, 21.7 M parameters |
| Initialisation | DINO ImageNet weights (`vit_small_patch16_224.dino`) |
| Method | DINO — student/teacher, cross-entropy over view pairs, centering and sharpening |
| Crops | 2 global (224 px) + 6 local (96 px) |
| Augmentation | Mild colour jitter (brightness 0.3, contrast 0.3, saturation 0.1), no hue shift, no grayscale |
| Head | MLP 384 → 2048 → 2048 → 256, output dimension 65,536 |
| Temperatures | Teacher 0.04, student 0.1 |
| Teacher momentum | 0.996 → 1 (cosine) |
| Optimiser | AdamW, peak LR 5e-5, 2 warm-up epochs, cosine decay to 1e-6 |
| Training | 20 epochs, batch size 64, mixed precision, ~1.7 h on a T4 |
| Final loss | 10.9 → 2.48 (minimum 1.92 at epoch 9) |

The trained encoder `encoder.pth` is available under [Releases](../../releases) (tag `dino-v1`).

```python
import timm
import torch

model = timm.create_model("vit_small_patch16_224", num_classes=0, dynamic_img_size=True)
model.load_state_dict(torch.load("encoder.pth", map_location="cpu"))
model.eval()  # returns 384 features per image
```

---

## Limitations

| Limitation | Impact |
|---|---|
| All OPMD test images are cheek images | Anatomical site may act as a shortcut |
| Only 4 cancer test images | No conclusion for the cancer class |
| One run per label fraction | Low-label results may vary with the sampled subset |
| Small pool, dominated by CODE (~79%) | Limited diversity for self-supervised learning |
| Short training (20 epochs) | The encoder may not be fully adapted |
| MeMoSA, Cairo and SMART Intraoral not available | Recommended datasets missing from the pool |

---

## Team

| Name | Role | Contact |
|---|---|---|
| Amina Addi | Data preparation, pretraining | [@aminaaddd](https://github.com/aminaaddd) |
| Yacine Ait Ali Yahia | Evaluation split, linear-probe evaluation | [@YacIneTheBox](https://github.com/YacIneTheBox) |

---

## References

1. Caron, M. et al. *Emerging Properties in Self-Supervised Vision Transformers.* ICCV 2021.
2. Oquab, M. et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
3. Dosovitskiy, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.

---

## License

This project was developed for academic purposes. The datasets are subject to their own licences; refer to each source
before use.
