# Project B — Progress Report: Self-Supervised Pretraining for Oral Lesion Classification

## 1. Project Goal

Manual annotation of oral cavity photographs is slow and expensive, especially in low-resource screening settings. In **Project B**, we test whether **self-supervised pretraining (DINO)** on unlabelled oral photographs helps a classifier reach higher diagnostic accuracy with fewer expert labels.

Our two-student division of work is:
- **Student A (Unlabelled Pretraining & Uncertainty):** Assembled an unlabelled pool of oral cavity photographs (excluding all test images), pretrained a `ViT-S/16` backbone with DINO (`encoder.pth`), and will evaluate uncertainty-based triage on the test predictions.
- **Student B (Labelled Splits & Benchmarking):** Built the patient-level evaluation benchmark on `SMART-OM`, created stratified label subsets (`1%`, `10%`, `25%`, `100%`), evaluated all encoders with a shared linear-probing pipeline, and generated the comparison figures.

---

## 2. Current Progress

| Task | Description | Status | Output |
| :--- | :--- | :---: | :--- |
| **B1** | Shared repository setup & dependencies | Done | `.gitignore`, `requirements.txt` |
| **B2** | Patient-level 80/20 split on `SMART-OM` + exam list for Student A | Done | `dataSplit.py`, `splits/train.csv`, `splits/test.csv`, `splits/exam_list.txt` |
| **B3** | Initial ImageNet baseline evaluation | Done | `pipeline.py`, `results/b3_imagenet_preds.csv` |
| **B4** | Stratified label fractions (`1%`, `10%`, `25%`, `100%`) | Done | `make_fractions.py`, `splits/train_*pct.csv` |
| **B5** | Reusable evaluation pipeline (`train -> test -> score`) | Done | `evaluate.py`, `results/csv/preds_*.csv` |
| **B6** | Evaluate ImageNet and frozen DINOv2 baselines | Done | `results/metrics.csv` |
| **B7** | Evaluate Student A's oral-pretrained DINO (`encoder.pth`) + same-backbone baseline | Done | `results/metrics.csv`, `results/csv/preds_dino_custom_*.csv` |
| **B8** | Generate label-efficiency curves, recall chart & confusion matrices | Done | `report/generate_report_plots.py`, `report/figures/*.png` |
| **A8** | Uncertainty / triage analysis using `100%` test predictions | Pending (Student A) | Using `results/csv/preds_*_100pct.csv` |
| **B9–B10** | Final report polish & 10-minute presentation slides | Next | Shared report & slides |

---

## 3. Dataset & Experimental Protocol

### SMART-OM Preparation & Patient-Level Split
- **Classes:** We use the 4-class schema from `SMART-OM` (`01. Unannotated/` folders only):
  `0: Normal`, `1: Variation from normal`, `2: OPMD`, `3: Oral Cancer`.
- **Deduplication:** Out of `2,469` raw unannotated images, `29` filenames appeared in two class folders. We deduplicated by keeping the higher-severity diagnosis, leaving **`2,440` unique images**.
- **Patient-Level Split (`dataSplit.py`):** Using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by parsed `patient_id`:
  - **Train set:** `1,952` images across `264` patients (`1,693` Normal, `142` Variation, `101` OPMD, `16` Oral Cancer).
  - **Test set (exam):** `488` images across `64` patients (`424` Normal, `36` Variation, `24` OPMD, `4` Oral Cancer).
  - **Patient overlap:** `0` patients appear in both train and test.
- **Label Fractions (`make_fractions.py`):** From `splits/train.csv`, we sampled fixed stratified subsets (`SEED = 42`) guaranteeing at least 1 image per class:
  - `1%`: `20` images (`17 / 1 / 1 / 1`)
  - `10%`: `195` images (`169 / 14 / 10 / 2`)
  - `25%`: `488` images (`423 / 36 / 25 / 4`)
  - `100%`: `1,952` images (`1,693 / 142 / 101 / 16`)

![SMART-OM Class Distribution](figures/fig1_class_distribution.png)

### Models Compared & Linear-Probing Pipeline
We compare **four frozen encoders** using identical splits and the exact same downstream classifier (`evaluate.py`):
1. **`imagenet` (`ResNet-50`)**: Standard ImageNet-1K supervised weights (`ResNet50_Weights.IMAGENET1K_V2`).
2. **`dino_imagenet` (`ViT-S/16`)**: ImageNet DINO weights (`vit_small_patch16_224.dino`) — the exact starting checkpoint before Student A's oral pretraining.
3. **`dinov2` (`ViT-S/14`)**: General-purpose frozen DINOv2 foundation model (`vit_small_patch14_dinov2.lvd142m`).
4. **`dino_custom` (`ViT-S/16`, Student A)**: `vit_small_patch16_224.dino` further pretrained for 20 epochs with DINO on Student A's `6,934`-image unlabelled oral cavity pool (BMIOCD, CODE Oral Mucosa, PhotoMOCI; `164` duplicates removed), loaded from `encoder.pth` (`missing=0, unexpected=0`).

For each encoder and label fraction, frozen embeddings are L2-normalized (`Normalizer()`) and fed to a class-weighted linear classifier (`LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`). We report **Balanced Accuracy**, **Macro AUROC (One-vs-Rest)**, and **per-class Recall** to handle the strong class imbalance.

---

## 4. Results

### Summary Table (`results/metrics.csv`)

| Fraction | Model | Balanced Acc | Macro AUROC | Recall Normal | Recall Variation | Recall OPMD | Recall Cancer |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%`** (n=20) | `imagenet` (ResNet-50) | 0.2999 | 0.6066 | 0.9080 | 0.0000 | 0.0417 | 0.2500 |
| | `dino_imagenet` (ViT-S/16) | 0.2623 | 0.7136 | 0.8962 | 0.1111 | 0.0417 | 0.0000 |
| | `dinov2` (ViT-S/14) | 0.2832 | 0.6509 | 0.7995 | 0.0833 | 0.2500 | 0.0000 |
| | **`dino_custom` (DINO Oral)** | **0.5667** | **0.7531** | 0.6557 | 0.1111 | **1.0000** | **0.5000** |
| **`10%`** (n=195) | `imagenet` (ResNet-50) | 0.4003 | 0.8141 | 0.8373 | 0.3056 | 0.4583 | 0.0000 |
| | `dino_imagenet` (ViT-S/16) | 0.4570 | 0.8444 | 0.8420 | 0.2778 | **0.7083** | 0.0000 |
| | `dinov2` (ViT-S/14) | 0.3734 | 0.8100 | 0.7854 | 0.1667 | 0.5417 | 0.0000 |
| | **`dino_custom` (DINO Oral)** | **0.5318** | **0.8677** | 0.7382 | 0.3056 | 0.5833 | **0.5000** |
| **`25%`** (n=488) | `imagenet` (ResNet-50) | 0.5795 | 0.8289 | 0.7901 | 0.3611 | 0.6667 | 0.5000 |
| | `dino_imagenet` (ViT-S/16) | 0.5062 | 0.8749 | 0.8302 | 0.3611 | 0.5833 | 0.2500 |
| | `dinov2` (ViT-S/14) | 0.4348 | 0.8432 | 0.7948 | 0.1944 | **0.7500** | 0.0000 |
| | **`dino_custom` (DINO Oral)** | **0.6206** | **0.8843** | 0.6769 | **0.3889** | 0.6667 | **0.7500** |
| **`100%`** (n=1,952) | `imagenet` (ResNet-50) | 0.5811 | 0.8818 | 0.7689 | 0.4722 | 0.5833 | 0.5000 |
| | `dino_imagenet` (ViT-S/16) | 0.6716 | 0.9094 | **0.8255** | 0.4444 | 0.6667 | 0.7500 |
| | `dinov2` (ViT-S/14) | 0.6785 | 0.8808 | 0.7972 | 0.3333 | **0.8333** | 0.7500 |
| | **`dino_custom` (DINO Oral)** | **0.7390** | **0.9193** | 0.7476 | **0.5000** | 0.7083 | **1.0000** |

### Label-Efficiency Curves

![Label-Efficiency Curves](figures/fig2_label_efficiency.png)

### Per-Class Recall & Confusion Matrices (100% Labels)

![Per-Class Recall at 100% Labels](figures/fig3_per_class_recall.png)

![Confusion Matrices at 100% Labels](figures/fig4_confusion_matrices.png)

---

## 5. Key Takeaways & Limitations

### Main Findings
1. **Direct proof on the exact same backbone (`ViT-S/16`):** Comparing `dino_imagenet` (before oral pretraining) vs `dino_custom` (after Student A's oral DINO pretraining) shows consistent gains at **every** label fraction:
   - `1%`: **+30.44 pts** Balanced Accuracy (`0.2623` -> `0.5667`), **+3.95 pts** AUROC (`0.7136` -> `0.7531`)
   - `10%`: **+7.48 pts** Balanced Accuracy (`0.4570` -> `0.5318`), **+2.33 pts** AUROC (`0.8444` -> `0.8677`)
   - `25%`: **+11.44 pts** Balanced Accuracy (`0.5062` -> `0.6206`), **+0.94 pts** AUROC (`0.8749` -> `0.8843`)
   - `100%`: **+6.74 pts** Balanced Accuracy (`0.6716` -> `0.7390`), **+0.99 pts** AUROC (`0.9094` -> `0.9193`)
2. **Strong label efficiency:** With only **25% of labelled data (`488` images)**, `dino_custom` (`0.6206` BalAcc, `0.8843` AUROC) already surpasses ResNet-50 ImageNet trained on **100% of the data** (`0.5811` BalAcc, `0.8818` AUROC).
3. **Outperforms frozen DINOv2:** Despite DINOv2 being trained on 142M curated general images, domain-specific oral DINO pretraining beats `dinov2` across all four label fractions in both Balanced Accuracy and Macro AUROC (`0.7390` vs `0.6785` BalAcc at 100%).
4. **High sensitivity to severe classes at 100% labels:** `dino_custom` identifies all `4/4` `Oral Cancer` test cases (`1.00` recall) and misses `0` `OPMD` or `Oral Cancer` cases as `Normal`.

### Limitations & Next Steps
- **Very small `Oral Cancer` sample size:** `SMART-OM` contains only `20` cancer images (`16` train, `4` test), so a single misclassified image shifts cancer recall by `0.25`.
- **Single split and single subsampling seed:** Results are measured on one 80/20 patient-level split and one random seed (`42`) for the low-label subsets (`1%`, `10%`, `25%`).
- **Linear probing only:** Encoders were kept frozen; end-to-end fine-tuning was not tested yet.
- **Next steps:** Share `results/csv/preds_dino_custom_100pct.csv` (and the baseline `100pct` predictions) with Student A for uncertainty and expert-triage analysis (**A8**), then finalize the joint presentation slides (**B10**).

---

## 6. Reproducibility

```bash
# 1. Patient-level 80/20 split (B2)
python dataSplit.py

# 2. Label-fraction subsets: 1%, 10%, 25% (B4)
python make_fractions.py

# 3. Evaluate all 4 frozen encoders (B5-B7)
python evaluate.py --model imagenet
python evaluate.py --model dino_imagenet
python evaluate.py --model dinov2
python evaluate.py --model dino_custom --checkpoint encoder.pth --backbone vit_small_patch16_224.dino

# 4. Generate all report figures (B8)
python report/generate_report_plots.py
```
