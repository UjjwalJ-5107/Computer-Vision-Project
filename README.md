# Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal

**Course:** CS-UCS532 — Computer Vision (Sessional Open Challenge)  
**Problem:** P03 — Shadow Removal for Natural Images  
**Roll Number:** `1024170168`  
**Repository:** https://github.com/UjjwalJ-5107/Computer-Vision-Project

---

## 1. Problem Overview

Cast shadows in outdoor natural scenes degrade downstream vision tasks and hide surface textures. This project implements and compares two capacity-matched shadow removal formulations on the **ISTD benchmark** under identical evaluation protocols and fixed random seed (`seed = 42`):

1. **Direct Pixel Regression (`UNetDirect`):** Predicts the shadow-free RGB image directly from `[shadow_RGB, mask]`.
2. **Illumination-Map Prediction (`UNetIllum`):** Predicts a spatial illumination scaling map $A \in [0, 4.0]$ and physically reconstructs the image via $I_{\text{free}} = (1 - M) \odot I_s + M \odot \text{clamp}(I_s \odot A, 0, 1)$, guaranteeing zero drift on non-shadow pixels, plus an optional boundary gradient penalty $\mathcal{L}_{\text{bound}}$ to reduce penumbra halos.

---

## 2. Dataset & Pretrained Checkpoints

### Dataset
- **Benchmark:** **ISTD Dataset** (Image Shadow Triplets Dataset; Wang et al., CVPR 2018)
- **Dataset Source / Link:** [ST-CGAN Official Repository (DeepInsight-PCALab/ST-CGAN)](https://github.com/DeepInsight-PCALab/ST-CGAN)
- **Subset Used:** Full official ISTD split resized to `256x256` — **1,330 training triplets** and **540 test triplets** (each containing shadow image `*_A`, binary shadow mask `*_B`, and shadow-free ground truth `*_C`).
- Extract into `Datasets/ISTD_Dataset/` so `Datasets/ISTD_Dataset/test/{test_A,test_B,test_C}` exist.

### Model Checkpoints (Not Stored in Git)
Because `UNetIllum` checkpoints exceed GitHub's 100 MB file limit (~153 MB each), checkpoints are excluded from Git via `.gitignore`.
- **Checkpoint Download Link:** [Google Drive — Checkpoints Folder](https://drive.google.com/drive/folders/1EIa1bwqrEKIQqxY2hUtV2gU_hrsi8ZgY?usp=sharing)
- Place downloaded checkpoints at:
  - `checkpoints/direct_best.pth` (Arm B — Direct Regression, ~51 MB)
  - `checkpoints/illum_no_bound/illum_best.pth` (Arm D — Illumination Map, ~153 MB)
  - `checkpoints/illum_best.pth` (Arm E — Illumination Map + $\mathcal{L}_{\text{bound}}$, ~153 MB)

---

## 3. Environment Setup & One-Command Reproduction

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Reproduce Main Table & Figures (One Command)
From a fresh clone (after placing `Datasets/ISTD_Dataset/` and `checkpoints/`):
```bash
bash run_all.sh
```
*(Pass `--cpu` via `bash run_all.sh --cpu` if running on a machine without CUDA.)*

This runs `reproduce_results.py` with `seed = 42`, verifies upstream negative controls (Zero-Shadow Identity & Inverted-Mask checks), evaluates all 540 ISTD test images, prints the complete benchmark table, regenerates the 300 DPI figures in `figures/`, and writes [`results/reproduced_results.json`](results/reproduced_results.json).

---

## 4. Hardware & Runtime

- **Training & Evaluation GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, CUDA)
- **Seed:** Fixed `seed = 42` across Python `random`, `numpy`, and `torch` (printed in logs and JSON outputs)
- **Runtime:**
  - `UNetIllum` training (50 epochs, batch size 8, 256×256): ~1–2 hours per arm on RTX 5060
  - Full 540-image one-command evaluation + 300 DPI figure generation (`bash run_all.sh`): ~1–2 minutes on GPU

---

## 5. Quantitative Results (ISTD Test Set — 540 Images, Seed 42)

All metrics are computed in CIELAB color space (S = Shadow, NS = Non-Shadow, Penumbra = 5-pixel morphological boundary ring, Umbra = eroded core interior):

| Method / Arm | S-RMSE ↓ | NS-RMSE ↓ | All-RMSE ↓ | Penumbra-RMSE ↓ | Umbra-RMSE ↓ | Shadow SSIM ↑ | $\Delta E_{00}$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unprocessed Floor (Lit.)* | *32.12* | *6.76* | *10.97* | *16.89* | *34.08* | *0.740* | *—* |
| *ST-CGAN (CVPR 2018, Lit.)* | *10.33* | *6.93* | *7.47* | *9.85* | *10.42* | *0.885* | *—* |
| *DHAN (CVPR 2020, Lit.)* | *8.14* | *6.04* | *6.37* | *—* | *—* | *—* | *—* |
| **(A) Unprocessed Input (Ours)** | 32.97 | 6.71 | 10.85 | 18.33 | 34.02 | 0.7401 | 21.94 |
| **(B) Direct Reg. (`UNetDirect`)** | 15.28 | 6.71 | 8.06 | 12.29 | 14.43 | 0.8376 | 8.68 |
| **(D) Illum. Map (`UNetIllum`)** | 11.18 | 6.71 | 7.41 | 9.19 | 11.06 | **0.8737** | 6.69 |
| **(E) Illum. Map + $\mathcal{L}_{\text{bound}}$** | **10.45** | **6.71** | **7.30** | **8.75** | **10.38** | 0.8705 | **6.37** |

### Key Findings
- **Texture & Interior Gain (H1 Confirmed):** Illumination-map prediction (Arm D) lowers S-RMSE from `15.28` to `11.18` and improves Shadow SSIM from `0.8376` to `0.8737` (`+0.0361`).
- **Boundary Regularization (H3 Confirmed):** Adding $\mathcal{L}_{\text{bound}}$ (Arm E) further reduces Penumbra-RMSE from `9.19` to `8.75` and achieves `10.45` S-RMSE / `7.30` All-RMSE, matching ST-CGAN (`10.33 / 7.47`) within tolerance.
- **Zero Non-Shadow Drift:** Non-shadow regions remain strictly untouched at `6.71` NS-RMSE.

---

## 6. Repository Structure

```text
├── Datasets/ISTD_Dataset/              # Local only (gitignored)
├── checkpoints/                        # Local only (gitignored; download via link above)
├── src/
│   ├── dataset.py                      # PyTorch ISTDDataset & DataLoader (256x256)
│   ├── metrics.py                      # CIELAB RMSE, SSIM, Penumbra/Umbra split
│   ├── train_direct.py                 # Direct Regression trainer
│   ├── train_illum.py                  # Illumination-Map + L_bound trainer
│   ├── generate_visual_panel.py        # 12-scene panel & texture zoom generator
│   ├── generate_failure_analysis.py    # 4-category failure figure & metrics generator
│   └── models/
│       ├── unet_direct.py              # UNetDirect architecture
│       └── unet_illum.py               # UNetIllum physical relighting architecture
├── figures/                            # Generated 300 DPI figures
├── results/                            # Committed JSON logs, metrics & run logs
│   ├── logs/                           # run_all.log (representative console output) & training notes
│   ├── ablation_study/                 # ablation_results.json (5-arm ablation)
│   ├── failure_analysis_metrics.json   # 4-category failure mode metrics
│   └── reproduced_results.json         # Full 540-image benchmark metrics (seed=42)
├── evaluate_floor.py                   # Gate 1 floor & negative controls
├── evaluate_baseline.py                # Gate 2 baseline evaluation
├── run_ablation_study.py               # Gate 3 5-arm ablation study
├── reproduce_results.py                # Gate 4 full evaluation & figure script
├── run_all.sh                          # One-command reproduction entry point
└── requirements.txt                    # Python dependencies
```

---

## 7. Credits & References

- **ISTD Dataset & ST-CGAN Reference:** Wang, J., Li, X., & Yang, J. (2018). *Stacked Conditional Generative Adversarial Networks for Jointly Detecting and Removing Shadows*. CVPR 2018. ([github.com/DeepInsight-PCALab/ST-CGAN](https://github.com/DeepInsight-PCALab/ST-CGAN))
- **DHAN Reference:** Cunha, A., et al. (2020). *Dual Hierarchical Aggregation Network for Shadow Removal*. CVPR 2020.
- **Illumination Decomposition Inspiration:** Le, H., & Samaras, D. (2019). *Shadow Removal via Shadow Image Decomposition*. ICCV 2019.
- **Libraries Used:** PyTorch, Torchvision, NumPy, OpenCV, Scikit-Image, Pillow, Matplotlib.

---

## 8. AI-Assistance Declaration

AI assistants (**Gemini 3.8 Flash** and **Gemini 4 Hydrogen**) were used for code scaffolding, boilerplate training/evaluation loops, metric & plotting scripts, debugging, and documentation drafting. All AI-generated code, experimental runs, tables, and prose were personally reviewed, tweaked, edited, and verified by the author (**Roll No. `1024170168`**).
