# Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal

**Course:** CS-UCS532 — Computer Vision (Sessional Open Challenge)  
**Problem:** P03 — Shadow Removal for Natural Images  
**Dataset:** ISTD (1,330 train / 540 test triplets at 256×256)

---

## Current Progress & Milestone Status

| Phase / Gate | Status | Key Outcome |
| :--- | :---: | :--- |
| **Gate 0 — Audit & Proposal** | Passed | Proposal finalized ([`1024170168_P03_Final_Proposal.pdf`](1024170168_P03_Final_Proposal.pdf)) |
| **Gate 1 — Data & Metric Harness** | Passed | `ISTDDataset` loader, CIELAB RMSE, SSIM, $\Delta E_{00}$, Penumbra/Umbra split, and floor test verified ([`gate1_floor_results.json`](gate1_floor_results.json)) |
| **Gate 2 — Direct Regression Baseline** | Passed | Direct regression U-Net trained and evaluated ([`checkpoints/direct_best.pth`](checkpoints/direct_best.pth)) |
| **Gate 3 — Illumination-Map & Ablations** | Passed | Physical relighting U-Net + boundary loss trained and evaluated across 540 test images ([`results/ablation_study/ablation_results.json`](results/ablation_study/ablation_results.json)) |
| **Gate 4 — Qualitative Panels & Reproduction** | Passed | 12-scene panel, texture zoom-ins, failure analysis, and one-command `reproduce_results.py` verified ([`results/reproduced_results.json`](results/reproduced_results.json)) |
| **Final Report & Viva** | Complete | 5-page CVPR two-column report (`report/final_report.{tex,md,pdf}`), editable `06_final_report_and_pdf_builder.ipynb`, and viva defense guide (`report/VIVA_DEFENSE_PREP.md`) |

---

## Quantitative Results (ISTD Test Set — 540 Images, Seed 42)

All metrics are computed in CIELAB color space (S = Shadow, NS = Non-Shadow, Penumbra = 5px boundary ring, Umbra = interior):

| Arm / Method | S-RMSE ↓ | NS-RMSE ↓ | All-RMSE ↓ | Penumbra-RMSE ↓ | Umbra-RMSE ↓ | Shadow SSIM ↑ | $\Delta E_{00}$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A:** Unprocessed Input (Floor) | 32.97 | 6.71 | 10.85 | 18.33 | 34.02 | 0.740 | 21.94 |
| **Arm B:** Direct Regression (U-Net) | 15.28 | 6.71 | 8.06 | 12.29 | 14.43 | 0.838 | 8.68 |
| **Arm D:** Illumination Map (Physical) | 11.18 | 6.71 | 7.41 | 9.19 | 11.06 | **0.874** | 6.69 |
| **Arm E:** Illumination Map + $\mathcal{L}_{\text{bound}}$ | **10.45** | **6.71** | **7.30** | **8.75** | **10.38** | 0.870 | **6.37** |
| *ST-CGAN (CVPR 2018, Lit. Ref.)* | *10.33* | *6.93* | *7.47* | *9.85* | *10.42* | *0.885* | *—* |

### Key Findings
- **Illumination-Map vs. Direct Regression:** Predicting a physical illumination scaling map (Arm D) improves S-RMSE from `15.28` to `11.18` and boosts Shadow SSIM from `0.838` to `0.874` while maintaining zero drift in non-shadow regions.
- **Boundary Regularization:** Adding $\mathcal{L}_{\text{bound}}$ (Arm E) further reduces Penumbra-RMSE from `9.19` to `8.75` and brings S-RMSE to `10.45` (within tolerance of the published ST-CGAN benchmark).

---

## Repository Structure

```text
CV Project/
├── Datasets/ISTD_Dataset/          # Extracted ISTD train (1,330) & test (540) triplets
├── Proposal/                       # Project proposal drafts, templates, and guidelines
├── src/
│   ├── dataset.py                  # PyTorch ISTDDataset & DataLoader (256x256)
│   ├── metrics.py                  # CIELAB RMSE, SSIM, dE00, Penumbra/Umbra split
│   ├── train_direct.py             # Training script for Direct Regression U-Net
│   ├── train_illum.py              # Training script for Illumination-Map U-Net
│   ├── generate_visual_panel.py    # Generates 12-scene comparison & texture zoom figures
│   ├── generate_failure_analysis.py# Generates categorized failure mode figure & metrics
│   └── models/
│       ├── unet_direct.py          # Direct Regression U-Net
│       └── unet_illum.py           # Physical Illumination-Map U-Net
├── checkpoints/                    # Saved model weights (direct_best.pth, illum_best.pth, etc.)
├── figures/                        # Generated plots (panel_12_scenes.png, texture_zoom.png, failure_analysis.png)
├── results/                        # JSON evaluation outputs & ablation logs
├── report/                         # CVPR report (.tex, .md, .pdf) & VIVA_DEFENSE_PREP.md
├── evaluate_floor.py               # Gate 1 unprocessed floor & negative controls
├── evaluate_baseline.py            # Gate 2 baseline evaluation
├── run_ablation_study.py           # Gate 3 full ablation evaluation
├── reproduce_results.py            # One-command reproduction script (Gate 4)
└── 01..06_*.ipynb                  # Exploration, Gate 1–4, & Editable Report Builder notebooks
```

---

## Quick Start & Reproduction

To reproduce the main evaluation tables, verification checks, and figures from the saved checkpoints:

```bash
python reproduce_results.py
```

To run individual stages:
- **Gate 1 (Floor & Controls):** `python evaluate_floor.py`
- **Gate 2 (Direct Baseline):** `python evaluate_baseline.py`
- **Gate 3 (Ablation Study):** `python run_ablation_study.py`
- **Unit Tests:** `python test_dataset.py` and `python test_metrics.py`
