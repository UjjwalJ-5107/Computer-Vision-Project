"""
Generator script for 04_gate3_illumination_and_ablation.ipynb.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Gate 3: Illumination-Map Prediction Network (Family 2) & Comparative Ablation Study.
Course: CS-UCS532 (Computer Vision)
"""

from __future__ import annotations

import json
from pathlib import Path


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def create_notebook() -> dict:
    cells = [
        # ── Title & Summary ───────────────────────────────────────────────
        _md([
            "# CS-UCS532: Computer Vision Project\n",
            "## Problem P03 — Shadow Removal for Natural Images\n",
            "### Notebook 04: Illumination-Map Network (Family 2), Comparative Ablation (Arms A–E) & Gate 3 Audit\n",
            "\n",
            "---\n",
            "\n",
            "### Overview\n",
            "This notebook walks through **Method Family 2 (Illumination-Map Prediction)** and the **5-Arm Comparative Ablation Study** on the ISTD benchmark (540 test images).\n",
            "\n",
            "All configuration parameters are grouped into editable variables at the top of each section so you can easily inspect, modify, or re-run any part.\n",
            "\n",
            "**What this notebook covers:**\n",
            "1. **Environment & Seed Setup** (`seed=42`, CUDA GPU detection)\n",
            "2. **Architecture Inspection (`UNetIllum` vs. `UNetDirect`)** — matched 13.32M-parameter capacity and physical reconstruction:\n",
            "   $$I_{\\text{free}} = (1 - M) \\cdot I_s + M \\cdot \\text{clamp}(I_s \\cdot A,\\; 0,\\; 1)$$\n",
            "3. **Loss Function & Boundary Regularization** — Shadow-masked $L_1$ + Sobel boundary gradient penalty $\\mathcal{L}_{\\text{bound}}$ on the dilated mask border\n",
            "4. **Training Pipeline** — Configurable training cell (disabled by default so you don't overwrite trained weights accidentally)\n",
            "5. **5-Arm Ablation Study (Arms A–E)** — Full 540-image evaluation across 7 metrics (`S-RMSE`, `NS-RMSE`, `All-RMSE`, `Penumbra-RMSE`, `Umbra-RMSE`, `Shadow SSIM`, `CIE ΔE00`)\n",
            "6. **Hypothesis Verification & Gate 3 Audit**\n",
            "7. **Qualitative Visual Comparison** — Side-by-side panels of Input, Mask, Direct Baseline, Illum Map, Illum Map + `L_bound`, Ground Truth, and Learned Illumination Map $A$\n",
        ]),

        # ── Section 1: Environment & Imports ──────────────────────────────
        _md([
            "## 1. Environment, Reproducibility Seed & Imports\n",
            "Set `SEED = 42` across Python, NumPy, and PyTorch for identical splits and reproducible runs.",
        ]),
        _code([
            "import json\n",
            "import random\n",
            "import sys\n",
            "from argparse import Namespace\n",
            "from pathlib import Path\n",
            "\n",
            "import matplotlib.pyplot as plt\n",
            "import numpy as np\n",
            "import torch\n",
            "\n",
            "# Editable global settings\n",
            "SEED = 42\n",
            "DATASET_ROOT = Path(\"Datasets/ISTD_Dataset\")\n",
            "\n",
            "random.seed(SEED)\n",
            "np.random.seed(SEED)\n",
            "torch.manual_seed(SEED)\n",
            "if torch.cuda.is_available():\n",
            "    torch.cuda.manual_seed_all(SEED)\n",
            "\n",
            "# Ensure project root is on sys.path\n",
            "PROJECT_ROOT = Path(\".\").resolve()\n",
            "if str(PROJECT_ROOT) not in sys.path:\n",
            "    sys.path.insert(0, str(PROJECT_ROOT))\n",
            "\n",
            "from src.dataset import ISTDDataset\n",
            "from src.models.unet_direct import UNetDirect, build_direct_model\n",
            "from src.models.unet_illum import UNetIllum, build_illum_model\n",
            "from src.train_illum import IlluminationLoss, BoundaryGradientPenalty, train_illum\n",
            "from run_ablation_study import (\n",
            "    run_arm,\n",
            "    print_ablation_table,\n",
            "    print_hypothesis_verification,\n",
            "    check_gate3,\n",
            ")\n",
            "\n",
            "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
            "print(f\"PyTorch : {torch.__version__}\")\n",
            "print(f\"Device  : {device}\" + (f\" ({torch.cuda.get_device_name(0)})\" if device.type == \"cuda\" else \"\"))\n",
            "print(f\"Seed    : {SEED}\")\n",
        ]),

        # ── Section 2: Architecture Inspection ────────────────────────────
        _md([
            "## 2. Architecture Inspection: `UNetIllum` vs. `UNetDirect`\n",
            "Both networks share the **exact same 4-stage U-Net encoder-decoder backbone** (`base_features=64`, ~13.32M parameters) for a fair capacity-matched comparison.\n",
            "\n",
            "**Key difference:**\n",
            "- `UNetDirect` outputs RGB pixels directly via `Sigmoid`.\n",
            "- `UNetIllum` outputs a non-negative 3-channel illumination scaling map $A$ via `ReLU` and reconstructs:\n",
            "  $$I_{\\text{free}} = (1 - M) \\cdot I_s + M \\cdot \\text{clamp}(I_s \\cdot A,\\; 0,\\; 1)$$\n",
            "  This guarantees **zero drift** in non-shadow pixels ($M = 0$).",
        ]),
        _code([
            "direct_net = UNetDirect(in_channels=4, out_channels=3, base_features=64)\n",
            "illum_net = UNetIllum(in_channels=4, out_channels=3, base_features=64, illum_max=4.0)\n",
            "\n",
            "print(f\"UNetDirect parameters : {direct_net.get_parameter_count():,}\")\n",
            "print(f\"UNetIllum  parameters : {illum_net.get_parameter_count():,}\")\n",
            "\n",
            "# Verify physical reconstruction preserves non-shadow pixels identically\n",
            "dummy_shadow = torch.rand(1, 3, 256, 256)\n",
            "dummy_mask = torch.zeros(1, 1, 256, 256)\n",
            "dummy_mask[:, :, 80:160, 80:160] = 1.0  # shadow patch\n",
            "\n",
            "with torch.no_grad():\n",
            "    reconstructed, illum_map = illum_net(dummy_shadow, mask=dummy_mask, return_illum_map=True)\n",
            "\n",
            "non_shadow_mask = dummy_mask[0, 0] < 0.5\n",
            "max_drift = (reconstructed[0, :, non_shadow_mask] - dummy_shadow[0, :, non_shadow_mask]).abs().max().item()\n",
            "print(f\"Output shape          : {tuple(reconstructed.shape)}\")\n",
            "print(f\"Illum map A range     : [{illum_map.min():.3f}, {illum_map.max():.3f}]\")\n",
            "print(f\"Max non-shadow drift  : {max_drift:.10f} (must be 0.0)\")\n",
        ]),

        # ── Section 3: Loss & Boundary Ring Visualization ─────────────────
        _md([
            "## 3. Loss Function & Boundary Regularization (`IlluminationLoss`)\n",
            "$$\\mathcal{L}_{\\text{total}} = \\mathcal{L}_{\\text{shadow-L1}} + \\lambda_{\\text{bound}} \\cdot \\mathcal{L}_{\\text{bound}}$$\n",
            "- **`L1_shadow`**: L1 reconstruction error strictly inside shadow pixels ($M = 1$).\n",
            "- **`L_bound`**: L1 difference of Sobel gradient magnitudes inside the dilated border ring `dilate(M, r) \\ M`, suppressing halo seams along shadow edges.",
        ]),
        _code([
            "test_ds = ISTDDataset(root_dir=DATASET_ROOT, split=\"test\", img_size=(256, 256), augment=False)\n",
            "sample_shadow, sample_mask, sample_gt = test_ds[0]\n",
            "\n",
            "# Inspect the dilated boundary ring used by BoundaryGradientPenalty\n",
            "penalty = BoundaryGradientPenalty(dilation_radius=5)\n",
            "with torch.no_grad():\n",
            "    m_batch = sample_mask.unsqueeze(0)\n",
            "    dilated = penalty._dilate_mask(m_batch)\n",
            "    border_ring = torch.clamp(dilated - m_batch, 0.0, 1.0)\n",
            "\n",
            "    criterion = IlluminationLoss(lambda_bound=1.0, dilation_radius=5)\n",
            "    total_loss, breakdown = criterion(sample_shadow.unsqueeze(0), sample_gt.unsqueeze(0), m_batch)\n",
            "\n",
            "print(\"Sample input loss breakdown:\", breakdown)\n",
            "\n",
            "fig, axes = plt.subplots(1, 3, figsize=(12, 4))\n",
            "axes[0].imshow(sample_shadow.permute(1, 2, 0))\n",
            "axes[0].set_title(\"Shadow Input\")\n",
            "axes[1].imshow(sample_mask[0], cmap=\"gray\")\n",
            "axes[1].set_title(\"Shadow Mask (M)\")\n",
            "axes[2].imshow(border_ring[0, 0], cmap=\"hot\")\n",
            "axes[2].set_title(\"Dilated Border Ring (r=5)\")\n",
            "for ax in axes:\n",
            "    ax.axis(\"off\")\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
        ]),

        # ── Section 4: Editable Training Cell ─────────────────────────────
        _md([
            "## 4. Training Pipeline (Editable Configuration)\n",
            "Set `RUN_TRAINING = True` below if you want to re-train Arm D (`lambda_bound=0.0`) or Arm E (`lambda_bound=1.0`) directly from this notebook.\n",
            "By default it is `False` so running the notebook uses your already-trained checkpoints.",
        ]),
        _code([
            "# Toggle to True to run training from this notebook\n",
            "RUN_TRAINING = False\n",
            "\n",
            "# Editable hyperparameters\n",
            "TRAIN_EPOCHS = 50\n",
            "TRAIN_BATCH_SIZE = 8\n",
            "TRAIN_LR = 2e-4\n",
            "LAMBDA_BOUND = 1.0      # 0.0 for Arm D, 1.0 for Arm E\n",
            "DILATION_RADIUS = 5\n",
            "SAVE_DIR = \"checkpoints\"  # e.g., \"checkpoints/illum_no_bound\" for Arm D\n",
            "\n",
            "if RUN_TRAINING:\n",
            "    train_args = Namespace(\n",
            "        dataset_root=str(DATASET_ROOT),\n",
            "        epochs=TRAIN_EPOCHS,\n",
            "        batch_size=TRAIN_BATCH_SIZE,\n",
            "        lr=TRAIN_LR,\n",
            "        weight_decay=1e-4,\n",
            "        lambda_bound=LAMBDA_BOUND,\n",
            "        dilation_radius=DILATION_RADIUS,\n",
            "        scheduler=\"cosine\",\n",
            "        lr_step=20,\n",
            "        lr_gamma=0.5,\n",
            "        save_dir=SAVE_DIR,\n",
            "        resume=None,\n",
            "        eval_interval=1,\n",
            "        val_samples=50,\n",
            "        limit_batches=None,\n",
            "        num_workers=0,\n",
            "        seed=SEED,\n",
            "        cpu=False,\n",
            "    )\n",
            "    train_illum(train_args)\n",
            "else:\n",
            "    print(\"Skipping training (RUN_TRAINING=False). Using saved checkpoints.\")\n",
        ]),

        # ── Section 5: 5-Arm Ablation Study ───────────────────────────────
        _md([
            "## 5. Comparative Ablation Study (Arms A–E on ISTD Test Set)\n",
            "You can either:\n",
            "- Load the cached 540-image results from `results/ablation_study/ablation_results.json` (`RECOMPUTE_ABLATION = False`), **or**\n",
            "- Re-run the full evaluation (`RECOMPUTE_ABLATION = True`; set `MAX_SAMPLES = 20` for a quick test or `None` for all 540 images).",
        ]),
        _code([
            "RECOMPUTE_ABLATION = False\n",
            "MAX_SAMPLES = None  # Set e.g. 20 for fast test, None for all 540 images\n",
            "\n",
            "DIRECT_CKPT = Path(\"checkpoints/direct_best.pth\")\n",
            "ILLUM_CKPT = Path(\"checkpoints/illum_no_bound/illum_best.pth\")\n",
            "ILLUM_BOUND_CKPT = Path(\"checkpoints/illum_best.pth\")\n",
            "RESULTS_JSON = Path(\"results/ablation_study/ablation_results.json\")\n",
            "\n",
            "if RECOMPUTE_ABLATION or not RESULTS_JSON.is_file():\n",
            "    direct_model = build_direct_model(checkpoint_path=DIRECT_CKPT, device=device)\n",
            "    illum_model = build_illum_model(checkpoint_path=ILLUM_CKPT, device=device)\n",
            "    illum_bound_model = build_illum_model(checkpoint_path=ILLUM_BOUND_CKPT, device=device)\n",
            "\n",
            "    ablation_results = {\n",
            "        \"A\": run_arm(\"A\", test_ds, device, model=None, radius=5, max_samples=MAX_SAMPLES),\n",
            "        \"B\": run_arm(\"B\", test_ds, device, model=direct_model, radius=5, max_samples=MAX_SAMPLES),\n",
            "        \"C\": run_arm(\"C\", test_ds, device, model=direct_model, radius=5, max_samples=MAX_SAMPLES),\n",
            "        \"D\": run_arm(\"D\", test_ds, device, model=illum_model, radius=5, max_samples=MAX_SAMPLES),\n",
            "        \"E\": run_arm(\"E\", test_ds, device, model=illum_bound_model, radius=5, max_samples=MAX_SAMPLES),\n",
            "    }\n",
            "else:\n",
            "    with open(RESULTS_JSON, \"r\", encoding=\"utf-8\") as f:\n",
            "        saved = json.load(f)\n",
            "    ablation_results = {arm: info[\"metrics\"] for arm, info in saved[\"arms\"].items()}\n",
            "    print(f\"Loaded cached results ({saved['n_images_evaluated']} images) from {RESULTS_JSON}\")\n",
            "\n",
            "print_ablation_table(ablation_results)\n",
        ]),

        # ── Section 6: Hypothesis Verification & Gate 3 Audit ─────────────
        _md([
            "## 6. Hypothesis Verification & Gate 3 Audit\n",
            "Verify our pre-declared hypotheses (`H1`, `H2`, `H3`) and audit Gate 3 pass criteria.",
        ]),
        _code([
            "hypotheses = print_hypothesis_verification(ablation_results)\n",
            "gate3_passed = check_gate3(ablation_results)\n",
        ]),

        # ── Section 7: Qualitative Visual Comparison ──────────────────────
        _md([
            "## 7. Qualitative Visual Comparison & Learned Illumination Map\n",
            "Edit `SAMPLE_INDICES` below to inspect any test scenes side-by-side: Input, Mask, Arm B (Direct), Arm D (Illum), Arm E (Illum + `L_bound`), Ground Truth, and the learned illumination map $A$ (Arm E).",
        ]),
        _code([
            "SAMPLE_INDICES = [0, 50, 150]  # Edit indices (0 to 539) to inspect other scenes\n",
            "\n",
            "m_direct = build_direct_model(checkpoint_path=DIRECT_CKPT, device=device)\n",
            "m_illum_d = build_illum_model(checkpoint_path=ILLUM_CKPT, device=device)\n",
            "m_illum_e = build_illum_model(checkpoint_path=ILLUM_BOUND_CKPT, device=device)\n",
            "\n",
            "fig, axes = plt.subplots(len(SAMPLE_INDICES), 7, figsize=(21, 3.2 * len(SAMPLE_INDICES)))\n",
            "if len(SAMPLE_INDICES) == 1:\n",
            "    axes = np.expand_dims(axes, axis=0)\n",
            "\n",
            "titles = [\n",
            "    \"Shadow Input\",\n",
            "    \"Mask (M)\",\n",
            "    \"Arm B: Direct\",\n",
            "    \"Arm D: Illum\",\n",
            "    \"Arm E: Illum+L_bound\",\n",
            "    \"Ground Truth\",\n",
            "    \"Illum Map A (Arm E)\",\n",
            "]\n",
            "\n",
            "with torch.no_grad():\n",
            "    for row, idx in enumerate(SAMPLE_INDICES):\n",
            "        s_t, mask_t, gt_t = test_ds[idx]\n",
            "        inp = torch.cat([s_t, mask_t], dim=0).unsqueeze(0).to(device)\n",
            "\n",
            "        pred_b = m_direct(inp).squeeze(0).cpu().permute(1, 2, 0).numpy()\n",
            "        pred_d = m_illum_d(inp).squeeze(0).cpu().permute(1, 2, 0).numpy()\n",
            "        pred_e, map_a = m_illum_e(inp, return_illum_map=True)\n",
            "        pred_e = pred_e.squeeze(0).cpu().permute(1, 2, 0).numpy()\n",
            "        # Normalize gain map A for display (A / illum_max)\n",
            "        map_a_vis = np.clip(map_a.squeeze(0).cpu().permute(1, 2, 0).numpy() / 4.0, 0.0, 1.0)\n",
            "\n",
            "        imgs = [\n",
            "            s_t.permute(1, 2, 0).numpy(),\n",
            "            mask_t[0].numpy(),\n",
            "            np.clip(pred_b, 0, 1),\n",
            "            np.clip(pred_d, 0, 1),\n",
            "            np.clip(pred_e, 0, 1),\n",
            "            gt_t.permute(1, 2, 0).numpy(),\n",
            "            map_a_vis,\n",
            "        ]\n",
            "\n",
            "        for col, img in enumerate(imgs):\n",
            "            ax = axes[row, col]\n",
            "            if col == 1:\n",
            "                ax.imshow(img, cmap=\"gray\")\n",
            "            else:\n",
            "                ax.imshow(img)\n",
            "            if row == 0:\n",
            "                ax.set_title(titles[col], fontsize=10)\n",
            "            if col == 0:\n",
            "                ax.set_ylabel(f\"#{idx} ({test_ds.get_filename(idx)})\", fontsize=8)\n",
            "            ax.set_xticks([])\n",
            "            ax.set_yticks([])\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
        ]),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = create_notebook()
    out_path = Path("04_gate3_illumination_and_ablation.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Generated {out_path.resolve()} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
