"""
Qualitative Visual Comparison Panel & Texture Zoom Generator (Gate 4).

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Generates publication-quality (300 DPI) qualitative figures:
1. figures/panel_12_scenes.png
   - 12 diverse, representative ISTD test scenes spanning 6 surface categories:
     (Vegetation/Grass, Concrete Pavement, Brick Paver, Gravel/Aggregate, Asphalt, Wall).
   - Columns: [Shadow Input] | [Shadow Mask] | [Ground Truth] |
              [Direct Regression] | [Illumination Map] | [Error Heatmap]
2. figures/texture_zoom.png
   - High-magnification zoomed patches comparing high-frequency surface texture
     preservation between Direct Regression and Illumination Mapping.

Usage:
    python src/generate_visual_panel.py [--dataset_root PATH] [--direct_ckpt PATH]
                                       [--illum_ckpt PATH] [--output_dir PATH] [--dpi 300]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ISTDDataset
from src.metrics import compute_lab_rmse, compute_shadow_ssim, rgb_to_cielab
from src.models.unet_direct import build_direct_model
from src.models.unet_illum import build_illum_model


# 12 curated, diverse test scenes (2 per surface category)
PANEL_SCENES: List[Tuple[str, str]] = [
    ("93-1.png",   "Vegetation / Grass\n(Lawn Turf)"),
    ("99-1.png",   "Vegetation / Grass\n(Dense Meadow)"),
    ("98-1.png",   "Concrete Pavement\n(Paving Slabs)"),
    ("128-9.png",  "Concrete Pavement\n(Foliage Shadow)"),
    ("105-3.png",  "Brick Paver\n(Two-Tone Pattern)"),
    ("119-1.png",  "Brick Paver\n(Diagonal Grid)"),
    ("95-1.png",   "Gravel / Aggregate\n(Coarse Surface)"),
    ("125-1.png",  "Gravel / Aggregate\n(Stone Mosaic)"),
    ("131-17.png", "Asphalt\n(Tree Branch Shadow)"),
    ("135-1.png",  "Asphalt\n(Painted Court)"),
    ("127-1.png",  "Wall\n(Rough Stone Brick)"),
    ("102-1.png",  "Wall\n(Tiled Facade)"),
]

# 4 high-texture scenes for magnified patch comparison
TEXTURE_ZOOM_SCENES: List[Tuple[str, str]] = [
    ("99-1.png",   "Grass / Vegetation"),
    ("128-9.png",  "Concrete + Foliage"),
    ("105-3.png",  "Patterned Brick Paver"),
    ("131-17.png", "Coarse Asphalt"),
]


def _configure_matplotlib() -> None:
    """Applies clean publication-quality typography defaults."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _predict_pair(
    dataset: ISTDDataset,
    filename: str,
    direct_model: torch.nn.Module,
    illum_model: torch.nn.Module,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Runs both models on a single named ISTD test sample and computes LAB error map."""
    if filename not in dataset.triplet_files:
        raise FileNotFoundError(f"Scene '{filename}' not found in dataset test split.")
    idx = dataset.triplet_files.index(filename)
    shadow_t, mask_t, gt_t = dataset[idx]
    inp = torch.cat([shadow_t, mask_t], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_d = direct_model(inp).squeeze(0).cpu().permute(1, 2, 0).numpy()
        pred_i = illum_model(inp).squeeze(0).cpu().permute(1, 2, 0).numpy()

    shadow_np = np.clip(shadow_t.permute(1, 2, 0).numpy().astype(np.float64), 0.0, 1.0)
    mask_np = (mask_t[0].numpy() > 0.5).astype(np.float64)
    gt_np = np.clip(gt_t.permute(1, 2, 0).numpy().astype(np.float64), 0.0, 1.0)
    pred_d = np.clip(pred_d.astype(np.float64), 0.0, 1.0)
    pred_i = np.clip(pred_i.astype(np.float64), 0.0, 1.0)

    # Pixel-wise CIELAB L1 error map (sum across L*, a*, b* matching benchmark)
    lab_gt = rgb_to_cielab(gt_np, method="matlab_cform")
    lab_d = rgb_to_cielab(pred_d, method="matlab_cform")
    lab_i = rgb_to_cielab(pred_i, method="matlab_cform")
    err_map_d = np.sum(np.abs(lab_d - lab_gt), axis=2)
    err_map_i = np.sum(np.abs(lab_i - lab_gt), axis=2)

    s_rmse_d = compute_lab_rmse(pred_d, gt_np, mask=mask_np, mode="benchmark")
    s_rmse_i = compute_lab_rmse(pred_i, gt_np, mask=mask_np, mode="benchmark")
    ssim_d = compute_shadow_ssim(pred_d, gt_np, mask=mask_np)
    ssim_i = compute_shadow_ssim(pred_i, gt_np, mask=mask_np)

    return {
        "shadow": shadow_np,
        "mask": mask_np,
        "gt": gt_np,
        "direct": pred_d,
        "illum": pred_i,
        "err_direct": err_map_d,
        "err_illum": err_map_i,
        "s_rmse_d": s_rmse_d,
        "s_rmse_i": s_rmse_i,
        "ssim_d": ssim_d,
        "ssim_i": ssim_i,
    }


def _find_best_texture_patch(
    gt_np: np.ndarray,
    mask_np: np.ndarray,
    err_d: np.ndarray,
    err_i: np.ndarray,
    patch_size: int = 72,
) -> Tuple[int, int, int]:
    """
    Locates a high-texture (patch_size x patch_size) crop window centered on the
    shadow region where texture contrast and model divergence are strongest.
    Returns (y0, x0, patch_size).
    """
    h, w = mask_np.shape
    half = patch_size // 2

    # High-frequency energy of ground truth via Laplacian magnitude
    gray_gt = cv2.cvtColor((gt_np * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    hf_energy = np.abs(cv2.Laplacian(gray_gt, cv2.CV_64F))

    # Integral / box-sum over patch_size window
    kernel = (patch_size, patch_size)
    box_mask = cv2.boxFilter(mask_np, -1, kernel, normalize=True, borderType=cv2.BORDER_CONSTANT)
    box_hf = cv2.boxFilter(hf_energy, -1, kernel, normalize=True, borderType=cv2.BORDER_CONSTANT)
    box_diff = cv2.boxFilter(np.maximum(err_d - err_i, 0.0), -1, kernel, normalize=True, borderType=cv2.BORDER_CONSTANT)

    # Require substantial shadow presence (between 20% and 90% of the patch)
    valid = np.zeros_like(mask_np, dtype=bool)
    valid[half : h - half, half : w - half] = True
    shadow_ok = valid & (box_mask >= 0.20) & (box_mask <= 0.90)
    if not np.any(shadow_ok):
        shadow_ok = valid & (box_mask >= 0.08)
    if not np.any(shadow_ok):
        ys, xs = np.where(mask_np > 0.5)
        cy = int(np.clip(np.mean(ys), half, h - half)) if len(ys) else h // 2
        cx = int(np.clip(np.mean(xs), half, w - half)) if len(xs) else w // 2
        return cy - half, cx - half, patch_size

    score = box_hf * (1.0 + 0.15 * box_diff)
    score[~shadow_ok] = -1.0
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    y0 = int(np.clip(cy - half, 0, h - patch_size))
    x0 = int(np.clip(cx - half, 0, w - patch_size))
    return y0, x0, patch_size


def _compute_hf_retention(pred_crop: np.ndarray, gt_crop: np.ndarray) -> float:
    """Computes high-frequency Laplacian energy ratio (pred / gt) inside a crop."""
    g_pred = cv2.cvtColor((np.clip(pred_crop, 0, 1) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    g_gt = cv2.cvtColor((np.clip(gt_crop, 0, 1) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    e_pred = float(np.mean(np.abs(cv2.Laplacian(g_pred, cv2.CV_64F))))
    e_gt = float(np.mean(np.abs(cv2.Laplacian(g_gt, cv2.CV_64F))))
    return (e_pred / max(e_gt, 1e-6)) * 100.0


def generate_12_scene_panel(
    dataset: ISTDDataset,
    direct_model: torch.nn.Module,
    illum_model: torch.nn.Module,
    device: torch.device,
    output_path: Path,
    dpi: int = 300,
    scenes: Optional[List[Tuple[str, str]]] = None,
) -> Path:
    """Generates and saves the 12-scene qualitative comparison panel."""
    _configure_matplotlib()
    scene_list = scenes if scenes is not None else PANEL_SCENES
    n_rows = len(scene_list)
    n_cols = 6
    col_titles = [
        "Shadow Input",
        "Shadow Mask",
        "Ground Truth",
        "Direct Regression\n(UNetDirect)",
        "Illumination Map\n(UNetIllum + L_bound)",
        "Error Heatmap\n(Illum. LAB |Δ|)",
    ]

    fig = plt.figure(figsize=(14.8, 25.8))
    gs = GridSpec(
        n_rows,
        n_cols + 1,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.08],
        wspace=0.04,
        hspace=0.10,
        left=0.11,
        right=0.94,
        top=0.925,
        bottom=0.02,
    )

    err_vmax = 45.0
    im_heat = None

    for row_idx, (fname, label) in enumerate(scene_list):
        res = _predict_pair(dataset, fname, direct_model, illum_model, device)
        panels = [
            res["shadow"],
            res["mask"],
            res["gt"],
            res["direct"],
            res["illum"],
            res["err_illum"],
        ]

        for col_idx in range(n_cols):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if col_idx == 1:
                ax.imshow(panels[col_idx], cmap="gray", vmin=0.0, vmax=1.0)
            elif col_idx == 5:
                im_heat = ax.imshow(panels[col_idx], cmap="inferno", vmin=0.0, vmax=err_vmax)
            else:
                ax.imshow(panels[col_idx])

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.6)

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold", pad=8, color="#111111")

            if col_idx == 0:
                ax.set_ylabel(
                    f"{label}\n[{fname}]",
                    fontsize=8.5,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                    color="#1F2937",
                )

            # Annotate quantitative badges on model columns
            if col_idx == 3:
                badge = f"S-RMSE {res['s_rmse_d']:.1f} | SSIM {res['ssim_d']:.3f}"
                ax.text(
                    0.5, 0.03, badge,
                    transform=ax.transAxes,
                    ha="center", va="bottom",
                    fontsize=6.8, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#111827", alpha=0.78, edgecolor="none"),
                )
            elif col_idx == 4:
                badge = f"S-RMSE {res['s_rmse_i']:.1f} | SSIM {res['ssim_i']:.3f}"
                ax.text(
                    0.5, 0.03, badge,
                    transform=ax.transAxes,
                    ha="center", va="bottom",
                    fontsize=6.8, color="#ECFDF5", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#065F46", alpha=0.82, edgecolor="none"),
                )

    # Shared colorbar along right side for LAB error heatmaps
    cax = fig.add_subplot(gs[:, n_cols])
    cbar = fig.colorbar(im_heat, cax=cax)
    cbar.set_label("Per-Pixel CIELAB Error  |ΔL*| + |Δa*| + |Δb*|", fontsize=9.5, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Qualitative Shadow Removal Comparison Across 12 Diverse ISTD Test Scenes",
        fontsize=14,
        fontweight="bold",
        y=0.978,
        color="#111111",
    )
    fig.text(
        0.525, 0.958,
        "Direct Pixel Regression (UNetDirect) vs. Physical Illumination-Map Prediction (UNetIllum + L_bound)",
        ha="center", va="center", fontsize=10, color="#4B5563",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def generate_texture_zoom_figure(
    dataset: ISTDDataset,
    direct_model: torch.nn.Module,
    illum_model: torch.nn.Module,
    device: torch.device,
    output_path: Path,
    dpi: int = 300,
    scenes: Optional[List[Tuple[str, str]]] = None,
    patch_size: int = 72,
) -> Path:
    """
    Generates high-magnification zoomed patches comparing high-frequency texture
    preservation between Direct Regression and Illumination Mapping.
    """
    _configure_matplotlib()
    scene_list = scenes if scenes is not None else TEXTURE_ZOOM_SCENES
    n_rows = len(scene_list)
    n_cols = 4
    col_titles = [
        f"Shadow Input\n({patch_size}×{patch_size} ROI Highlighted)",
        "Ground Truth\n(Zoomed Patch)",
        "Direct Regression\n(Zoomed Patch)",
        "Illumination Map\n(Zoomed Patch)",
    ]

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(12.2, 11.4),
        gridspec_kw={"wspace": 0.08, "hspace": 0.24},
    )

    for row_idx, (fname, surface_label) in enumerate(scene_list):
        res = _predict_pair(dataset, fname, direct_model, illum_model, device)
        y0, x0, ps = _find_best_texture_patch(
            res["gt"], res["mask"], res["err_direct"], res["err_illum"], patch_size=patch_size
        )

        crop_gt = res["gt"][y0 : y0 + ps, x0 : x0 + ps]
        crop_d = res["direct"][y0 : y0 + ps, x0 : x0 + ps]
        crop_i = res["illum"][y0 : y0 + ps, x0 : x0 + ps]

        hf_d = _compute_hf_retention(crop_d, crop_gt)
        hf_i = _compute_hf_retention(crop_i, crop_gt)

        # Column 0: Full shadow input with bright ROI rectangle
        ax0 = axes[row_idx, 0]
        ax0.imshow(res["shadow"])
        rect = patches.Rectangle(
            (x0, y0), ps, ps,
            linewidth=2.0, edgecolor="#EF4444", facecolor="none", linestyle="-",
        )
        ax0.add_patch(rect)
        ax0.set_ylabel(
            f"{surface_label}\n[{fname}]",
            fontsize=9, fontweight="bold", rotation=0, ha="right", va="center", labelpad=10, color="#1F2937",
        )

        # Columns 1-3: Magnified patches (nearest interpolation preserves true pixel sharpness)
        axes[row_idx, 1].imshow(crop_gt, interpolation="nearest")
        axes[row_idx, 2].imshow(crop_d, interpolation="nearest")
        axes[row_idx, 3].imshow(crop_i, interpolation="nearest")

        axes[row_idx, 1].set_xlabel("Reference Texture (100% HF)", fontsize=8, color="#374151")
        axes[row_idx, 2].set_xlabel(
            f"SSIM: {res['ssim_d']:.3f} | S-RMSE: {res['s_rmse_d']:.1f} | HF: {hf_d:.0f}%",
            fontsize=8, color="#991B1B", fontweight="bold",
        )
        axes[row_idx, 3].set_xlabel(
            f"SSIM: {res['ssim_i']:.3f} | S-RMSE: {res['s_rmse_i']:.1f} | HF: {hf_i:.0f}%",
            fontsize=8, color="#065F46", fontweight="bold",
        )

        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            edge_color = "#EF4444" if col_idx > 0 else "#9CA3AF"
            lw = 1.4 if col_idx > 0 else 0.8
            for spine in ax.spines.values():
                spine.set_edgecolor(edge_color)
                spine.set_linewidth(lw)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold", pad=8, color="#111111")

    fig.subplots_adjust(left=0.16, right=0.98, top=0.84, bottom=0.05)
    fig.suptitle(
        "High-Frequency Surface Texture Preservation: Direct Regression vs. Illumination Mapping",
        fontsize=13,
        fontweight="bold",
        y=0.965,
        color="#111111",
    )
    fig.text(
        0.57, 0.925,
        f"Magnified {patch_size}×{patch_size} patches inside cast shadows (HF = High-Frequency Laplacian energy relative to Ground Truth)",
        ha="center", va="center", fontsize=9.2, color="#4B5563",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def generate_visual_panels(
    dataset_root: str = "Datasets/ISTD_Dataset",
    direct_ckpt: str = "checkpoints/direct_best.pth",
    illum_ckpt: str = "checkpoints/illum_best.pth",
    output_dir: str = "figures",
    dpi: int = 300,
    force_cpu: bool = False,
) -> Tuple[Path, Path]:
    """Entry point to generate both panel_12_scenes.png and texture_zoom.png."""
    device = torch.device("cuda" if (torch.cuda.is_available() and not force_cpu) else "cpu")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = ISTDDataset(root_dir=dataset_root, split="test", img_size=(256, 256), augment=False)
    direct_model = build_direct_model(checkpoint_path=direct_ckpt, device=device)
    illum_model = build_illum_model(checkpoint_path=illum_ckpt, device=device)

    panel_path = generate_12_scene_panel(
        dataset, direct_model, illum_model, device, out_dir / "panel_12_scenes.png", dpi=dpi
    )
    zoom_path = generate_texture_zoom_figure(
        dataset, direct_model, illum_model, device, out_dir / "texture_zoom.png", dpi=dpi
    )
    return panel_path, zoom_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gate 4 qualitative comparison panels.")
    parser.add_argument("--dataset_root", type=str, default="Datasets/ISTD_Dataset")
    parser.add_argument("--direct_ckpt", type=str, default="checkpoints/direct_best.pth")
    parser.add_argument("--illum_ckpt", type=str, default="checkpoints/illum_best.pth")
    parser.add_argument("--output_dir", type=str, default="figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    panel_path, zoom_path = generate_visual_panels(
        dataset_root=args.dataset_root,
        direct_ckpt=args.direct_ckpt,
        illum_ckpt=args.illum_ckpt,
        output_dir=args.output_dir,
        dpi=args.dpi,
        force_cpu=args.cpu,
    )
    print(f"Saved 12-scene panel : {panel_path.resolve()}")
    print(f"Saved texture zoom   : {zoom_path.resolve()}")


if __name__ == "__main__":
    main()
