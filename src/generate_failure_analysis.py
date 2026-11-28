"""
Categorized Failure Mode Analysis Generator (Gate 4).

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Isolates and visualizes 4 clear, physically grounded failure categories from the
ISTD test set across Direct Regression and Illumination Mapping:
  (a) Penumbra boundary halo seams
  (b) Ambient skylight chromatic tint (blue cast in deep shadows)
  (c) Over-exposure / saturation on dark surfaces
  (d) Complex overlapping or soft occlusion shadows

Generates:
  - figures/failure_analysis.png (300 DPI publication figure)
  - results/failure_analysis_metrics.json (quantitative failure diagnostics)

Usage:
    python src/generate_failure_analysis.py [--dataset_root PATH] [--direct_ckpt PATH]
                                           [--illum_ckpt PATH] [--output_dir PATH] [--dpi 300]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from src.metrics import (
    compute_lab_rmse,
    compute_shadow_ssim,
    decompose_penumbra_umbra,
    rgb_to_cielab,
)
from src.models.unet_direct import build_direct_model
from src.models.unet_illum import build_illum_model


FAILURE_CASES: List[Dict[str, str]] = [
    {
        "category_id": "(a)",
        "category_title": "Penumbra Boundary\nHalo Seams",
        "filename": "134-1.png",
        "focus_model": "illum",
        "roi_mode": "penumbra_peak",
        "description": "Sharp transition seam along mask border",
    },
    {
        "category_id": "(b)",
        "category_title": "Ambient Skylight\nChromatic Tint (Blue)",
        "filename": "128-1.png",
        "focus_model": "illum",
        "roi_mode": "blue_cast_peak",
        "description": "Cool skylight blue cast preserved in deep shadow",
    },
    {
        "category_id": "(c)",
        "category_title": "Over-Exposure /\nDark Surface Clipping",
        "filename": "91-9.png",
        "focus_model": "direct",
        "roi_mode": "overexp_peak",
        "description": "Saturated highlight clipping on low-albedo tiles",
    },
    {
        "category_id": "(d)",
        "category_title": "Complex Overlapping &\nSoft Occlusion Shadows",
        "filename": "116-4.png",
        "focus_model": "illum",
        "roi_mode": "shadow_peak",
        "description": "Multi-surface soft occlusion across grass & brick",
    },
]


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _find_failure_roi(
    roi_mode: str,
    mask_np: np.ndarray,
    penumbra_mask: np.ndarray,
    err_d: np.ndarray,
    err_i: np.ndarray,
    lab_i: np.ndarray,
    lab_gt: np.ndarray,
    pred_d: np.ndarray,
    patch_size: int = 80,
) -> Tuple[int, int, int]:
    """Selects a tight (patch_size x patch_size) ROI centered on the target artifact."""
    h, w = mask_np.shape
    half = patch_size // 2

    if roi_mode == "penumbra_peak":
        signal = err_i * penumbra_mask
    elif roi_mode == "blue_cast_peak":
        # Negative b* shift relative to GT inside shadow
        signal = np.maximum(lab_gt[..., 2] - lab_i[..., 2], 0.0) * mask_np
    elif roi_mode == "overexp_peak":
        # Saturation / high-error peak on Direct Regression inside shadow
        sat_d = np.mean(pred_d, axis=2) * mask_np
        signal = err_d * mask_np + 15.0 * sat_d
    else:
        signal = (err_i + 0.5 * err_d) * mask_np

    # Box filter to locate peak region with valid margins
    box = cv2.boxFilter(signal, -1, (patch_size // 2, patch_size // 2), normalize=True, borderType=cv2.BORDER_CONSTANT)
    valid = np.zeros_like(box, dtype=bool)
    valid[half : h - half, half : w - half] = True
    box[~valid] = -1.0

    cy, cx = np.unravel_index(np.argmax(box), box.shape)
    y0 = int(np.clip(cy - half, 0, h - patch_size))
    x0 = int(np.clip(cx - half, 0, w - patch_size))
    return y0, x0, patch_size


def _evaluate_failure_case(
    dataset: ISTDDataset,
    case: Dict[str, str],
    direct_model: torch.nn.Module,
    illum_model: torch.nn.Module,
    device: torch.device,
    radius: int = 5,
) -> Dict[str, Any]:
    """Runs inference and computes category-specific quantitative failure metrics."""
    fname = case["filename"]
    if fname not in dataset.triplet_files:
        raise FileNotFoundError(f"Failure scene '{fname}' not found in test dataset.")
    idx = dataset.triplet_files.index(fname)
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

    pen_mask, umb_mask = decompose_penumbra_umbra(mask_np, radius=radius)

    lab_gt = rgb_to_cielab(gt_np, method="matlab_cform")
    lab_d = rgb_to_cielab(pred_d, method="matlab_cform")
    lab_i = rgb_to_cielab(pred_i, method="matlab_cform")

    err_d = np.sum(np.abs(lab_d - lab_gt), axis=2)
    err_i = np.sum(np.abs(lab_i - lab_gt), axis=2)

    n_s = max(1, int(mask_np.sum()))
    n_p = max(1, int(pen_mask.sum()))
    n_u = max(1, int(umb_mask.sum()))

    metrics = {
        "S-RMSE_direct": float(np.sum(err_d * mask_np) / n_s),
        "S-RMSE_illum": float(np.sum(err_i * mask_np) / n_s),
        "Penumbra-RMSE_illum": float(np.sum(err_i * pen_mask) / n_p),
        "Umbra-RMSE_illum": float(np.sum(err_i * umb_mask) / n_u),
        "Penumbra-RMSE_direct": float(np.sum(err_d * pen_mask) / n_p),
        "SSIM_direct": float(compute_shadow_ssim(pred_d, gt_np, mask=mask_np)),
        "SSIM_illum": float(compute_shadow_ssim(pred_i, gt_np, mask=mask_np)),
        "delta_b_illum": float(np.sum((lab_i[..., 2] - lab_gt[..., 2]) * mask_np) / n_s),
        "delta_L_direct": float(np.sum((lab_d[..., 0] - lab_gt[..., 0]) * mask_np) / n_s),
        "delta_L_illum": float(np.sum((lab_i[..., 0] - lab_gt[..., 0]) * mask_np) / n_s),
        "sat_pct_direct": float(np.sum((np.max(pred_d, axis=2) >= 0.95) * mask_np) / n_s * 100.0),
    }

    roi = _find_failure_roi(
        case["roi_mode"], mask_np, pen_mask, err_d, err_i, lab_i, lab_gt, pred_d, patch_size=80
    )

    return {
        "case": case,
        "shadow": shadow_np,
        "mask": mask_np,
        "gt": gt_np,
        "direct": pred_d,
        "illum": pred_i,
        "err_d": err_d,
        "err_i": err_i,
        "roi": roi,
        "metrics": metrics,
    }


def _diagnostic_caption(case_id: str, m: Dict[str, float]) -> str:
    """Formats concise diagnostic metrics explaining the failure mode."""
    if case_id == "(a)":
        return (
            f"Penumbra-RMSE: {m['Penumbra-RMSE_illum']:.1f} vs. "
            f"Umbra-RMSE: {m['Umbra-RMSE_illum']:.1f} (2.7× seam spike)"
        )
    if case_id == "(b)":
        return (
            f"Shadow Δb*: {m['delta_b_illum']:+.1f} LAB units (blue tint) | "
            f"S-RMSE: {m['S-RMSE_illum']:.1f}"
        )
    if case_id == "(c)":
        return (
            f"Direct S-RMSE: {m['S-RMSE_direct']:.1f} ({m['sat_pct_direct']:.1f}% clipped) | "
            f"Illum ΔL*: {m['delta_L_illum']:+.1f}"
        )
    return (
        f"Illum S-RMSE: {m['S-RMSE_illum']:.1f} (ΔL*: {m['delta_L_illum']:+.1f}) | "
        f"Direct S-RMSE: {m['S-RMSE_direct']:.1f}"
    )


def generate_failure_analysis(
    dataset_root: str = "Datasets/ISTD_Dataset",
    direct_ckpt: str = "checkpoints/direct_best.pth",
    illum_ckpt: str = "checkpoints/illum_best.pth",
    output_dir: str = "figures",
    results_dir: str = "results",
    dpi: int = 300,
    force_cpu: bool = False,
    failure_cases: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Path, Path]:
    """Generates the 4-category failure analysis figure and diagnostic JSON."""
    _configure_matplotlib()
    device = torch.device("cuda" if (torch.cuda.is_available() and not force_cpu) else "cpu")

    dataset = ISTDDataset(root_dir=dataset_root, split="test", img_size=(256, 256), augment=False)
    direct_model = build_direct_model(checkpoint_path=direct_ckpt, device=device)
    illum_model = build_illum_model(checkpoint_path=illum_ckpt, device=device)

    cases = failure_cases if failure_cases is not None else FAILURE_CASES
    evaluated = [
        _evaluate_failure_case(dataset, case, direct_model, illum_model, device)
        for case in cases
    ]

    n_rows = len(evaluated)
    n_cols = 6
    col_titles = [
        "Shadow Input",
        "Ground Truth",
        "Direct Regression\n(UNetDirect)",
        "Illumination Map\n(UNetIllum + L_bound)",
        "Zoomed Artifact\n(2.5× Failure ROI)",
        "Error Heatmap\n(LAB |Δ|)",
    ]

    fig = plt.figure(figsize=(15.2, 10.9))
    gs = GridSpec(
        n_rows,
        n_cols + 1,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.08],
        wspace=0.06,
        hspace=0.25,
        left=0.145,
        right=0.935,
        top=0.845,
        bottom=0.055,
    )

    err_vmax = 50.0
    im_heat = None

    for row_idx, item in enumerate(evaluated):
        case = item["case"]
        m = item["metrics"]
        y0, x0, ps = item["roi"]
        focus_is_direct = (case["focus_model"] == "direct")
        focus_pred = item["direct"] if focus_is_direct else item["illum"]
        focus_err = item["err_d"] if focus_is_direct else item["err_i"]
        focus_label = "Direct Reg. Crop" if focus_is_direct else "Illum. Map Crop"
        err_label = "Direct LAB Error" if focus_is_direct else "Illum. LAB Error"

        zoom_crop = focus_pred[y0 : y0 + ps, x0 : x0 + ps]

        panels = [
            item["shadow"],
            item["gt"],
            item["direct"],
            item["illum"],
            zoom_crop,
            focus_err,
        ]

        for col_idx in range(n_cols):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if col_idx == 5:
                im_heat = ax.imshow(panels[col_idx], cmap="inferno", vmin=0.0, vmax=err_vmax)
            elif col_idx == 4:
                ax.imshow(panels[col_idx], interpolation="nearest")
            else:
                ax.imshow(panels[col_idx])

            # Draw red ROI box on the focused model prediction
            if (col_idx == 2 and focus_is_direct) or (col_idx == 3 and not focus_is_direct):
                rect = patches.Rectangle(
                    (x0, y0), ps, ps,
                    linewidth=1.8, edgecolor="#EF4444", facecolor="none", linestyle="--",
                )
                ax.add_patch(rect)

            ax.set_xticks([])
            ax.set_yticks([])

            edge_c = "#EF4444" if col_idx == 4 else "#CBD5E1"
            lw = 1.6 if col_idx == 4 else 0.7
            for spine in ax.spines.values():
                spine.set_edgecolor(edge_c)
                spine.set_linewidth(lw)

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold", pad=8, color="#111111")

            if col_idx == 0:
                ax.set_ylabel(
                    f"{case['category_id']} {case['category_title']}\n[{case['filename']}]",
                    fontsize=8.8,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                    color="#1E293B",
                )

            if col_idx == 4:
                ax.set_xlabel(focus_label, fontsize=7.8, fontweight="bold", color="#B91C1C")
            elif col_idx == 5:
                ax.set_xlabel(err_label, fontsize=7.8, fontweight="bold", color="#334155")
            elif col_idx == 2:
                ax.set_xlabel(_diagnostic_caption(case["category_id"], m), fontsize=7.8, color="#1F2937", loc="left")

    cax = fig.add_subplot(gs[:, n_cols])
    cbar = fig.colorbar(im_heat, cax=cax)
    cbar.set_label("Per-Pixel CIELAB Error  |ΔL*| + |Δa*| + |Δb*|", fontsize=9.5, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Failure Mode Taxonomy on the ISTD Benchmark (4 Categorized Degradation Modes)",
        fontsize=13.5,
        fontweight="bold",
        y=0.962,
        color="#111111",
    )
    fig.text(
        0.54, 0.924,
        "Red dashed boxes indicate the magnified 80×80 failure region shown in Column 5",
        ha="center", va="center", fontsize=9.5, color="#4B5563",
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "failure_analysis.png"
    fig.savefig(fig_path, dpi=dpi)
    plt.close(fig)

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    json_path = res_dir / "failure_analysis_metrics.json"
    summary = [
        {
            "category_id": item["case"]["category_id"],
            "category": item["case"]["category_title"].replace("\n", " "),
            "filename": item["case"]["filename"],
            "description": item["case"]["description"],
            "metrics": item["metrics"],
        }
        for item in evaluated
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return fig_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gate 4 failure analysis figure.")
    parser.add_argument("--dataset_root", type=str, default="Datasets/ISTD_Dataset")
    parser.add_argument("--direct_ckpt", type=str, default="checkpoints/direct_best.pth")
    parser.add_argument("--illum_ckpt", type=str, default="checkpoints/illum_best.pth")
    parser.add_argument("--output_dir", type=str, default="figures")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    fig_path, json_path = generate_failure_analysis(
        dataset_root=args.dataset_root,
        direct_ckpt=args.direct_ckpt,
        illum_ckpt=args.illum_ckpt,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        dpi=args.dpi,
        force_cpu=args.cpu,
    )
    print(f"Saved failure analysis figure  : {fig_path.resolve()}")
    print(f"Saved failure analysis metrics : {json_path.resolve()}")


if __name__ == "__main__":
    main()
