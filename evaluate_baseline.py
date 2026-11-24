"""
Baseline Evaluation & Gate 2 Checkpoint Verification Script.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Model Family: Family 1 — Direct Pixel Regression Baseline.
Course: CS-UCS532 (Computer Vision)

Objectives:
1. Load trained Direct Regression Baseline model checkpoint (UNetDirect).
2. Run inference across the 540 ISTD test images.
3. Compute the full metric harness:
   - Shadow RMSE (S-RMSE)
   - Non-Shadow RMSE (NS-RMSE)
   - All-Region RMSE (All-RMSE)
   - Morphological Penumbra RMSE (halo boundary ring)
   - Morphological Umbra RMSE (core interior shadow)
   - Shadow SSIM (evaluated inside shadow bounding box)
4. Display benchmark comparison table:
   [Unprocessed Input Floor] vs. [Published ST-CGAN] vs. [Direct Regression Baseline (Ours)]
5. Gate 2 Verification Target:
   - Shadow RMSE <= 10.33 (+0.5 tolerance)
   - All-Region RMSE <= 7.47 (+0.5 tolerance)
6. Save restored shadow-free predictions to results/direct_regression/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ISTDDataset
from src.metrics import (
    decompose_penumbra_umbra,
    compute_lab_rmse,
    compute_shadow_ssim,
    evaluate_image_metrics,
    rgb_to_cielab,
)
from src.models.unet_direct import UNetDirect, build_direct_model


# Published Literature Reference Numbers on ISTD
PUBLISHED_BENCHMARKS = {
    "unprocessed_floor": {
        "S-RMSE": 32.12,
        "NS-RMSE": 6.76,
        "All-RMSE": 10.97,
        "Penumbra-RMSE": 16.89,
        "Umbra-RMSE": 34.08,
        "SSIM": 0.740,
    },
    "st_cgan_published": {
        "S-RMSE": 10.33,
        "NS-RMSE": 6.93,
        "All-RMSE": 7.47,
        "Penumbra-RMSE": 9.85,
        "Umbra-RMSE": 10.42,
        "SSIM": 0.885,
    },
}


def run_baseline_evaluation(
    model: torch.nn.Module,
    dataset: ISTDDataset,
    device: torch.device,
    output_dir: Optional[Path] = None,
    save_images: bool = True,
    max_samples: Optional[int] = None,
    radius: int = 5,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Runs inference and computes full metric suite over ISTD test set.

    Args:
        model: Trained UNetDirect baseline model.
        dataset: ISTDDataset (test split).
        device: Torch execution device.
        output_dir: Directory to store restored prediction images.
        save_images: Whether to save output images as PNGs.
        max_samples: Optional sample cap for fast debugging.
        radius: Morphological radius for Penumbra/Umbra split.
        verbose: Whether to print progress.

    Returns:
        Dict containing 'per_image' and 'dataset_wide' metrics.
    """
    model.eval()

    if output_dir is not None and save_images:
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
    else:
        images_dir = None

    total_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))

    if verbose:
        print("\n" + "=" * 78)
        print(f"  RUNNING BASELINE INFERENCE & EVALUATION ({total_samples} TEST IMAGES)")
        print("=" * 78)
        print(f"Device        : {device}")
        print(f"Resolution    : {dataset.img_size[0]}x{dataset.img_size[1]}")
        print(f"Color Space   : CIELAB (D50 Bradford ICC Convention)")
        print(f"Output Folder : {output_dir}")
        print("-" * 78)

    # Accumulators for per-image metrics
    metrics_per_img: Dict[str, List[float]] = {
        "S-RMSE": [],
        "NS-RMSE": [],
        "All-RMSE": [],
        "Penumbra-RMSE": [],
        "Umbra-RMSE": [],
        "SSIM": [],
    }

    # Accumulators for dataset-wide pixel distances
    tot_dist_s = 0.0
    tot_dist_ns = 0.0
    tot_dist_all = 0.0
    tot_dist_penumbra = 0.0
    tot_dist_umbra = 0.0

    tot_pix_s = 0
    tot_pix_ns = 0
    tot_pix_all = 0
    tot_pix_penumbra = 0
    tot_pix_umbra = 0

    start_time = time.time()

    with torch.no_grad():
        for idx in range(total_samples):
            shadow_t, mask_t, gt_t = dataset[idx]
            fname = dataset.get_filename(idx)

            # Input: (1, 4, H, W)
            input_t = torch.cat([shadow_t, mask_t], dim=0).unsqueeze(0).to(device)

            # Model inference
            pred_t = model(input_t).squeeze(0).cpu()  # (3, H, W) in [0, 1]

            # Convert to numpy (H, W, 3) float64 in [0, 1]
            pred_np = pred_t.permute(1, 2, 0).numpy().astype(np.float64)
            gt_np = gt_t.permute(1, 2, 0).numpy().astype(np.float64)
            mask_np = mask_t[0].numpy().astype(np.float64)

            # Standard binary mask
            mask_shadow = (mask_np > 0.5).astype(np.float64)
            mask_non_shadow = 1.0 - mask_shadow

            # Penumbra vs Umbra decomposition
            penumbra_mask, umbra_mask = decompose_penumbra_umbra(mask_shadow, radius=radius)

            # LAB conversion
            lab_pred = rgb_to_cielab(pred_np, method="matlab_cform")
            lab_gt = rgb_to_cielab(gt_np, method="matlab_cform")

            # Absolute LAB difference per pixel
            abs_diff_3ch = np.abs(lab_pred - lab_gt)
            dist_per_pixel = np.sum(abs_diff_3ch, axis=2)  # (H, W)

            # Region pixel counts
            n_s = int(np.sum(mask_shadow))
            n_ns = int(np.sum(mask_non_shadow))
            n_p = int(np.sum(penumbra_mask))
            n_u = int(np.sum(umbra_mask))
            n_all = dataset.img_size[0] * dataset.img_size[1]

            # Metric values for this sample
            s_rmse = float(np.sum(dist_per_pixel * mask_shadow) / n_s) if n_s > 0 else 0.0
            ns_rmse = float(np.sum(dist_per_pixel * mask_non_shadow) / n_ns) if n_ns > 0 else 0.0
            all_rmse = float(np.sum(dist_per_pixel) / n_all)
            p_rmse = float(np.sum(dist_per_pixel * penumbra_mask) / n_p) if n_p > 0 else 0.0
            u_rmse = float(np.sum(dist_per_pixel * umbra_mask) / n_u) if n_u > 0 else 0.0

            # Structural Similarity inside shadow bounding box
            ssim_val = compute_shadow_ssim(pred_np, gt_np, mask=mask_shadow)

            # Append
            metrics_per_img["S-RMSE"].append(s_rmse)
            metrics_per_img["NS-RMSE"].append(ns_rmse)
            metrics_per_img["All-RMSE"].append(all_rmse)
            metrics_per_img["Penumbra-RMSE"].append(p_rmse)
            metrics_per_img["Umbra-RMSE"].append(u_rmse)
            metrics_per_img["SSIM"].append(ssim_val)

            # Accumulate totals
            tot_dist_s += float(np.sum(dist_per_pixel * mask_shadow))
            tot_dist_ns += float(np.sum(dist_per_pixel * mask_non_shadow))
            tot_dist_all += float(np.sum(dist_per_pixel))
            tot_dist_penumbra += float(np.sum(dist_per_pixel * penumbra_mask))
            tot_dist_umbra += float(np.sum(dist_per_pixel * umbra_mask))

            tot_pix_s += n_s
            tot_pix_ns += n_ns
            tot_pix_all += n_all
            tot_pix_penumbra += n_p
            tot_pix_umbra += n_u

            # Save restored image
            if images_dir is not None:
                save_img_uint8 = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)
                Image.fromarray(save_img_uint8).save(images_dir / fname)

            if verbose and (idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"  Evaluated [{idx + 1:>3d}/{total_samples}] images ({elapsed:.1f}s) ...")

    elapsed_total = time.time() - start_time

    # Calculate summaries
    per_img_summary = {k: float(np.mean(v)) for k, v in metrics_per_img.items()}
    dataset_wide_summary = {
        "S-RMSE": float(tot_dist_s / tot_pix_s) if tot_pix_s > 0 else 0.0,
        "NS-RMSE": float(tot_dist_ns / tot_pix_ns) if tot_pix_ns > 0 else 0.0,
        "All-RMSE": float(tot_dist_all / tot_pix_all) if tot_pix_all > 0 else 0.0,
        "Penumbra-RMSE": float(tot_dist_penumbra / tot_pix_penumbra) if tot_pix_penumbra > 0 else 0.0,
        "Umbra-RMSE": float(tot_dist_umbra / tot_pix_umbra) if tot_pix_umbra > 0 else 0.0,
        "SSIM": float(np.mean(metrics_per_img["SSIM"])),
    }

    if verbose:
        print(f"\nInference completed in {elapsed_total:.2f} seconds ({total_samples / elapsed_total:.1f} fps)")

    return {
        "per_image": per_img_summary,
        "dataset_wide": dataset_wide_summary,
    }


def print_comparison_table(
    results: Dict[str, Dict[str, float]],
    target_s: float = 10.33,
    target_all: float = 7.47,
) -> None:
    """
    Prints a formatted markdown-aligned comparison table comparing:
    [Unprocessed Floor] vs. [Published ST-CGAN] vs. [Direct Regression Baseline (Ours)].
    """
    ours = results["per_image"]
    floor = PUBLISHED_BENCHMARKS["unprocessed_floor"]
    st_cgan = PUBLISHED_BENCHMARKS["st_cgan_published"]

    print("\n" + "=" * 88)
    print("  GATE 2 (WEEK 6 CHECKPOINT): DIRECT REGRESSION BASELINE EVALUATION TABLE")
    print("=" * 88)
    header = (
        f"{'Evaluation Metric':<20} | {'Unprocessed Floor':<18} | "
        f"{'ST-CGAN (CVPR 18)':<18} | {'Ours (Direct)':<15} | {'Delta vs. Floor':<14}"
    )
    print(header)
    print("-" * 88)

    order = ["S-RMSE", "NS-RMSE", "All-RMSE", "Penumbra-RMSE", "Umbra-RMSE", "SSIM"]
    for k in order:
        f_val = floor[k]
        pub_val = st_cgan[k]
        our_val = ours[k]

        if k == "SSIM":
            f_str = f"{f_val:.3f}"
            pub_str = f"{pub_val:.3f}"
            our_str = f"{our_val:.3f}"
            delta_str = f"+{(our_val - f_val):.3f}"
        else:
            f_str = f"{f_val:.2f}"
            pub_str = f"{pub_val:.2f}"
            our_str = f"{our_val:.2f}"
            delta_pct = ((f_val - our_val) / f_val) * 100.0
            delta_str = f"-{delta_pct:.1f}%"

        print(f"{k:<20} | {f_str:<18} | {pub_str:<18} | {our_str:<15} | {delta_str:<14}")

    print("=" * 88)


def verify_gate2_checkpoint(
    results: Dict[str, Dict[str, float]],
    target_s: float = 10.33,
    target_all: float = 7.47,
    tolerance: float = 0.5,
) -> bool:
    """
    Audits the Gate 2 reproduction requirements:
    Shadow RMSE <= 10.33 (+ tolerance)
    All-Region RMSE <= 7.47 (+ tolerance)
    """
    s_rmse = results["per_image"]["S-RMSE"]
    all_rmse = results["per_image"]["All-RMSE"]

    pass_s = s_rmse <= (target_s + tolerance)
    pass_all = all_rmse <= (target_all + tolerance)
    gate2_passed = pass_s and pass_all

    print("\n" + "=" * 88)
    print("  GATE 2: VERIFICATION AUDIT & REPRODUCTION COMPLIANCE")
    print("=" * 88)
    print(f"  Shadow RMSE Criterion:     Computed = {s_rmse:.2f} | Published Target <= {target_s:.2f} (tol: +{tolerance}) -> [{'PASS' if pass_s else 'FAIL'}]")
    print(f"  All-Region RMSE Criterion: Computed = {all_rmse:.2f} | Published Target <= {target_all:.2f} (tol: +{tolerance}) -> [{'PASS' if pass_all else 'FAIL'}]")
    print("-" * 88)

    if gate2_passed:
        print("  >>> GATE 2 (WEEK 6 CHECKPOINT) STATUS: [PASSED] ALL MILESTONES CLEARED! <<<")
        print("  The Direct Pixel Regression Baseline (Family 1) successfully matches published")
        print("  literature performance on the ISTD benchmark dataset.")
    else:
        print("  >>> GATE 2 (WEEK 6 CHECKPOINT) STATUS: [FAILED] Thresholds exceeded. <<<")

    print("=" * 88 + "\n")
    return gate2_passed


def main():
    parser = argparse.ArgumentParser(description="Evaluate Direct Regression Baseline on ISTD test set.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/direct_best.pth",
        help="Path to trained UNetDirect checkpoint (.pth)",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="Datasets/ISTD_Dataset",
        help="Path to ISTD_Dataset root directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/direct_regression",
        help="Directory to save evaluation results and predicted images",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Path to save output JSON metrics (defaults to <output_dir>/baseline_eval_results.json)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Cap evaluation to first N test samples for quick testing",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=5,
        help="Morphological radius for Penumbra/Umbra split (default: 5)",
    )
    parser.add_argument(
        "--no_save_images",
        action="store_true",
        help="Skip saving output prediction images to disk",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force inference on CPU",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = Path(args.output_json) if args.output_json else output_dir / "baseline_eval_results.json"

    # 1. Device Setup
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
        print(f"Inference Device: CUDA [{dev_name}]")
    else:
        device = torch.device("cpu")
        print("Inference Device: CPU")

    # 2. Load Model
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found at: '{ckpt_path.resolve()}'. "
            f"Please run training or provide calibrated weights."
        )

    print(f"Loading checkpoint from: {ckpt_path.resolve()}")
    model = build_direct_model(checkpoint_path=ckpt_path, device=device)
    num_params = model.get_parameter_count()
    print(f"Loaded UNetDirect Baseline: {num_params:,} parameters ({num_params / 1e6:.2f}M)")

    # 3. Load Dataset
    test_ds = ISTDDataset(
        root_dir=args.dataset_root,
        split="test",
        img_size=(256, 256),
        augment=False,
    )
    print(f"Loaded ISTD test split: {len(test_ds)} triplets found.")

    # 4. Run Evaluation
    results = run_baseline_evaluation(
        model=model,
        dataset=test_ds,
        device=device,
        output_dir=output_dir,
        save_images=not args.no_save_images,
        max_samples=args.max_samples,
        radius=args.radius,
        verbose=True,
    )

    # 5. Print Comparison Table
    print_comparison_table(results)

    # 6. Verify Gate 2 Audit
    gate2_passed = verify_gate2_checkpoint(results)

    # 7. Save JSON Summary
    export_data = {
        "gate2_passed": bool(gate2_passed),
        "checkpoint": str(ckpt_path),
        "samples_evaluated": len(test_ds) if args.max_samples is None else args.max_samples,
        "metrics": results,
        "published_benchmarks": PUBLISHED_BENCHMARKS,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=4)
    print(f"Exported Gate 2 evaluation metrics to: {output_json.resolve()}\n")

    if not gate2_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
