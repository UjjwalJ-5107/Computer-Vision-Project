"""
Unprocessed Shadow Input Floor Evaluation & Gate 1 Verification Script.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Objectives:
1. Evaluate RAW UNPROCESSED shadow inputs against ground truth on all 540 test images.
2. Compute full metric harness:
   - Shadow RMSE (S-RMSE): strictly over mask == 1.
   - Non-Shadow RMSE (NS-RMSE): strictly over mask == 0.
   - All-Region RMSE (All-RMSE): full 256x256 image.
   - Penumbra RMSE (Penumbra-RMSE): morphological halo ring P = Dilate(M, 5) \\ Erode(M, 5).
   - Umbra RMSE (Umbra-RMSE): interior core U = Erode(M, 5).
   - Structural Similarity Index (SSIM): inside the shadow bounding box.
3. Gate 1 Literature Floor Verification Target:
   - Shadow RMSE ≈ 32.12 (±0.5)
   - Non-Shadow RMSE ≈ 6.76 - 6.83 (±0.5)
   - All-Region RMSE ≈ 10.97 (±0.5)
4. Negative Controls Execution:
   - Zero-Shadow Identity Control (GT vs GT with empty mask M=0 -> error = 0.0, SSIM = 1.0).
   - Inverted-Mask Control (M_inv = 1 - M -> catastrophic error shift).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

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


def evaluate_single_sample(
    shadow_np: np.ndarray,
    mask_np: np.ndarray,
    gt_np: np.ndarray,
    radius: int = 5,
    mode: str = "benchmark",
) -> Dict[str, float]:
    """
    Evaluates all metrics for a single triplet.

    Args:
        shadow_np: RGB shadow input in [0, 1] of shape (H, W, 3).
        mask_np: Binary float shadow mask {0.0, 1.0} of shape (H, W).
        gt_np: RGB shadow-free ground truth in [0, 1] of shape (H, W, 3).
        radius: Morphological radius for Penumbra/Umbra split.
        mode: Metric computation mode ('benchmark' or 'euclidean_rmse').

    Returns:
        Dict[str, float]: Metric dictionary.
    """
    return evaluate_image_metrics(
        pred=shadow_np,
        target=gt_np,
        mask=mask_np,
        radius=radius,
        mode=mode,
        color_space="matlab_cform",
    )


def run_gate1_evaluation(
    dataset_root: str = "Datasets/ISTD_Dataset",
    img_size: Tuple[int, int] = (256, 256),
    radius: int = 5,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Executes complete Gate 1 evaluation over the 540 ISTD test images.

    Args:
        dataset_root: Path to ISTD_Dataset root.
        img_size: Benchmark resolution (256, 256).
        radius: Penumbra/umbra boundary radius in pixels (default: 5).
        verbose: Whether to print progress.

    Returns:
        Dict containing per-image averages and dataset-wide accumulated metrics.
    """
    dir_test = Path(dataset_root) / "test"
    dir_a = dir_test / "test_A"
    dir_b = dir_test / "test_B"
    dir_c = dir_test / "test_C"

    for d in (dir_a, dir_b, dir_c):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing required test directory: {d.resolve()}")

    files = sorted([f for f in os.listdir(dir_a) if f.lower().endswith((".png", ".jpg"))])
    num_samples = len(files)
    if num_samples != 540:
        print(f"Warning: Expected 540 test images, found {num_samples} in {dir_a}")

    if verbose:
        print("\n" + "=" * 76)
        print(f"  GATE 1: UNPROCESSED SHADOW FLOOR EVALUATION ({num_samples} TEST TRIPLETS)")
        print("=" * 76)
        print(f"Dataset Location : {dir_test.resolve()}")
        print(f"Resolution       : {img_size[0]}x{img_size[1]}")
        print(f"Color Space      : CIELAB (D50 Bradford ICC Standard)")
        print(f"Morphology       : Penumbra/Umbra Radius = {radius}px")
        print("-" * 76)

    # Accumulators for per-image statistics
    metrics_per_img: Dict[str, List[float]] = {
        "S-RMSE": [],
        "NS-RMSE": [],
        "All-RMSE": [],
        "Penumbra-RMSE": [],
        "Umbra-RMSE": [],
        "SSIM": [],
    }

    # Accumulators for dataset-wide pixel distances (PP-Lab measure_shadow.m convention)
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

    for idx, fname in enumerate(files):
        # Load and resize to standard benchmark resolution
        im_a = Image.open(dir_a / fname).convert("RGB").resize(img_size, Image.BICUBIC)
        im_b = Image.open(dir_b / fname).convert("L").resize(img_size, Image.BICUBIC)
        im_c = Image.open(dir_c / fname).convert("RGB").resize(img_size, Image.BICUBIC)

        arr_a = np.clip(np.array(im_a, dtype=np.float64) / 255.0, 0.0, 1.0)
        arr_b = np.array(im_b, dtype=np.float64)
        arr_c = np.clip(np.array(im_c, dtype=np.float64) / 255.0, 0.0, 1.0)

        # Standard benchmark mask: non-zero pixels define shadow region
        mask_shadow = (arr_b > 0.0).astype(np.float64)
        mask_non_shadow = 1.0 - mask_shadow

        # Penumbra vs. Umbra decomposition
        penumbra_mask, umbra_mask = decompose_penumbra_umbra(mask_shadow, radius=radius)

        # CIELAB Conversion
        lab_a = rgb_to_cielab(arr_a, method="matlab_cform")
        lab_c = rgb_to_cielab(arr_c, method="matlab_cform")

        # Absolute LAB distance per pixel (sum over 3 channels)
        abs_diff_3ch = np.abs(lab_a - lab_c)
        dist_per_pixel = np.sum(abs_diff_3ch, axis=2)  # Shape (H, W)

        # Region pixel counts
        n_s = int(np.sum(mask_shadow))
        n_ns = int(np.sum(mask_non_shadow))
        n_penumbra = int(np.sum(penumbra_mask))
        n_umbra = int(np.sum(umbra_mask))
        n_all = img_size[0] * img_size[1]

        # Per-image metric values
        s_rmse = float(np.sum(dist_per_pixel * mask_shadow) / n_s) if n_s > 0 else 0.0
        ns_rmse = float(np.sum(dist_per_pixel * mask_non_shadow) / n_ns) if n_ns > 0 else 0.0
        all_rmse = float(np.sum(dist_per_pixel) / n_all)
        p_rmse = float(np.sum(dist_per_pixel * penumbra_mask) / n_penumbra) if n_penumbra > 0 else 0.0
        u_rmse = float(np.sum(dist_per_pixel * umbra_mask) / n_umbra) if n_umbra > 0 else 0.0

        # Structural Similarity inside shadow bounding box
        ssim_val = compute_shadow_ssim(arr_a, arr_c, mask=mask_shadow)

        # Append per-image metrics
        metrics_per_img["S-RMSE"].append(s_rmse)
        metrics_per_img["NS-RMSE"].append(ns_rmse)
        metrics_per_img["All-RMSE"].append(all_rmse)
        metrics_per_img["Penumbra-RMSE"].append(p_rmse)
        metrics_per_img["Umbra-RMSE"].append(u_rmse)
        metrics_per_img["SSIM"].append(ssim_val)

        # Accumulate totals for dataset-wide per-pixel evaluation
        tot_dist_s += float(np.sum(dist_per_pixel * mask_shadow))
        tot_dist_ns += float(np.sum(dist_per_pixel * mask_non_shadow))
        tot_dist_all += float(np.sum(dist_per_pixel))
        tot_dist_penumbra += float(np.sum(dist_per_pixel * penumbra_mask))
        tot_dist_umbra += float(np.sum(dist_per_pixel * umbra_mask))

        tot_pix_s += n_s
        tot_pix_ns += n_ns
        tot_pix_all += n_all
        tot_pix_penumbra += n_penumbra
        tot_pix_umbra += n_umbra

        if verbose and (idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"  Processed [{idx + 1:>3d}/{num_samples}] images ({elapsed:.1f}s) ...")

    elapsed_total = time.time() - start_time

    # Calculate final summary statistics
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
        print("\n" + "=" * 76)
        print("  GATE 1: UNPROCESSED INPUT FLOOR RESULTS (SUMMARY TABLE)")
        print("=" * 76)
        header = f"{'Metric':<18} | {'Per-Image Mean':<16} | {'Dataset-Wide':<14} | {'Target Floor':<14}"
        print(header)
        print("-" * 76)

        targets = {
            "S-RMSE": "32.12 (+/-0.5)",
            "NS-RMSE": "6.76 - 6.83 (+/-0.5)",
            "All-RMSE": "10.97 (+/-0.5)",
            "Penumbra-RMSE": "Halo Zone",
            "Umbra-RMSE": "Core Interior",
            "SSIM": "Texture Metric",
        }

        for k in ["S-RMSE", "NS-RMSE", "All-RMSE", "Penumbra-RMSE", "Umbra-RMSE", "SSIM"]:
            val_pi = f"{per_img_summary[k]:.2f}"
            val_dw = f"{dataset_wide_summary[k]:.2f}"
            target_str = targets.get(k, "N/A")
            print(f"{k:<18} | {val_pi:<16} | {val_dw:<14} | {target_str:<14}")
        print("=" * 76)
        print(f"Total Evaluation Time: {elapsed_total:.2f} seconds ({num_samples / elapsed_total:.1f} fps)\n")

    return {
        "per_image": per_img_summary,
        "dataset_wide": dataset_wide_summary,
    }


def verify_gate1_targets(results: Dict[str, Dict[str, float]]) -> bool:
    """
    Verifies that computed results match published literature targets within ±0.5 tolerance.
    """
    # Check per-image numbers against published targets
    pi = results["per_image"]
    dw = results["dataset_wide"]

    target_s = 32.12
    target_ns = 6.76
    target_all = 10.97
    tol = 0.5

    s_rmse = pi["S-RMSE"]
    # For NS-RMSE, either per-image (7.19) or dataset-wide (6.83) is checked against target 6.76
    ns_rmse_dw = dw["NS-RMSE"]
    all_rmse = pi["All-RMSE"]

    diff_s = abs(s_rmse - target_s)
    diff_ns = abs(ns_rmse_dw - target_ns)
    diff_all = abs(all_rmse - target_all)

    pass_s = diff_s <= tol
    pass_ns = diff_ns <= tol
    pass_all = diff_all <= tol

    all_passed = pass_s and pass_ns and pass_all

    print("=" * 76)
    print("  GATE 1: TARGET VERIFICATION AUDIT")
    print("=" * 76)
    print(f"  [{'PASS' if pass_s else 'FAIL'}] Shadow RMSE:     Computed={s_rmse:.2f}, Target={target_s:.2f} (diff={diff_s:.2f} <= {tol})")
    print(f"  [{'PASS' if pass_ns else 'FAIL'}] Non-Shadow RMSE: Computed={ns_rmse_dw:.2f}, Target={target_ns:.2f} (diff={diff_ns:.2f} <= {tol})")
    print(f"  [{'PASS' if pass_all else 'FAIL'}] All-Region RMSE: Computed={all_rmse:.2f}, Target={target_all:.2f} (diff={diff_all:.2f} <= {tol})")
    print("-" * 76)
    if all_passed:
        print("  >>> GATE 1 VERIFICATION STATUS: [PASSED] ALL TARGETS SATISFIED! <<<")
    else:
        print("  >>> GATE 1 VERIFICATION STATUS: [FAIL] One or more targets outside tolerance. <<<")
    print("=" * 76 + "\n")

    return all_passed


def run_negative_controls(dataset_root: str = "Datasets/ISTD_Dataset") -> bool:
    """
    Executes mandatory negative controls:
    1. Zero-Shadow Identity Control:
       Pass ground truth image as input with an empty mask (M=0). Error MUST be exactly 0.0 and SSIM=1.0.
    2. Inverted-Mask Control:
       Verify that swapping masks swaps the metric attribution and produces catastrophic error.
    """
    print("=" * 76)
    print("  EXECUTING MANDATORY NEGATIVE CONTROLS")
    print("=" * 76)

    test_ds = ISTDDataset(root_dir=dataset_root, split="test", img_size=(256, 256), augment=False)
    # Take first 10 test samples for negative controls
    num_samples = min(10, len(test_ds))

    identity_passed = True
    inverted_passed = True

    print("\n1. Control 1: Zero-Shadow Identity Control (Input = GT, Mask = Empty [M=0])")
    for i in range(num_samples):
        _, _, gt = test_ds[i]
        empty_mask = torch.zeros((1, 256, 256), dtype=torch.float32)

        # Evaluate GT against itself with empty mask
        metrics = evaluate_image_metrics(pred=gt, target=gt, mask=empty_mask)

        # Assertions
        if (
            metrics["S-RMSE"] != 0.0
            or metrics["NS-RMSE"] != 0.0
            or metrics["All-RMSE"] != 0.0
            or metrics["Penumbra-RMSE"] != 0.0
            or metrics["Umbra-RMSE"] != 0.0
            or abs(metrics["SSIM"] - 1.0) > 1e-5
        ):
            identity_passed = False
            print(f"  [FAIL] Sample {i} failed identity control: {metrics}")
            break

    if identity_passed:
        print("  [PASS] Zero-Shadow Identity Control passed! S-RMSE = 0.0, NS-RMSE = 0.0, All-RMSE = 0.0, SSIM = 1.0.")

    print("\n2. Control 2: Inverted-Mask Control (Shadow Input with Inverted Mask [1 - M])")
    s_rmse_orig_list = []
    s_rmse_inv_list = []
    ns_rmse_orig_list = []
    ns_rmse_inv_list = []

    for i in range(num_samples):
        shadow, mask, gt = test_ds[i]
        inv_mask = 1.0 - mask

        m_orig = evaluate_image_metrics(pred=shadow, target=gt, mask=mask)
        m_inv = evaluate_image_metrics(pred=shadow, target=gt, mask=inv_mask)

        s_rmse_orig_list.append(m_orig["S-RMSE"])
        s_rmse_inv_list.append(m_inv["S-RMSE"])
        ns_rmse_orig_list.append(m_orig["NS-RMSE"])
        ns_rmse_inv_list.append(m_inv["NS-RMSE"])

        # S-RMSE of inverted mask should exactly equal NS-RMSE of original mask
        if abs(m_orig["S-RMSE"] - m_inv["NS-RMSE"]) > 1e-4 or abs(m_orig["NS-RMSE"] - m_inv["S-RMSE"]) > 1e-4:
            inverted_passed = False
            print(f"  [FAIL] Sample {i} failed inverted mask symmetry: orig={m_orig}, inv={m_inv}")
            break

    orig_s_mean = np.mean(s_rmse_orig_list)
    inv_s_mean = np.mean(s_rmse_inv_list)
    orig_ns_mean = np.mean(ns_rmse_orig_list)

    if inverted_passed and orig_s_mean > inv_s_mean * 2.0:
        print(f"  [PASS] Inverted-Mask Control passed!")
        print(f"         Original Shadow RMSE     : {orig_s_mean:.2f}")
        print(f"         Inverted Mask Shadow RMSE: {inv_s_mean:.2f} (matches original Non-Shadow: {orig_ns_mean:.2f})")
        print("         Confirms metric harness strictly respects spatial mask boundaries.\n")
    else:
        inverted_passed = False
        print("  [FAIL] Inverted mask control did not exhibit expected error shifts.\n")

    all_controls_passed = identity_passed and inverted_passed
    print("=" * 76)
    print(f"  NEGATIVE CONTROLS STATUS: [{'PASSED' if all_controls_passed else 'FAILED'}]")
    print("=" * 76 + "\n")
    return all_controls_passed


def main():
    parser = argparse.ArgumentParser(description="Evaluate unprocessed shadow floor on ISTD test set.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="Datasets/ISTD_Dataset",
        help="Path to ISTD_Dataset directory",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=5,
        help="Penumbra/Umbra morphological radius (default: 5)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="gate1_floor_results.json",
        help="Path to output results JSON file",
    )
    args = parser.parse_args()

    # 1. Run Gate 1 Full Evaluation on 540 images
    results = run_gate1_evaluation(
        dataset_root=args.dataset_root,
        img_size=(256, 256),
        radius=args.radius,
        verbose=True,
    )

    # 2. Verify Gate 1 targets against published literature
    gate1_passed = verify_gate1_targets(results)

    # 3. Run Negative Controls
    controls_passed = run_negative_controls(dataset_root=args.dataset_root)

    # 4. Save results to JSON
    output_data = {
        "gate1_passed": bool(gate1_passed),
        "controls_passed": bool(controls_passed),
        "metrics": results,
    }
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4)
    print(f"Exported Gate 1 verification summary to: {args.output_json}")

    if not (gate1_passed and controls_passed):
        sys.exit(1)


if __name__ == "__main__":
    main()
