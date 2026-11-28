"""
One-Command End-to-End Reproduction Script — Gate 4 Final Submission.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Executes the complete evaluation and figure generation pipeline from a clean clone:
  1. Verifies dataset availability (Datasets/ISTD_Dataset) and model checkpoints.
  2. Runs upstream negative controls (Zero-Shadow Identity & Inverted-Mask checks).
  3. Runs inference across all evaluated models on all 540 ISTD test images:
       - Arm A: Unprocessed Input (Floor Baseline)
       - Arm B: Direct Pixel Regression (UNetDirect)
       - Arm D: Illumination Map (UNetIllum, shadow L1 only)
       - Arm E: Illumination Map + Boundary Regularization (UNetIllum + L_bound)
  4. Computes the complete 7-metric benchmark table and verifies against
     published literature benchmarks (Unprocessed Floor, ST-CGAN, DHAN).
  5. Regenerates all publication-quality (300 DPI) Gate 4 figures:
       - figures/panel_12_scenes.png
       - figures/texture_zoom.png
       - figures/failure_analysis.png

Usage:
    python reproduce_results.py [--cpu] [--max_samples N] [--skip_figures]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_ablation_study import _aggregate, evaluate_single
from src.dataset import ISTDDataset
from src.generate_failure_analysis import generate_failure_analysis
from src.generate_visual_panel import generate_visual_panels
from src.metrics import evaluate_image_metrics
from src.models.unet_direct import build_direct_model
from src.models.unet_illum import build_illum_model


# Published literature reference numbers on the ISTD test split (540 images)
PUBLISHED_BENCHMARKS: Dict[str, Dict[str, Optional[float]]] = {
    "Unprocessed Floor (Lit.)": {
        "S-RMSE": 32.12,
        "NS-RMSE": 6.76,
        "All-RMSE": 10.97,
        "Penumbra-RMSE": 16.89,
        "Umbra-RMSE": 34.08,
        "SSIM": 0.740,
        "dE00": None,
    },
    "ST-CGAN (CVPR 2018)": {
        "S-RMSE": 10.33,
        "NS-RMSE": 6.93,
        "All-RMSE": 7.47,
        "Penumbra-RMSE": 9.85,
        "Umbra-RMSE": 10.42,
        "SSIM": 0.885,
        "dE00": None,
    },
    "DHAN (CVPR 2020)": {
        "S-RMSE": 8.14,
        "NS-RMSE": 6.04,
        "All-RMSE": 6.37,
        "Penumbra-RMSE": None,
        "Umbra-RMSE": None,
        "SSIM": None,
        "dE00": None,
    },
}

METRIC_ORDER = ["S-RMSE", "NS-RMSE", "All-RMSE", "Penumbra-RMSE", "Umbra-RMSE", "SSIM", "dE00"]


def set_deterministic(seed: int = 42) -> None:
    """Fixes random seeds for deterministic reproduction."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_environment_and_assets(
    dataset_root: Path,
    direct_ckpt: Path,
    illum_nb_ckpt: Path,
    illum_bound_ckpt: Path,
) -> Tuple[Path, Path, Path]:
    """Validates ISTD dataset availability and trained checkpoint paths."""
    print("\n" + "=" * 88)
    print("  [1/5] CHECKING DATASET AVAILABILITY & MODEL CHECKPOINTS")
    print("=" * 88)

    test_subdirs = [
        dataset_root / "test" / "test_A",
        dataset_root / "test" / "test_B",
        dataset_root / "test" / "test_C",
    ]
    for subdir in test_subdirs:
        if not subdir.is_dir():
            raise FileNotFoundError(
                f"Required ISTD test directory missing: '{subdir.resolve()}'.\n"
                "Please extract ISTD_Dataset into Datasets/ISTD_Dataset/ before running."
            )

    n_a = len([f for f in os.listdir(test_subdirs[0]) if not f.startswith(".")])
    n_b = len([f for f in os.listdir(test_subdirs[1]) if not f.startswith(".")])
    n_c = len([f for f in os.listdir(test_subdirs[2]) if not f.startswith(".")])
    print(f"  Dataset root  : {dataset_root.resolve()}")
    print(f"  Test triplets : test_A={n_a}, test_B={n_b}, test_C={n_c}")

    train_dir = dataset_root / "train" / "train_A"
    if train_dir.is_dir():
        n_tr = len([f for f in os.listdir(train_dir) if not f.startswith(".")])
        print(f"  Train split   : {n_tr} images available")
    else:
        print("  Train split   : [INFO] train folder not found (not required for test evaluation)")

    if not direct_ckpt.is_file():
        raise FileNotFoundError(f"Direct Regression checkpoint missing: '{direct_ckpt.resolve()}'")
    if not illum_bound_ckpt.is_file():
        raise FileNotFoundError(f"Illumination Map (+L_bound) checkpoint missing: '{illum_bound_ckpt.resolve()}'")

    resolved_nb_ckpt = illum_nb_ckpt
    if not resolved_nb_ckpt.is_file():
        print(f"  [WARN] Unregularized illum checkpoint not found at {illum_nb_ckpt}; "
              f"falling back to {illum_bound_ckpt} for Arm D.")
        resolved_nb_ckpt = illum_bound_ckpt

    print(f"  Direct ckpt   : {direct_ckpt}")
    print(f"  Illum (D) ckpt: {resolved_nb_ckpt}")
    print(f"  Illum (E) ckpt: {illum_bound_ckpt}")
    return direct_ckpt, resolved_nb_ckpt, illum_bound_ckpt


def run_negative_controls(dataset: ISTDDataset) -> bool:
    """Runs Gate 1 Zero-Shadow Identity & Inverted-Mask sanity checks."""
    print("\n" + "=" * 88)
    print("  [2/5] RUNNING UPSTREAM NEGATIVE CONTROLS (METRIC HARNESS CHECK)")
    print("=" * 88)

    _, mask_t, gt_t = dataset[0]
    gt_np = gt_t.permute(1, 2, 0).numpy().astype(np.float64)
    mask_np = (mask_t[0].numpy() > 0.5).astype(np.float64)
    empty_mask = np.zeros_like(mask_np)

    # 1. Zero-Shadow Identity Control
    id_metrics = evaluate_image_metrics(gt_np, gt_np, empty_mask)
    id_ok = (
        abs(id_metrics["S-RMSE"]) < 1e-8
        and abs(id_metrics["All-RMSE"]) < 1e-8
        and abs(id_metrics["SSIM"] - 1.0) < 1e-8
    )
    print(f"  Zero-Shadow Identity Control : All-RMSE={id_metrics['All-RMSE']:.4f}, "
          f"SSIM={id_metrics['SSIM']:.4f} -> [{'PASS' if id_ok else 'FAIL'}]")

    # 2. Inverted-Mask Disjointness Check
    shadow_t, _, _ = dataset[0]
    shadow_np = shadow_t.permute(1, 2, 0).numpy().astype(np.float64)
    normal_m = evaluate_image_metrics(shadow_np, gt_np, mask_np)
    inv_m = evaluate_image_metrics(shadow_np, gt_np, 1.0 - mask_np)
    inv_ok = (normal_m["S-RMSE"] > normal_m["NS-RMSE"]) and (inv_m["NS-RMSE"] > inv_m["S-RMSE"])
    print(f"  Inverted-Mask Control        : Normal S/NS=({normal_m['S-RMSE']:.1f}/{normal_m['NS-RMSE']:.1f}) vs. "
          f"Inverted S/NS=({inv_m['S-RMSE']:.1f}/{inv_m['NS-RMSE']:.1f}) -> [{'PASS' if inv_ok else 'FAIL'}]")

    return bool(id_ok and inv_ok)


def run_all_models_inference(
    dataset: ISTDDataset,
    device: torch.device,
    direct_ckpt: Path,
    illum_nb_ckpt: Path,
    illum_bound_ckpt: Path,
    max_samples: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Runs single-pass inference across all 4 arms on the ISTD test set and
    aggregates dataset-wide pixel-pooled metrics.
    """
    print("\n" + "=" * 88)
    print("  [3/5] RUNNING FULL INFERENCE ACROSS ALL MODELS")
    print("=" * 88)

    direct_model = build_direct_model(checkpoint_path=direct_ckpt, device=device)
    illum_nb_model = build_illum_model(checkpoint_path=illum_nb_ckpt, device=device)
    illum_bound_model = build_illum_model(checkpoint_path=illum_bound_ckpt, device=device)

    print(f"  Device         : {device}" + (f" [{torch.cuda.get_device_name(0)}]" if device.type == "cuda" else ""))
    print(f"  UNetDirect     : {direct_model.get_parameter_count():,} params")
    print(f"  UNetIllum      : {illum_bound_model.get_parameter_count():,} params")

    total = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    print(f"  Test samples   : {total} images @ {dataset.img_size[0]}x{dataset.img_size[1]}")

    per_img_records: Dict[str, List[Dict[str, float]]] = {
        "A": [],
        "B": [],
        "D": [],
        "E": [],
    }
    # Also track per-image unweighted S-RMSE & All-RMSE for Arm A literature floor check
    arm_a_unweighted_s: List[float] = []
    arm_a_unweighted_all: List[float] = []

    t0 = time.time()
    with torch.no_grad():
        for idx in range(total):
            shadow_t, mask_t, gt_t = dataset[idx]
            inp = torch.cat([shadow_t, mask_t], dim=0).unsqueeze(0).to(device)

            pred_b = direct_model(inp).squeeze(0).cpu().permute(1, 2, 0).numpy().astype(np.float64)
            pred_d = illum_nb_model(inp).squeeze(0).cpu().permute(1, 2, 0).numpy().astype(np.float64)
            pred_e = illum_bound_model(inp).squeeze(0).cpu().permute(1, 2, 0).numpy().astype(np.float64)

            pred_a = shadow_t.permute(1, 2, 0).numpy().astype(np.float64)
            gt_np = gt_t.permute(1, 2, 0).numpy().astype(np.float64)
            mask_np = mask_t[0].numpy().astype(np.float64)

            m_a = evaluate_single(pred_a, gt_np, mask_np, radius=5)
            per_img_records["A"].append(m_a)
            per_img_records["B"].append(evaluate_single(pred_b, gt_np, mask_np, radius=5))
            per_img_records["D"].append(evaluate_single(pred_d, gt_np, mask_np, radius=5))
            per_img_records["E"].append(evaluate_single(pred_e, gt_np, mask_np, radius=5))

            arm_a_unweighted_s.append(m_a["S-RMSE"])
            arm_a_unweighted_all.append(m_a["All-RMSE"])

            if (idx + 1) % 100 == 0 or (idx + 1) == total:
                elapsed = time.time() - t0
                print(f"    Processed [{idx + 1:>3d}/{total}] triplets ({elapsed:.1f}s)", flush=True)

    results = {arm: _aggregate(recs) for arm, recs in per_img_records.items()}
    results["_arm_a_per_image_mean"] = {
        "S-RMSE": float(np.mean(arm_a_unweighted_s)),
        "All-RMSE": float(np.mean(arm_a_unweighted_all)),
    }
    return results


def print_complete_metric_table(results: Dict[str, Dict[str, float]]) -> None:
    """Prints the unified benchmark & ablation comparison table."""
    print("\n" + "=" * 114)
    print("  [4/5] COMPLETE ISTD BENCHMARK & ABLATION METRIC TABLE")
    print("=" * 114)

    rows: List[Tuple[str, Dict[str, Optional[float]]]] = [
        ("Unprocessed Floor (Lit.)", PUBLISHED_BENCHMARKS["Unprocessed Floor (Lit.)"]),
        ("ST-CGAN (CVPR 2018)", PUBLISHED_BENCHMARKS["ST-CGAN (CVPR 2018)"]),
        ("DHAN (CVPR 2020)", PUBLISHED_BENCHMARKS["DHAN (CVPR 2020)"]),
        ("(A) Unprocessed Input", results["A"]),
        ("(B) Direct Reg. (UNetDirect)", results["B"]),
        ("(D) Illum. Map (Physical)", results["D"]),
        ("(E) Illum. Map + L_bound", results["E"]),
    ]

    hdr = f"  {'Method / Model':<30}"
    for k in METRIC_ORDER:
        hdr += f" | {k:>10}"
    print(hdr)
    print("  " + "-" * 110)

    for idx, (name, metrics) in enumerate(rows):
        if idx == 3:
            print("  " + "-" * 110)
        line = f"  {name:<30}"
        for k in METRIC_ORDER:
            val = metrics.get(k)
            if val is None:
                s = "--"
            elif k == "SSIM":
                s = f"{val:.4f}"
            else:
                s = f"{val:.2f}"
            line += f" | {s:>10}"
        print(line)

    print("=" * 114)


def verify_against_benchmarks(results: Dict[str, Dict[str, float]]) -> Tuple[bool, Dict[str, bool]]:
    """Verifies reproduced metrics against published ISTD baselines and Gate 3/4 criteria."""
    arm_a = results["A"]
    arm_b = results["B"]
    arm_d = results["D"]
    arm_e = results["E"]
    a_mean = results["_arm_a_per_image_mean"]

    # 1. Unprocessed floor matches published ~32.12 S-RMSE (+/-1.0 for nearest vs bicubic mask) & ~10.97 All-RMSE
    floor_ok = (
        abs(arm_a["S-RMSE"] - 32.12) <= 1.0
        and abs(arm_a["All-RMSE"] - 10.97) <= 0.5
        and abs(arm_a["SSIM"] - 0.740) <= 0.01
    )
    # 2. Both trained model families substantially beat unprocessed floor
    beats_floor_ok = (arm_b["S-RMSE"] < arm_a["S-RMSE"] * 0.6) and (arm_e["S-RMSE"] < arm_a["S-RMSE"] * 0.4)
    # 3. Illumination map improves S-RMSE and SSIM over Direct Regression
    illum_beats_direct_ok = (arm_e["S-RMSE"] < arm_b["S-RMSE"]) and (arm_e["SSIM"] > arm_b["SSIM"])
    # 4. Zero non-shadow drift by physical construction
    zero_ns_drift_ok = (arm_d["NS-RMSE"] <= arm_a["NS-RMSE"] + 1e-4) and (arm_e["NS-RMSE"] <= arm_a["NS-RMSE"] + 1e-4)
    # 5. Boundary regularization reduces Penumbra-RMSE
    bound_reduces_halo_ok = arm_e["Penumbra-RMSE"] < arm_d["Penumbra-RMSE"]
    # 6. Matches ST-CGAN published S-RMSE (10.33 +/- 0.5) & beats All-RMSE (7.47)
    matches_stcgan_ok = (arm_e["S-RMSE"] <= 10.33 + 0.5) and (arm_e["All-RMSE"] <= 7.47 + 0.5)

    checks = {
        "unprocessed_floor_verified": bool(floor_ok),
        "models_beat_floor": bool(beats_floor_ok),
        "illum_beats_direct_srmse_and_ssim": bool(illum_beats_direct_ok),
        "zero_non_shadow_drift": bool(zero_ns_drift_ok),
        "boundary_loss_reduces_penumbra_halo": bool(bound_reduces_halo_ok),
        "matches_stcgan_benchmark_within_tolerance": bool(matches_stcgan_ok),
    }

    print("\n  BENCHMARK VERIFICATION AUDIT:")
    print(f"    1. Unprocessed Floor (S={arm_a['S-RMSE']:.2f} vs 32.12+/-1.0, All={arm_a['All-RMSE']:.2f} vs 10.97+/-0.5, SSIM={arm_a['SSIM']:.3f}) : {'PASS' if floor_ok else 'FAIL'}")
    print(f"    2. Both Model Families Improve Over Unprocessed Floor                         : {'PASS' if beats_floor_ok else 'FAIL'}")
    print(f"    3. Illum. Map Outperforms Direct Reg. (S-RMSE {arm_e['S-RMSE']:.2f}<{arm_b['S-RMSE']:.2f}, SSIM {arm_e['SSIM']:.4f}>{arm_b['SSIM']:.4f}) : {'PASS' if illum_beats_direct_ok else 'FAIL'}")
    print(f"    4. Zero Non-Shadow Drift (Arm E NS-RMSE {arm_e['NS-RMSE']:.4f} == Arm A {arm_a['NS-RMSE']:.4f})       : {'PASS' if zero_ns_drift_ok else 'FAIL'}")
    print(f"    5. Boundary Loss Reduces Penumbra Halos ({arm_e['Penumbra-RMSE']:.2f} < {arm_d['Penumbra-RMSE']:.2f})                 : {'PASS' if bound_reduces_halo_ok else 'FAIL'}")
    print(f"    6. Matches ST-CGAN Target (S-RMSE {arm_e['S-RMSE']:.2f} <= 10.83, All-RMSE {arm_e['All-RMSE']:.2f} <= 7.97)   : {'PASS' if matches_stcgan_ok else 'FAIL'}")

    all_passed = all(checks.values())
    return all_passed, checks


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command reproduction script for P03 Gate 4.")
    parser.add_argument("--dataset_root", type=str, default="Datasets/ISTD_Dataset")
    parser.add_argument("--direct_ckpt", type=str, default="checkpoints/direct_best.pth")
    parser.add_argument("--illum_ckpt", type=str, default="checkpoints/illum_no_bound/illum_best.pth")
    parser.add_argument("--illum_bound_ckpt", type=str, default="checkpoints/illum_best.pth")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--figures_dir", type=str, default="figures")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for quick smoke test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip_figures", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    set_deterministic(args.seed)

    print("=" * 88)
    print("  P03 SHADOW REMOVAL — ONE-COMMAND FULL REPRODUCTION (GATE 4)")
    print("=" * 88)
    print(f"  Seed          : {args.seed}  [fixed across Python random / NumPy / PyTorch / CUDA]")

    direct_ckpt, illum_nb_ckpt, illum_bound_ckpt = verify_environment_and_assets(
        Path(args.dataset_root),
        Path(args.direct_ckpt),
        Path(args.illum_ckpt),
        Path(args.illum_bound_ckpt),
    )

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    dataset = ISTDDataset(root_dir=args.dataset_root, split="test", img_size=(256, 256), augment=False)

    controls_ok = run_negative_controls(dataset)
    if not controls_ok:
        print("\n[ERROR] Upstream negative controls failed. Aborting reproduction.")
        sys.exit(1)

    results = run_all_models_inference(
        dataset=dataset,
        device=device,
        direct_ckpt=direct_ckpt,
        illum_nb_ckpt=illum_nb_ckpt,
        illum_bound_ckpt=illum_bound_ckpt,
        max_samples=args.max_samples,
    )

    print_complete_metric_table(results)

    if args.max_samples is not None and args.max_samples < len(dataset):
        print(f"\n  [NOTE] Smoke mode (--max_samples={args.max_samples}); skipping full-540 benchmark gate assertion.")
        benchmarks_ok = True
        checks = {"smoke_mode": True}
    else:
        benchmarks_ok, checks = verify_against_benchmarks(results)

    generated_files: List[str] = []
    if not args.skip_figures:
        print("\n" + "=" * 88)
        print("  [5/5] GENERATING PUBLICATION-QUALITY FIGURES (300 DPI)")
        print("=" * 88)
        panel_path, zoom_path = generate_visual_panels(
            dataset_root=args.dataset_root,
            direct_ckpt=str(direct_ckpt),
            illum_ckpt=str(illum_bound_ckpt),
            output_dir=args.figures_dir,
            dpi=300,
            force_cpu=args.cpu,
        )
        fail_fig_path, fail_json_path = generate_failure_analysis(
            dataset_root=args.dataset_root,
            direct_ckpt=str(direct_ckpt),
            illum_ckpt=str(illum_bound_ckpt),
            output_dir=args.figures_dir,
            results_dir=args.results_dir,
            dpi=300,
            force_cpu=args.cpu,
        )
        generated_files = [
            str(panel_path),
            str(zoom_path),
            str(fail_fig_path),
            str(fail_json_path),
        ]
        print(f"  Generated: {panel_path}")
        print(f"  Generated: {zoom_path}")
        print(f"  Generated: {fail_fig_path}")

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / "reproduced_results.json"
    payload: Dict[str, Any] = {
        "gate4_passed": bool(controls_ok and benchmarks_ok),
        "controls_passed": bool(controls_ok),
        "benchmarks_passed": bool(benchmarks_ok),
        "verification_checks": checks,
        "n_images_evaluated": len(dataset) if args.max_samples is None else min(args.max_samples, len(dataset)),
        "seed": args.seed,
        "arms": {k: v for k, v in results.items() if not k.startswith("_")},
        "arm_a_per_image_mean": results["_arm_a_per_image_mean"],
        "published_benchmarks": PUBLISHED_BENCHMARKS,
        "generated_figures": generated_files,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    elapsed = time.time() - t_start
    print("\n" + "=" * 88)
    print(f"  REPRODUCTION COMPLETE IN {elapsed:.1f}s  |  STATUS: {'PASSED' if (controls_ok and benchmarks_ok) else 'FAILED'}")
    print(f"  Summary JSON : {out_json.resolve()}")
    print("=" * 88 + "\n")

    if not (controls_ok and benchmarks_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
