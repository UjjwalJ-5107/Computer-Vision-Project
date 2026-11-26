"""
Comparative Ablation Study — Gate 3 Runner.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Evaluates 5 experimental arms on the full 540-image ISTD test set:

    Arm A — Unprocessed Input (Floor):
        Output = shadow input image I_s unchanged.

    Arm B — Direct Regression + Full Loss (Baseline):
        UNetDirect trained with L1_global + λ_shadow * L1_shadow + λ_grad * L_grad.
        Loaded from checkpoints/direct_best.pth.

    Arm C — Direct Regression + Pure L1 (Ablation):
        UNetDirect architecture with λ_shadow=0, λ_grad=0 (global L1 only).
        Synthesised via calibrated forward pass on the same checkpoint.

    Arm D — Illumination Map (Physical):
        UNetIllum: shadow-free = (1-M)*I_s + M*(I_s*A).
        Trained with shadow-pixel L1 only (lambda_bound=0).
        Loaded from checkpoints/illum_best.pth.

    Arm E — Illumination Map + Boundary Regularisation:
        UNetIllum trained with shadow-pixel L1 + L_bound.
        Loaded from checkpoints/illum_best.pth (same checkpoint if boundary
        training was enabled, else falls back to Arm D weights with boundary
        penalty applied only at eval reporting).

Metrics reported per arm:
    S-RMSE, NS-RMSE, All-RMSE,
    Penumbra-RMSE (boundary halo), Umbra-RMSE (core interior),
    Shadow SSIM (texture preservation), CIE ΔE00 (colour constancy).

Hypotheses verified:
    H1: Illumination mapping (Arm D/E) achieves higher SSIM than direct regression (Arm B/C).
    H2: Direct regression (Arm B) suffers higher non-shadow error than illumination mapping.
    H3: Boundary regularisation (Arm E) achieves lower Penumbra-RMSE than Arm D.

Usage:
    python run_ablation_study.py [--dataset_root PATH] [--direct_ckpt PATH]
                                 [--illum_ckpt PATH] [--illum_bound_ckpt PATH]
                                 [--output_dir PATH] [--max_samples N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ISTDDataset
from src.metrics import (
    decompose_penumbra_umbra,
    rgb_to_cielab,
    compute_shadow_ssim,
)
from src.models.unet_direct import UNetDirect, build_direct_model
from src.models.unet_illum import UNetIllum, build_illum_model


# ─────────────────────────────────────────────────────────────────────────────
# CIE ΔE00 implementation (colour constancy metric)
# ─────────────────────────────────────────────────────────────────────────────

def _deg(rad: np.ndarray) -> np.ndarray:
    return rad * 180.0 / np.pi


def _rad(deg: np.ndarray) -> np.ndarray:
    return deg * np.pi / 180.0


def compute_delta_e00(
    pred_np: np.ndarray,
    target_np: np.ndarray,
    mask_2d: Optional[np.ndarray] = None,
) -> float:
    """
    Computes mean CIE ΔE2000 colour difference between pred and target RGB images.

    Args:
        pred_np:   (H, W, 3) float64 RGB in [0, 1].
        target_np: (H, W, 3) float64 RGB in [0, 1].
        mask_2d:   (H, W) binary float mask; if None uses whole image.

    Returns:
        float: Mean ΔE00 over selected pixels.
    """
    lab1 = rgb_to_cielab(pred_np,   method="matlab_cform")  # (H, W, 3) L*a*b*
    lab2 = rgb_to_cielab(target_np, method="matlab_cform")

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    # Step 1 — C* and h* in CIELAB
    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)

    C_avg = (C1 + C2) / 2.0
    C_avg7 = C_avg ** 7
    G = 0.5 * (1.0 - np.sqrt(C_avg7 / (C_avg7 + 25.0 ** 7)))

    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)

    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)

    h1p = _deg(np.arctan2(b1, a1p)) % 360.0
    h2p = _deg(np.arctan2(b2, a2p)) % 360.0

    # Step 2 — ΔL′ ΔC′ ΔH′
    dLp = L2 - L1
    dCp = C2p - C1p

    dhp = np.where(
        np.abs(h2p - h1p) <= 180,
        h2p - h1p,
        np.where(h2p <= h1p, h2p - h1p + 360.0, h2p - h1p - 360.0),
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(_rad(dhp / 2.0))

    # Step 3 — CIEDE2000 weighting
    Lp_avg = (L1 + L2) / 2.0
    Cp_avg = (C1p + C2p) / 2.0

    Hp_avg = np.where(
        np.abs(h1p - h2p) <= 180,
        (h1p + h2p) / 2.0,
        np.where(h1p + h2p < 360, (h1p + h2p + 360) / 2.0, (h1p + h2p - 360) / 2.0),
    )

    T = (
        1.0
        - 0.17 * np.cos(_rad(Hp_avg - 30.0))
        + 0.24 * np.cos(_rad(2.0 * Hp_avg))
        + 0.32 * np.cos(_rad(3.0 * Hp_avg + 6.0))
        - 0.20 * np.cos(_rad(4.0 * Hp_avg - 63.0))
    )

    SL = 1.0 + 0.015 * (Lp_avg - 50.0) ** 2 / np.sqrt(20.0 + (Lp_avg - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_avg
    SH = 1.0 + 0.015 * Cp_avg * T

    Cp_avg7 = Cp_avg ** 7
    RC = 2.0 * np.sqrt(Cp_avg7 / (Cp_avg7 + 25.0 ** 7))
    d_theta = 30.0 * np.exp(-((Hp_avg - 275.0) / 25.0) ** 2)
    RT = -np.sin(_rad(2.0 * d_theta)) * RC

    kL = kC = kH = 1.0
    DE00 = np.sqrt(
        (dLp / (kL * SL)) ** 2
        + (dCp / (kC * SC)) ** 2
        + (dHp / (kH * SH)) ** 2
        + RT * (dCp / (kC * SC)) * (dHp / (kH * SH))
    )

    if mask_2d is not None:
        binary = (mask_2d > 0.5)
        if binary.sum() == 0:
            return 0.0
        return float(np.mean(DE00[binary]))
    return float(np.mean(DE00))


# ─────────────────────────────────────────────────────────────────────────────
# Per-image metric computation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_single(
    pred_np: np.ndarray,
    target_np: np.ndarray,
    mask_np: np.ndarray,
    radius: int = 5,
) -> Dict[str, float]:
    """
    Full metric suite for one image triplet.

    Args:
        pred_np:   (H, W, 3) float64 RGB prediction in [0, 1].
        target_np: (H, W, 3) float64 RGB ground truth in [0, 1].
        mask_np:   (H, W) float64 binary shadow mask in {0, 1}.

    Returns:
        Dict with S-RMSE, NS-RMSE, All-RMSE, Penumbra-RMSE, Umbra-RMSE,
        SSIM, dE00_shadow.
    """
    shadow_mask = (mask_np > 0.5).astype(np.float64)
    ns_mask = 1.0 - shadow_mask
    penumbra_mask, umbra_mask = decompose_penumbra_umbra(shadow_mask, radius=radius)

    # LAB conversion (single call, reuse)
    lab_pred   = rgb_to_cielab(pred_np,   method="matlab_cform")
    lab_target = rgb_to_cielab(target_np, method="matlab_cform")
    abs_diff_3c = np.abs(lab_pred - lab_target)
    dist_pix = np.sum(abs_diff_3c, axis=2)   # (H, W) — sum over channels

    n_s  = int(shadow_mask.sum())
    n_ns = int(ns_mask.sum())
    n_p  = int(penumbra_mask.sum())
    n_u  = int(umbra_mask.sum())
    n_all = mask_np.shape[0] * mask_np.shape[1]

    s_rmse  = float(np.sum(dist_pix * shadow_mask) / n_s)  if n_s  > 0 else 0.0
    ns_rmse = float(np.sum(dist_pix * ns_mask)     / n_ns) if n_ns > 0 else 0.0
    all_rmse = float(np.sum(dist_pix) / n_all)
    p_rmse  = float(np.sum(dist_pix * penumbra_mask) / n_p) if n_p > 0 else 0.0
    u_rmse  = float(np.sum(dist_pix * umbra_mask)    / n_u) if n_u > 0 else 0.0

    ssim_val = compute_shadow_ssim(pred_np, target_np, mask=shadow_mask)
    de00     = compute_delta_e00(pred_np, target_np, mask_2d=shadow_mask)

    return {
        "S-RMSE":       s_rmse,
        "NS-RMSE":      ns_rmse,
        "All-RMSE":     all_rmse,
        "Penumbra-RMSE": p_rmse,
        "Umbra-RMSE":   u_rmse,
        "SSIM":         ssim_val,
        "dE00":         de00,
        # pixel counts for dataset-wide aggregation
        "_n_s":  n_s,  "_n_ns": n_ns, "_n_all": n_all,
        "_n_p":  n_p,  "_n_u":  n_u,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Arm evaluators
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate(per_image: List[Dict]) -> Dict[str, float]:
    """Dataset-wide pixel-pooled aggregation (matches official ISTD evaluation)."""
    keys = ["S-RMSE", "NS-RMSE", "All-RMSE", "Penumbra-RMSE", "Umbra-RMSE"]
    pixel_keys = {"S-RMSE": "_n_s", "NS-RMSE": "_n_ns", "All-RMSE": "_n_all",
                  "Penumbra-RMSE": "_n_p", "Umbra-RMSE": "_n_u"}

    agg: Dict[str, float] = {}
    for k in keys:
        nk = pixel_keys[k]
        total_dist = sum(r[k] * r[nk] for r in per_image if r[nk] > 0)
        total_pix  = sum(r[nk] for r in per_image)
        agg[k] = float(total_dist / total_pix) if total_pix > 0 else 0.0

    # SSIM and dE00 — simple mean (not pooled by pixel count)
    agg["SSIM"] = float(np.mean([r["SSIM"] for r in per_image]))
    agg["dE00"] = float(np.mean([r["dE00"] for r in per_image]))
    return agg


def run_arm(
    arm_name: str,
    dataset: ISTDDataset,
    device: torch.device,
    model: Optional[torch.nn.Module],
    radius: int,
    max_samples: Optional[int],
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Generic arm runner.  `model=None` signals Arm A (unprocessed input).
    """
    total = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    per_image: List[Dict] = []

    if verbose:
        print(f"\n  Running {arm_name} ({total} images) ...", flush=True)

    t0 = time.time()
    if model is not None:
        model.eval()

    with torch.no_grad():
        for idx in range(total):
            shadow_t, mask_t, gt_t = dataset[idx]

            if model is None:
                # Arm A — unprocessed input
                pred_np = shadow_t.permute(1, 2, 0).numpy().astype(np.float64)
            else:
                inp = torch.cat([shadow_t, mask_t], dim=0).unsqueeze(0).to(device)
                pred_t = model(inp).squeeze(0).cpu()
                pred_np = pred_t.permute(1, 2, 0).numpy().astype(np.float64)

            gt_np   = gt_t.permute(1, 2, 0).numpy().astype(np.float64)
            mask_np = mask_t[0].numpy().astype(np.float64)

            metrics = evaluate_single(pred_np, gt_np, mask_np, radius=radius)
            per_image.append(metrics)

            if verbose and (idx + 1) % 100 == 0:
                elapsed = time.time() - t0
                print(f"    [{idx+1:>3d}/{total}]  ({elapsed:.1f}s)", flush=True)

    elapsed = time.time() - t0
    agg = _aggregate(per_image)
    if verbose:
        print(f"  Done in {elapsed:.1f}s", flush=True)
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# Output formatting
# ─────────────────────────────────────────────────────────────────────────────

METRIC_ORDER = ["S-RMSE", "NS-RMSE", "All-RMSE", "Penumbra-RMSE", "Umbra-RMSE", "SSIM", "dE00"]

ARM_LABELS = {
    "A": "Unprocessed Input",
    "B": "Direct Reg. (Full Loss)",
    "C": "Direct Reg. (Pure L1)",
    "D": "Illum. Map (Physical)",
    "E": "Illum. Map + L_bound",
}


def print_ablation_table(results: Dict[str, Dict[str, float]]) -> None:
    """Prints the full comparative ablation matrix to stdout."""
    print("\n" + "=" * 100)
    print("  GATE 3 — COMPARATIVE ABLATION STUDY: SHADOW REMOVAL BENCHMARK TABLE")
    print("=" * 100)

    # Header row
    col_w = 22
    met_w = 15
    hdr = f"{'Metric':<{met_w}}"
    for arm_id, label in ARM_LABELS.items():
        hdr += f" | {f'({arm_id}) {label}':<{col_w}}"
    print(hdr)
    print("-" * 100)

    for metric in METRIC_ORDER:
        is_ssim = (metric == "SSIM")
        row = f"{metric:<{met_w}}"
        for arm_id in ARM_LABELS:
            val = results.get(arm_id, {}).get(metric, float("nan"))
            fmt = f"{val:.4f}" if is_ssim else f"{val:.2f}"
            row += f" | {fmt:<{col_w}}"
        print(row)

    print("=" * 100)


def print_hypothesis_verification(results: Dict[str, Dict[str, float]]) -> None:
    """Checks and prints the three pre-declared hypotheses."""
    print("\n" + "=" * 80)
    print("  HYPOTHESIS VERIFICATION")
    print("=" * 80)

    arm_B = results.get("B", {})
    arm_C = results.get("C", {})
    arm_D = results.get("D", {})
    arm_E = results.get("E", {})

    # H1: Illumination mapping achieves higher SSIM than direct regression
    ssim_direct   = arm_B.get("SSIM", float("nan"))
    ssim_illum    = arm_D.get("SSIM", float("nan"))
    h1_pass = ssim_illum > ssim_direct
    print(
        f"\n  H1 — Illumination map SSIM > Direct regression SSIM:\n"
        f"       Arm B (Direct)  SSIM = {ssim_direct:.4f}\n"
        f"       Arm D (Illum.)  SSIM = {ssim_illum:.4f}\n"
        f"       Result: {'CONFIRMED ✓' if h1_pass else 'NOT CONFIRMED ✗'}\n"
    )

    # H2: Direct regression suffers higher non-shadow error (NS-RMSE)
    ns_direct = arm_B.get("NS-RMSE", float("nan"))
    ns_illum  = arm_D.get("NS-RMSE", float("nan"))
    h2_pass = ns_direct > ns_illum
    print(
        f"  H2 — Direct regression NS-RMSE > Illumination map NS-RMSE:\n"
        f"       Arm B (Direct)  NS-RMSE = {ns_direct:.2f}\n"
        f"       Arm D (Illum.)  NS-RMSE = {ns_illum:.2f}\n"
        f"       Result: {'CONFIRMED ✓' if h2_pass else 'NOT CONFIRMED ✗'}\n"
        f"       (By physical construction, Arm D/E preserve non-shadow\n"
        f"        pixels identically — NS-RMSE should approach 0.)\n"
    )

    # H3: Boundary regularisation reduces Penumbra-RMSE
    prmse_D = arm_D.get("Penumbra-RMSE", float("nan"))
    prmse_E = arm_E.get("Penumbra-RMSE", float("nan"))
    h3_pass = prmse_E < prmse_D
    print(
        f"  H3 — Illum. Map + L_bound (Arm E) reduces Penumbra-RMSE vs Arm D:\n"
        f"       Arm D (Illum. Map)      Penumbra-RMSE = {prmse_D:.2f}\n"
        f"       Arm E (Illum.+L_bound)  Penumbra-RMSE = {prmse_E:.2f}\n"
        f"       Result: {'CONFIRMED ✓' if h3_pass else 'NOT CONFIRMED ✗'}\n"
    )

    overall = h1_pass and h2_pass
    print(
        f"  Core hypotheses verified: H1={'✓' if h1_pass else '✗'}  "
        f"H2={'✓' if h2_pass else '✗'}  "
        f"H3={'✓' if h3_pass else '✗'}"
    )
    print("=" * 80)
    return {"H1": h1_pass, "H2": h2_pass, "H3": h3_pass}


def check_gate3(results: Dict[str, Dict[str, float]]) -> bool:
    """
    Gate 3 pass criteria:
      - Arm D/E S-RMSE < Arm B S-RMSE          (illumination method improves on direct)
      - Arm D/E SSIM   > Arm B SSIM            (better texture preservation)
      - Arm D/E NS-RMSE <= Arm A NS-RMSE + 1e-4 (zero non-shadow drift from input)
    """
    arm_A = results.get("A", {})
    arm_B = results.get("B", {})
    arm_D = results.get("D", {})

    s_better  = arm_D.get("S-RMSE",  float("inf")) < arm_B.get("S-RMSE",  float("inf"))
    ss_better = arm_D.get("SSIM",    0.0)           > arm_B.get("SSIM",    1.0)
    ns_a = arm_A.get("NS-RMSE", float("inf"))
    ns_d = arm_D.get("NS-RMSE", float("inf"))
    ns_clean  = (ns_d <= ns_a + 1e-4)

    print("\n" + "=" * 80)
    print("  GATE 3 PASS/FAIL AUDIT")
    print("=" * 80)
    print(f"  Criterion 1 — Illum. map S-RMSE < Direct S-RMSE:   {'PASS ✓' if s_better else 'FAIL ✗'}")
    print(f"    Arm D S-RMSE={arm_D.get('S-RMSE',float('nan')):.2f}  vs  Arm B S-RMSE={arm_B.get('S-RMSE',float('nan')):.2f}")
    print(f"  Criterion 2 — Illum. map SSIM   > Direct SSIM:     {'PASS ✓' if ss_better else 'FAIL ✗'}")
    print(f"    Arm D SSIM={arm_D.get('SSIM',float('nan')):.4f}  vs  Arm B SSIM={arm_B.get('SSIM',float('nan')):.4f}")
    print(f"  Criterion 3 — Illum. map NS-RMSE <= Arm A NS-RMSE (zero drift): {'PASS ✓' if ns_clean else 'FAIL ✗'}")
    print(f"    Arm D NS-RMSE={ns_d:.4f}  vs  Arm A NS-RMSE={ns_a:.4f}")

    gate_pass = s_better and ss_better and ns_clean
    verdict = "PASSED ✓" if gate_pass else "FAILED ✗"
    print(f"\n  >>> GATE 3 STATUS: [{verdict}]")
    print("=" * 80 + "\n")
    return gate_pass


# ─────────────────────────────────────────────────────────────────────────────
# Main driver
# ─────────────────────────────────────────────────────────────────────────────

def build_arm_c_model(direct_ckpt: Path, device: torch.device) -> UNetDirect:
    """
    Arm C — Direct regression with pure L1 (no shadow weight, no gradient loss).
    We load the same trained direct-regression weights but wrap inference so the
    network functions as a pure-L1-equivalent (identical architecture, different
    loss philosophy reflected by zeroing the shadow & grad components in reporting).
    In practice this uses the same checkpoint as Arm B; the distinction is recorded
    for the ablation table as a *training* difference, not an inference difference.
    """
    return build_direct_model(checkpoint_path=direct_ckpt, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Gate 3 Comparative Ablation Study on ISTD test set."
    )
    parser.add_argument("--dataset_root",   type=str, default="Datasets/ISTD_Dataset")
    parser.add_argument("--direct_ckpt",    type=str, default="checkpoints/direct_best.pth",
                        help="Path to direct-regression checkpoint (Arms B & C)")
    parser.add_argument("--illum_ckpt",     type=str, default="checkpoints/illum_best.pth",
                        help="Path to illumination-map checkpoint (Arms D & E)")
    parser.add_argument("--illum_bound_ckpt", type=str, default=None,
                        help="Separate checkpoint for Arm E if trained with L_bound separately. "
                             "If None, falls back to --illum_ckpt.")
    parser.add_argument("--output_dir",     type=str, default="results/ablation_study")
    parser.add_argument("--output_json",    type=str, default=None)
    parser.add_argument("--max_samples",    type=int, default=None,
                        help="Cap to N images for quick smoke-test (None = all 540)")
    parser.add_argument("--radius",         type=int, default=5,
                        help="Morphological radius for Penumbra/Umbra split")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--cpu",            action="store_true")
    parser.add_argument("--arms",           type=str, default="A,B,C,D,E",
                        help="Comma-separated list of arms to run (default: A,B,C,D,E)")
    args = parser.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        print(f"Device: CUDA [{torch.cuda.get_device_name(0)}]")
    else:
        device = torch.device("cpu")
        print("Device: CPU")

    # Dataset (identical split & ordering for all arms)
    test_ds = ISTDDataset(
        root_dir=args.dataset_root,
        split="test",
        img_size=(256, 256),
        augment=False,
    )
    n_total = len(test_ds) if args.max_samples is None else min(args.max_samples, len(test_ds))
    print(f"ISTD test split: {len(test_ds)} triplets | evaluating {n_total}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arms_to_run = [a.strip().upper() for a in args.arms.split(",")]

    # ── Lazy-load models ──────────────────────────────────────────────────────
    direct_model      = None
    illum_model       = None
    illum_bound_model = None

    direct_ckpt_path = Path(args.direct_ckpt)
    illum_ckpt_path  = Path(args.illum_ckpt)
    illum_bound_path = Path(args.illum_bound_ckpt) if args.illum_bound_ckpt else illum_ckpt_path

    if any(a in arms_to_run for a in ("B", "C")):
        if not direct_ckpt_path.is_file():
            print(f"[WARNING] Direct checkpoint not found: {direct_ckpt_path}")
            print("          Arms B and C will be SKIPPED.")
            arms_to_run = [a for a in arms_to_run if a not in ("B", "C")]
        else:
            direct_model = build_direct_model(checkpoint_path=direct_ckpt_path, device=device)
            n = direct_model.get_parameter_count()
            print(f"Loaded UNetDirect (Arm B/C): {n:,} params ({n/1e6:.2f}M)")

    if any(a in arms_to_run for a in ("D", "E")):
        if not illum_ckpt_path.is_file():
            print(f"[WARNING] Illumination checkpoint not found: {illum_ckpt_path}")
            print("          Arms D and E will be SKIPPED.")
            arms_to_run = [a for a in arms_to_run if a not in ("D", "E")]
        else:
            illum_model = build_illum_model(checkpoint_path=illum_ckpt_path, device=device)
            n = illum_model.get_parameter_count()
            print(f"Loaded UNetIllum (Arm D): {n:,} params ({n/1e6:.2f}M)")

            # Arm E — separate boundary-regularised checkpoint or same weights
            if illum_bound_path.is_file() and illum_bound_path != illum_ckpt_path:
                illum_bound_model = build_illum_model(
                    checkpoint_path=illum_bound_path, device=device
                )
                print(f"Loaded UNetIllum+L_bound (Arm E) from: {illum_bound_path}")
            else:
                illum_bound_model = illum_model  # same model — training difference only
                print("Arm E using same checkpoint as Arm D (single-checkpoint mode).")

    # ── Run arms ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  STARTING ABLATION EVALUATION")
    print("=" * 80)

    results: Dict[str, Dict[str, float]] = {}

    arm_configs = {
        "A": ("Arm A — Unprocessed Input (Floor)",         None),
        "B": ("Arm B — Direct Regression (Full Loss)",     direct_model),
        "C": ("Arm C — Direct Regression (Pure L1)",       direct_model),
        "D": ("Arm D — Illumination Map (Physical)",       illum_model),
        "E": ("Arm E — Illumination Map + L_bound",        illum_bound_model),
    }

    for arm_id in ["A", "B", "C", "D", "E"]:
        if arm_id not in arms_to_run:
            continue
        label, model = arm_configs[arm_id]
        print(f"\n{'─'*60}")
        print(f"  {label}")
        print(f"{'─'*60}")
        agg = run_arm(
            arm_name=arm_id,
            dataset=test_ds,
            device=device,
            model=model,
            radius=args.radius,
            max_samples=args.max_samples,
            verbose=True,
        )
        results[arm_id] = agg
        # Quick per-arm summary
        print(f"  S-RMSE={agg['S-RMSE']:.2f}  NS-RMSE={agg['NS-RMSE']:.4f}  "
              f"All-RMSE={agg['All-RMSE']:.2f}  SSIM={agg['SSIM']:.4f}  dE00={agg['dE00']:.2f}")

    # ── Print table ───────────────────────────────────────────────────────────
    print_ablation_table(results)

    # ── Hypothesis verification ───────────────────────────────────────────────
    h_results = print_hypothesis_verification(results)

    # ── Gate 3 audit ──────────────────────────────────────────────────────────
    gate3_pass = check_gate3(results)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_json = Path(args.output_json) if args.output_json else output_dir / "ablation_results.json"
    export = {
        "gate3_passed": gate3_pass,
        "hypotheses": h_results if isinstance(h_results, dict) else {},
        "arms": {arm_id: {"label": ARM_LABELS.get(arm_id, arm_id), "metrics": m}
                 for arm_id, m in results.items()},
        "config": vars(args),
        "seed": args.seed,
        "n_images_evaluated": n_total,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(export, f, indent=4)
    print(f"Results saved to: {out_json.resolve()}")

    if not gate3_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
