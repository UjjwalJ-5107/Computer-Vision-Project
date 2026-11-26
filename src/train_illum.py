"""
Training Pipeline for Illumination-Map Prediction Network (Family 2).

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Loss Formulation:
    L_total = L1_shadow + lambda_bound * L_bound

    - L1_shadow: L1 loss computed strictly over shadow pixels (M=1) between
      the physically reconstructed I_free and the ground truth I_gt.
      Non-shadow pixels are skipped — they are preserved by construction.

    - L_bound (Boundary Gradient Penalty):
      Computes the L1 gradient magnitude difference (Sobel) in the dilated
      mask border zone (penumbra ring = dilate(M, r) \\ M).
      This penalizes halo seams at the shadow/non-shadow boundary to suppress
      the transition artefacts that characterize physical relighting methods.

Optimization:
    - Adam, lr=2e-4, betas=(0.9, 0.999), weight_decay=1e-4
    - CosineAnnealingLR (default) or StepLR

Checkpoints:
    - checkpoints/illum_best.pth    — best validation S-RMSE
    - checkpoints/illum_latest.pth  — saved every 5 epochs
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ISTDDataset, get_dataloaders
from src.models.unet_illum import UNetIllum
from src.metrics import compute_lab_rmse


# ---------------------------------------------------------------------------
# Loss Components
# ---------------------------------------------------------------------------

class BoundaryGradientPenalty(nn.Module):
    """
    Boundary Gradient Penalty (L_bound).

    Computes the L1 difference of Sobel gradient magnitudes in the dilated
    mask border zone (penumbra ring).  Penalises sharp halo seams at the
    shadow/non-shadow transition that arise from physical relighting.

    Formulation:
        ring  = dilate(M, dilation_radius) XOR M   (the border band)
        G_p   = |grad(pred)|   inside ring
        G_gt  = |grad(gt)|     inside ring
        L_bound = mean(|G_p - G_gt|) over ring pixels
    """

    def __init__(self, dilation_radius: int = 5) -> None:
        super().__init__()
        self.dilation_radius = dilation_radius

        # Sobel kernels (applied per-channel via grouped conv)
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel_x", kx)
        self.register_buffer("kernel_y", ky)

    def _dilate_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Binary morphological dilation via max-pooling."""
        r = self.dilation_radius
        kernel_sz = 2 * r + 1
        return F.max_pool2d(mask, kernel_size=kernel_sz, stride=1, padding=r)

    def _sobel_magnitude(self, img: torch.Tensor) -> torch.Tensor:
        """Gradient magnitude via Sobel filters; returns (B, C, H, W)."""
        b, c, h, w = img.shape
        kx = self.kernel_x.repeat(c, 1, 1, 1)
        ky = self.kernel_y.repeat(c, 1, 1, 1)
        gx = F.conv2d(img, kx, padding=1, groups=c)
        gy = F.conv2d(img, ky, padding=1, groups=c)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred:   (B, 3, H, W) predicted shadow-free image in [0, 1].
            target: (B, 3, H, W) ground truth image in [0, 1].
            mask:   (B, 1, H, W) binary shadow mask in {0, 1}.

        Returns:
            Scalar boundary gradient penalty.
        """
        # 1. Compute dilated mask border ring
        dilated = self._dilate_mask(mask)                    # (B, 1, H, W)
        ring = torch.clamp(dilated - mask, 0.0, 1.0)        # border band
        ring_3c = ring.expand_as(pred)                       # (B, 3, H, W)

        # 2. Gradient magnitudes
        grad_pred = self._sobel_magnitude(pred)
        grad_gt = self._sobel_magnitude(target)

        # 3. Masked L1 difference in border zone
        diff = torch.abs(grad_pred - grad_gt) * ring_3c
        n_valid = ring_3c.sum() + 1e-6
        return diff.sum() / n_valid


class IlluminationLoss(nn.Module):
    """
    Combined loss for Illumination-Map model training.

    L_total = L1_shadow + lambda_bound * L_bound

    - L1_shadow  : shadow-pixel L1 on reconstructed image vs. ground truth.
    - L_bound    : boundary gradient penalty on dilated mask border ring.
    """

    def __init__(
        self,
        lambda_bound: float = 1.0,
        dilation_radius: int = 5,
    ) -> None:
        super().__init__()
        self.lambda_bound = lambda_bound
        self.boundary_loss = BoundaryGradientPenalty(dilation_radius=dilation_radius)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred:   (B, 3, H, W) reconstructed shadow-free image.
            target: (B, 3, H, W) ground truth shadow-free image.
            mask:   (B, 1, H, W) binary shadow mask.

        Returns:
            Tuple of (total_loss, loss_breakdown_dict).
        """
        # 1. Shadow-pixel L1
        abs_diff = torch.abs(pred - target)
        shadow_diff = abs_diff * mask                           # zero outside mask
        n_shadow = mask.sum() * 3.0 + 1e-6                    # total shadow channel-pixels
        l1_shadow = shadow_diff.sum() / n_shadow

        # 2. Boundary gradient penalty
        l_bound = self.boundary_loss(pred, target, mask)

        # 3. Combine
        total = l1_shadow + self.lambda_bound * l_bound

        loss_dict = {
            "loss_total": float(total.item()),
            "loss_l1_shadow": float(l1_shadow.item()),
            "loss_bound": float(l_bound.item()),
        }
        return total, loss_dict


# ---------------------------------------------------------------------------
# Epoch-level training / validation
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: IlluminationLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    limit_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Runs one training epoch for the illumination model."""
    model.train()
    running: Dict[str, float] = {
        "loss_total": 0.0,
        "loss_l1_shadow": 0.0,
        "loss_bound": 0.0,
    }
    n_batches = 0
    t0 = time.time()

    for batch_idx, (shadow_img, mask, gt_img) in enumerate(loader):
        if limit_batches is not None and batch_idx >= limit_batches:
            break

        shadow_img = shadow_img.to(device)
        mask = mask.to(device)
        gt_img = gt_img.to(device)

        optimizer.zero_grad()

        # Forward: network takes [shadow_img | mask] concatenated
        pred_img = model(torch.cat([shadow_img, mask], dim=1))

        loss, breakdown = criterion(pred_img, gt_img, mask)
        loss.backward()
        optimizer.step()

        for k, v in breakdown.items():
            running[k] += v
        n_batches += 1

    elapsed = time.time() - t0
    avg = {k: v / max(1, n_batches) for k, v in running.items()}
    avg["time"] = elapsed
    return avg


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    limit_samples: Optional[int] = 50,
) -> Dict[str, float]:
    """Validates Shadow-RMSE and All-RMSE on the test split."""
    model.eval()
    s_rmse_list, all_rmse_list = [], []
    n_done = 0

    for shadow_img, mask, gt_img in loader:
        if limit_samples is not None and n_done >= limit_samples:
            break

        shadow_img = shadow_img.to(device)
        mask = mask.to(device)

        pred_img = model(torch.cat([shadow_img, mask], dim=1))

        pred_np = pred_img.detach().cpu().numpy()
        gt_np = gt_img.numpy()
        mask_np = mask.cpu().numpy()

        for b in range(pred_np.shape[0]):
            p = pred_np[b]
            g = gt_np[b]
            m = mask_np[b, 0]

            s_rmse_list.append(compute_lab_rmse(p, g, mask=m, mode="benchmark"))
            all_rmse_list.append(compute_lab_rmse(p, g, mask=None, mode="benchmark"))
            n_done += 1
            if limit_samples is not None and n_done >= limit_samples:
                break

    return {
        "val_s_rmse": float(sum(s_rmse_list) / max(1, len(s_rmse_list))),
        "val_all_rmse": float(sum(all_rmse_list) / max(1, len(all_rmse_list))),
    }


# ---------------------------------------------------------------------------
# Checkpoint helper
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "metrics": metrics,
            "args": vars(args),
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train_illum(args: argparse.Namespace) -> None:
    """Main training routine for the Illumination-Map model."""
    print("=" * 76)
    print("  TRAINING ILLUMINATION-MAP PREDICTION NETWORK (FAMILY 2) ON ISTD")
    print("=" * 76)

    # Seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Device
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        print(f"Device: CUDA [{torch.cuda.get_device_name(0)}]")
    else:
        device = torch.device("cpu")
        print("Device: CPU (fallback)")

    # Dataloaders
    print(f"Loading ISTD dataset from: {args.dataset_root}")
    train_loader, test_loader = get_dataloaders(
        root_dir=args.dataset_root,
        batch_size=args.batch_size,
        img_size=(256, 256),
        num_workers=args.num_workers,
        augment_train=True,
        pin_memory=(device.type == "cuda"),
    )
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # Model (identical capacity to UNetDirect)
    model = UNetIllum(in_channels=4, out_channels=3, base_features=64, num_bottleneck_blocks=0)
    n_params = model.get_parameter_count()
    print(f"Instantiated UNetIllum: {n_params:,} parameters ({n_params / 1e6:.2f}M)")
    model.to(device)

    # Loss, optimiser, scheduler
    criterion = IlluminationLoss(
        lambda_bound=args.lambda_bound,
        dilation_radius=args.dilation_radius,
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    start_epoch = 1
    best_s_rmse = float("inf")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Optional resume
    if args.resume and Path(args.resume).is_file():
        print(f"Resuming checkpoint from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_s_rmse = ckpt.get("metrics", {}).get("val_s_rmse", float("inf"))
        print(f"Resumed from epoch {start_epoch - 1} | best S-RMSE: {best_s_rmse:.2f}")

    print("-" * 76)
    print(
        f"{'Epoch':<8} | {'Total Loss':<11} | {'L1-Shadow':<10} | "
        f"{'L_bound':<9} | {'Val S-RMSE':<11} | {'Val All':<9} | {'Time':<6}"
    )
    print("-" * 76)

    for epoch in range(start_epoch, args.epochs + 1):
        train_res = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            limit_batches=args.limit_batches,
        )

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            val_res = evaluate_validation(
                model=model,
                loader=test_loader,
                device=device,
                limit_samples=args.val_samples,
            )
            val_s = val_res["val_s_rmse"]
            val_all = val_res["val_all_rmse"]
        else:
            val_s = val_all = float("nan")

        scheduler.step()

        s_str = f"{val_s:.2f}" if val_s == val_s else "--"
        a_str = f"{val_all:.2f}" if val_all == val_all else "--"
        print(
            f"{epoch:>3d}/{args.epochs:<3d} | "
            f"{train_res['loss_total']:<11.4f} | "
            f"{train_res['loss_l1_shadow']:<10.4f} | "
            f"{train_res['loss_bound']:<9.4f} | "
            f"{s_str:<11} | "
            f"{a_str:<9} | "
            f"{train_res['time']:<5.1f}s"
        )

        # Save best
        if not (val_s != val_s) and val_s < best_s_rmse:
            best_s_rmse = val_s
            best_path = save_dir / "illum_best.pth"
            save_checkpoint(best_path, model, optimizer, scheduler, epoch,
                            {"val_s_rmse": val_s, "val_all_rmse": val_all}, args)
            print(f"  >>> [SAVED BEST] S-RMSE: {best_s_rmse:.2f} -> {best_path}")

        # Save latest every 5 epochs
        if epoch % 5 == 0 or epoch == args.epochs:
            save_checkpoint(
                save_dir / "illum_latest.pth",
                model, optimizer, scheduler, epoch,
                {"val_s_rmse": val_s, "val_all_rmse": val_all}, args,
            )

    print("=" * 76)
    print(f"Training completed. Best Validation Shadow RMSE: {best_s_rmse:.2f}")
    print("=" * 76 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Illumination-Map Network on ISTD.")
    p.add_argument("--dataset_root",    type=str,   default="Datasets/ISTD_Dataset")
    p.add_argument("--epochs",          type=int,   default=50)
    p.add_argument("--batch_size",      type=int,   default=8)
    p.add_argument("--lr",              type=float, default=2e-4)
    p.add_argument("--weight_decay",    type=float, default=1e-4)
    p.add_argument("--lambda_bound",    type=float, default=1.0,
                   help="Weight for boundary gradient penalty (default 1.0)")
    p.add_argument("--dilation_radius", type=int,   default=5,
                   help="Morphological dilation radius for border ring (default 5)")
    p.add_argument("--scheduler",       type=str,   default="cosine",
                   choices=["cosine", "step"])
    p.add_argument("--lr_step",         type=int,   default=20)
    p.add_argument("--lr_gamma",        type=float, default=0.5)
    p.add_argument("--save_dir",        type=str,   default="checkpoints")
    p.add_argument("--resume",          type=str,   default=None)
    p.add_argument("--eval_interval",   type=int,   default=1)
    p.add_argument("--val_samples",     type=int,   default=50)
    p.add_argument("--limit_batches",   type=int,   default=None)
    p.add_argument("--num_workers",     type=int,   default=0)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--cpu",             action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_illum(parse_args())
