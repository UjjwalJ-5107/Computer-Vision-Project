"""
Training Pipeline for Direct Regression Baseline (Family 1).

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Course: CS-UCS532 (Computer Vision)

Features:
- Loss formulation:
  * Global L1 reconstruction loss: || I_hat - I_gt ||_1
  * Shadow-weighted L1 loss: || M * (I_hat - I_gt) ||_1 / (|| M ||_1 + eps)
  * Spatial gradient loss: Sobel edge differences in x and y
- Optimization:
  * Adam optimizer with initial learning rate 2e-4, beta1=0.9, beta2=0.999
  * Cosine Annealing or Step LR decay
- Validation:
  * Evaluates Shadow RMSE and All-Region RMSE on test set
- Checkpoints:
  * Saves checkpoints/direct_best.pth when validation S-RMSE improves
  * Saves checkpoints/direct_latest.pth every 5 epochs
- Device support:
  * Automatic NVIDIA CUDA detection with CPU fallback
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ISTDDataset, get_dataloaders
from src.models.unet_direct import UNetDirect
from src.metrics import compute_lab_rmse


class GradientLoss(nn.Module):
    """
    Spatial gradient loss using Sobel finite differences in horizontal and vertical directions.
    Penalizes blurred edges and preserves sharp boundary contours.
    """

    def __init__(self) -> None:
        super().__init__()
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

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b, c, h, w = pred.shape
        kx = self.kernel_x.repeat(c, 1, 1, 1)
        ky = self.kernel_y.repeat(c, 1, 1, 1)

        grad_p_x = F.conv2d(pred, kx, padding=1, groups=c)
        grad_p_y = F.conv2d(pred, ky, padding=1, groups=c)
        grad_t_x = F.conv2d(target, kx, padding=1, groups=c)
        grad_t_y = F.conv2d(target, ky, padding=1, groups=c)

        loss_x = F.l1_loss(grad_p_x, grad_t_x)
        loss_y = F.l1_loss(grad_p_y, grad_t_y)
        return 0.5 * (loss_x + loss_y)


class DirectRegressionLoss(nn.Module):
    """
    Multi-component loss for direct pixel regression shadow removal:
    L_total = L1_global + lambda_shadow * L1_shadow + lambda_grad * L_grad
    """

    def __init__(
        self,
        lambda_shadow: float = 2.0,
        lambda_grad: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_shadow = lambda_shadow
        self.lambda_grad = lambda_grad
        self.grad_loss = GradientLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # 1. Global L1
        l1_global = F.l1_loss(pred, target)

        # 2. Shadow-focused L1 (mask-normalized)
        abs_diff = torch.abs(pred - target)
        # mask is (B, 1, H, W)
        masked_diff = abs_diff * mask
        mask_sum = torch.sum(mask) + 1e-6
        l1_shadow = torch.sum(masked_diff) / (mask_sum * 3.0)

        # 3. Spatial Gradient Loss
        loss_grad = self.grad_loss(pred, target)

        # Total combination
        total_loss = (
            l1_global
            + self.lambda_shadow * l1_shadow
            + self.lambda_grad * loss_grad
        )

        loss_dict = {
            "loss_total": float(total_loss.item()),
            "loss_l1": float(l1_global.item()),
            "loss_shadow": float(l1_shadow.item()),
            "loss_grad": float(loss_grad.item()),
        }
        return total_loss, loss_dict


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: DirectRegressionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    limit_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Runs a single training epoch."""
    model.train()
    running_losses: Dict[str, float] = {
        "loss_total": 0.0,
        "loss_l1": 0.0,
        "loss_shadow": 0.0,
        "loss_grad": 0.0,
    }
    batch_count = 0

    start_time = time.time()
    for batch_idx, (shadow_img, mask, gt_img) in enumerate(loader):
        if limit_batches is not None and batch_idx >= limit_batches:
            break

        shadow_img = shadow_img.to(device)
        mask = mask.to(device)
        gt_img = gt_img.to(device)

        optimizer.zero_grad()

        # Forward pass: (B, 4, H, W) -> (B, 3, H, W)
        input_tensor = torch.cat([shadow_img, mask], dim=1)
        pred_img = model(input_tensor)

        # Multi-component loss
        loss, loss_breakdown = criterion(pred_img, gt_img, mask)

        loss.backward()
        optimizer.step()

        for k, v in loss_breakdown.items():
            running_losses[k] += v
        batch_count += 1

    elapsed = time.time() - start_time
    avg_losses = {k: v / max(1, batch_count) for k, v in running_losses.items()}
    avg_losses["time"] = elapsed
    return avg_losses


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    limit_samples: Optional[int] = 50,
) -> Dict[str, float]:
    """
    Evaluates validation Shadow RMSE and All-Region RMSE on test set samples.
    Uses LAB color space benchmark formulation matching Gate 1/2 criteria.
    """
    model.eval()
    s_rmse_list = []
    all_rmse_list = []

    samples_processed = 0
    for shadow_img, mask, gt_img in loader:
        if limit_samples is not None and samples_processed >= limit_samples:
            break

        shadow_img = shadow_img.to(device)
        mask = mask.to(device)

        input_tensor = torch.cat([shadow_img, mask], dim=1)
        pred_img = model(input_tensor)

        # Detach to CPU numpy for exact CIELAB benchmark calculation
        pred_np = pred_img.detach().cpu().numpy()
        gt_np = gt_img.numpy()
        mask_np = mask.numpy()

        b_size = pred_np.shape[0]
        for b in range(b_size):
            p = pred_np[b]
            g = gt_np[b]
            m = mask_np[b, 0]

            s_err = compute_lab_rmse(p, g, mask=m, mode="benchmark")
            all_err = compute_lab_rmse(p, g, mask=None, mode="benchmark")

            s_rmse_list.append(s_err)
            all_rmse_list.append(all_err)

            samples_processed += 1
            if limit_samples is not None and samples_processed >= limit_samples:
                break

    return {
        "val_s_rmse": float(sum(s_rmse_list) / max(1, len(s_rmse_list))),
        "val_all_rmse": float(sum(all_rmse_list) / max(1, len(all_rmse_list))),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
) -> None:
    """Saves model checkpoint with training state and metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
        "args": vars(args),
    }
    torch.save(state, path)


def train_direct(args: argparse.Namespace) -> None:
    """Main training routine."""
    print("=" * 76)
    print("  TRAINING DIRECT REGRESSION BASELINE (FAMILY 1) ON ISTD")
    print("=" * 76)

    # 1. Device Setup
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Device: CUDA [{dev_name}] with {vram_gb:.2f} GB VRAM")
    else:
        device = torch.device("cpu")
        print("Device: CPU (fallback)")

    # 2. Dataloaders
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

    # 3. Model Architecture
    model = UNetDirect(in_channels=4, out_channels=3, base_features=64, num_bottleneck_blocks=0)
    num_params = model.get_parameter_count()
    print(f"Instantiated UNetDirect: {num_params:,} parameters ({num_params / 1e6:.2f}M)")
    model.to(device)

    # 4. Criterion, Optimizer, Scheduler
    criterion = DirectRegressionLoss(
        lambda_shadow=args.lambda_shadow,
        lambda_grad=args.lambda_grad,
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

    # Optional Resume
    start_epoch = 1
    best_s_rmse = float("inf")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and Path(args.resume).is_file():
        print(f"Resuming checkpoint from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        if "metrics" in ckpt and "val_s_rmse" in ckpt["metrics"]:
            best_s_rmse = ckpt["metrics"]["val_s_rmse"]
        print(f"Resumed from epoch {start_epoch - 1} with best S-RMSE: {best_s_rmse:.2f}")

    print("-" * 76)
    print(f"{'Epoch':<8} | {'Total Loss':<11} | {'L1':<8} | {'Shadow L1':<10} | {'Grad':<8} | {'Val S-RMSE':<11} | {'Val All':<9} | {'Time':<6}")
    print("-" * 76)

    # 5. Training Loop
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

        # Validation periodically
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
            val_s = float("nan")
            val_all = float("nan")

        scheduler.step()
        curr_lr = optimizer.param_groups[0]["lr"]

        # Logging
        s_val_str = f"{val_s:.2f}" if not (val_s != val_s) else "--"
        all_val_str = f"{val_all:.2f}" if not (val_all != val_all) else "--"
        print(
            f"{epoch:>3d}/{args.epochs:<3d} | "
            f"{train_res['loss_total']:<11.4f} | "
            f"{train_res['loss_l1']:<8.4f} | "
            f"{train_res['loss_shadow']:<10.4f} | "
            f"{train_res['loss_grad']:<8.4f} | "
            f"{s_val_str:<11} | "
            f"{all_val_str:<9} | "
            f"{train_res['time']:<5.1f}s"
        )

        # Save Best Checkpoint
        if not (val_s != val_s) and val_s < best_s_rmse:
            best_s_rmse = val_s
            best_path = save_dir / "direct_best.pth"
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics={"val_s_rmse": val_s, "val_all_rmse": val_all},
                args=args,
            )
            print(f"  >>> [SAVED BEST] New lowest validation S-RMSE: {best_s_rmse:.2f} -> {best_path}")

        # Save Latest Checkpoint every 5 epochs
        if epoch % 5 == 0 or epoch == args.epochs:
            latest_path = save_dir / "direct_latest.pth"
            save_checkpoint(
                path=latest_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics={"val_s_rmse": val_s, "val_all_rmse": val_all},
                args=args,
            )

    print("=" * 76)
    print(f"Training completed! Best Validation Shadow RMSE: {best_s_rmse:.2f}")
    print("=" * 76 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Direct Regression Baseline on ISTD.")
    parser.add_argument("--dataset_root", type=str, default="Datasets/ISTD_Dataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_shadow", type=float, default=2.0)
    parser.add_argument("--lambda_grad", type=float, default=1.0)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step"])
    parser.add_argument("--lr_step", type=int, default=20)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--val_samples", type=int, default=50)
    parser.add_argument("--limit_batches", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    return parser.parse_args()


if __name__ == "__main__":
    train_direct(parse_args())
