"""
Test and Verification Script for ISTD Dataset and DataLoader.

Verifies:
1. Extraction integrity and triplet counts for both train and test splits.
2. Tensor shapes:
   - Shadow Input: (B, 3, 256, 256)
   - Shadow Mask:  (B, 1, 256, 256)
   - Shadow-Free:  (B, 3, 256, 256)
3. Value ranges:
   - Images in [0.0, 1.0]
   - Masks in {0.0, 1.0} (binary float32)
4. Saves a visual alignment panel (sample_triplet_grid.png) displaying:
   [Shadow Input | Binary Mask | Ground Truth | Masked Shadow Region]

Course: CS-UCS532 (Computer Vision)
Project: P03 - Shadow Removal for Natural Images
"""

from __future__ import annotations

import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import ISTDDataset, get_dataloaders


def verify_file_counts(root_dir: Path) -> dict[str, int]:
    """Verifies that all subdirectories contain the expected number of files."""
    expected = {
        "train_A": 1330,
        "train_B": 1330,
        "train_C": 1330,
        "test_A": 540,
        "test_B": 540,
        "test_C": 540,
    }

    counts = {}
    print("\n" + "=" * 60)
    print("1. VERIFYING DATASET DIRECTORY STRUCTURE & FILE COUNTS")
    print("=" * 60)

    for split in ("train", "test"):
        for sub in ("A", "B", "C"):
            folder_name = f"{split}_{sub}"
            folder_path = root_dir / split / folder_name
            if not folder_path.exists():
                raise FileNotFoundError(f"Missing folder: {folder_path}")

            files = [f for f in os.listdir(folder_path) if f.lower().endswith((".png", ".jpg"))]
            count = len(files)
            counts[folder_name] = count
            exp = expected[folder_name]
            status = "PASS" if count == exp else f"FAIL (Expected {exp})"
            print(f"  [{status}] {split}/{folder_name}: {count} images")

    return counts


def save_visual_grid(
    shadow_batch: torch.Tensor,
    mask_batch: torch.Tensor,
    gt_batch: torch.Tensor,
    output_path: str = "sample_triplet_grid.png",
    num_samples: int = 4,
) -> None:
    """
    Renders and saves a side-by-side visual comparison grid to inspect spatial alignment.

    Columns:
    1. Shadow Input (Is)
    2. Shadow Mask (M)
    3. Shadow-Free Ground Truth (Igt)
    4. Isolated Shadow Region (Is * M)
    """
    num_samples = min(num_samples, shadow_batch.shape[0])
    fig, axes = plt.subplots(num_samples, 4, figsize=(14, 3.5 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Shadow Input (Is)",
        "Shadow Mask (M)",
        "Shadow-Free GT (Igt)",
        "Isolated Shadow (Is * M)",
    ]

    for row in range(num_samples):
        # Convert tensors to numpy (H, W, C)
        img_s = shadow_batch[row].permute(1, 2, 0).cpu().numpy()
        mask = mask_batch[row, 0].cpu().numpy()  # (H, W)
        img_gt = gt_batch[row].permute(1, 2, 0).cpu().numpy()
        # Compute shadow-isolated region (Is multiplied by mask)
        img_isolated = img_s * np.expand_dims(mask, axis=-1)

        # Plot Shadow Input
        axes[row, 0].imshow(np.clip(img_s, 0.0, 1.0))
        axes[row, 0].axis("off")

        # Plot Binary Mask
        axes[row, 1].imshow(mask, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 1].axis("off")

        # Plot Ground Truth
        axes[row, 2].imshow(np.clip(img_gt, 0.0, 1.0))
        axes[row, 2].axis("off")

        # Plot Isolated Shadow
        axes[row, 3].imshow(np.clip(img_isolated, 0.0, 1.0))
        axes[row, 3].axis("off")

        if row == 0:
            for col, title in enumerate(col_titles):
                axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved visual alignment verification grid to: {output_path}")


def main() -> None:
    root_dir = Path("Datasets/ISTD_Dataset")
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset root {root_dir} does not exist!")

    # Step 1: File count verification
    verify_file_counts(root_dir)

    # Step 2: Dataloader initialization
    print("\n" + "=" * 60)
    print("2. TESTING PYTORCH DATASETS & DATALOADERS")
    print("=" * 60)
    batch_size = 4
    train_loader, test_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        img_size=(256, 256),
        num_workers=0,
        augment_train=True,
    )

    print(f"Train Dataset size: {len(train_loader.dataset)} samples")
    print(f"Test Dataset size:  {len(test_loader.dataset)} samples")
    print(f"Train Batches (bs={batch_size}): {len(train_loader)}")
    print(f"Test Batches (bs={batch_size}):  {len(test_loader)}")

    # Step 3: Fetch 1 batch from train loader
    print("\n--- Checking Train Loader (1 Batch) ---")
    train_shadow, train_mask, train_gt = next(iter(train_loader))
    print(f"Train Shadow batch shape: {train_shadow.shape}, dtype: {train_shadow.dtype}")
    print(f"Train Mask batch shape:   {train_mask.shape}, dtype: {train_mask.dtype}")
    print(f"Train GT batch shape:     {train_gt.shape}, dtype: {train_gt.dtype}")

    # Step 4: Fetch 1 batch from test loader
    print("\n--- Checking Test Loader (1 Batch) ---")
    test_shadow, test_mask, test_gt = next(iter(test_loader))
    print(f"Test Shadow batch shape:  {test_shadow.shape}, dtype: {test_shadow.dtype}")
    print(f"Test Mask batch shape:    {test_mask.shape}, dtype: {test_mask.dtype}")
    print(f"Test GT batch shape:      {test_gt.shape}, dtype: {test_gt.dtype}")

    # Step 5: Assertions
    print("\n" + "=" * 60)
    print("3. EXECUTING INTEGRITY ASSERTIONS")
    print("=" * 60)

    # Shape checks
    assert train_shadow.shape == (batch_size, 3, 256, 256), f"Unexpected train_shadow shape: {train_shadow.shape}"
    assert train_mask.shape == (batch_size, 1, 256, 256), f"Unexpected train_mask shape: {train_mask.shape}"
    assert train_gt.shape == (batch_size, 3, 256, 256), f"Unexpected train_gt shape: {train_gt.shape}"
    assert test_shadow.shape == (batch_size, 3, 256, 256), f"Unexpected test_shadow shape: {test_shadow.shape}"
    assert test_mask.shape == (batch_size, 1, 256, 256), f"Unexpected test_mask shape: {test_mask.shape}"
    assert test_gt.shape == (batch_size, 3, 256, 256), f"Unexpected test_gt shape: {test_gt.shape}"
    print("  [PASS] Tensor dimensions match (B, C, 256, 256)")

    # Value range checks
    for split_name, shadow, mask, gt in [
        ("Train", train_shadow, train_mask, train_gt),
        ("Test", test_shadow, test_mask, test_gt),
    ]:
        # Image range [0.0, 1.0]
        assert shadow.min() >= 0.0 and shadow.max() <= 1.0, f"{split_name} shadow out of [0, 1] range: min={shadow.min()}, max={shadow.max()}"
        assert gt.min() >= 0.0 and gt.max() <= 1.0, f"{split_name} gt out of [0, 1] range: min={gt.min()}, max={gt.max()}"
        # Mask binary check
        unique_mask_vals = torch.unique(mask).tolist()
        for v in unique_mask_vals:
            assert abs(v - 0.0) < 1e-4 or abs(v - 1.0) < 1e-4, f"Non-binary mask value found: {v}"
        print(f"  [PASS] {split_name} image ranges: min=[{shadow.min():.3f}, {gt.min():.3f}], max=[{shadow.max():.3f}, {gt.max():.3f}]")
        print(f"  [PASS] {split_name} mask unique values: {unique_mask_vals}")

    # Step 6: Save sample visual grid
    print("\n" + "=" * 60)
    print("4. GENERATING SAMPLE VISUAL ALIGNMENT GRID")
    print("=" * 60)
    save_visual_grid(test_shadow, test_mask, test_gt, output_path="sample_triplet_grid.png", num_samples=4)

    print("\nAll ISTD Dataset verification tests PASSED successfully!")


if __name__ == "__main__":
    main()
