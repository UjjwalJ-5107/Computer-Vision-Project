"""
ISTD Dataset Module for Natural Shadow Removal.

Provides PyTorch Dataset and DataLoader implementations for the ISTD benchmark:
- Input A: Shadow Image (RGB)
- Input B: Shadow Mask (Single-channel binary float in [0.0, 1.0])
- Input C: Shadow-Free Ground Truth (RGB)

Course: CS-UCS532 (Computer Vision)
Project: P03 - Shadow Removal for Natural Images
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms.functional as TF


class ISTDDataset(Dataset):
    """
    PyTorch Dataset for paired ISTD shadow removal triplets.

    Loads and synchronizes:
        - `shadow_img`: Input image with shadow (C=3, H=256, W=256, float32 in [0, 1])
        - `shadow_mask`: Binary mask where 1 indicates shadow (C=1, H=256, W=256, float32 in {0.0, 1.0})
        - `shadow_free_img`: Ground truth image without shadow (C=3, H=256, W=256, float32 in [0, 1])

    Attributes:
        root_dir (Path): Base path to the extracted ISTD_Dataset directory.
        split (str): 'train' or 'test'.
        img_size (Tuple[int, int]): Target image dimensions (height, width).
        augment (bool): Whether to apply synchronized data augmentations (e.g. horizontal flip).
        normalize_tanh (bool): If True, normalizes RGB images to [-1.0, 1.0]. Default is False ([0.0, 1.0]).
        triplet_files (List[str]): List of verified common file basenames present in all 3 subfolders.
    """

    def __init__(
        self,
        root_dir: Union[str, Path] = "Datasets/ISTD_Dataset",
        split: str = "train",
        img_size: Tuple[int, int] = (256, 256),
        augment: bool = True,
        normalize_tanh: bool = False,
    ) -> None:
        """
        Initialize the ISTDDataset.

        Args:
            root_dir: Path to ISTD_Dataset root containing 'train' and 'test' subdirectories.
            split: 'train' or 'test'.
            img_size: Target (height, width) for resizing. Default is (256, 256).
            augment: If True and split == 'train', apply synchronized random horizontal flips.
            normalize_tanh: If True, scale RGB images from [0, 1] to [-1, 1]. Default False.

        Raises:
            ValueError: If split is not 'train' or 'test'.
            FileNotFoundError: If directories do not exist or no matching triplets are found.
        """
        super().__init__()

        self.root_dir = Path(root_dir)
        self.split = split.lower().strip()
        if self.split not in ("train", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train' or 'test'.")

        self.img_size = img_size
        self.augment = augment and (self.split == "train")
        self.normalize_tanh = normalize_tanh

        # Directory structure: <root_dir>/<split>/<split>_A, <split>_B, <split>_C
        self.dir_a = self.root_dir / self.split / f"{self.split}_A"  # Shadow input
        self.dir_b = self.root_dir / self.split / f"{self.split}_B"  # Shadow mask
        self.dir_c = self.root_dir / self.split / f"{self.split}_C"  # Shadow-free GT

        # Validate directory existence
        for p in (self.dir_a, self.dir_b, self.dir_c):
            if not p.is_dir():
                raise FileNotFoundError(
                    f"Required dataset directory not found: '{p.resolve()}'. "
                    f"Please ensure Datasets/ISTD_Dataset.rar is extracted."
                )

        # Match triplet filenames across A, B, and C
        files_a = {f for f in os.listdir(self.dir_a) if not f.startswith(".")}
        files_b = {f for f in os.listdir(self.dir_b) if not f.startswith(".")}
        files_c = {f for f in os.listdir(self.dir_c) if not f.startswith(".")}

        common_files = sorted(list(files_a & files_b & files_c))
        if not common_files:
            raise FileNotFoundError(
                f"No matching file triplets found across {self.dir_a}, {self.dir_b}, {self.dir_c}."
            )

        # Warn if some files were dropped due to mismatch
        if len(common_files) != len(files_a):
            print(
                f"Warning [{self.split}]: Found {len(files_a)} in A, {len(files_b)} in B, "
                f"{len(files_c)} in C. Using {len(common_files)} matched triplets."
            )

        self.triplet_files: List[str] = common_files

    def __len__(self) -> int:
        """Returns the total number of verified image triplets in this split."""
        return len(self.triplet_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Loads and processes a single triplet of (shadow_img, shadow_mask, shadow_free_img).

        Args:
            idx: Index of sample to load.

        Returns:
            Tuple of:
                - shadow_img: (3, H, W) float32 tensor
                - shadow_mask: (1, H, W) float32 binary tensor ({0.0, 1.0})
                - shadow_free_img: (3, H, W) float32 tensor
        """
        filename = self.triplet_files[idx]
        path_a = self.dir_a / filename
        path_b = self.dir_b / filename
        path_c = self.dir_c / filename

        # Load images with explicit color mode conversion
        # Shadow image: RGB 3-channel
        img_a = Image.open(path_a).convert("RGB")
        # Mask: L 1-channel grayscale
        mask_b = Image.open(path_b).convert("L")
        # Shadow-free ground truth: RGB 3-channel
        img_c = Image.open(path_c).convert("RGB")

        # Synchronized Resizing to target resolution (H, W)
        # Using BILINEAR for RGB images, and NEAREST for masks to prevent soft edges
        img_a = TF.resize(img_a, self.img_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask_b = TF.resize(mask_b, self.img_size, interpolation=TF.InterpolationMode.NEAREST)
        img_c = TF.resize(img_c, self.img_size, interpolation=TF.InterpolationMode.BILINEAR)

        # Synchronized Augmentation: Identical Random Horizontal Flip
        if self.augment and random.random() > 0.5:
            img_a = TF.hflip(img_a)
            mask_b = TF.hflip(mask_b)
            img_c = TF.hflip(img_c)

        # Convert to PyTorch Tensors in range [0.0, 1.0]
        tensor_a = TF.to_tensor(img_a)  # Shape: (3, H, W), float32 in [0.0, 1.0]
        tensor_b = TF.to_tensor(mask_b)  # Shape: (1, H, W), float32 in [0.0, 1.0]
        tensor_c = TF.to_tensor(img_c)  # Shape: (3, H, W), float32 in [0.0, 1.0]

        # Enforce crisp binary mask: threshold at 0.5 to strictly map to {0.0, 1.0}
        # In ISTD, 1 represents shadow region, 0 represents non-shadow background
        tensor_b = (tensor_b > 0.5).to(torch.float32)

        # Optional normalization to [-1.0, 1.0] for GAN generators with tanh activations
        if self.normalize_tanh:
            tensor_a = TF.normalize(tensor_a, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            tensor_c = TF.normalize(tensor_c, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        return tensor_a, tensor_b, tensor_c

    def get_filename(self, idx: int) -> str:
        """Returns the file basename for a given sample index."""
        return self.triplet_files[idx]


def get_dataloaders(
    root_dir: Union[str, Path] = "Datasets/ISTD_Dataset",
    batch_size: int = 8,
    img_size: Tuple[int, int] = (256, 256),
    num_workers: int = 0,
    augment_train: bool = True,
    normalize_tanh: bool = False,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Constructs ready-to-use PyTorch DataLoaders for both train and test splits.

    Args:
        root_dir: Root path to ISTD_Dataset directory.
        batch_size: Number of samples per batch.
        img_size: Tuple of (height, width) resolution.
        num_workers: Subprocesses for data loading. Default is 0 for Windows safety.
        augment_train: Whether to enable training data augmentations.
        normalize_tanh: Whether to normalize RGB images to [-1, 1].
        pin_memory: Whether to copy tensors into CUDA pinned memory before returning.

    Returns:
        Tuple of (train_loader, test_loader).
    """
    train_dataset = ISTDDataset(
        root_dir=root_dir,
        split="train",
        img_size=img_size,
        augment=augment_train,
        normalize_tanh=normalize_tanh,
    )

    test_dataset = ISTDDataset(
        root_dir=root_dir,
        split="test",
        img_size=img_size,
        augment=False,
        normalize_tanh=normalize_tanh,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, test_loader
