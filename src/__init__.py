"""
Modular computer vision library for Shadow Removal on the ISTD Dataset.
Course: CS-UCS532, Problem P03.
"""

from src.dataset import ISTDDataset, get_dataloaders
from src.metrics import (
    rgb_to_cielab,
    decompose_penumbra_umbra,
    compute_lab_rmse,
    compute_shadow_ssim,
    evaluate_image_metrics,
)

__all__ = [
    "ISTDDataset",
    "get_dataloaders",
    "rgb_to_cielab",
    "decompose_penumbra_umbra",
    "compute_lab_rmse",
    "compute_shadow_ssim",
    "evaluate_image_metrics",
]

