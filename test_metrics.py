"""
Automated Test Suite for src.metrics Module.

Verifies:
1. Color Space Conversion (CIELAB range, white/black points, PyTorch vs NumPy parity).
2. Morphological Penumbra/Umbra Decomposition (Disjointness, dilation coverage, subset logic).
3. Robust Edge Case Handling (Empty masks, all-ones masks, sub-window tiny shadows).
4. Zero-Shadow Identity and Inverted-Mask Controls.

Course: CS-UCS532 (Computer Vision)
Project: P03 - Shadow Removal for Natural Images (Gate 1 Harness)
"""

import sys
import unittest
import numpy as np
import torch
import cv2

from src.metrics import (
    rgb_to_cielab,
    decompose_penumbra_umbra,
    compute_lab_rmse,
    compute_shadow_ssim,
    evaluate_image_metrics,
)


class TestMetricsModule(unittest.TestCase):
    """Test suite covering metric calculations, color conversions, and edge cases."""

    def setUp(self):
        """Set up synthetic test fixtures."""
        self.H, self.W = 256, 256
        # Solid colors
        self.white = np.ones((self.H, self.W, 3), dtype=np.float32)
        self.black = np.zeros((self.H, self.W, 3), dtype=np.float32)
        # Random RGB images
        np.random.seed(42)
        self.img_a = np.random.uniform(0.0, 1.0, (self.H, self.W, 3)).astype(np.float32)
        self.img_b = np.random.uniform(0.0, 1.0, (self.H, self.W, 3)).astype(np.float32)

        # Centered circular synthetic shadow mask
        self.mask = np.zeros((self.H, self.W), dtype=np.float32)
        cv2.circle(self.mask, (128, 128), radius=50, color=1.0, thickness=-1)

    def test_cielab_conversion_ranges(self):
        """Test CIELAB values for pure black, pure white, and realistic images."""
        # 1. Pure White
        lab_white = rgb_to_cielab(self.white, method="matlab_cform")
        self.assertAlmostEqual(lab_white[..., 0].mean(), 100.0, delta=0.5)
        self.assertAlmostEqual(lab_white[..., 1].mean(), 0.0, delta=1.0)
        self.assertAlmostEqual(lab_white[..., 2].mean(), 0.0, delta=1.0)

        # 2. Pure Black
        lab_black = rgb_to_cielab(self.black, method="matlab_cform")
        self.assertAlmostEqual(lab_black[..., 0].mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(lab_black[..., 1].mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(lab_black[..., 2].mean(), 0.0, delta=0.1)

        # 3. Torch Tensor vs NumPy Parity
        torch_img = torch.from_numpy(self.img_a).permute(2, 0, 1)  # (3, H, W)
        lab_from_torch = rgb_to_cielab(torch_img, method="matlab_cform")
        lab_from_numpy = rgb_to_cielab(self.img_a, method="matlab_cform")
        np.testing.assert_allclose(lab_from_torch, lab_from_numpy, atol=1e-5)

    def test_penumbra_umbra_decomposition(self):
        """Verify mathematical set properties of Penumbra and Umbra."""
        radius = 5
        penumbra, umbra = decompose_penumbra_umbra(self.mask, radius=radius)

        # 1. Output types and shapes
        self.assertEqual(penumbra.shape, (self.H, self.W))
        self.assertEqual(umbra.shape, (self.H, self.W))

        # 2. Disjointness: P and U must not share any pixels (P ∩ U = ∅)
        overlap = np.logical_and(penumbra > 0, umbra > 0)
        self.assertEqual(np.sum(overlap), 0, "Penumbra and Umbra must be strictly disjoint!")

        # 3. Umbra subset of original mask: U ⊆ M
        umbra_outside_mask = np.logical_and(umbra > 0, self.mask == 0)
        self.assertEqual(np.sum(umbra_outside_mask), 0, "Umbra must be strictly inside the original mask!")

        # 4. Union coverage: P ∪ U must equal the dilated mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        dilated = cv2.dilate(self.mask.astype(np.uint8), kernel).astype(np.float32)
        union_pu = np.logical_or(penumbra > 0, umbra > 0).astype(np.float32)
        np.testing.assert_array_equal(union_pu, dilated, "P ∪ U must equal Dilate(M, 5)!")

    def test_zero_shadow_identity_control(self):
        """Zero-Shadow Identity Control: passing GT with empty mask must produce 0.0 error and SSIM=1.0."""
        empty_mask = np.zeros((self.H, self.W), dtype=np.float32)
        metrics = evaluate_image_metrics(self.img_a, self.img_a, empty_mask)

        self.assertEqual(metrics["S-RMSE"], 0.0, "Shadow RMSE on empty mask must be 0.0!")
        self.assertEqual(metrics["NS-RMSE"], 0.0, "Identical images must have 0.0 Non-Shadow RMSE!")
        self.assertEqual(metrics["All-RMSE"], 0.0, "Identical images must have 0.0 All-RMSE!")
        self.assertEqual(metrics["Penumbra-RMSE"], 0.0, "Penumbra RMSE must be 0.0 on empty mask!")
        self.assertEqual(metrics["Umbra-RMSE"], 0.0, "Umbra RMSE must be 0.0 on empty mask!")
        self.assertEqual(metrics["SSIM"], 1.0, "SSIM must be 1.0 for identity images!")

    def test_edge_cases_no_division_by_zero(self):
        """Ensure no ZeroDivisionError occurs on extreme masks."""
        # 1. Empty mask (0 shadow pixels)
        empty_mask = np.zeros((self.H, self.W), dtype=np.float32)
        s_rmse = compute_lab_rmse(self.img_a, self.img_b, mask=empty_mask)
        self.assertEqual(s_rmse, 0.0)

        # 2. Full mask (0 non-shadow pixels)
        full_mask = np.ones((self.H, self.W), dtype=np.float32)
        ns_rmse = compute_lab_rmse(self.img_a, self.img_b, mask=(1.0 - full_mask))
        self.assertEqual(ns_rmse, 0.0)

        # 3. Single-pixel shadow mask
        tiny_mask = np.zeros((self.H, self.W), dtype=np.float32)
        tiny_mask[128, 128] = 1.0
        # Should not crash and compute SSIM
        ssim_val = compute_shadow_ssim(self.img_a, self.img_b, mask=tiny_mask)
        self.assertTrue(0.0 <= ssim_val <= 1.0)

    def test_inverted_mask_control(self):
        """Inverted mask test: swapping mask shifts S-RMSE to NS-RMSE."""
        metrics_orig = evaluate_image_metrics(self.img_a, self.img_b, self.mask)
        inverted_mask = 1.0 - self.mask
        metrics_inv = evaluate_image_metrics(self.img_a, self.img_b, inverted_mask)

        # S-RMSE of inverted mask should equal NS-RMSE of original mask
        self.assertAlmostEqual(metrics_orig["S-RMSE"], metrics_inv["NS-RMSE"], delta=1e-5)
        self.assertAlmostEqual(metrics_orig["NS-RMSE"], metrics_inv["S-RMSE"], delta=1e-5)
        self.assertAlmostEqual(metrics_orig["All-RMSE"], metrics_inv["All-RMSE"], delta=1e-5)


def run_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMetricsModule)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
