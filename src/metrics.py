"""
Evaluation Metrics Harness for ISTD Shadow Removal Benchmark.

Implements standard computer vision evaluation metrics for Problem P03:
- RGB to CIELAB conversion matching standard conventions (MATLAB cform D50 Bradford, skimage D65, OpenCV).
- LAB Root Mean Squared Error (RMSE) partitioned into:
    * Shadow RMSE (S-RMSE): pixels where mask == 1.
    * Non-Shadow RMSE (NS-RMSE): pixels where mask == 0.
    * All-Region RMSE (All-RMSE): full 256x256 image.
- Morphological Penumbra vs. Umbra spatial error decomposition:
    * Dilate mask by 5-pixel radius, erode mask by 5-pixel radius.
    * Penumbra (P): Dilate(M, 5) \\ Erode(M, 5) (boundary halo transition zone).
    * Umbra (U): Erode(M, 5) (core interior shadow).
    * Penumbra-RMSE and Umbra-RMSE computed separately.
- Structural Similarity (SSIM) computed inside the shadow bounding box region.
- Literature Benchmark mode matching published floor benchmarks on ISTD:
    * Shadow RMSE ≈ 32.12 (±0.5)
    * Non-Shadow RMSE ≈ 6.76 - 6.83 (±0.5)
    * All-Region RMSE ≈ 10.97 (±0.5)

Course: CS-UCS532 (Computer Vision)
Project: P03 - Shadow Removal for Natural Images (Gate 1 Harness)
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn
import torch


# -----------------------------------------------------------------------------
# 1. CIELAB Color Space Transformation Matrices & Constants
# -----------------------------------------------------------------------------

# Combined sRGB (D65) to XYZ (D50) Bradford chromatic adaptation matrix.
# This exactly matches MATLAB's makecform('srgb2lab') used across standard
# ISTD benchmark evaluation scripts (Wang et al., CVPR 2018 ST-CGAN; ShadowFormer; DHAN).
_M_SRGB_TO_XYZ_D50 = np.array(
    [
        [0.4360747, 0.3850649, 0.1430804],
        [0.2225045, 0.7168786, 0.0606169],
        [0.0139322, 0.0971045, 0.7141733],
    ],
    dtype=np.float64,
)

# D50 Reference White Point in normalized XYZ
_XN_D50, _YN_D50, _ZN_D50 = 0.96422, 1.00000, 0.82521

# Standard D65 Matrix (skimage standard)
_M_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XN_D65, _YN_D65, _ZN_D65 = 0.95047, 1.00000, 1.08883


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Applies inverse sRGB companding (gamma expansion) to linear light."""
    mask = rgb <= 0.04045
    linear = np.empty_like(rgb, dtype=np.float64)
    linear[mask] = rgb[mask] / 12.92
    linear[~mask] = ((rgb[~mask] + 0.055) / 1.055) ** 2.4
    return linear


def _cielab_f(t: np.ndarray) -> np.ndarray:
    """Standard piecewise transfer function f(t) for CIELAB conversion."""
    delta = 6.0 / 29.0
    threshold = delta**3  # ≈ 0.008856
    mask = t > threshold
    res = np.empty_like(t, dtype=np.float64)
    res[mask] = np.cbrt(t[mask])
    res[~mask] = t[~mask] / (3.0 * (delta**2)) + 4.0 / 29.0
    return res


def rgb_to_cielab(
    img: Union[np.ndarray, torch.Tensor],
    method: str = "matlab_cform",
) -> np.ndarray:
    """
    Converts an RGB image to the CIELAB (L*a*b*) color space.

    Args:
        img: RGB image as numpy array or torch Tensor.
             Shapes accepted: (H, W, 3), (3, H, W), or (B, 3, H, W).
             Value range: float in [0.0, 1.0] or uint8 in [0, 255].
        method: Color conversion standard:
                - 'matlab_cform' (default): D50 Bradford-adapted sRGB-to-Lab
                  matching official MATLAB makecform('srgb2lab') used in ISTD papers.
                - 'skimage': Scikit-image D65 standard rgb2lab.
                - 'opencv': OpenCV cv2.cvtColor(RGB2LAB).

    Returns:
        np.ndarray: CIELAB image of shape (H, W, 3) with float64 precision.
                    L* in [0, 100], a* and b* in [-128, 128].
    """
    # 1. Convert PyTorch tensor to numpy if needed
    if isinstance(img, torch.Tensor):
        img_np = img.detach().cpu().numpy()
    else:
        img_np = np.array(img)

    # Handle (3, H, W) -> (H, W, 3) or (B, 3, H, W) -> (H, W, 3)
    if img_np.ndim == 3 and img_np.shape[0] == 3:
        img_np = np.transpose(img_np, (1, 2, 0))
    elif img_np.ndim == 4 and img_np.shape[1] == 3:
        img_np = np.transpose(img_np[0], (1, 2, 0))

    # 2. Normalize input range to float [0.0, 1.0]
    if img_np.dtype == np.uint8 or img_np.max() > 1.5:
        rgb_norm = img_np.astype(np.float64) / 255.0
    else:
        rgb_norm = img_np.astype(np.float64)

    rgb_norm = np.clip(rgb_norm, 0.0, 1.0)

    # 3. Apply requested color space conversion
    method = method.lower().strip()
    if method == "matlab_cform":
        # Full D50 Bradford ICC implementation matching MATLAB makecform('srgb2lab')
        lin = _srgb_to_linear(rgb_norm)
        xyz = np.dot(lin, _M_SRGB_TO_XYZ_D50.T)
        fx = _cielab_f(xyz[..., 0] / _XN_D50)
        fy = _cielab_f(xyz[..., 1] / _YN_D50)
        fz = _cielab_f(xyz[..., 2] / _ZN_D50)
        l_star = 116.0 * fy - 16.0
        a_star = 500.0 * (fx - fy)
        b_star = 200.0 * (fy - fz)
        return np.stack([l_star, a_star, b_star], axis=-1)

    elif method == "skimage":
        import skimage.color

        return skimage.color.rgb2lab(rgb_norm)

    elif method == "opencv":
        # OpenCV on float32 RGB input produces L in [0, 100], a, b in [-127, 127]
        lab = cv2.cvtColor(rgb_norm.astype(np.float32), cv2.COLOR_RGB2LAB)
        return lab.astype(np.float64)

    else:
        raise ValueError(
            f"Unknown CIELAB conversion method: '{method}'. "
            f"Supported options: 'matlab_cform', 'skimage', 'opencv'."
        )


# -----------------------------------------------------------------------------
# 2. Morphological Penumbra vs. Umbra Decomposition
# -----------------------------------------------------------------------------

def decompose_penumbra_umbra(
    mask: Union[np.ndarray, torch.Tensor],
    radius: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decomposes a binary shadow mask into Penumbra (boundary halo) and Umbra (core interior).

    Morphological formulation:
        - Kernel: 2D circular disk structuring element with the given radius.
        - Dilated mask: D = dilate(M, radius)
        - Eroded mask:  E = erode(M, radius)
        - Penumbra:     P = D \\ E  (boundary halo zone where partial occlusion occurs)
        - Umbra:        U = E       (core interior shadow where direct light is fully blocked)

    Args:
        mask: 2D binary mask of shape (H, W) or (1, H, W). Values in {0, 1} or [0, 255].
        radius: Pixel radius for morphological dilation and erosion. Default: 5.

    Returns:
        Tuple of (penumbra_mask, umbra_mask):
            - penumbra_mask: Binary float32 array (H, W) with 1.0 in penumbra boundary.
            - umbra_mask: Binary float32 array (H, W) with 1.0 in umbra core interior.
    """
    if isinstance(mask, torch.Tensor):
        mask_np = mask.detach().cpu().numpy()
        if mask_np.ndim == 3 and mask_np.shape[0] == 1:
            mask_np = mask_np[0]
    else:
        mask_np = np.array(mask)
        if mask_np.ndim == 3 and mask_np.shape[0] == 1:
            mask_np = mask_np[0]
        elif mask_np.ndim == 3 and mask_np.shape[2] == 1:
            mask_np = mask_np[:, :, 0]

    # Convert to binary uint8 {0, 1}
    binary_mask = (mask_np > 0.5).astype(np.uint8)

    # If mask is completely empty (zero-shadow control), return empty masks
    if np.sum(binary_mask) == 0:
        zeros = np.zeros_like(binary_mask, dtype=np.float32)
        return zeros, zeros

    # Construct circular structuring element of diameter = 2*radius + 1
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Apply morphological operations
    dilated = cv2.dilate(binary_mask, kernel, iterations=1)
    eroded = cv2.erode(binary_mask, kernel, iterations=1)

    # Penumbra = Dilated setminus Eroded (boundary ring zone)
    penumbra = np.logical_and(dilated == 1, eroded == 0).astype(np.float32)

    # Umbra = Eroded (core interior)
    umbra = eroded.astype(np.float32)

    return penumbra, umbra


# -----------------------------------------------------------------------------
# 3. LAB Root Mean Squared Error (RMSE) Calculation
# -----------------------------------------------------------------------------

def compute_lab_rmse(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    mode: str = "benchmark",
    color_space: str = "matlab_cform",
) -> float:
    """
    Calculates error in CIELAB color space constrained to a binary mask region.

    Handles edge cases gracefully (e.g. empty masks return 0.0 with no zero-division).

    Modes:
        - 'benchmark' (default): Matches standard ISTD shadow removal evaluation scripts
          (Wang et al., ST-CGAN CVPR 2018; DSC; DHAN; ShadowFormer). In this literature
          convention, error is computed as per-pixel L1 LAB distance summed over channels
          and normalized by the number of region pixels: sum(|dL| + |da| + |db|) / N_pixels.
          This produces the exact published floor (S-RMSE ≈ 32.12, NS-RMSE ≈ 6.76 - 6.83, All ≈ 10.97).
        - 'euclidean_rmse': Classical mathematical root mean square Euclidean distance:
          sqrt( 1/N * sum( (dL)^2 + (da)^2 + (db)^2 ) ).

    Args:
        pred: Predicted RGB image (float in [0, 1] or uint8 [0, 255]).
        target: Ground truth RGB image (float in [0, 1] or uint8 [0, 255]).
        mask: Optional binary mask (H, W). If None, computes across the whole image.
        mode: 'benchmark' (literature standard) or 'euclidean_rmse' (mathematical L2).
        color_space: 'matlab_cform', 'skimage', or 'opencv'.

    Returns:
        float: Computed RMSE error in CIELAB space.
    """
    lab_pred = rgb_to_cielab(pred, method=color_space)
    lab_target = rgb_to_cielab(target, method=color_space)

    diff = lab_pred - lab_target

    if mask is None:
        # Full image evaluation
        n_pixels = lab_pred.shape[0] * lab_pred.shape[1]
        if mode == "benchmark":
            abs_diff = np.abs(diff)
            return float(np.sum(abs_diff) / n_pixels)
        else:
            sq_diff = diff**2
            return float(np.sqrt(np.sum(sq_diff) / n_pixels))

    # Mask conversion
    if isinstance(mask, torch.Tensor):
        m_np = mask.detach().cpu().numpy()
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]
    else:
        m_np = np.array(mask)
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]

    binary_mask = (m_np > 0.5).astype(np.float64)
    n_valid = np.sum(binary_mask)

    # Edge case: Empty mask region (e.g. zero-shadow test or completely eroded mask)
    if n_valid == 0:
        return 0.0

    mask_3d = binary_mask[:, :, None]

    if mode == "benchmark":
        abs_diff = np.abs(diff)
        masked_abs = abs_diff * mask_3d
        return float(np.sum(masked_abs) / n_valid)
    else:
        sq_diff = diff**2
        masked_sq = sq_diff * mask_3d
        return float(np.sqrt(np.sum(masked_sq) / n_valid))


# -----------------------------------------------------------------------------
# 4. Structural Similarity Index (SSIM) in Shadow Bounding Box
# -----------------------------------------------------------------------------

def compute_shadow_ssim(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    mask: Union[np.ndarray, torch.Tensor],
    data_range: float = 1.0,
) -> float:
    """
    Computes Structural Similarity Index (SSIM) strictly within the bounding box of the shadow.

    Evaluating SSIM over the shadow bounding box isolates texture and structure recovery
    in the affected scene area without being artificially inflated by undisturbed background.

    Args:
        pred: Predicted RGB image, float in [0.0, 1.0].
        target: Ground truth RGB image, float in [0.0, 1.0].
        mask: Binary shadow mask.
        data_range: Dynamic range of input images (default 1.0 for float [0, 1]).

    Returns:
        float: SSIM score in [-1.0, 1.0], where 1.0 indicates perfect structural identity.
    """
    # Convert inputs to standard numpy arrays (H, W, 3) in [0, 1]
    def _to_numpy_rgb(x):
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
            if x_np.ndim == 3 and x_np.shape[0] == 3:
                x_np = np.transpose(x_np, (1, 2, 0))
        else:
            x_np = np.array(x)
        if x_np.dtype == np.uint8 or x_np.max() > 1.5:
            x_np = x_np.astype(np.float64) / 255.0
        return np.clip(x_np, 0.0, 1.0)

    p_np = _to_numpy_rgb(pred)
    t_np = _to_numpy_rgb(target)

    if isinstance(mask, torch.Tensor):
        m_np = mask.detach().cpu().numpy()
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]
    else:
        m_np = np.array(mask)
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]

    binary_mask = (m_np > 0.5)

    # Edge case 1: Empty mask (Zero-shadow negative control) -> perfect identity
    if not np.any(binary_mask):
        return 1.0

    # Extract shadow bounding box [y_min:y_max+1, x_min:x_max+1]
    y_indices, x_indices = np.where(binary_mask)
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()

    crop_pred = p_np[y_min : y_max + 1, x_min : x_max + 1, :]
    crop_target = t_np[y_min : y_max + 1, x_min : x_max + 1, :]

    h, w, _ = crop_pred.shape

    # Minimum window size for skimage SSIM is 3x3 (default is 7x7)
    min_dim = min(h, w)
    if min_dim < 3:
        # Bounding box is too tiny to compute structural window statistics; fallback to pixel similarity
        mae = np.mean(np.abs(crop_pred - crop_target))
        return float(max(0.0, 1.0 - mae))

    win_size = min(7, min_dim)
    if win_size % 2 == 0:
        win_size -= 1  # win_size must be odd

    score = ssim_fn(
        crop_pred,
        crop_target,
        win_size=win_size,
        channel_axis=2,
        data_range=data_range,
    )
    return float(score)


# -----------------------------------------------------------------------------
# 5. Comprehensive Single-Image & Dataset Evaluator
# -----------------------------------------------------------------------------

def evaluate_image_metrics(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    mask: Union[np.ndarray, torch.Tensor],
    radius: int = 5,
    mode: str = "benchmark",
    color_space: str = "matlab_cform",
) -> Dict[str, float]:
    """
    Evaluates all required metrics on a single image triplet.

    Metrics computed:
        - 'S-RMSE': Shadow RMSE (pixels where mask == 1).
        - 'NS-RMSE': Non-Shadow RMSE (pixels where mask == 0).
        - 'All-RMSE': Full image RMSE.
        - 'Penumbra-RMSE': Boundary halo RMSE (P = Dilate(M, 5) \\ Erode(M, 5)).
        - 'Umbra-RMSE': Core interior RMSE (U = Erode(M, 5)).
        - 'SSIM': Structural similarity inside shadow bounding box.

    Args:
        pred: Predicted shadow-free image.
        target: Ground truth shadow-free image.
        mask: Binary shadow mask.
        radius: Morphological radius for penumbra/umbra split (default: 5).
        mode: Metric computation mode ('benchmark' or 'euclidean_rmse').
        color_space: CIELAB color conversion method.

    Returns:
        Dict[str, float]: Clean dictionary containing all 6 metrics.
    """
    # 1. Morphological Penumbra / Umbra decomposition
    penumbra_mask, umbra_mask = decompose_penumbra_umbra(mask, radius=radius)

    # 2. Extract Non-Shadow mask (invert shadow mask)
    if isinstance(mask, torch.Tensor):
        m_np = mask.detach().cpu().numpy()
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]
    else:
        m_np = np.array(mask)
        if m_np.ndim == 3:
            m_np = m_np[0] if m_np.shape[0] == 1 else m_np[:, :, 0]

    shadow_mask = (m_np > 0.5).astype(np.float32)
    non_shadow_mask = (1.0 - shadow_mask).astype(np.float32)

    # 3. Compute LAB RMSEs
    s_rmse = compute_lab_rmse(pred, target, mask=shadow_mask, mode=mode, color_space=color_space)
    ns_rmse = compute_lab_rmse(pred, target, mask=non_shadow_mask, mode=mode, color_space=color_space)
    all_rmse = compute_lab_rmse(pred, target, mask=None, mode=mode, color_space=color_space)
    penumbra_rmse = compute_lab_rmse(pred, target, mask=penumbra_mask, mode=mode, color_space=color_space)
    umbra_rmse = compute_lab_rmse(pred, target, mask=umbra_mask, mode=mode, color_space=color_space)

    # 4. Compute SSIM inside shadow bounding box
    ssim_val = compute_shadow_ssim(pred, target, mask=shadow_mask)

    return {
        "S-RMSE": s_rmse,
        "NS-RMSE": ns_rmse,
        "All-RMSE": all_rmse,
        "Penumbra-RMSE": penumbra_rmse,
        "Umbra-RMSE": umbra_rmse,
        "SSIM": ssim_val,
    }
