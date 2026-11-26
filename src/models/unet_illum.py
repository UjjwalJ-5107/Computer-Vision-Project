"""
Illumination-Map Prediction Network for Physical Shadow Removal.

Problem P03: Natural Shadow Removal on ISTD Benchmark Dataset.
Model Family: Family 2 — Illumination-Map Prediction (Physical Formulation).

Architecture:
    Identical backbone to UNetDirect (matched capacity, fair comparison):
    - 4-stage encoder:  64 -> 128 -> 256 -> 512 channels
    - Residual bottleneck blocks
    - 4-stage decoder with skip connections and transposed convolutions
    - Identical normalization and activation choices

Physical Formulation (key difference from Family 1):
    - Network outputs a 3-channel spatial illumination scaling map A in [0, inf)
      (specifically clamped to [0.0, 4.0] via ReLU + clamp to prevent extreme gain).
    - Shadow-free image is physically reconstructed as:
          I_free = (1 - M) * I_s  +  M * (I_s * A)
      where:
          I_s   = shadow input image  (B, 3, H, W) in [0, 1]
          M     = binary shadow mask  (B, 1, H, W) in {0, 1}
          A     = predicted illumination scaling map  (B, 3, H, W) in [0, 4]
          I_free= shadow-free reconstruction  (B, 3, H, W) in [0, 1]
    - Non-shadow pixels are preserved IDENTICALLY (zero drift) via the (1-M) branch.
    - Shadow pixels are relighted by multiplying input intensities by the learned gain A.

Guarantees:
    - Structural identity in non-shadow regions: NS-RMSE is by construction 0
      when evaluated strictly against the unmodified shadow pixels.
    - Only shadow pixels (M=1) are modified.

Parameter Capacity: ~13.5M parameters (identical to UNetDirect for fair ablation).

Course: CS-UCS532 (Computer Vision)
"""

from __future__ import annotations

from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared building blocks (identical to UNetDirect for capacity parity)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """
    Standard 2-layer Convolutional Block:
    [Conv2d -> Norm -> LeakyReLU] x 2
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: str = "instance",
    ) -> None:
        super().__init__()
        norm_layer = (
            nn.InstanceNorm2d if norm_type == "instance" else nn.BatchNorm2d
        )
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBottleneckBlock(nn.Module):
    """
    Residual bottleneck block with skip connection:
    x -> [Conv -> Norm -> ReLU -> Conv -> Norm] + x -> ReLU
    """

    def __init__(self, channels: int, norm_type: str = "instance") -> None:
        super().__init__()
        norm_layer = (
            nn.InstanceNorm2d if norm_type == "instance" else nn.BatchNorm2d
        )
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            norm_layer(channels, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            norm_layer(channels, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.res(x), inplace=True)


# ---------------------------------------------------------------------------
# Main Illumination-Map Network
# ---------------------------------------------------------------------------

class UNetIllum(nn.Module):
    """
    Illumination-Map Prediction Network (Family 2).

    Maps (shadow_img, shadow_mask) -> illumination scaling map A -> shadow-free image.

    Physical reconstruction:
        I_free = (1 - M) * I_s  +  M * clamp(I_s * A, 0, 1)

    Non-shadow pixels are UNCHANGED by construction (guaranteed zero NS drift).
    Shadow pixels are relighted by the learned spatial illumination gain A.

    Attributes:
        in_channels (int): 4 (3 RGB + 1 mask).
        out_channels (int): 3 (illumination scaling map A).
        base_features (int): First-layer filter count (default 64).
        norm_type (str): 'instance' or 'batch'.
        illum_max (float): Maximum scaling factor clamp for A (default 4.0).
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_features: int = 64,
        num_bottleneck_blocks: int = 0,
        norm_type: str = "instance",
        illum_max: float = 4.0,
    ) -> None:
        """
        Initializes UNetIllum.

        Args:
            in_channels: 4 (3 RGB + 1 Mask). Same as UNetDirect.
            out_channels: 3 (illumination scaling map channels). Same as UNetDirect.
            base_features: Base filter count (default 64). Identical to UNetDirect.
            num_bottleneck_blocks: Residual bottleneck repetitions (default 0).
            norm_type: 'instance' (default) or 'batch'.
            illum_max: Max value for illumination gain clamp A (default 4.0).
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_features = base_features
        self.illum_max = illum_max

        f = base_features  # 64

        # -----------------------------------------------------------------
        # Encoder Stages (Downsampling via MaxPool2d)  — identical to UNetDirect
        # -----------------------------------------------------------------
        # Stage 1: (B, 4, 256, 256) -> (B, 64, 256, 256)
        self.enc1 = ConvBlock(in_channels, f, norm_type=norm_type)
        self.down1 = nn.MaxPool2d(kernel_size=2, stride=2)      # 128x128

        # Stage 2: (B, 64, 128, 128) -> (B, 128, 128, 128)
        self.enc2 = ConvBlock(f, f * 2, norm_type=norm_type)
        self.down2 = nn.MaxPool2d(kernel_size=2, stride=2)      # 64x64

        # Stage 3: (B, 128, 64, 64) -> (B, 256, 64, 64)
        self.enc3 = ConvBlock(f * 2, f * 4, norm_type=norm_type)
        self.down3 = nn.MaxPool2d(kernel_size=2, stride=2)      # 32x32

        # Stage 4: (B, 256, 32, 32) -> (B, 512, 32, 32)
        self.enc4 = ConvBlock(f * 4, f * 8, norm_type=norm_type)
        self.down4 = nn.MaxPool2d(kernel_size=2, stride=2)      # 16x16

        # -----------------------------------------------------------------
        # Bottleneck (16x16) — identical to UNetDirect
        # -----------------------------------------------------------------
        self.bottleneck_conv = ConvBlock(f * 8, f * 8, norm_type=norm_type)
        bottleneck_res = [
            ResidualBottleneckBlock(f * 8, norm_type=norm_type)
            for _ in range(num_bottleneck_blocks)
        ]
        self.bottleneck_res = nn.Sequential(*bottleneck_res)

        # -----------------------------------------------------------------
        # Decoder Stages (Upsampling via ConvTranspose2d + Skip connections)
        # — identical structure to UNetDirect
        # -----------------------------------------------------------------
        # Up 1: 16x16 -> 32x32. Skip from enc4 (512)
        self.up4 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f * 4 + f * 8, f * 4, norm_type=norm_type)

        # Up 2: 32x32 -> 64x64. Skip from enc3 (256)
        self.up3 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 2 + f * 4, f * 2, norm_type=norm_type)

        # Up 3: 64x64 -> 128x128. Skip from enc2 (128)
        self.up2 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f + f * 2, f, norm_type=norm_type)

        # Up 4: 128x128 -> 256x256. Skip from enc1 (64)
        self.up1 = nn.ConvTranspose2d(f, f, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f + f, f, norm_type=norm_type)

        # -----------------------------------------------------------------
        # Illumination Map Head  (KEY DIFFERENCE from UNetDirect)
        # Outputs A in [0, illum_max] via ReLU + scaling instead of Sigmoid.
        # This allows the network to predict gain factors > 1.0 (brightening).
        # -----------------------------------------------------------------
        self.head = nn.Sequential(
            nn.Conv2d(f, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),   # Non-negative gain (shadows need brightening)
        )

    def _reconstruct(
        self,
        shadow_img: torch.Tensor,
        mask: torch.Tensor,
        illum_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Physical reconstruction from illumination map.

        I_free = (1 - M) * I_s  +  M * clamp(I_s * A, 0, 1)

        Args:
            shadow_img: (B, 3, H, W) input shadow image in [0, 1].
            mask: (B, 1, H, W) binary shadow mask in {0, 1}.
            illum_map: (B, 3, H, W) predicted illumination scaling map A in [0, illum_max].

        Returns:
            torch.Tensor: (B, 3, H, W) restored shadow-free image in [0, 1].
        """
        # Clamp illumination map to [0, illum_max] for numeric stability
        A = torch.clamp(illum_map, 0.0, self.illum_max)

        # Relit shadow region
        relit = torch.clamp(shadow_img * A, 0.0, 1.0)  # (B, 3, H, W)

        # Physical blending: preserve non-shadow pixels exactly
        I_free = (1.0 - mask) * shadow_img + mask * relit  # (B, 3, H, W)

        # Final clamp — guarantees output is strictly in [0, 1] regardless of gains
        return torch.clamp(I_free, 0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_illum_map: bool = False,
    ) -> Union[torch.Tensor, tuple]:
        """
        Forward pass for illumination-map shadow removal.

        Args:
            x: Input tensor. Either:
               - (B, 4, H, W): Pre-concatenated [RGB | mask]
               - (B, 3, H, W): RGB image, with `mask` provided separately
            mask: Optional (B, 1, H, W) binary shadow mask.
            return_illum_map: If True, also returns the raw illumination map A.

        Returns:
            If return_illum_map=False (default):
                torch.Tensor: (B, 3, H, W) restored shadow-free image in [0, 1].
            If return_illum_map=True:
                Tuple of (I_free, A):
                    - I_free: (B, 3, H, W) shadow-free image in [0, 1].
                    - A: (B, 3, H, W) raw illumination map in [0, illum_max].
        """
        # Normalize inputs
        if x.shape[1] == 3 and mask is not None:
            shadow_img = x
            mask_in = mask
            x_in = torch.cat([x, mask], dim=1)
        elif x.shape[1] == 4:
            shadow_img = x[:, :3]
            mask_in = x[:, 3:4]
            x_in = x
        else:
            raise ValueError(
                f"Expected 4-channel input [RGB+Mask] or 3-channel RGB with separate mask. Got shape {x.shape}."
            )

        # --- Encoder ---
        e1 = self.enc1(x_in)             # (B, 64, 256, 256)
        e2 = self.enc2(self.down1(e1))   # (B, 128, 128, 128)
        e3 = self.enc3(self.down2(e2))   # (B, 256, 64, 64)
        e4 = self.enc4(self.down3(e3))   # (B, 512, 32, 32)

        # --- Bottleneck ---
        b = self.bottleneck_conv(self.down4(e4))  # (B, 512, 16, 16)
        b = self.bottleneck_res(b)                # (B, 512, 16, 16)

        # --- Decoder with Skip Connections ---
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))   # (B, 256, 32, 32)

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))   # (B, 128, 64, 64)

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))   # (B, 64, 128, 128)

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))   # (B, 64, 256, 256)

        # --- Illumination Map Head ---
        # Raw network output: ReLU-activated gain map (B, 3, 256, 256) in [0, inf)
        illum_map = self.head(d1)   # (B, 3, H, W) in [0, inf)

        # --- Physical Reconstruction ---
        I_free = self._reconstruct(shadow_img, mask_in, illum_map)  # (B, 3, H, W)

        if return_illum_map:
            return I_free, torch.clamp(illum_map, 0.0, self.illum_max)
        return I_free

    def get_parameter_count(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_illum_model(
    checkpoint_path: Optional[Union[str, "torch.Path"]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> UNetIllum:
    """
    Convenience factory to instantiate and optionally load UNetIllum.

    Args:
        checkpoint_path: Optional path to saved state_dict (.pth).
        device: Device to place the model on ('cuda', 'cpu', or torch.device).

    Returns:
        UNetIllum model, set to eval mode if checkpoint is loaded.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNetIllum(in_channels=4, out_channels=3, base_features=64)

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt)
        else:
            raise ValueError(f"Unrecognized checkpoint format at '{checkpoint_path}'.")
        model.eval()

    model = model.to(device)
    return model
