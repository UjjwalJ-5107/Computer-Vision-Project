"""
Models package for ISTD Natural Shadow Removal (Problem P03).

Exports:
- UNetDirect:      Compact encoder-decoder generator for direct pixel regression (Family 1).
- build_direct_model: Model factory and checkpoint loading utility for Family 1.
- UNetIllum:       Illumination-Map Prediction Network — physical formulation (Family 2).
- build_illum_model: Model factory and checkpoint loading utility for Family 2.
"""

from src.models.unet_direct import UNetDirect, build_direct_model
from src.models.unet_illum  import UNetIllum, build_illum_model

__all__ = [
    "UNetDirect",
    "build_direct_model",
    "UNetIllum",
    "build_illum_model",
]
