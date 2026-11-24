"""
Models package for ISTD Natural Shadow Removal (Problem P03).

Exports:
- UNetDirect: Compact encoder-decoder generator for direct pixel regression baseline (Family 1).
- build_direct_model: Model factory and checkpoint loading utility.
"""

from src.models.unet_direct import UNetDirect, build_direct_model

__all__ = [
    "UNetDirect",
    "build_direct_model",
]
