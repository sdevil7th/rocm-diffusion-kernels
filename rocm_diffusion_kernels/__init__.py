"""Opt-in ROCm inference kernels."""

from .group_norm import GroupNormSiLU, LaunchConfig

__all__ = ["GroupNormSiLU", "LaunchConfig"]
