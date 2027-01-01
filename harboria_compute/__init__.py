"""Harboria's reusable compute primitives.

The package is intentionally optional: the research models retain their
PyTorch reference paths when the native CUDA extension is not enabled.
"""
from .native import maybe_native_hadamard, native_hadamard_available
from .torch_ops import grouped_hbc_stage

__all__ = [
    "maybe_native_hadamard",
    "native_hadamard_available",
    "grouped_hbc_stage",
]
