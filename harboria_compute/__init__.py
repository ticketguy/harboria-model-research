"""Harboria's reusable compute primitives.

Every accelerated operation has a reference fallback; optional CUDA/Triton paths
must pass forward and backward parity checks on the target runtime.
"""
from .native import maybe_native_hadamard, native_hadamard_available
from .torch_ops import grouped_hbc_stage
from .triton_hbc import maybe_cold_slab_dispatch
from .triton_recurrences import affine_scan, maybe_causal_ema_prev, maybe_laplace1d
from .khl_triton import khl_v3_hph_scan, khl_v3_hph_scan_ref

__all__ = [
    "maybe_native_hadamard",
    "native_hadamard_available",
    "grouped_hbc_stage",
    "maybe_cold_slab_dispatch",
    "affine_scan",
    "maybe_causal_ema_prev",
    "maybe_laplace1d",
    "khl_v3_hph_scan",
    "khl_v3_hph_scan_ref",
]
