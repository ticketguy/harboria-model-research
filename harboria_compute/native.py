"""Optional on-demand CUDA extension for Ruby's orthogonal Hadamard transform."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

_EXTENSION = None
_EXTENSION_ERROR: Optional[BaseException] = None


def _load_extension():
    global _EXTENSION, _EXTENSION_ERROR
    if _EXTENSION is not None:
        return _EXTENSION
    if _EXTENSION_ERROR is not None:
        raise RuntimeError("Harboria CUDA extension previously failed to build") from _EXTENSION_ERROR

    if not torch.cuda.is_available():
        raise RuntimeError("Harboria CUDA Hadamard requested without a CUDA device")

    try:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if CUDA_HOME is None:
            raise RuntimeError("CUDA toolkit / nvcc was not found (CUDA_HOME is unset)")
        root = Path(__file__).resolve().parent
        _EXTENSION = load(
            name="harboria_ruby_hadamard_cuda_v1",
            sources=[
                str(root / "csrc" / "bindings.cpp"),
                str(root / "csrc" / "hadamard_cuda.cu"),
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=os.getenv("HARBORIA_CUDA_VERBOSE", "0") == "1",
        )
        return _EXTENSION
    except BaseException as exc:
        _EXTENSION_ERROR = exc
        raise


def native_hadamard_available() -> bool:
    """Whether this runtime has CUDA and nvcc available; does not compile."""
    if not torch.cuda.is_available():
        return False
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        return CUDA_HOME is not None
    except Exception:
        return False


class _NativeOrthoHadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ext = _load_extension()
        ctx.input_shape = tuple(x.shape)
        return ext.ortho_hadamard(x.contiguous()).view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Q is symmetric and self-inverse: Q^T = Q and Q^2 = I.
        ext = _load_extension()
        grad = ext.ortho_hadamard(grad_output.contiguous()).view(ctx.input_shape)
        return grad


def maybe_native_hadamard(x: torch.Tensor) -> Optional[torch.Tensor]:
    """Apply native CUDA Q when explicitly enabled; otherwise return None.

    Set HARBORIA_NATIVE_CUDA=1 in the environment to opt in. The transform is
    implemented for the Ruby model widths D=384 (10M) and D=768 (100M).
    Build failures are raised rather than silently hiding a broken native path.
    """
    if os.getenv("HARBORIA_NATIVE_CUDA", "0") != "1":
        return None
    if not x.is_cuda or x.ndim < 1 or x.shape[-1] not in (384, 768):
        return None
    return _NativeOrthoHadamard.apply(x.contiguous())
