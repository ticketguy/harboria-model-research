"""PyTorch operations shared by Ruby HBC implementations."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .triton_hbc import maybe_grouped_hbc_stage
except Exception:
    maybe_grouped_hbc_stage = None


def grouped_hbc_stage(
    x_grouped: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Run one grouped SwiGLU stage with two batched GEMMs.

    Args:
        x_grouped: [N, G, Dg]
        w_gate:    [G, R, Dg]
        w_up:      [G, R, Dg]
        w_down:    [G, Dg, R]

    Returns:
        [N, G, Dg]

    The gate and up projections are concatenated along their output dimension,
    computed in one batched GEMM, split, passed through SiLU multiplication,
    and projected down in a second batched GEMM. This preserves the HBC stage
    equations and parameter tensors while reducing three einsum operations to
    two batched matrix multiplications.
    """
    if x_grouped.ndim != 3:
        raise ValueError(f"x_grouped must be [N,G,Dg], got {tuple(x_grouped.shape)}")
    if maybe_grouped_hbc_stage is not None:
        fused = maybe_grouped_hbc_stage(x_grouped, w_gate, w_up, w_down)
        if fused is not None:
            return fused
    if w_gate.ndim != 3 or w_up.ndim != 3 or w_down.ndim != 3:
        raise ValueError("HBC stage weights must be rank-3 grouped tensors")

    n, groups, d_group = x_grouped.shape
    if w_gate.shape != w_up.shape:
        raise ValueError("w_gate and w_up must have identical shapes")
    if w_gate.shape[0] != groups or w_gate.shape[2] != d_group:
        raise ValueError("HBC input and gate/up weight dimensions do not match")
    rank = w_gate.shape[1]
    if w_down.shape != (groups, d_group, rank):
        raise ValueError("w_down must have shape [G,Dg,R]")

    # Batched GEMM layout: [G,N,Dg] @ [G,Dg,2R] -> [G,N,2R].
    x_g = x_grouped.transpose(0, 1).contiguous()
    gate_up_weight = torch.cat((w_gate, w_up), dim=1)
    gate_up = torch.bmm(x_g, gate_up_weight.transpose(1, 2))
    gate, up = gate_up.split(rank, dim=-1)
    hidden = F.silu(gate) * up

    # [G,N,R] @ [G,R,Dg] -> [G,N,Dg].
    out = torch.bmm(hidden, w_down.transpose(1, 2))
    return out.transpose(0, 1).contiguous().view(n, groups, d_group)
