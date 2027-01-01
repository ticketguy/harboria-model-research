"""Triton kernels for grouped HBC projections and sparse HBC-Slab dispatch.

These kernels preserve the model equations. The HBC-Slab dispatch operates on
(token, top-k slot) routes directly, so it never constructs per-expert masks,
calls mask.any(), or invokes CUDA nonzero() from Python.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _grouped_hbc_forward_kernel(
        X, WG, WU, WD, Y,
        N: tl.constexpr, G: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr, BO: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        pid_o = tl.program_id(2)
        rows = pid_m * BM + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        rr = tl.arange(0, BR)
        oo = pid_o * BO + tl.arange(0, BO)

        acc_g = tl.zeros((BM, BR), dtype=tl.float32)
        acc_u = tl.zeros((BM, BR), dtype=tl.float32)
        for d0 in range(0, D, BK):
            ds = d0 + kk
            x = tl.load(
                X + (rows[:, None] * G + pid_g) * D + ds[None, :],
                mask=(rows[:, None] < N) & (ds[None, :] < D),
                other=0,
            ).to(tl.float32)
            wg = tl.load(
                WG + pid_g * R * D + rr[None, :] * D + ds[:, None],
                mask=(rr[None, :] < R) & (ds[:, None] < D),
                other=0,
            ).to(tl.float32)
            wu = tl.load(
                WU + pid_g * R * D + rr[None, :] * D + ds[:, None],
                mask=(rr[None, :] < R) & (ds[:, None] < D),
                other=0,
            ).to(tl.float32)
            acc_g += tl.dot(x, wg)
            acc_u += tl.dot(x, wu)

        gate = acc_g
        up = acc_u
        silu_gate = gate / (1.0 + tl.exp(-gate))
        hidden = silu_gate * up
        wd = tl.load(
            WD + pid_g * D * R + oo[None, :] * R + rr[:, None],
            mask=(oo[None, :] < D) & (rr[:, None] < R),
            other=0,
        ).to(tl.float32)
        out = tl.dot(hidden, wd)
        tl.store(
            Y + (rows[:, None] * G + pid_g) * D + oo[None, :],
            out,
            mask=(rows[:, None] < N) & (oo[None, :] < D),
        )


    @triton.jit
    def _grouped_hbc_backward_kernel(
        X, WG, WU, WD, DY, DX, DWG, DWU, DWD,
        N: tl.constexpr, G: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
        BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        rows = pid_m * BM + tl.arange(0, BM)
        dd = tl.arange(0, BD)
        rr = tl.arange(0, BR)

        x = tl.load(
            X + (rows[:, None] * G + pid_g) * D + dd[None, :],
            mask=(rows[:, None] < N) & (dd[None, :] < D),
            other=0,
        ).to(tl.float32)
        dy = tl.load(
            DY + (rows[:, None] * G + pid_g) * D + dd[None, :],
            mask=(rows[:, None] < N) & (dd[None, :] < D),
            other=0,
        ).to(tl.float32)

        wg = tl.load(
            WG + pid_g * R * D + rr[:, None] * D + dd[None, :],
            mask=(rr[:, None] < R) & (dd[None, :] < D),
            other=0,
        ).to(tl.float32)
        wu = tl.load(
            WU + pid_g * R * D + rr[:, None] * D + dd[None, :],
            mask=(rr[:, None] < R) & (dd[None, :] < D),
            other=0,
        ).to(tl.float32)
        wd = tl.load(
            WD + pid_g * D * R + dd[:, None] * R + rr[None, :],
            mask=(dd[:, None] < D) & (rr[None, :] < R),
            other=0,
        ).to(tl.float32)

        gate = tl.dot(x, tl.trans(wg))
        up = tl.dot(x, tl.trans(wu))
        hidden = (gate / (1.0 + tl.exp(-gate))) * up
        grad_hidden = tl.dot(dy, wd)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        grad_gate = grad_hidden * up * sig * (1.0 + gate * (1.0 - sig))
        grad_up = grad_hidden * (gate * sig)

        dx = tl.dot(grad_gate, wg) + tl.dot(grad_up, wu)
        tl.store(
            DX + (rows[:, None] * G + pid_g) * D + dd[None, :],
            dx,
            mask=(rows[:, None] < N) & (dd[None, :] < D),
        )

        dwg = tl.dot(tl.trans(grad_gate), x)
        dwu = tl.dot(tl.trans(grad_up), x)
        dwd = tl.dot(tl.trans(dy), hidden)
        tl.atomic_add(
            DWG + pid_g * R * D + rr[:, None] * D + dd[None, :],
            dwg,
            mask=(rr[:, None] < R) & (dd[None, :] < D),
            sem="relaxed",
        )
        tl.atomic_add(
            DWU + pid_g * R * D + rr[:, None] * D + dd[None, :],
            dwu,
            mask=(rr[:, None] < R) & (dd[None, :] < D),
            sem="relaxed",
        )
        tl.atomic_add(
            DWD + pid_g * D * R + dd[:, None] * R + rr[None, :],
            dwd,
            mask=(dd[:, None] < D) & (rr[None, :] < R),
            sem="relaxed",
        )


    @triton.jit
    def _cold_slab_forward_kernel(
        X, WG, WU, WD, ROUTES, Y,
        N: tl.constexpr, K: tl.constexpr, M: tl.constexpr,
        D: tl.constexpr, R: tl.constexpr,
        BD: tl.constexpr, BR: tl.constexpr,
    ):
        route = tl.program_id(0)
        n = route // K
        expert = tl.load(ROUTES + route).to(tl.int32)
        rr = tl.arange(0, BR)
        dd = tl.arange(0, BD)

        gate = tl.zeros((BR,), dtype=tl.float32)
        up = tl.zeros((BR,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            ds = d0 + dd
            xv = tl.load(X + n * D + ds, mask=ds < D, other=0).to(tl.float32)
            wgp = WG + expert * R * D + rr[:, None] * D + ds[None, :]
            wup = WU + expert * R * D + rr[:, None] * D + ds[None, :]
            wg = tl.load(wgp, mask=(rr[:, None] < R) & (ds[None, :] < D), other=0).to(tl.float32)
            wu = tl.load(wup, mask=(rr[:, None] < R) & (ds[None, :] < D), other=0).to(tl.float32)
            gate += tl.sum(wg * xv[None, :], axis=1)
            up += tl.sum(wu * xv[None, :], axis=1)

        silu_gate = gate / (1.0 + tl.exp(-gate))
        hidden = silu_gate * up
        for d0 in range(0, D, BD):
            ds = d0 + dd
            wdp = WD + expert * D * R + ds[:, None] * R + rr[None, :]
            wd = tl.load(wdp, mask=(ds[:, None] < D) & (rr[None, :] < R), other=0).to(tl.float32)
            out = tl.sum(wd * hidden[None, :], axis=1)
            tl.store(Y + route * D + ds, out, mask=ds < D)


    @triton.jit
    def _cold_slab_backward_kernel(
        X, WG, WU, WD, ROUTES, DY,
        DX_ROUTE, DWG, DWU, DWD,
        N: tl.constexpr, K: tl.constexpr, M: tl.constexpr,
        D: tl.constexpr, R: tl.constexpr,
        BD: tl.constexpr, BR: tl.constexpr,
    ):
        route = tl.program_id(0)
        n = route // K
        expert = tl.load(ROUTES + route).to(tl.int32)
        rr = tl.arange(0, BR)
        dd = tl.arange(0, BD)

        gate = tl.zeros((BR,), dtype=tl.float32)
        up = tl.zeros((BR,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            ds = d0 + dd
            xv = tl.load(X + n * D + ds, mask=ds < D, other=0).to(tl.float32)
            wg = tl.load(
                WG + expert * R * D + rr[:, None] * D + ds[None, :],
                mask=(rr[:, None] < R) & (ds[None, :] < D), other=0
            ).to(tl.float32)
            wu = tl.load(
                WU + expert * R * D + rr[:, None] * D + ds[None, :],
                mask=(rr[:, None] < R) & (ds[None, :] < D), other=0
            ).to(tl.float32)
            gate += tl.sum(wg * xv[None, :], axis=1)
            up += tl.sum(wu * xv[None, :], axis=1)

        sig = 1.0 / (1.0 + tl.exp(-gate))
        silu_gate = gate * sig
        hidden = silu_gate * up
        grad_hidden = tl.zeros((BR,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            ds = d0 + dd
            dy = tl.load(DY + route * D + ds, mask=ds < D, other=0).to(tl.float32)
            wd = tl.load(
                WD + expert * D * R + ds[:, None] * R + rr[None, :],
                mask=(ds[:, None] < D) & (rr[None, :] < R), other=0
            ).to(tl.float32)
            grad_hidden += tl.sum(wd * dy[:, None], axis=0)

        grad_gate = grad_hidden * up * sig * (1.0 + gate * (1.0 - sig))
        grad_up = grad_hidden * silu_gate

        for d0 in range(0, D, BD):
            ds = d0 + dd
            xv = tl.load(X + n * D + ds, mask=ds < D, other=0).to(tl.float32)
            dy = tl.load(DY + route * D + ds, mask=ds < D, other=0).to(tl.float32)
            wg = tl.load(
                WG + expert * R * D + rr[:, None] * D + ds[None, :],
                mask=(rr[:, None] < R) & (ds[None, :] < D), other=0
            ).to(tl.float32)
            wu = tl.load(
                WU + expert * R * D + rr[:, None] * D + ds[None, :],
                mask=(rr[:, None] < R) & (ds[None, :] < D), other=0
            ).to(tl.float32)
            dx = tl.sum(grad_gate[:, None] * wg + grad_up[:, None] * wu, axis=0)
            tl.store(DX_ROUTE + route * D + ds, dx, mask=ds < D)

            dwg = grad_gate[:, None] * xv[None, :]
            dwu = grad_up[:, None] * xv[None, :]
            tl.atomic_add(
                DWG + expert * R * D + rr[:, None] * D + ds[None, :],
                dwg, mask=(rr[:, None] < R) & (ds[None, :] < D), sem="relaxed"
            )
            tl.atomic_add(
                DWU + expert * R * D + rr[:, None] * D + ds[None, :],
                dwu, mask=(rr[:, None] < R) & (ds[None, :] < D), sem="relaxed"
            )
            dwd = dy[:, None] * hidden[None, :]
            tl.atomic_add(
                DWD + expert * D * R + ds[:, None] * R + rr[None, :],
                dwd, mask=(ds[:, None] < D) & (rr[None, :] < R), sem="relaxed"
            )


class _GroupedHBCStage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down):
        n, groups, d_group = x.shape
        rank = w_gate.shape[1]
        out = torch.empty_like(x)
        bm, bk, bo = 16, 32, 32
        br = triton.next_power_of_2(rank)
        grid = (triton.cdiv(n, bm), groups, triton.cdiv(d_group, bo))
        _grouped_hbc_forward_kernel[grid](
            x, w_gate, w_up, w_down, out,
            n, groups, d_group, rank,
            bm, bk, br, bo,
            num_warps=4,
        )
        ctx.save_for_backward(x, w_gate, w_up, w_down)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w_gate, w_up, w_down = ctx.saved_tensors
        n, groups, d_group = x.shape
        rank = w_gate.shape[1]
        grad_x = torch.empty_like(x)
        grad_w_gate = torch.zeros_like(w_gate, dtype=torch.float32)
        grad_w_up = torch.zeros_like(w_up, dtype=torch.float32)
        grad_w_down = torch.zeros_like(w_down, dtype=torch.float32)
        bm = 16
        bd = triton.next_power_of_2(d_group)
        br = triton.next_power_of_2(rank)
        _grouped_hbc_backward_kernel[(triton.cdiv(n, bm), groups)](
            x, w_gate, w_up, w_down, grad_out.contiguous(),
            grad_x, grad_w_gate, grad_w_up, grad_w_down,
            n, groups, d_group, rank, bm, bd, br,
            num_warps=4,
        )
        return (
            grad_x,
            grad_w_gate.to(w_gate.dtype),
            grad_w_up.to(w_up.dtype),
            grad_w_down.to(w_down.dtype),
        )


class _ColdSlabDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down, route_indices):
        n, d = x.shape
        k = route_indices.shape[1]
        experts, rank, _ = w_gate.shape
        out = torch.empty((n, k, d), device=x.device, dtype=x.dtype)
        br = triton.next_power_of_2(rank)
        _cold_slab_forward_kernel[(n * k,)](
            x, w_gate, w_up, w_down, route_indices, out,
            n, k, experts, d, rank, 32, br,
            num_warps=4,
        )
        ctx.save_for_backward(x, w_gate, w_up, w_down, route_indices)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w_gate, w_up, w_down, route_indices = ctx.saved_tensors
        n, d = x.shape
        k = route_indices.shape[1]
        experts, rank, _ = w_gate.shape
        grad_route_x = torch.empty((n, k, d), device=x.device, dtype=torch.float32)
        grad_wg = torch.zeros_like(w_gate, dtype=torch.float32)
        grad_wu = torch.zeros_like(w_up, dtype=torch.float32)
        grad_wd = torch.zeros_like(w_down, dtype=torch.float32)
        _cold_slab_backward_kernel[(n * k,)](
            x, w_gate, w_up, w_down, route_indices, grad_out.contiguous(),
            grad_route_x, grad_wg, grad_wu, grad_wd,
            n, k, experts, d, rank, 32, triton.next_power_of_2(rank),
            num_warps=4,
        )
        grad_x = grad_route_x.sum(dim=1).to(x.dtype)
        return grad_x, grad_wg.to(w_gate.dtype), grad_wu.to(w_up.dtype), grad_wd.to(w_down.dtype), None


def maybe_grouped_hbc_stage(x, w_gate, w_up, w_down) -> Optional[torch.Tensor]:
    """Fused Triton HBC stage. Returns None when the Triton path is disabled."""
    if (
        not HAS_TRITON
        or os.getenv("HARBORIA_TRITON_HBC", "0") != "1"
        or not x.is_cuda
    ):
        return None
    return _GroupedHBCStage.apply(x.contiguous(), w_gate.contiguous(), w_up.contiguous(), w_down.contiguous())


def maybe_cold_slab_dispatch(x, w_gate, w_up, w_down, route_indices) -> Optional[torch.Tensor]:
    """Sparse route-native cold slab dispatch with a custom atomic-add backward."""
    if (
        not HAS_TRITON
        or os.getenv("HARBORIA_TRITON_SLAB", "0") != "1"
        or not x.is_cuda
    ):
        return None
    return _ColdSlabDispatch.apply(
        x.contiguous(), w_gate.contiguous(), w_up.contiguous(), w_down.contiguous(),
        route_indices.contiguous(),
    )
