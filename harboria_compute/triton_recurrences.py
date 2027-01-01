"""Triton implementations of the shared affine recurrences.

The scan kernels implement the same causal equations as the original PyTorch
reference paths. Each kernel has an explicit backward; the reference remains
available as the fallback and as the parity oracle.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def _enabled(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and x.is_cuda
        and os.getenv("HARBORIA_TRITON_RECURRENCES", "0") == "1"
    )


if HAS_TRITON:
    @triton.jit
    def _affine_scan_fwd(A, B, INIT, OUT,
                         T: tl.constexpr, LANES: tl.constexpr,
                         A_LANES: tl.constexpr, REPEAT_A: tl.constexpr,
                         BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        lane = block * BLOCK + tl.arange(0, BLOCK)
        a_lane = lane // REPEAT_A
        state = tl.load(INIT + batch * LANES + lane, mask=lane < LANES, other=0).to(tl.float32)
        for t in range(0, T):
            aa = tl.load(A + (batch * T + t) * A_LANES + a_lane,
                         mask=lane < LANES, other=1).to(tl.float32)
            bb = tl.load(B + (batch * T + t) * LANES + lane,
                         mask=lane < LANES, other=0).to(tl.float32)
            state = aa * state + bb
            tl.store(OUT + (batch * T + t) * LANES + lane, state, mask=lane < LANES)


    @triton.jit
    def _affine_scan_bwd(A, INIT, OUT, DOUT, DA_EXPANDED, DB, DINIT,
                         T: tl.constexpr, LANES: tl.constexpr,
                         A_LANES: tl.constexpr, REPEAT_A: tl.constexpr,
                         BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        lane = block * BLOCK + tl.arange(0, BLOCK)
        a_lane = lane // REPEAT_A
        carry = tl.zeros((BLOCK,), dtype=tl.float32)
        for rev in range(0, T):
            t = T - 1 - rev
            g = tl.load(DOUT + (batch * T + t) * LANES + lane,
                        mask=lane < LANES, other=0).to(tl.float32) + carry
            if t == 0:
                prev = tl.load(INIT + batch * LANES + lane,
                               mask=lane < LANES, other=0).to(tl.float32)
            else:
                prev = tl.load(OUT + (batch * T + t - 1) * LANES + lane,
                               mask=lane < LANES, other=0).to(tl.float32)
            aa = tl.load(A + (batch * T + t) * A_LANES + a_lane,
                         mask=lane < LANES, other=1).to(tl.float32)
            tl.store(DA_EXPANDED + (batch * T + t) * LANES + lane,
                     g * prev, mask=lane < LANES)
            tl.store(DB + (batch * T + t) * LANES + lane, g, mask=lane < LANES)
            carry = aa * g
        tl.store(DINIT + batch * LANES + lane, carry, mask=lane < LANES)


    @triton.jit
    def _ema_fwd(X, RHO, Y, PREV,
                 T: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        d = block * BLOCK + tl.arange(0, BLOCK)
        rho = tl.load(RHO).to(tl.float32)
        h = tl.zeros((BLOCK,), dtype=tl.float32)
        one_minus = 1.0 - rho
        for t in range(0, T):
            tl.store(PREV + (batch * T + t) * D + d, h, mask=d < D)
            if t == 0:
                x_prev = tl.zeros((BLOCK,), dtype=tl.float32)
            else:
                x_prev = tl.load(X + (batch * T + t - 1) * D + d,
                                 mask=d < D, other=0).to(tl.float32)
            h = rho * h + one_minus * x_prev
            tl.store(Y + (batch * T + t) * D + d, h, mask=d < D)


    @triton.jit
    def _ema_bwd(X, RHO, PREV, DOUT, DX, DRHO_PART,
                 T: tl.constexpr, D: tl.constexpr, N_BLOCKS: tl.constexpr,
                 BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        d = block * BLOCK + tl.arange(0, BLOCK)
        rho = tl.load(RHO).to(tl.float32)
        one_minus = 1.0 - rho
        carry = tl.zeros((BLOCK,), dtype=tl.float32)
        grad_rho = tl.zeros((BLOCK,), dtype=tl.float32)
        for rev in range(0, T):
            t = T - 1 - rev
            gy = tl.load(DOUT + (batch * T + t) * D + d,
                         mask=d < D, other=0).to(tl.float32)
            g = gy + rho * carry
            prev = tl.load(PREV + (batch * T + t) * D + d,
                           mask=d < D, other=0).to(tl.float32)
            if t == 0:
                x_prev = tl.zeros((BLOCK,), dtype=tl.float32)
            else:
                x_prev = tl.load(X + (batch * T + t - 1) * D + d,
                                 mask=d < D, other=0).to(tl.float32)
                tl.store(DX + (batch * T + t - 1) * D + d,
                         one_minus * g, mask=d < D)
            grad_rho += g * (prev - x_prev)
            carry = g
        partial = tl.sum(grad_rho, axis=0)
        tl.store(DRHO_PART + batch * N_BLOCKS + block, partial)


    @triton.jit
    def _laplace_fwd(X, A_RAW, W, MIX, Y, PREV_RE, PREV_IM,
                     T: tl.constexpr, C: tl.constexpr, CLAMP_DECAY: tl.constexpr,
                     BC: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        c = block * BC + tl.arange(0, BC)
        a_raw = tl.load(A_RAW + c, mask=c < C, other=0).to(tl.float32)
        w = tl.load(W + c, mask=c < C, other=0).to(tl.float32)
        mix = tl.load(MIX + c, mask=c < C, other=0).to(tl.float32)
        softplus = tl.maximum(a_raw, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(a_raw)))
        r_raw = tl.exp(-(softplus + 1.0e-4))
        if CLAMP_DECAY:
            r_decay = tl.maximum(r_raw, 1.0e-7)
        else:
            r_decay = r_raw
        ar = r_decay * tl.cos(w)
        ai = r_decay * tl.sin(w)
        beta = 1.0 - r_raw
        hr = tl.zeros((BC,), dtype=tl.float32)
        hi = tl.zeros((BC,), dtype=tl.float32)
        for t in range(0, T):
            tl.store(PREV_RE + (batch * T + t) * C + c, hr, mask=c < C)
            tl.store(PREV_IM + (batch * T + t) * C + c, hi, mask=c < C)
            xr = tl.load(X + (batch * T + t) * (2 * C) + 2 * c,
                         mask=c < C, other=0).to(tl.float32)
            xi = tl.load(X + (batch * T + t) * (2 * C) + 2 * c + 1,
                         mask=c < C, other=0).to(tl.float32)
            next_r = ar * hr - ai * hi + beta * xr
            next_i = ai * hr + ar * hi + beta * xi
            hr, hi = next_r, next_i
            tl.store(Y + (batch * T + t) * (2 * C) + 2 * c,
                     mix * hr, mask=c < C)
            tl.store(Y + (batch * T + t) * (2 * C) + 2 * c + 1,
                     mix * hi, mask=c < C)


    @triton.jit
    def _laplace_bwd(X, A_RAW, W, MIX, PREV_RE, PREV_IM, DOUT, DX,
                     DA_BATCH, DW_BATCH, DMIX_BATCH,
                     T: tl.constexpr, C: tl.constexpr, CLAMP_DECAY: tl.constexpr,
                     BC: tl.constexpr):
        batch = tl.program_id(0)
        block = tl.program_id(1)
        c = block * BC + tl.arange(0, BC)
        a_raw = tl.load(A_RAW + c, mask=c < C, other=0).to(tl.float32)
        w = tl.load(W + c, mask=c < C, other=0).to(tl.float32)
        mix = tl.load(MIX + c, mask=c < C, other=0).to(tl.float32)
        softplus = tl.maximum(a_raw, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(a_raw)))
        sig_a = 1.0 / (1.0 + tl.exp(-a_raw))
        r_raw = tl.exp(-(softplus + 1.0e-4))
        if CLAMP_DECAY:
            r_decay = tl.maximum(r_raw, 1.0e-7)
            decay_grad = (r_raw > 1.0e-7).to(tl.float32)
        else:
            r_decay = r_raw
            decay_grad = 1.0
        cw = tl.cos(w)
        sw = tl.sin(w)
        ar = r_decay * cw
        ai = r_decay * sw
        beta = 1.0 - r_raw

        carry_r = tl.zeros((BC,), dtype=tl.float32)
        carry_i = tl.zeros((BC,), dtype=tl.float32)
        grad_r = tl.zeros((BC,), dtype=tl.float32)
        grad_w = tl.zeros((BC,), dtype=tl.float32)
        grad_mix = tl.zeros((BC,), dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            gy_r = tl.load(DOUT + (batch * T + t) * (2 * C) + 2 * c,
                           mask=c < C, other=0).to(tl.float32)
            gy_i = tl.load(DOUT + (batch * T + t) * (2 * C) + 2 * c + 1,
                           mask=c < C, other=0).to(tl.float32)
            prev_r = tl.load(PREV_RE + (batch * T + t) * C + c,
                             mask=c < C, other=0).to(tl.float32)
            prev_i = tl.load(PREV_IM + (batch * T + t) * C + c,
                             mask=c < C, other=0).to(tl.float32)
            xr = tl.load(X + (batch * T + t) * (2 * C) + 2 * c,
                         mask=c < C, other=0).to(tl.float32)
            xi = tl.load(X + (batch * T + t) * (2 * C) + 2 * c + 1,
                         mask=c < C, other=0).to(tl.float32)

            g_r = gy_r * mix + ar * carry_r + ai * carry_i
            g_i = gy_i * mix - ai * carry_r + ar * carry_i
            h_r = ar * prev_r - ai * prev_i + beta * xr
            h_i = ai * prev_r + ar * prev_i + beta * xi

            d_ar = g_r * prev_r + g_i * prev_i
            d_ai = -g_r * prev_i + g_i * prev_r
            d_beta = g_r * xr + g_i * xi
            d_r_raw = decay_grad * (d_ar * cw + d_ai * sw) - d_beta
            grad_r += d_r_raw * (-r_raw * sig_a)
            grad_w += d_ar * (-r_decay * sw) + d_ai * (r_decay * cw)
            grad_mix += gy_r * h_r + gy_i * h_i

            tl.store(DX + (batch * T + t) * (2 * C) + 2 * c,
                     beta * g_r, mask=c < C)
            tl.store(DX + (batch * T + t) * (2 * C) + 2 * c + 1,
                     beta * g_i, mask=c < C)

            carry_r = ar * g_r + ai * g_i
            carry_i = -ai * g_r + ar * g_i

        tl.store(DA_BATCH + batch * C + c, grad_r, mask=c < C)
        tl.store(DW_BATCH + batch * C + c, grad_w, mask=c < C)
        tl.store(DMIX_BATCH + batch * C + c, grad_mix, mask=c < C)


class _AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, initial, repeat_a: int):
        batch, t, a_lanes = a.shape
        lanes = b.shape[-1]
        out = torch.empty((batch, t, lanes), device=b.device, dtype=b.dtype)
        block = 128
        _affine_scan_fwd[(batch, triton.cdiv(lanes, block))](
            a.contiguous(), b.contiguous(), initial.contiguous(), out,
            t, lanes, a_lanes, repeat_a, block, num_warps=4,
        )
        ctx.repeat_a = repeat_a
        ctx.a_lanes = a_lanes
        ctx.save_for_backward(a.contiguous(), initial.contiguous(), out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        a, initial, out = ctx.saved_tensors
        batch, t, a_lanes = a.shape
        lanes = out.shape[-1]
        block = 128
        grad_a_expanded = torch.empty_like(out, dtype=torch.float32)
        grad_b = torch.empty_like(out, dtype=torch.float32)
        grad_initial = torch.empty_like(initial, dtype=torch.float32)
        _affine_scan_bwd[(batch, triton.cdiv(lanes, block))](
            a, initial, out, grad_out.contiguous().float(),
            grad_a_expanded, grad_b, grad_initial,
            t, lanes, a_lanes, ctx.repeat_a, block, num_warps=4,
        )
        if ctx.repeat_a == 1:
            grad_a = grad_a_expanded.to(a.dtype)
        else:
            grad_a = grad_a_expanded.reshape(
                batch, t, a_lanes, ctx.repeat_a
            ).sum(dim=-1).to(a.dtype)
        return grad_a, grad_b.to(grad_out.dtype), grad_initial.to(initial.dtype), None


class _CausalEMAPrev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rho):
        b, t, d = x.shape
        y = torch.empty_like(x)
        prev = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
        block = 128
        _ema_fwd[(b, triton.cdiv(d, block))](
            x.contiguous(), rho.float().contiguous(), y, prev,
            t, d, block, num_warps=4,
        )
        ctx.save_for_backward(x, rho, prev)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, rho, prev = ctx.saved_tensors
        b, t, d = x.shape
        dx = torch.zeros_like(x)
        n_blocks = triton.cdiv(d, 128)
        drho_part = torch.empty((b, n_blocks), device=x.device, dtype=torch.float32)
        _ema_bwd[(b, n_blocks)](
            x.contiguous(), rho.float().contiguous(), prev, grad_out.contiguous(),
            dx, drho_part, t, d, n_blocks, 128, num_warps=4,
        )
        drho = drho_part.sum().reshape_as(rho).to(rho.dtype)
        return dx, drho


class _Laplace1D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a_raw, w, mix, clamp_decay: bool):
        b, t, d = x.shape
        c = d // 2
        y = torch.empty_like(x)
        prev_r = torch.empty((b, t, c), device=x.device, dtype=torch.float32)
        prev_i = torch.empty_like(prev_r)
        _laplace_fwd[(b, triton.cdiv(c, 32))](
            x.contiguous(), a_raw.contiguous(), w.contiguous(), mix.contiguous(),
            y, prev_r, prev_i, t, c, clamp_decay, 32, num_warps=4,
        )
        ctx.clamp_decay = clamp_decay
        ctx.save_for_backward(x, a_raw, w, mix, prev_r, prev_i)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, a_raw, w, mix, prev_r, prev_i = ctx.saved_tensors
        b, t, d = x.shape
        c = d // 2
        dx = torch.empty_like(x)
        da_batch = torch.empty((b, c), device=x.device, dtype=torch.float32)
        dw_batch = torch.empty_like(da_batch)
        dm_batch = torch.empty_like(da_batch)
        _laplace_bwd[(b, triton.cdiv(c, 32))](
            x.contiguous(), a_raw.contiguous(), w.contiguous(), mix.contiguous(),
            prev_r, prev_i, grad_out.contiguous(), dx,
            da_batch, dw_batch, dm_batch, t, c, ctx.clamp_decay, 32, num_warps=4,
        )
        da = da_batch.sum(dim=0).to(a_raw.dtype)
        dw = dw_batch.sum(dim=0).to(w.dtype)
        dm = dm_batch.sum(dim=0).to(mix.dtype)
        return dx, da, dw, dm, None


def affine_scan(a: torch.Tensor, b: torch.Tensor, initial: torch.Tensor,
                repeat_a: int = 1) -> torch.Tensor:
    """Return the exact recurrence state sequence h[t]=a[t]*h[t-1]+b[t].

    a: [B,T,A], b: [B,T,N], initial: [B,N]. For per-register-file updates,
    repeat_a=m repeats each register's scalar decay across its m-dimensional
    value vector.
    """
    if b.ndim != 3 or a.ndim != 3 or initial.ndim != 2:
        raise ValueError("affine_scan expects a=[B,T,A], b=[B,T,N], initial=[B,N]")
    batch, t, lanes = b.shape
    if a.shape[:2] != (batch, t):
        raise ValueError("affine_scan a and b batch/time dimensions must match")
    if repeat_a < 1 or a.shape[-1] * repeat_a != lanes:
        raise ValueError("repeat_a must expand the affine coefficients to the b lane count")
    if initial.shape != (batch, lanes):
        raise ValueError("affine_scan initial state must have shape [B,N]")
    if _enabled(b):
        return _AffineScan.apply(a.contiguous(), b.contiguous(), initial.contiguous(), int(repeat_a))
    a_expanded = a.repeat_interleave(repeat_a, dim=-1)
    state = initial
    outputs = []
    for step in range(t):
        state = a_expanded[:, step] * state + b[:, step]
        outputs.append(state)
    return torch.stack(outputs, dim=1)


def maybe_causal_ema_prev(x: torch.Tensor, rho: torch.Tensor) -> Optional[torch.Tensor]:
    if not _enabled(x):
        return None
    return _CausalEMAPrev.apply(x.contiguous(), rho.contiguous())


def maybe_laplace1d(x: torch.Tensor, a_raw: torch.Tensor,
                    w: torch.Tensor, mix: torch.Tensor,
                    clamp_decay: bool = False) -> Optional[torch.Tensor]:
    """Use the Laplace recurrence; clamp_decay matches the 10M FFT reference's
    r.clamp(min=1e-7) in the exponential kernel while retaining beta=1-r_raw.
    The 100M FFT reference does not clamp and uses the default False.
    """
    if not _enabled(x):
        return None
    if x.shape[-1] % 2:
        raise ValueError("Laplace1D expects an even feature width")
    return _Laplace1D.apply(
        x.contiguous(), a_raw.contiguous(), w.contiguous(), mix.contiguous(), bool(clamp_decay)
    )
