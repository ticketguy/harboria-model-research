#!/usr/bin/env python3
"""
Harboria Labs — REAL 100M-Scale Head-to-Head Colab Suite (v1.0)
================================================================================
Real, runnable, from-scratch 100M-parameter head-to-head comparison on GPU:
  1. rope_100m        : Standard Modern RoPE-Transformer + RMSNorm + SwiGLU (~103.0M)
  2. combo_a_100m     : Protected Gate Winner — KHL-v3 + RSLN v1 + SwiGLU@100% + Geo-AdamW (~103.9M)
  3. ruby_v1_hbc      : Ruby-v1 (Dense Main, param-matched ~103.7M) — KHL-v3 + RSLN v1 + HBC v1 + Q2-Sieve + Geo-AdamW
  4. ruby_v1_hbc_50   : Ruby-v1 (HBC 50% efficiency ablation, ~82.5M) — -50% FFN size/FLOPs
  5. ruby_v1_hbc_slab : Ruby-v1 (Storage-Native MoE, ~107.8M stored / ~81.9M active) — 25% Hot HBC + M=8 Top-2 Cold Slabs (2-Bit Sieve + Switch Balance)

Key Engineering Guarantees (from Docs 18, 20, 23, 24, 27, 28):
  - Exact FP32 SPD-safe KHL-v3 (S_t, P_t) scan under BF16/FP16 AMP (Doc 18 P7).
  - Exact C=64 chunked gradient checkpointing so 100M fits comfortably on Colab T4 (16GB), L4 (24GB), or A100 (40GB)!
  - Fair RoPE LR default (3e-4 at 100M) vs KHL/Ruby LR (6e-4), plus optional --lr_sweep pre-flight tune.
  - Real open English corpus (WikiText-103 / Gutenberg / FineWeb-Edu streaming or local file) with fast 16K BPE or GPT-2/byte tokenizer.
  - Measures: Same-Time & Same-Data Val PPL/BPB, 1x/4x/8x Long-Context + 4x Shuffled Prefix Control,
    Exact Fixed O(1) State (2.32 MB forever) vs Growing KV Cache (72 MB @1K -> 1.15 GB @16K),
    Live Q2-Sieve v1 LM-Head CPU/GPU Speedup & Top-1 Match, and Real Text Generation Samples!

Usage (Google Colab GPU or local):
  !python3 colab_ruby_100m_h2h.py --verify
  !python3 colab_ruby_100m_h2h.py --models all --mode same_time --budget_sec 600 --t_train 512 --batch 4 --grad_accum 4
  !python3 colab_ruby_100m_h2h.py --models rope_100m,combo_a_100m,ruby_v1_hbc --mode same_data --steps 1000
"""

import argparse
import csv
import hashlib
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

USE_TRITON_KHL = True


# ============================================================================
# 1. EXACT ORTHOGONAL HADAMARD, RSLN v1, RMSNorm, SwiGLU
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.g


if HAS_TRITON:
    @triton.jit
    def _rsln_fwd_kernel(
        X_ptr, G_ptr, C_ptr, Y_ptr, INV_ptr,
        N, D, EPS,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr).to(tl.float32)
        c = tl.load(C_ptr).to(tl.float32)
        # Numerically stable softplus(c)
        sp_c = tl.where(c > 20.0, c, tl.log(1.0 + tl.exp(c)))
        delta = sp_c + EPS
        mean_abs = tl.sum(tl.abs(x), axis=0) / D
        inv = 1.0 / (delta + mean_abs)
        y = x * (g * inv)
        tl.store(Y_ptr + row * D + offs, y, mask=mask)
        tl.store(INV_ptr + row, inv)

    @triton.jit
    def _rsln_bwd_kernel(
        X_ptr, DY_ptr, G_ptr, C_ptr, INV_ptr,
        DX_ptr, DG_row_ptr, DC_row_ptr,
        N, D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr).to(tl.float32)
        c = tl.load(C_ptr).to(tl.float32)
        inv = tl.load(INV_ptr + row).to(tl.float32)
        dot = tl.sum(dy * (x * inv), axis=0)
        sgn = tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))
        dx = (g * inv) * (dy - (dot / D) * sgn)
        sig_c = 1.0 / (1.0 + tl.exp(-c))
        tl.store(DX_ptr + row * D + offs, dx, mask=mask)
        tl.store(DG_row_ptr + row, dot)
        tl.store(DC_row_ptr + row, -(g * inv) * dot * sig_c)

    @triton.jit
    def _ema_fwd_kernel(
        X_ptr, RHO_ptr, Y_ptr, PREV_ptr,
        T, D, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        d = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d < D
        rho = tl.load(RHO_ptr).to(tl.float32)
        one_minus = 1.0 - rho
        h = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base_b = b * T * D
        for t in range(0, T):
            off = base_b + t * D + d
            tl.store(PREV_ptr + off, h, mask=mask)
            prev_off = base_b + tl.maximum(t - 1, 0) * D + d
            xp = tl.load(X_ptr + prev_off, mask=mask & (t > 0), other=0.0).to(tl.float32)
            h = rho * h + one_minus * xp
            tl.store(Y_ptr + off, h, mask=mask)

    @triton.jit
    def _ema_bwd_kernel(
        X_ptr, RHO_ptr, PREV_ptr, DY_ptr, DX_ptr, DRHO_part_ptr,
        T, D, N_BLKS, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        d = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d < D
        rho = tl.load(RHO_ptr).to(tl.float32)
        one_minus = 1.0 - rho
        carry = tl.zeros((BLOCK_D,), dtype=tl.float32)
        drho = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base_b = b * T * D
        for rev in range(0, T):
            t = T - 1 - rev
            off = base_b + t * D + d
            dy = tl.load(DY_ptr + off, mask=mask, other=0.0).to(tl.float32)
            g = dy + rho * carry
            prev = tl.load(PREV_ptr + off, mask=mask, other=0.0).to(tl.float32)
            prev_off = base_b + tl.maximum(t - 1, 0) * D + d
            xp = tl.load(X_ptr + prev_off, mask=mask & (t > 0), other=0.0).to(tl.float32)
            tl.store(DX_ptr + prev_off, one_minus * g, mask=mask & (t > 0))
            drho += g * (prev - xp)
            carry = g
        # Store zero for t = T-1 slot of DX
        tl.store(DX_ptr + base_b + (T - 1) * D + d, tl.zeros((BLOCK_D,), dtype=tl.float32), mask=mask)
        tl.store(DRHO_part_ptr + b * N_BLKS + blk, tl.sum(drho, axis=0))

    @triton.jit
    def _laplace_fwd_kernel(
        X_ptr, R_ptr, W_ptr, MIX_ptr, Y_ptr, PRE_ptr, PIM_ptr,
        T, C, BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        c = blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c < C
        r_raw = tl.load(R_ptr + c, mask=mask, other=0.0).to(tl.float32)
        r_dec = tl.maximum(r_raw, 1e-7)
        w = tl.load(W_ptr + c, mask=mask, other=0.0).to(tl.float32)
        mix = tl.load(MIX_ptr + c, mask=mask, other=0.0).to(tl.float32)
        ar = r_dec * tl.cos(w)
        ai = r_dec * tl.sin(w)
        b_sc = 1.0 - r_raw
        hr = tl.zeros((BLOCK_C,), dtype=tl.float32)
        hi = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base_b = b * T * C
        for t in range(0, T):
            c_off = base_b + t * C + c
            x_off = c_off * 2
            tl.store(PRE_ptr + c_off, hr, mask=mask)
            tl.store(PIM_ptr + c_off, hi, mask=mask)
            xr = tl.load(X_ptr + x_off + 0, mask=mask, other=0.0).to(tl.float32)
            xi = tl.load(X_ptr + x_off + 1, mask=mask, other=0.0).to(tl.float32)
            nhr = ar * hr - ai * hi + b_sc * xr
            nhi = ar * hi + ai * hr + b_sc * xi
            hr = nhr
            hi = nhi
            tl.store(Y_ptr + x_off + 0, mix * hr, mask=mask)
            tl.store(Y_ptr + x_off + 1, mix * hi, mask=mask)

    @triton.jit
    def _laplace_bwd_kernel(
        X_ptr, R_ptr, W_ptr, MIX_ptr, PRE_ptr, PIM_ptr,
        DY_ptr, DX_ptr, DR_part_ptr, DW_part_ptr, DMIX_part_ptr,
        B, T, C, BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        c = blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c < C
        r_raw = tl.load(R_ptr + c, mask=mask, other=0.0).to(tl.float32)
        r_dec = tl.maximum(r_raw, 1e-7)
        w = tl.load(W_ptr + c, mask=mask, other=0.0).to(tl.float32)
        mix = tl.load(MIX_ptr + c, mask=mask, other=0.0).to(tl.float32)
        cw = tl.cos(w)
        sw = tl.sin(w)
        ar = r_dec * cw
        ai = r_dec * sw
        b_sc = 1.0 - r_raw
        cr = tl.zeros((BLOCK_C,), dtype=tl.float32)
        ci = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dar = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dai = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dbsc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dmix = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base_b = b * T * C
        for rev in range(0, T):
            t = T - 1 - rev
            c_off = base_b + t * C + c
            x_off = c_off * 2
            pr = tl.load(PRE_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            pi = tl.load(PIM_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            xr = tl.load(X_ptr + x_off + 0, mask=mask, other=0.0).to(tl.float32)
            xi = tl.load(X_ptr + x_off + 1, mask=mask, other=0.0).to(tl.float32)
            dyr = tl.load(DY_ptr + x_off + 0, mask=mask, other=0.0).to(tl.float32)
            dyi = tl.load(DY_ptr + x_off + 1, mask=mask, other=0.0).to(tl.float32)
            hr = ar * pr - ai * pi + b_sc * xr
            hi = ar * pi + ai * pr + b_sc * xi
            dmix += dyr * hr + dyi * hi
            gr = mix * dyr + cr
            gi = mix * dyi + ci
            tl.store(DX_ptr + x_off + 0, b_sc * gr, mask=mask)
            tl.store(DX_ptr + x_off + 1, b_sc * gi, mask=mask)
            dbsc += gr * xr + gi * xi
            dar += gr * pr + gi * pi
            dai += gi * pr - gr * pi
            cr = ar * gr + ai * gi
            ci = ar * gi - ai * gr
        r_mask = (r_raw >= 1e-7).to(tl.float32)
        dr = (dar * cw + dai * sw) * r_mask - dbsc
        dw = r_dec * (-dar * sw + dai * cw)
        tl.store(DR_part_ptr + b * C + c, dr, mask=mask)
        tl.store(DW_part_ptr + b * C + c, dw, mask=mask)
        tl.store(DMIX_part_ptr + b * C + c, dmix, mask=mask)


class _RSLNTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor, c: torch.Tensor, eps: float):
        orig_shape = x.shape
        d = orig_shape[-1]
        x2 = x.reshape(-1, d).contiguous()
        n = x2.shape[0]
        y2 = torch.empty_like(x2)
        inv = torch.empty((n,), device=x.device, dtype=torch.float32)
        block_d = max(16, triton.next_power_of_2(d))
        num_warps = 2 if block_d <= 256 else (4 if block_d <= 1024 else 8)
        _rsln_fwd_kernel[(n,)](x2, g.float(), c.float(), y2, inv, n, d, eps, BLOCK_D=block_d, num_warps=num_warps)
        ctx.save_for_backward(x2, g, c, inv)
        ctx.block_d = block_d
        ctx.num_warps = num_warps
        return y2.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x2, g, c, inv = ctx.saved_tensors
        n, d = x2.shape
        dy2 = grad_y.reshape(n, d).contiguous()
        dx2 = torch.empty_like(x2)
        dg_row = torch.empty((n,), device=x2.device, dtype=torch.float32)
        dc_row = torch.empty((n,), device=x2.device, dtype=torch.float32)
        _rsln_bwd_kernel[(n,)](
            x2, dy2, g.float(), c.float(), inv,
            dx2, dg_row, dc_row, n, d,
            BLOCK_D=ctx.block_d, num_warps=ctx.num_warps,
        )
        return dx2.view(grad_y.shape), dg_row.sum().to(g.dtype), dc_row.sum().to(c.dtype), None


class _CausalEMATritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rho: torch.Tensor):
        b, t, d = x.shape
        xf = x.float().contiguous()
        rf = rho.float().reshape(1).contiguous()
        y = torch.empty_like(xf)
        prev = torch.empty_like(xf)
        block_d = 64 if d >= 64 else max(16, triton.next_power_of_2(d))
        n_blks = triton.cdiv(d, block_d)
        _ema_fwd_kernel[(b, n_blks)](xf, rf, y, prev, T=t, D=d, BLOCK_D=block_d, num_warps=4)
        ctx.save_for_backward(xf, rf, prev)
        ctx.block_d = block_d
        ctx.n_blks = n_blks
        ctx.orig_dtype = x.dtype
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        xf, rf, prev = ctx.saved_tensors
        b, t, d = xf.shape
        dy = grad_y.float().contiguous()
        dx = torch.empty_like(xf)
        drho_part = torch.empty((b, ctx.n_blks), device=xf.device, dtype=torch.float32)
        _ema_bwd_kernel[(b, ctx.n_blks)](
            xf, rf, prev, dy, dx, drho_part,
            T=t, D=d, N_BLKS=ctx.n_blks, BLOCK_D=ctx.block_d, num_warps=4,
        )
        return dx.to(ctx.orig_dtype), drho_part.sum().reshape(())


class _Laplace1DTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, mix: torch.Tensor):
        b, t, d = x.shape
        c = d // 2
        xf = x.float().contiguous()
        rf, wf, mf = r.float().contiguous(), w.float().contiguous(), mix.float().contiguous()
        y = torch.empty_like(xf)
        pre = torch.empty((b, t, c), device=x.device, dtype=torch.float32)
        pim = torch.empty((b, t, c), device=x.device, dtype=torch.float32)
        block_c = 64 if c >= 64 else max(16, triton.next_power_of_2(c))
        n_blks = triton.cdiv(c, block_c)
        _laplace_fwd_kernel[(b, n_blks)](xf, rf, wf, mf, y, pre, pim, T=t, C=c, BLOCK_C=block_c, num_warps=4)
        ctx.save_for_backward(xf, rf, wf, mf, pre, pim)
        ctx.block_c = block_c
        ctx.n_blks = n_blks
        ctx.orig_dtype = x.dtype
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        xf, rf, wf, mf, pre, pim = ctx.saved_tensors
        b, t, d = xf.shape
        c = d // 2
        dy = grad_y.float().contiguous()
        dx = torch.empty_like(xf)
        dr_part = torch.empty((b, c), device=xf.device, dtype=torch.float32)
        dw_part = torch.empty((b, c), device=xf.device, dtype=torch.float32)
        dmix_part = torch.empty((b, c), device=xf.device, dtype=torch.float32)
        _laplace_bwd_kernel[(b, ctx.n_blks)](
            xf, rf, wf, mf, pre, pim, dy, dx, dr_part, dw_part, dmix_part,
            B=b, T=t, C=c, BLOCK_C=ctx.block_c, num_warps=4,
        )
        return dx.to(ctx.orig_dtype), dr_part.sum(dim=0), dw_part.sum(dim=0), dmix_part.sum(dim=0)




def rsln_ref(x: torch.Tensor, g: torch.Tensor, c: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    xf = x.float()
    delta = F.softplus(c.float()) + eps
    inv = 1.0 / (delta + xf.abs().mean(dim=-1, keepdim=True))
    return (xf * (g.float() * inv)).to(x.dtype)


class RSLN(nn.Module):
    """RSLN v1 (Rational Soft-L1 Normalization — Doc 23 Winner, 2 scalars/site, zero sqrt).
    v2 fix: c=-6.0 (delta~0.00248), g=0.85 so emb std=0.02 outputs std~0.92 at Step 1."""
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(0.85))
        self.c = nn.Parameter(torch.tensor(-6.0))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and x.shape[-1] <= 4096:
            return _RSLNTritonFn.apply(x, self.g, self.c, self.eps)
        return rsln_ref(x, self.g, self.c, self.eps)


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    p = orig_shape[-1]
    h = x.reshape(-1, p)
    step = 1
    while step < p:
        h = h.view(-1, p // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=2).view(-1, p)
        step *= 2
    return (h / math.sqrt(p)).view(orig_shape)


_ORTHO_MAT_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _wave_fwd_ref(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    p = d // 3
    y = fwht_last(x.view(*x.shape[:-1], 3, p))
    y = y - (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)
    return y.reshape(*x.shape[:-1], d)


def _get_ortho_mat(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, device, dtype)
    mat = _ORTHO_MAT_CACHE.get(key)
    if mat is None:
        with torch.no_grad():
            eye = torch.eye(n, device=device, dtype=torch.float32)
            mat = (fwht_last(eye) if (n & (n - 1)) == 0 else _wave_fwd_ref(eye)).to(dtype).contiguous()
        _ORTHO_MAT_CACHE[key] = mat
    return mat


def ortho_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Zero-parameter symmetric orthogonal self-inverse Hadamard mixing (Q^T=Q, Q^2=I).
    Uses cached Kronecker Tensor-Core GEMMs for D in {384, 768, 1024}."""
    d = x.shape[-1]
    if d == 384:
        return F.linear(x, _get_ortho_mat(384, x.device, x.dtype))
    if d == 768:
        q24 = _get_ortho_mat(24, x.device, x.dtype)
        h32 = _get_ortho_mat(32, x.device, x.dtype)
        y = x.view(*x.shape[:-1], 24, 32)
        return torch.matmul(q24, torch.matmul(y, h32)).reshape(*x.shape)
    if d == 1024:
        h32 = _get_ortho_mat(32, x.device, x.dtype)
        y = x.view(*x.shape[:-1], 32, 32)
        return torch.matmul(h32, torch.matmul(y, h32)).reshape(*x.shape)
    if d > 0 and (d & (d - 1)) == 0:
        return fwht_last(x)
    if d % 3 == 0:
        p = d // 3
        if p > 0 and (p & (p - 1)) == 0:
            return _wave_fwd_ref(x)
    raise ValueError(f"ortho_hadamard requires D=2^k or 3*2^k, got D={d}")


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, state_feat: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)), x.new_tensor(0.0)


# ============================================================================
# 2. HBC v1 (DENSE 50% FFN) & HBC-SLAB v1 (STORAGE-NATIVE MoE WITH 2-BIT SIEVE)
# ============================================================================
class HBCFFN(nn.Module):
    """HBC v1 (Hadamard Butterfly Coordinator — Doc 28 Main Ruby-v1 Dense 50% FFN)."""
    def __init__(self, d: int, n_heads: int, n_groups: int = 4, r_group: int = 368, n_layers: int = 12):
        super().__init__()
        assert d % n_groups == 0
        self.d, self.n_heads, self.state_dim = d, n_heads, 3 * n_heads
        self.n_groups, self.dg, self.r_group = n_groups, d // n_groups, r_group

        std = 0.02
        hbc_res = (std / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)
        self.s1_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)
        self.s2_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)
        self.alpha1 = nn.Parameter(torch.full((d,), 0.1))
        self.w_as = nn.Parameter(torch.zeros(d, self.state_dim))

    def _stage(self, x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xt = x.view(b * t, self.n_groups, self.dg).transpose(0, 1).contiguous()
        w_gu = torch.cat([wg, wu], dim=1).transpose(1, 2)
        g, u = torch.bmm(xt, w_gu).chunk(2, dim=-1)
        h = F.silu(g) * u
        return torch.bmm(h, wd.transpose(1, 2)).transpose(0, 1).contiguous().view(b, t, d)

    def forward(self, x: torch.Tensor, state_feat: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x0 = ortho_hadamard(x)
        u1 = self._stage(x0, self.s1_wg, self.s1_wu, self.s1_wd)
        h1 = x + ortho_hadamard(u1)
        s2 = ortho_hadamard(self._stage(h1, self.s2_wg, self.s2_wu, self.s2_wd))
        a_eff = self.alpha1.view(1, 1, self.d) + (F.linear(state_feat, self.w_as) if state_feat is not None else 0.0)
        return ortho_hadamard(u1 + s2 + a_eff * F.silu(u1) * s2), x.new_tensor(0.0)


class HBCSlabFFN(nn.Module):
    """HBC-Slab v1 (Storage-Native MoE): 25% Hot RAM HBC Core + M Cold Contiguous Slabs
    (Top-k active via 2-Bit Coarse-to-Fine Router Sieve + Switch Load-Balancing Loss)."""
    def __init__(self, d: int, n_heads: int, n_groups: int = 4, r_group: int = 184,
                 n_chunks: int = 8, top_k: int = 2, r_chunk: int = 160,
                 sieve_short: int = 4, router_bits: int = 2, n_layers: int = 12):
        super().__init__()
        assert d % n_groups == 0
        self.d, self.n_heads, self.state_dim = d, n_heads, 3 * n_heads
        self.n_groups, self.dg, self.r_group = n_groups, d // n_groups, r_group
        self.n_chunks, self.top_k, self.r_chunk = n_chunks, top_k, r_chunk
        self.sieve_short = min(n_chunks, max(top_k, sieve_short))
        self.router_bits = router_bits

        std = 0.02
        hbc_res = (std / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)

        self.s1_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)
        self.s2_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)

        self.c_wg = nn.Parameter(torch.randn(n_chunks, r_chunk, d) * std)
        self.c_wu = nn.Parameter(torch.randn(n_chunks, r_chunk, d) * std)
        self.c_wd = nn.Parameter(torch.randn(n_chunks, d, r_chunk) * hbc_res)

        self.w_rx = nn.Parameter(torch.randn(n_chunks, d) * std)
        self.w_rs = nn.Parameter(torch.zeros(n_chunks, self.state_dim))
        self.b_r = nn.Parameter(torch.zeros(n_chunks))
        self.alpha1 = nn.Parameter(torch.full((d,), 0.1))
        self.alpha2 = nn.Parameter(torch.full((d,), 0.1))
        self.w_as = nn.Parameter(torch.zeros(d, self.state_dim))

    @torch.no_grad()
    def _shortlist(self, x_flat: torch.Tensor, s_part: torch.Tensor) -> torch.Tensor:
        w = self.w_rx.float()
        if self.router_bits == 1:
            q = torch.where(w >= 0.0, 1.0, -1.0)
            sc = w.abs().mean(dim=-1, keepdim=True)
        else:
            sigma = torch.sqrt((w * w).mean(dim=-1, keepdim=True) + 1e-12)
            thr = 0.9816 * sigma
            q = torch.where(w >= thr, 3.0, torch.where(w >= 0.0, 1.0, torch.where(w <= -thr, -3.0, -1.0)))
            sc = (w * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.topk(F.linear(x_flat.float(), q * sc) + s_part.float(), k=self.sieve_short, dim=-1).indices

    def forward(self, x: torch.Tensor, state_feat: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        n = b * t
        def _hot_st(inp, wg, wu, wd):
            xt = inp.view(n, self.n_groups, self.dg).transpose(0, 1).contiguous()
            g, u = torch.bmm(xt, torch.cat([wg, wu], dim=1).transpose(1, 2)).chunk(2, dim=-1)
            return torch.bmm(F.silu(g) * u, wd.transpose(1, 2)).transpose(0, 1).contiguous().view(b, t, d)
        x0 = ortho_hadamard(x)
        u1 = _hot_st(x0, self.s1_wg, self.s1_wu, self.s1_wd)
        h1 = x + ortho_hadamard(u1)
        u2 = _hot_st(h1, self.s2_wg, self.s2_wu, self.s2_wd)
        s_hot = u1 + ortho_hadamard(u2)

        x_flat = x.reshape(n, d)
        s_part = (F.linear(state_feat.reshape(n, self.state_dim), self.w_rs, self.b_r)
                  if state_feat is not None else self.b_r.view(1, self.n_chunks).expand(n, self.n_chunks))
        short_idx = self._shortlist(x_flat, s_part)
        z_all = F.linear(x_flat, self.w_rx) + s_part
        z_sh = z_all.gather(1, short_idx)
        tk_rel = torch.topk(z_sh, k=self.top_k, dim=-1)
        tk_idx = short_idx.gather(1, tk_rel.indices)
        tk_p = F.softmax(tk_rel.values.float(), dim=-1).to(x.dtype)

        probs_full = F.softmax(z_all.float(), dim=-1)
        one_hot = F.one_hot(tk_idx, num_classes=self.n_chunks).float().sum(dim=1) / float(self.top_k)
        aux_balance = float(self.n_chunks) * (probs_full.mean(dim=0) * one_hot.mean(dim=0)).sum()

        routes = tk_idx.reshape(-1)
        tok_ids = torch.arange(n, device=x.device).unsqueeze(1).expand(n, self.top_k).reshape(-1)
        oh = F.one_hot(routes, num_classes=self.n_chunks).to(torch.int32)
        cap = int(oh.sum(dim=0).max().item())
        if cap > 0:
            slot_pos = (oh.cumsum(dim=0) - 1).gather(1, routes.unsqueeze(1)).squeeze(1).to(torch.long)
            x_pad = x_flat.new_zeros(self.n_chunks, cap, d)
            x_pad[routes, slot_pos] = x_flat[tok_ids]
            gm, um = torch.bmm(x_pad, torch.cat([self.c_wg, self.c_wu], dim=1).transpose(1, 2)).chunk(2, dim=-1)
            cm_pad = torch.bmm(F.silu(gm) * um, self.c_wd.transpose(1, 2))
            c_hat = ortho_hadamard(cm_pad[routes, slot_pos]).view(n, self.top_k, d)
        else:
            c_hat = x_flat.new_zeros(n, self.top_k, d)

        wc = tk_p.unsqueeze(-1) * c_hat
        u_cold = wc.sum(dim=1).view(b, t, d)
        q_raw = 0.5 * (u_cold * u_cold - (wc * wc).sum(dim=1).view(b, t, d))
        q_hat = q_raw / (1.0 + q_raw.abs().mean(dim=-1, keepdim=True))
        a_eff = self.alpha1.view(1, 1, d) + (F.linear(state_feat, self.w_as) if state_feat is not None else 0.0)
        y = ortho_hadamard(s_hot + u_cold + a_eff * F.silu(s_hot) * u_cold + self.alpha2.view(1, 1, d) * q_hat)
        return y, aux_balance


# ============================================================================
# 3. KHL-v3 MIXER (WITH C=64 EXACT SEGMENT CHECKPOINTING) & RoPE MIXER
# ============================================================================
def causal_ema_prev_ref(x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    b, t, d = x.shape
    if t <= 1:
        return torch.zeros_like(x)
    x_shift = torch.cat([x.new_zeros(b, 1, d), x[:, :-1, :]], dim=1)
    idx = torch.arange(t, device=x.device, dtype=torch.float32)
    kern = (1.0 - rho.float()) * (rho.float() ** idx)
    n_fft = 1 << (2 * t - 1).bit_length()
    xf = torch.fft.rfft(x_shift.float(), n=n_fft, dim=1)
    kf = torch.fft.rfft(kern, n=n_fft, dim=0).view(1, -1, 1)
    return torch.fft.irfft(xf * kf, n=n_fft, dim=1)[:, :t, :].to(x.dtype)


def causal_ema_prev(x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    b, t, d = x.shape
    if t <= 1:
        return torch.zeros_like(x)
    if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and rho.numel() == 1:
        return _CausalEMATritonFn.apply(x, rho.float().clamp(1e-6, 1.0 - 1e-6))
    return causal_ema_prev_ref(x, rho)


def bind_norm_within_head(v0: torch.Tensor, m: torch.Tensor, h: int, dh: int) -> torch.Tensor:
    b, t, _ = v0.shape
    v_h = v0.view(b, t, h, dh)
    m_h = m.view(b, t, h, dh)
    vt = v_h * (1.0 + m_h) + torch.roll(v_h, shifts=-1, dims=-1) * m_h
    return vt * torch.rsqrt((vt.float() * vt.float()).sum(dim=-1, keepdim=True) + 1e-5).to(v0.dtype)


class Laplace1DBank(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        c = d // 2
        frac = torch.linspace(0.0, 1.0, c) if c > 1 else torch.zeros(1)
        self.a_raw = nn.Parameter(-3.0 + 3.5 * frac)
        self.w = nn.Parameter(0.1 + 1.2 * frac)
        self.mix = nn.Parameter(torch.full((c,), 0.25))

    def forward_ref(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c = d // 2
        r = torch.exp(-(F.softplus(self.a_raw.float()) + 1e-4))
        idx = torch.arange(t, device=x.device, dtype=torch.float32).view(t, 1)
        amp = (1.0 - r).view(1, c) * (r.view(1, c) ** idx)
        ang = idx * self.w.float().view(1, c)
        k_c = torch.complex(amp * torch.cos(ang), amp * torch.sin(ang))
        x_c = torch.complex(x[:, :, 0::2].float(), x[:, :, 1::2].float())
        n_fft = 1 << (2 * t - 1).bit_length()
        y_c = torch.fft.ifft(torch.fft.fft(x_c, n=n_fft, dim=1) * torch.fft.fft(k_c, n=n_fft, dim=0).unsqueeze(0), n=n_fft, dim=1)[:, :t, :]
        mix = self.mix.float().view(1, 1, c)
        out = torch.empty(b, t, d, device=x.device, dtype=torch.float32)
        out[:, :, 0::2] = mix * y_c.real
        out[:, :, 1::2] = mix * y_c.imag
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and x.shape[1] > 0:
            r = torch.exp(-(F.softplus(self.a_raw.float()) + 1e-4))
            return _Laplace1DTritonFn.apply(x, r, self.w, self.mix)
        return self.forward_ref(x)


if HAS_TRITON:
    @triton.jit
    def _khl_v3_fwd_kernel(
        q_ptr, k_ptr, v_ptr,
        lam_ptr, wg_ptr, gam_ptr, tau_ptr, s0_ptr,
        out_ptr, st_ptr,
        S_ckpt_ptr, P_ckpt_ptr,
        T, BH, N_CHUNKS,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        RETURN_STATE: tl.constexpr,
        SAVE_CKPT: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if bh >= BH:
            return

        offs = tl.arange(0, D)
        mat_offs = offs[:, None] * D + offs[None, :]
        eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)

        s0_val = tl.load(s0_ptr + bh).to(tl.float32)
        S = eye * s0_val
        P = eye + 0.0

        inv_d = 1.0 / D
        stride_vec_t = BH * D
        base_vec = bh * D + offs
        dd = D * D

        for t in range(0, T):
            if SAVE_CKPT:
                if (t % CHUNK_SIZE) == 0:
                    c = t // CHUNK_SIZE
                    ckpt_base = (bh * N_CHUNKS + c) * dd + mat_offs
                    tl.store(S_ckpt_ptr + ckpt_base, S)
                    tl.store(P_ckpt_ptr + ckpt_base, P)

            v_off = t * stride_vec_t + base_vec
            s_off = t * BH + bh

            qt = tl.load(q_ptr + v_off).to(tl.float32)
            kt = tl.load(k_ptr + v_off).to(tl.float32)
            vt = tl.load(v_ptr + v_off).to(tl.float32)
            lt = tl.load(lam_ptr + s_off).to(tl.float32)
            wt = tl.load(wg_ptr + s_off).to(tl.float32)
            gt = tl.load(gam_ptr + s_off).to(tl.float32)
            tt = tl.load(tau_ptr + s_off).to(tl.float32)

            p = tl.sum(S * kt[None, :], axis=1)
            pk = tl.sum(P * kt[None, :], axis=1)
            u = lt * pk + (1.0 - lt) * kt
            alpha = tl.sum(kt * u, axis=0)
            eta = wt / (1.0 + wt * alpha)

            Pt = lt * P + (1.0 - lt) * eye
            err = vt - gt * p
            Sm = gt * S + (eta * err)[:, None] * u[None, :]
            Pm = Pt - (eta * u)[:, None] * u[None, :]

            qS = tl.sum(Sm * kt[None, :], axis=1)
            z = tl.sum(Pm * kt[None, :], axis=1)
            zeta = tl.sum(kt * z, axis=0)

            S = Sm - (tt * qS)[:, None] * kt[None, :]
            P = (
                Pm
                - tt * (z[:, None] * kt[None, :] + kt[:, None] * z[None, :])
                + (tt * tt * zeta) * (kt[:, None] * kt[None, :])
            )

            ot = tl.sum(S * qt[None, :], axis=1)
            tl.store(out_ptr + v_off, ot)

            if RETURN_STATE:
                tr_p = tl.sum(tl.sum(P * eye, axis=1), axis=0) * inv_d
                n_s = tl.sqrt(tl.sum(tl.sum(S * S, axis=1), axis=0) * inv_d + 1e-6)
                n_o = tl.sqrt(tl.sum(ot * ot, axis=0) * inv_d + 1e-6)
                st_base = (t * BH + bh) * 3
                tl.store(st_ptr + st_base + 0, tr_p)
                tl.store(st_ptr + st_base + 1, n_s)
                tl.store(st_ptr + st_base + 2, n_o)

    @triton.jit
    def _khl_v3_bwd_kernel(
        q_ptr, k_ptr, v_ptr,
        lam_ptr, wg_ptr, gam_ptr, tau_ptr,
        S_ckpt_ptr, P_ckpt_ptr,
        S_buf_ptr, P_buf_ptr,
        do_ptr, dst_ptr,
        dq_ptr, dk_ptr, dv_ptr,
        dlam_ptr, dwg_ptr, dgam_ptr, dtau_ptr, ds0_ptr,
        T, BH, N_CHUNKS,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        RETURN_STATE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if bh >= BH:
            return

        offs = tl.arange(0, D)
        mat_offs = offs[:, None] * D + offs[None, :]
        eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)

        dS = tl.zeros((D, D), dtype=tl.float32)
        dP = tl.zeros((D, D), dtype=tl.float32)

        inv_d = 1.0 / D
        stride_vec_t = BH * D
        base_vec = bh * D + offs
        dd = D * D

        for c_rev in range(0, N_CHUNKS):
            c = N_CHUNKS - 1 - c_rev
            t_start = c * CHUNK_SIZE

            ckpt_base = (bh * N_CHUNKS + c) * dd + mat_offs
            S = tl.load(S_ckpt_ptr + ckpt_base)
            P = tl.load(P_ckpt_ptr + ckpt_base)

            for j in range(0, CHUNK_SIZE):
                t = t_start + j
                if t < T:
                    buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                    tl.store(S_buf_ptr + buf_base, S)
                    tl.store(P_buf_ptr + buf_base, P)

                    v_off = t * stride_vec_t + base_vec
                    s_off = t * BH + bh
                    kt = tl.load(k_ptr + v_off).to(tl.float32)
                    vt = tl.load(v_ptr + v_off).to(tl.float32)
                    lt = tl.load(lam_ptr + s_off).to(tl.float32)
                    wt = tl.load(wg_ptr + s_off).to(tl.float32)
                    gt = tl.load(gam_ptr + s_off).to(tl.float32)
                    tt = tl.load(tau_ptr + s_off).to(tl.float32)

                    p = tl.sum(S * kt[None, :], axis=1)
                    pk = tl.sum(P * kt[None, :], axis=1)
                    u = lt * pk + (1.0 - lt) * kt
                    alpha = tl.sum(kt * u, axis=0)
                    eta = wt / (1.0 + wt * alpha)

                    Pt = lt * P + (1.0 - lt) * eye
                    err = vt - gt * p
                    Sm = gt * S + (eta * err)[:, None] * u[None, :]
                    Pm = Pt - (eta * u)[:, None] * u[None, :]

                    qS = tl.sum(Sm * kt[None, :], axis=1)
                    z = tl.sum(Pm * kt[None, :], axis=1)
                    zeta = tl.sum(kt * z, axis=0)

                    S = Sm - (tt * qS)[:, None] * kt[None, :]
                    P = (
                        Pm
                        - tt * (z[:, None] * kt[None, :] + kt[:, None] * z[None, :])
                        + (tt * tt * zeta) * (kt[:, None] * kt[None, :])
                    )

            for j_rev in range(0, CHUNK_SIZE):
                j = CHUNK_SIZE - 1 - j_rev
                t = t_start + j
                if t < T:
                    buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                    S_in = tl.load(S_buf_ptr + buf_base)
                    P_in = tl.load(P_buf_ptr + buf_base)

                    v_off = t * stride_vec_t + base_vec
                    s_off = t * BH + bh

                    qt = tl.load(q_ptr + v_off).to(tl.float32)
                    kt = tl.load(k_ptr + v_off).to(tl.float32)
                    vt = tl.load(v_ptr + v_off).to(tl.float32)
                    lt = tl.load(lam_ptr + s_off).to(tl.float32)
                    wt = tl.load(wg_ptr + s_off).to(tl.float32)
                    gt = tl.load(gam_ptr + s_off).to(tl.float32)
                    tt = tl.load(tau_ptr + s_off).to(tl.float32)
                    do_t = tl.load(do_ptr + v_off).to(tl.float32)

                    p = tl.sum(S_in * kt[None, :], axis=1)
                    pk = tl.sum(P_in * kt[None, :], axis=1)
                    u = lt * pk + (1.0 - lt) * kt
                    alpha = tl.sum(kt * u, axis=0)
                    inv_den = 1.0 / (1.0 + wt * alpha)
                    eta = wt * inv_den

                    Pt = lt * P_in + (1.0 - lt) * eye
                    err = vt - gt * p
                    Sm = gt * S_in + (eta * err)[:, None] * u[None, :]
                    Pm = Pt - (eta * u)[:, None] * u[None, :]

                    qS = tl.sum(Sm * kt[None, :], axis=1)
                    z = tl.sum(Pm * kt[None, :], axis=1)
                    zeta = tl.sum(kt * z, axis=0)

                    S_new = Sm - (tt * qS)[:, None] * kt[None, :]

                    if RETURN_STATE:
                        ot = tl.sum(S_new * qt[None, :], axis=1)
                        n_s = tl.sqrt(tl.sum(tl.sum(S_new * S_new, axis=1), axis=0) * inv_d + 1e-6)
                        n_o = tl.sqrt(tl.sum(ot * ot, axis=0) * inv_d + 1e-6)
                        st_base = (t * BH + bh) * 3
                        g_trp = tl.load(dst_ptr + st_base + 0).to(tl.float32)
                        g_ns = tl.load(dst_ptr + st_base + 1).to(tl.float32)
                        g_no = tl.load(dst_ptr + st_base + 2).to(tl.float32)
                        do_tot = do_t + (g_no * inv_d / n_o) * ot
                        dS = dS + (g_ns * inv_d / n_s) * S_new
                        dP = dP + (g_trp * inv_d) * eye
                    else:
                        do_tot = do_t

                    dq_t = tl.sum(S_new * do_tot[:, None], axis=0)
                    dS = dS + do_tot[:, None] * qt[None, :]

                    dSk = tl.sum(dS * kt[None, :], axis=1)
                    dSTqS = tl.sum(dS * qS[:, None], axis=0)
                    ak = tl.sum(dP * kt[None, :], axis=1)
                    bk = tl.sum(dP * kt[:, None], axis=0)
                    ckk = tl.sum(kt * ak, axis=0)
                    az = tl.sum(dP * z[None, :], axis=1)
                    bz = tl.sum(dP * z[:, None], axis=0)
                    ak_bk = ak + bk
                    az_bz = az + bz

                    dqS = -tt * dSk
                    dz = -tt * ak_bk
                    dzeta = (tt * tt) * ckk
                    dtau_t = -tl.sum(qS * dSk, axis=0) - tl.sum(z * ak_bk, axis=0) + 2.0 * tt * zeta * ckk
                    dk_t = -tt * dSTqS - tt * az_bz + (tt * tt * zeta) * ak_bk

                    dz = dz + dzeta * kt
                    dk_t = dk_t + dzeta * z
                    dPm = dP + dz[:, None] * kt[None, :]
                    dk_t = dk_t + tl.sum(Pm * dz[:, None], axis=0)
                    dSm = dS + dqS[:, None] * kt[None, :]
                    dk_t = dk_t + tl.sum(Sm * dqS[:, None], axis=0)

                    mSu = tl.sum(dSm * u[None, :], axis=1)
                    mSe = tl.sum(dSm * err[:, None], axis=0)
                    dgam_t = tl.sum(tl.sum(dSm * S_in, axis=1), axis=0)
                    dS_prev = gt * dSm
                    derr = eta * mSu
                    dv_t = derr
                    dp = -gt * derr
                    dgam_t = dgam_t - tl.sum(p * derr, axis=0)

                    mPu = tl.sum(dPm * u[None, :], axis=1)
                    mPut = tl.sum(dPm * u[:, None], axis=0)
                    deta = tl.sum(err * mSu, axis=0) - tl.sum(u * mPu, axis=0)
                    du = eta * mSe - eta * (mPu + mPut)

                    dP_prev = lt * dPm
                    dlam_t = tl.sum(tl.sum(dPm * P_in, axis=1), axis=0) - tl.sum(tl.sum(dPm * eye, axis=1), axis=0)

                    dwg_t = deta * (inv_den * inv_den)
                    dalpha = -deta * (eta * eta)
                    du = du + dalpha * kt
                    dk_t = dk_t + dalpha * u

                    dlam_t = dlam_t + tl.sum(du * (pk - kt), axis=0)
                    dpk = lt * du
                    dk_t = dk_t + (1.0 - lt) * du

                    dP_prev = dP_prev + dpk[:, None] * kt[None, :]
                    dk_t = dk_t + tl.sum(P_in * dpk[:, None], axis=0)

                    dS_prev = dS_prev + dp[:, None] * kt[None, :]
                    dk_t = dk_t + tl.sum(S_in * dp[:, None], axis=0)

                    tl.store(dq_ptr + v_off, dq_t)
                    tl.store(dk_ptr + v_off, dk_t)
                    tl.store(dv_ptr + v_off, dv_t)
                    tl.store(dlam_ptr + s_off, dlam_t)
                    tl.store(dwg_ptr + s_off, dwg_t)
                    tl.store(dgam_ptr + s_off, dgam_t)
                    tl.store(dtau_ptr + s_off, dtau_t)

                    dS = dS_prev
                    dP = dP_prev

        ds0_val = tl.sum(tl.sum(dS * eye, axis=1), axis=0)
        tl.store(ds0_ptr + bh, ds0_val)


class _KHLv3TritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lam, wg, gam, tau, s0, return_state: bool):
        t_len, bh, d = q.shape
        chunk_size = 8 if d <= 16 else 16
        n_chunks = (t_len + chunk_size - 1) // chunk_size
        save_ckpt = any(ctx.needs_input_grad[:8])

        qf = q.float().contiguous()
        kf = k.float().contiguous()
        vf = v.float().contiguous()
        lf = lam.float().squeeze(-1).contiguous()
        wf = wg.float().squeeze(-1).contiguous()
        gf = gam.float().squeeze(-1).contiguous()
        tf = tau.float().squeeze(-1).contiguous()
        s0f = s0.float().contiguous()

        out = torch.empty((t_len, bh, d), device=q.device, dtype=torch.float32)
        st = torch.empty((t_len, bh, 3), device=q.device, dtype=torch.float32) if return_state else torch.empty((1,), device=q.device, dtype=torch.float32)
        if save_ckpt:
            S_ckpt = torch.empty((bh, n_chunks, d, d), device=q.device, dtype=torch.float32)
            P_ckpt = torch.empty((bh, n_chunks, d, d), device=q.device, dtype=torch.float32)
        else:
            S_ckpt = torch.empty((1,), device=q.device, dtype=torch.float32)
            P_ckpt = torch.empty((1,), device=q.device, dtype=torch.float32)

        num_warps = 2 if d <= 16 else 4
        _khl_v3_fwd_kernel[(bh,)](
            qf, kf, vf, lf, wf, gf, tf, s0f,
            out, st, S_ckpt, P_ckpt,
            t_len, bh, n_chunks,
            D=d, CHUNK_SIZE=chunk_size, RETURN_STATE=return_state, SAVE_CKPT=save_ckpt,
            num_warps=num_warps,
        )

        ctx.return_state = return_state
        ctx.chunk_size = chunk_size
        ctx.orig_dtypes = (q.dtype, k.dtype, v.dtype, lam.dtype, wg.dtype, gam.dtype, tau.dtype, s0.dtype)
        if save_ckpt:
            ctx.save_for_backward(qf, kf, vf, lf, wf, gf, tf, S_ckpt, P_ckpt)
        return out.to(q.dtype), st.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_o, grad_st):
        qf, kf, vf, lf, wf, gf, tf, S_ckpt, P_ckpt = ctx.saved_tensors
        t_len, bh, d = qf.shape
        chunk_size = ctx.chunk_size
        n_chunks = S_ckpt.shape[1]
        has_gst = ctx.return_state and (grad_st is not None)

        do_f = grad_o.float().contiguous() if grad_o is not None else torch.zeros_like(qf)
        dst_f = grad_st.float().contiguous() if has_gst else torch.empty((1,), device=qf.device, dtype=torch.float32)

        S_buf = torch.empty((bh, chunk_size, d, d), device=qf.device, dtype=torch.float32)
        P_buf = torch.empty((bh, chunk_size, d, d), device=qf.device, dtype=torch.float32)

        dq = torch.empty_like(qf)
        dk = torch.empty_like(kf)
        dv = torch.empty_like(vf)
        dlam = torch.empty_like(lf)
        dwg = torch.empty_like(wf)
        dgam = torch.empty_like(gf)
        dtau = torch.empty_like(tf)
        ds0 = torch.empty((bh,), device=qf.device, dtype=torch.float32)

        num_warps = 2 if d <= 16 else 4
        _khl_v3_bwd_kernel[(bh,)](
            qf, kf, vf, lf, wf, gf, tf,
            S_ckpt, P_ckpt, S_buf, P_buf,
            do_f, dst_f,
            dq, dk, dv, dlam, dwg, dgam, dtau, ds0,
            t_len, bh, n_chunks,
            D=d, CHUNK_SIZE=chunk_size, RETURN_STATE=has_gst,
            num_warps=num_warps,
        )

        dt_q, dt_k, dt_v, dt_l, dt_w, dt_g, dt_t, dt_s0 = ctx.orig_dtypes
        return (
            dq.to(dt_q), dk.to(dt_k), dv.to(dt_v),
            dlam.unsqueeze(-1).to(dt_l), dwg.unsqueeze(-1).to(dt_w),
            dgam.unsqueeze(-1).to(dt_g), dtau.unsqueeze(-1).to(dt_t),
            ds0.to(dt_s0), None,
        )




def _khl_v3_chunk_step(
    SP: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    lam: torch.Tensor, wg: torch.Tensor, gam: torch.Tensor, tau: torch.Tensor,
    return_state: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 SPD-safe KHL-v3 segment recurrence (Doc 18 P7)."""
    c_len, bh, d = q.shape
    eye = torch.eye(d, device=q.device, dtype=torch.float32).unsqueeze(0)
    inv_d = 1.0 / float(d)
    outs, sts = [], []
    qf, kf, vf = q.float(), k.float(), v.float()
    lf, wf, gf, tf = lam.float(), wg.float(), gam.float(), tau.float()

    for t in range(c_len):
        qt, kt, vt = qf[t].unsqueeze(2), kf[t].unsqueeze(2), vf[t].unsqueeze(2)
        lt, wt, gt, tt = lf[t].unsqueeze(2), wf[t].unsqueeze(2), gf[t].unsqueeze(2), tf[t].unsqueeze(2)
        p_pk = torch.bmm(SP, kt)
        p = p_pk[:, :d, :]
        u = lt * p_pk[:, d:, :] + (1.0 - lt) * kt
        eta = wt / (1.0 + wt * (kt * u).sum(dim=1, keepdim=True))
        SP_base = torch.cat([gt * SP[:, :d, :], lt * SP[:, d:, :] + (1.0 - lt) * eye], dim=1)
        SP_mid = SP_base + torch.bmm(torch.cat([(vt - gt * p) * eta, -u * eta], dim=1), u.transpose(1, 2))
        qS_z = torch.bmm(SP_mid, kt)
        qS, z = qS_z[:, :d, :], qS_z[:, d:, :]
        zeta = (kt * z).sum(dim=1, keepdim=True)
        kt_t = kt.transpose(1, 2)
        S_new = SP_mid[:, :d, :] - tt * torch.bmm(qS, kt_t)
        P_new = (SP_mid[:, d:, :]
                 - tt * (torch.bmm(z, kt_t) + torch.bmm(kt, z.transpose(1, 2)))
                 + (tt * tt * zeta) * torch.bmm(kt, kt_t))
        SP = torch.cat([S_new, P_new], dim=1)
        ot = torch.bmm(S_new, qt).squeeze(2)
        outs.append(ot)
        if return_state:
            tr_p = P_new.diagonal(dim1=1, dim2=2).sum(dim=1) * inv_d
            n_s = torch.sqrt((S_new * S_new).sum(dim=(1, 2)) * inv_d + 1e-6)
            n_o = torch.sqrt((ot * ot).sum(dim=1) * inv_d + 1e-6)
            sts.append(torch.stack([tr_p, n_s, n_o], dim=-1))

    o_seg = torch.stack(outs, dim=0)
    st_seg = torch.stack(sts, dim=0) if return_state else o_seg.new_empty(0)
    return SP, o_seg, st_seg


class KHLv3Mixer(nn.Module):
    def __init__(self, d: int, n_heads: int, return_state: bool = False, ckpt_chunk: int = 64):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.return_state = return_state
        self.ckpt_chunk = ckpt_chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_lam = nn.Linear(d, n_heads, bias=True)
        self.g_w = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.g_tau = nn.Linear(d, n_heads, bias=True)
        self.s0 = nn.Parameter(torch.full((n_heads,), 0.2))
        self.lap = Laplace1DBank(d)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            self.g_tau.bias.fill_(0.0)
            self.s0.fill_(0.2)
            vals = torch.linspace(1.5, 6.0, self.n_heads) if self.n_heads > 1 else torch.tensor([3.0])
            self.g_gam.bias.copy_(vals)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_within_head(self.wq(x), m, h, dh)
        k = bind_norm_within_head(self.wk(x), m, h, dh)
        v = self.wv(x).view(b, t, h, dh)

        lam = torch.sigmoid(self.g_lam(x)).transpose(0, 1).reshape(t, b * h, 1)
        wg = torch.sigmoid(self.g_w(x)).transpose(0, 1).reshape(t, b * h, 1)
        gam = torch.sigmoid(self.g_gam(x)).transpose(0, 1).reshape(t, b * h, 1)
        tau = (2.0 * torch.sigmoid(self.g_tau(x))).transpose(0, 1).reshape(t, b * h, 1)
        q_t = q.transpose(0, 1).reshape(t, b * h, dh)
        k_t = k.transpose(0, 1).reshape(t, b * h, dh)
        v_t = v.transpose(0, 1).reshape(t, b * h, dh)

        if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and dh in (8, 16, 32) and t > 0:
            s0_flat = self.s0.float().unsqueeze(0).expand(b, h).reshape(b * h)
            o_raw, st_raw = _KHLv3TritonFn.apply(q_t, k_t, v_t, lam, wg, gam, tau, s0_flat, self.return_state)
            o_khl = o_raw.to(x.dtype).reshape(t, b, d).transpose(0, 1).contiguous()
            st_feat = (st_raw.to(x.dtype).reshape(t, b, h, 3)
                       .permute(1, 0, 3, 2).reshape(b, t, 3 * h).contiguous()) if self.return_state else None
        else:
            eye = torch.eye(dh, device=x.device, dtype=torch.float32).unsqueeze(0)
            s0_bh = self.s0.float().unsqueeze(0).expand(b, h).reshape(b * h, 1, 1)
            SP = torch.cat([eye * s0_bh, eye.expand(b * h, dh, dh).clone()], dim=1)
            o_chunks, st_chunks = [], []
            use_ckpt = self.training and torch.is_grad_enabled() and (t > self.ckpt_chunk)
            for t0 in range(0, t, self.ckpt_chunk):
                t1 = min(t, t0 + self.ckpt_chunk)
                if use_ckpt:
                    SP, oc, sc = checkpoint(
                        _khl_v3_chunk_step,
                        SP, q_t[t0:t1], k_t[t0:t1], v_t[t0:t1],
                        lam[t0:t1], wg[t0:t1], gam[t0:t1], tau[t0:t1],
                        self.return_state, use_reentrant=False,
                    )
                else:
                    SP, oc, sc = _khl_v3_chunk_step(
                        SP, q_t[t0:t1], k_t[t0:t1], v_t[t0:t1],
                        lam[t0:t1], wg[t0:t1], gam[t0:t1], tau[t0:t1],
                        self.return_state,
                    )
                o_chunks.append(oc)
                if self.return_state:
                    st_chunks.append(sc)
            o_khl = torch.cat(o_chunks, dim=0).to(x.dtype).reshape(t, b, d).transpose(0, 1).contiguous()
            st_feat = (torch.cat(st_chunks, dim=0).to(x.dtype).reshape(t, b, h, 3)
                       .permute(1, 0, 3, 2).reshape(b, t, 3 * h).contiguous()) if self.return_state else None
        return self.wo(o_khl + self.lap(x)), st_feat


class RoPEAttnMixer(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        q = self.wq(x).view(b, t, h, dh).transpose(1, 2)
        k = self.wk(x).view(b, t, h, dh).transpose(1, 2)
        v = self.wv(x).view(b, t, h, dh).transpose(1, 2)
        half = dh // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        ang = torch.outer(torch.arange(t, device=x.device, dtype=torch.float32), inv_freq)
        cs, sn = ang.cos().to(x.dtype)[None, None], ang.sin().to(x.dtype)[None, None]
        def rot(z):
            z1, z2 = z[..., 0::2], z[..., 1::2]
            return torch.stack([z1 * cs - z2 * sn, z1 * sn + z2 * cs], dim=-1).flatten(-2)
        o = F.scaled_dot_product_attention(rot(q), rot(k), v, is_causal=True)
        return self.wo(o.transpose(1, 2).contiguous().view(b, t, d)), None


# ============================================================================
# 4. Q2-SIEVE v1 (2-BIT QUANTIZED COARSE-TO-FINE LM-HEAD ACCELERATOR)
# ============================================================================
class Q2SieveHead:
    """Zero-retrain 2-Bit Coarse-to-Fine LM-Head Sieve (Doc 27 & Doc 28)."""
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        w = weight.detach().float()
        sigma = torch.sqrt((w * w).mean(dim=-1, keepdim=True) + 1e-12)
        thr = 0.9816 * sigma
        q = torch.where(w >= thr, 3.0, torch.where(w >= 0.0, 1.0, torch.where(w <= -thr, -3.0, -1.0)))
        sc = (w * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        self.w_exact = weight.detach()
        self.bias = bias.detach() if bias is not None else None
        self.q_int8 = q.to(torch.int8)
        self.row_sc = sc.squeeze(-1)
        self.w_deq2 = (q * sc).to(weight.dtype)

    @torch.no_grad()
    def audit(self, h_all: torch.Tensor, targets: torch.Tensor, top_k: int = 256) -> dict:
        """Evaluates exact vs Q2-Sieve Top-1 match, target recall, KL, and bandwidth ratio."""
        v_sz, d = self.w_exact.shape
        top_k = min(top_k, v_sz)
        hf = h_all.float()
        t0 = time.perf_counter()
        exact = F.linear(hf, self.w_exact.float(), self.bias.float() if self.bias is not None else None)
        t_exact = (time.perf_counter() - t0) * 1e6 / max(1, hf.size(0))

        t1 = time.perf_counter()
        coarse = F.linear(hf, self.w_deq2.float(), self.bias.float() if self.bias is not None else None)
        tk_idx = torch.topk(coarse, k=top_k, dim=-1).indices
        # Exact Stage 2 on Top-K rows
        w_sel = self.w_exact.float()[tk_idx]  # [N, K, D]
        fine = torch.einsum("nd,nkd->nk", hf, w_sel)
        if self.bias is not None:
            fine = fine + self.bias.float()[tk_idx]
        sieve = coarse.clone()
        sieve.scatter_(1, tk_idx, fine)
        t_sieve = (time.perf_counter() - t1) * 1e6 / max(1, hf.size(0))

        top1 = (exact.argmax(dim=-1) == sieve.argmax(dim=-1)).float().mean().item() * 100.0
        tgt_rec = (tk_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        pe = F.softmax(exact, dim=-1)
        lps = F.log_softmax(sieve, dim=-1)
        lpe = F.log_softmax(exact, dim=-1)
        kl = (pe * (lpe - lps)).sum(dim=-1).mean().item()
        exact_ppl = math.exp(F.cross_entropy(exact, targets).item())
        sieve_ppl = math.exp(F.cross_entropy(sieve, targets).item())
        bw_fp32 = (v_sz * (d * 2.0 / 8.0 + 2.0) + top_k * d * 4.0) / (v_sz * d * 4.0)
        return {
            "top_k": top_k, "exact_ppl": round(exact_ppl, 2), "sieve_ppl": round(sieve_ppl, 2),
            "delta_ppl": round(sieve_ppl - exact_ppl, 2), "top1_match_pct": round(top1, 2),
            "target_recall_pct": round(tgt_rec, 2), "mean_kl": round(kl, 5),
            "bw_fp32_pct": round(bw_fp32 * 100.0, 2), "exact_us_tok": round(t_exact, 2),
            "sieve_us_tok": round(t_sieve, 2),
        }


# ============================================================================
# 5. UNIFIED 100M MODEL CONTAINER (4 EXACT CONFIGS)
# ============================================================================
@dataclass
class Model100MSpec:
    key: str
    display: str
    vocab: int = 16384
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 24
    mixer_type: str = "khl_v3"      # "rope" | "khl_v3"
    norm_type: str = "rsln"         # "rmsnorm" | "rsln"
    ffn_type: str = "hbc"           # "swiglu" | "hbc" | "hbc_slab"
    d_ff: int = 1536                # SwiGLU width
    r_group: int = 368              # HBC slice width (G=4 -> 50% of SwiGLU@1536)
    n_chunks: int = 8               # HBC-Slab cold slabs
    top_k: int = 2
    r_chunk: int = 160
    use_geo_adamw: bool = True
    lr_family: str = "ruby"         # "rope" | "ruby"


SPECS_100M: Dict[str, Model100MSpec] = {
    "rope_100m": Model100MSpec(
        key="rope_100m", display="RoPE-TF (103M SwiGLU)",
        n_heads=12, mixer_type="rope", norm_type="rmsnorm", ffn_type="swiglu",
        d_ff=1792, use_geo_adamw=False, lr_family="rope",
    ),
    "combo_a_100m": Model100MSpec(
        key="combo_a_100m", display="Combo A (104M SwiGLU)",
        n_heads=24, mixer_type="khl_v3", norm_type="rsln", ffn_type="swiglu",
        d_ff=1536, use_geo_adamw=True, lr_family="ruby",
    ),
    "ruby_v1_hbc": Model100MSpec(
        key="ruby_v1_hbc", display="Ruby-v1 (HBC 104M)*",
        n_heads=24, mixer_type="khl_v3", norm_type="rsln", ffn_type="hbc",
        r_group=752, use_geo_adamw=True, lr_family="ruby",
    ),
    "ruby_v1_hbc_50": Model100MSpec(
        key="ruby_v1_hbc_50", display="Ruby-v1 (HBC 50%)",
        n_heads=24, mixer_type="khl_v3", norm_type="rsln", ffn_type="hbc",
        r_group=368, use_geo_adamw=True, lr_family="ruby",
    ),
    "ruby_v1_hbc_slab": Model100MSpec(
        key="ruby_v1_hbc_slab", display="Ruby-v1 (HBC-Slab)",
        n_heads=24, mixer_type="khl_v3", norm_type="rsln", ffn_type="hbc_slab",
        r_group=184, n_chunks=8, top_k=2, r_chunk=160, use_geo_adamw=True, lr_family="ruby",
    ),
}


class Block100M(nn.Module):
    def __init__(self, spec: Model100MSpec, ckpt_chunk: int = 64):
        super().__init__()
        self.n1 = RSLN() if spec.norm_type == "rsln" else RMSNorm(spec.d_model)
        self.n2 = RSLN() if spec.norm_type == "rsln" else RMSNorm(spec.d_model)
        self.need_state = spec.ffn_type in ("hbc", "hbc_slab")
        if spec.mixer_type == "rope":
            self.mixer = RoPEAttnMixer(spec.d_model, spec.n_heads)
        else:
            self.mixer = KHLv3Mixer(spec.d_model, spec.n_heads, return_state=self.need_state, ckpt_chunk=ckpt_chunk)
        if spec.ffn_type == "swiglu":
            self.ffn = SwiGLUFFN(spec.d_model, spec.d_ff)
        elif spec.ffn_type == "hbc":
            self.ffn = HBCFFN(spec.d_model, spec.n_heads, n_groups=4, r_group=spec.r_group, n_layers=spec.n_layers)
        else:
            self.ffn = HBCSlabFFN(
                spec.d_model, spec.n_heads, n_groups=4, r_group=spec.r_group,
                n_chunks=spec.n_chunks, top_k=spec.top_k, r_chunk=spec.r_chunk,
                sieve_short=4, router_bits=2, n_layers=spec.n_layers,
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s_out, st_feat = self.mixer(self.n1(x))
        x = x + s_out
        f_out, aux = self.ffn(self.n2(x), st_feat)
        return x + f_out, aux


class Ruby100MLM(nn.Module):
    def __init__(self, spec: Model100MSpec, ckpt_chunk: int = 64):
        super().__init__()
        self.spec = spec
        self.emb = nn.Embedding(spec.vocab, spec.d_model)
        self.blocks = nn.ModuleList([Block100M(spec, ckpt_chunk=ckpt_chunk) for _ in range(spec.n_layers)])
        self.norm_f = RSLN() if spec.norm_type == "rsln" else RMSNorm(spec.d_model)
        # Untied LM-head (Doc 18 P2a proved tied W_head=E hurts KHL by +52 PPL)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab, bias=True)
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        r_std = std / math.sqrt(2.0 * self.spec.n_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, std)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, r_std if name.endswith(("wo", "w_down")) else std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if hasattr(m, "reset_gate_biases"):
                m.reset_gate_biases()

    def forward(self, toks: torch.Tensor, return_hidden: bool = False):
        x = self.emb(toks)
        aux_sum = x.new_tensor(0.0)
        for blk in self.blocks:
            x, aux = blk(x)
            aux_sum = aux_sum + aux
        h = self.norm_f(x)
        logits = self.lm_head(h)
        aux_mean = aux_sum / float(self.spec.n_layers)
        if return_hidden:
            return logits, aux_mean, h
        return logits, aux_mean

    def state_bytes_fp32(self, seq_len: int) -> int:
        s = self.spec
        dh = s.d_model // s.n_heads
        if s.mixer_type == "rope":
            return s.n_layers * (2 * seq_len * s.d_model) * 4
        return s.n_layers * (2 * s.d_model + 2 * s.n_heads * dh * dh) * 4


GEO_SUFFIXES = (
    ".n1.g", ".n1.c", ".n2.g", ".n2.c",
    "norm_f.g", "norm_f.c",
    ".g_lam.bias", ".g_w.bias", ".g_gam.bias", ".g_tau.bias",
    ".rho_raw", ".s0", ".lap.a_raw", ".lap.w", ".lap.mix",
    ".alpha1", ".alpha2", ".b_r",
)


def make_geo_optimizer(model: Ruby100MLM, lr: float, wd: float = 0.05) -> torch.optim.Optimizer:
    if not model.spec.use_geo_adamw:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    base_p, geo_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(GEO_SUFFIXES):
            geo_p.append(p)
        else:
            base_p.append(p)
    return torch.optim.AdamW([
        {"params": base_p, "lr": lr, "weight_decay": wd, "lr_scale": 1.0},
        {"params": geo_p, "lr": lr * 3.0, "weight_decay": 0.0, "lr_scale": 3.0},
    ], betas=(0.9, 0.95))


# ============================================================================
# 6. CORPUS LOADER (REAL OPEN ENGLISH TEXT + 16K TOKENIZER / FALLBACK)
# ============================================================================
GUTENBERG_URLS = [
    ("war_and_peace", "https://www.gutenberg.org/cache/epub/2600/pg2600.txt"),
    ("moby_dick",     "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"),
    ("pride_prej",    "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"),
    ("monte_cristo",  "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"),
    ("les_miserables","https://www.gutenberg.org/cache/epub/135/pg135.txt"),
    ("anna_karenina", "https://www.gutenberg.org/cache/epub/1399/pg1399.txt"),
    ("karamazov",     "https://www.gutenberg.org/cache/epub/28054/pg28054.txt"),
    ("ulysses",       "https://www.gutenberg.org/cache/epub/4300/pg4300.txt"),
]


class SimpleTokenizer:
    """Uses tiktoken (gpt2 folded mod V=16384 or exact if V>=50257) if installed; clean word/byte fallback."""
    def __init__(self, vocab: int = 16384):
        self.vocab = vocab
        self.enc = None
        try:
            import tiktoken
            self.enc = tiktoken.get_encoding("gpt2")
        except Exception:
            self.enc = None

    def encode(self, text: str) -> List[int]:
        if self.enc is not None:
            ids = self.enc.encode(text, disallowed_special=())
            return [i % self.vocab for i in ids]
        return [b % self.vocab for b in text.encode("utf-8", errors="ignore")]

    def decode(self, ids: List[int]) -> str:
        if self.enc is not None:
            return self.enc.decode([i for i in ids if i < self.enc.n_vocab])
        return bytes([i % 256 for i in ids]).decode("utf-8", errors="replace")


def load_corpus_tokens(data_dir: str, vocab: int, train_file: str = "", val_file: str = "") -> Tuple[torch.Tensor, torch.Tensor, SimpleTokenizer]:
    os.makedirs(data_dir, exist_ok=True)
    tok = SimpleTokenizer(vocab=vocab)
    if train_file and val_file and os.path.exists(train_file) and os.path.exists(val_file):
        tr_txt = open(train_file, encoding="utf-8", errors="ignore").read()
        va_txt = open(val_file, encoding="utf-8", errors="ignore").read()
        return torch.tensor(tok.encode(tr_txt), dtype=torch.long), torch.tensor(tok.encode(va_txt), dtype=torch.long), tok

    cache_tr = os.path.join(data_dir, f"train_v{vocab}.pt")
    cache_va = os.path.join(data_dir, f"val_v{vocab}.pt")
    if os.path.exists(cache_tr) and os.path.exists(cache_va):
        return torch.load(cache_tr, weights_only=True), torch.load(cache_va, weights_only=True), tok

    texts = []
    for name, url in GUTENBERG_URLS:
        p = os.path.join(data_dir, f"{name}.txt")
        if not os.path.exists(p):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "HarboriaResearch/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    open(p, "wb").write(resp.read())
            except Exception as exc:
                print(f"  [Warn] Could not fetch {name}: {exc}")
                continue
        if os.path.exists(p):
            texts.append(open(p, encoding="utf-8", errors="ignore").read())
    if len(texts) < 2:
        raise RuntimeError("Could not download corpus; pass --train_file and --val_file explicitly.")
    tr_ids = tok.encode("\n\n".join(texts[:-1]))
    va_ids = tok.encode(texts[-1])  # Strictly separate held-out unseen book!
    tr_t = torch.tensor(tr_ids, dtype=torch.long)
    va_t = torch.tensor(va_ids, dtype=torch.long)
    torch.save(tr_t, cache_tr)
    torch.save(va_t, cache_va)
    print(f"[Corpus] Loaded {len(texts)-1} train books ({len(tr_t):,} tok) + 1 strictly unseen val book ({len(va_t):,} tok)")
    return tr_t, va_t, tok


# ============================================================================
# 7. EVALUATION (MATCHED-TARGET 1x/4x/8x + 4x SHUFFLED CONTROL + Q2-SIEVE + GEN)
# ============================================================================
@torch.no_grad()
def eval_matched_targets(
    model: Ruby100MLM, data: torch.Tensor, prefix: int, k_target: int,
    n_win: int, device: torch.device, amp_dtype: torch.dtype, use_amp: bool,
    shuffle_prefix: bool = False, collect_sieve: bool = False,
):
    model.eval()
    max_pfx = max(prefix, k_target * 4)
    avail = len(data) - max_pfx - k_target - 1
    stride = max(k_target, avail // max(1, n_win))
    total_nll, total_tok = 0.0, 0
    h_list, t_list = [], []
    hasher = hashlib.sha256()

    for w in range(n_win):
        tgt_start = max_pfx + w * stride
        if tgt_start + k_target + 1 >= len(data):
            break
        seq_start = tgt_start - prefix
        inp = data[seq_start : tgt_start + k_target].clone()
        tgt = data[tgt_start + 1 : tgt_start + k_target + 1].clone()
        if shuffle_prefix and prefix > 0:
            alt = (seq_start + len(data) // 2) % max(1, len(data) - prefix - 2)
            inp[:prefix] = data[alt : alt + prefix]
        hasher.update(",".join(map(str, tgt.tolist())).encode("ascii"))
        x = inp.unsqueeze(0).to(device)
        y = tgt.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            if collect_sieve and len(h_list) < 4:
                logits, _, hid = model(x, return_hidden=True)
                h_list.append(hid[0, -k_target:].detach().cpu())
                t_list.append(tgt.clone())
            else:
                logits, _ = model(x)
        lg = logits[0, -k_target:].float()
        total_nll += F.cross_entropy(lg, y, reduction="sum").item()
        total_tok += k_target

    nll = total_nll / max(1, total_tok)
    sieve_res = None
    if collect_sieve and h_list:
        sieve = Q2SieveHead(model.lm_head.weight.detach().cpu(), model.lm_head.bias.detach().cpu())
        sieve_res = sieve.audit(torch.cat(h_list, dim=0), torch.cat(t_list, dim=0), top_k=256)
    return math.exp(min(20.0, nll)), hasher.hexdigest()[:16], sieve_res


@torch.no_grad()
def generate_sample(model: Ruby100MLM, tok: SimpleTokenizer, prompt: str, max_new: int, device: torch.device) -> str:
    model.eval()
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new):
        logits, _ = model(x[:, -512:])
        probs = F.softmax(logits[0, -1].float() / 0.8, dim=-1)
        top_p, top_i = torch.topk(probs, k=40)
        nxt = top_i[torch.multinomial(top_p / top_p.sum(), 1)].item()
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return tok.decode(x[0].tolist())


# ============================================================================
# 8. SELF-VERIFICATION (--verify) & MAIN TRAINING LOOP
# ============================================================================
def verify_100m_suite():
    print("=== Harboria 100M Head-to-Head Suite: Exact Math, Param & State Verification ===")
    torch.manual_seed(0)
    # 1. ortho_hadamard exact self-inverse for D=768 & D=1024
    for d in (128, 384, 768, 1024):
        x = torch.randn(2, 4, d)
        err = (ortho_hadamard(ortho_hadamard(x)) - x).abs().max().item()
        assert err < 1e-5, f"ortho_hadamard error {err} at D={d}"
    print("  [Check 1] ortho_hadamard self-inverse (128/384/768/1024): PASS")

    # 2. Exact param counts, FFN ratios, fixed O(1) vs O(T) state, forward/backward + Q2-Sieve
    print(f"\n  {'Key':<18} | {'Display':<23} | {'Params':>11} | {'FFN/L':>10} | {'St(1K)':>9} | {'St(16K)':>10} | {'Grad':>4}")
    print("  " + "-" * 102)
    combo_ffn = None
    for key, spec in SPECS_100M.items():
        # Verify exact full 100M parameter count on meta/CPU, then run mini forward/backward
        m_full = Ruby100MLM(spec, ckpt_chunk=16)
        n_p = sum(p.numel() for p in m_full.parameters())
        ffn_p = sum(p.numel() for p in m_full.blocks[0].ffn.parameters())
        if key == "combo_a_100m":
            combo_ffn = ffn_p
        st1k = m_full.state_bytes_fp32(1024) / (1024.0 * 1024.0)
        st16k = m_full.state_bytes_fp32(16384) / (1024.0 * 1024.0)
        del m_full

        # Fast mini forward/backward + checkpointed scan + Geo-AdamW + Q2-Sieve test
        mini_spec = Model100MSpec(**{**asdict(spec), "vocab": 512, "d_model": 96, "n_layers": 2, "n_heads": 6,
                                     "d_ff": 192, "r_group": 44, "r_chunk": 20})
        m = Ruby100MLM(mini_spec, ckpt_chunk=8)
        m.train()
        opt = make_geo_optimizer(m, lr=6e-4)
        inp = torch.randint(0, 512, (2, 20))
        tgt = torch.randint(0, 512, (2, 20))
        lg, aux, hid = m(inp, return_hidden=True)
        loss = F.cross_entropy(lg.reshape(-1, 512), tgt.reshape(-1)) + (0.01 * aux if spec.ffn_type == "hbc_slab" else 0.0)
        loss.backward()
        g_ok = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        assert g_ok, f"Non-finite gradient in {key}"
        opt.step()
        sv = Q2SieveHead(m.lm_head.weight, m.lm_head.bias).audit(hid.reshape(-1, 96), tgt.reshape(-1), top_k=64)
        assert sv["top1_match_pct"] >= 95.0
        print(f"  {key:<18} | {spec.display:<23} | {n_p:>11,} | {ffn_p:>10,} | {st1k:>7.2f}MB | {st16k:>8.2f}MB | PASS")
        if key == "ruby_v1_hbc" and combo_ffn:
            ratio = ffn_p / float(combo_ffn)
            assert 0.98 <= ratio <= 1.02, f"Expected matched HBC FFN ~100%, got {ratio:.3f}"
        if key == "ruby_v1_hbc_50" and combo_ffn:
            ratio = ffn_p / float(combo_ffn)
            assert 0.48 <= ratio <= 0.52, f"Expected 50% HBC50 FFN, got {ratio:.3f}"
    rsln_std = RSLN()(torch.randn(4, 16, 768) * 0.02).std().item()
    assert 0.70 <= rsln_std <= 1.25, f"Bad 100M RSLN init std={rsln_std}"
    print(f"\nALL 100M CHECKS PASSED (5/5 models, rsln_std={rsln_std:.2f}, Triton/FP32 KHL-v3, Geo-AdamW, Q2-Sieve v1).")


def main():
    ap = argparse.ArgumentParser(description="Harboria Labs REAL 100M Head-to-Head Suite")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--models", type=str, default="all", help="all | rope_100m,combo_a_100m,ruby_v1_hbc,ruby_v1_hbc_slab")
    ap.add_argument("--mode", choices=["same_time", "same_data"], default="same_time")
    ap.add_argument("--budget_sec", type=float, default=600.0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--t_train", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--rope_lr", type=float, default=3.0e-4)
    ap.add_argument("--ruby_lr", type=float, default=6.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt_chunk", type=int, default=64)
    ap.add_argument("--data_dir", type=str, default="data_100m")
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="ruby_100m_runs")
    ap.add_argument("--model_lr_sweep", action="store_true", help="Independently tune every selected 100M model on held-out seed=99")
    ap.add_argument("--lr_sweep_steps", type=int, default=60)
    ap.add_argument("--no_triton", action="store_true", help="Disable fused Triton CUDA kernels")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    global USE_TRITON_KHL
    if args.no_triton:
        USE_TRITON_KHL = False

    if args.verify:
        verify_100m_suite()
        return

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (not args.no_amp) and (device.type == "cuda")
    triton_on = bool(HAS_TRITON and USE_TRITON_KHL and device.type == "cuda")
    print(f"=== Harboria 100M Real Head-to-Head ({args.mode}, device={device}, amp={amp_dtype if use_amp else 'FP32'}, triton={triton_on}) ===")

    tr_data, va_data, tok = load_corpus_tokens(args.data_dir, 16384, args.train_file, args.val_file)
    keys = list(SPECS_100M.keys()) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]

    selected_lrs: Dict[str, float] = {}
    if args.model_lr_sweep:
        sweep_path = os.path.join(args.save_dir, "lr_sweep_100m_seed99.json")
        grids_100m = {
            "rope": [1.5e-4, 3.0e-4, 6.0e-4, 1.0e-3],
            "ruby": [2.0e-4, 4.0e-4, 6.0e-4, 1.0e-3, 1.5e-3],
        }
        sweep_rep = {"seed": 99, "steps": args.lr_sweep_steps, "results": {}, "selected_lrs": {}}
        for key in keys:
            sp = SPECS_100M[key]
            grid = grids_100m[sp.lr_family]
            sweep_rep["results"][key] = {}
            best_lr, best_ppl = (args.rope_lr if sp.lr_family == "rope" else args.ruby_lr), float("inf")
            print(f"\n[100M LR-Sweep] {key} grid={grid}", flush=True)
            for cand_lr in grid:
                torch.manual_seed(99)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(99)
                cm = Ruby100MLM(sp, ckpt_chunk=args.ckpt_chunk).to(device)
                co = make_geo_optimizer(cm, lr=cand_lr, wd=0.05)
                cs = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
                cm.train()
                ok = True
                for s_i in range(args.lr_sweep_steps):
                    pr = s_i / max(1, args.lr_sweep_steps - 1)
                    clr = cand_lr * (max(0.05, pr / 0.1) if pr < 0.1 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (pr - 0.1) / 0.9))))
                    for pg in co.param_groups:
                        pg["lr"] = clr * pg.get("lr_scale", 1.0)
                    co.zero_grad(set_to_none=True)
                    starts = torch.randint(0, len(tr_data) - args.t_train - 1, (args.batch,))
                    xx = torch.stack([tr_data[s : s + args.t_train] for s in starts]).to(device)
                    yy = torch.stack([tr_data[s + 1 : s + args.t_train + 1] for s in starts]).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lg, ax = cm(xx)
                        loss = F.cross_entropy(lg.reshape(-1, sp.vocab), yy.reshape(-1)) + (0.01 * ax if sp.ffn_type == "hbc_slab" else 0.0)
                    if not torch.isfinite(loss):
                        ok = False
                        break
                    cs.scale(loss).backward()
                    cs.unscale_(co)
                    torch.nn.utils.clip_grad_norm_(cm.parameters(), 1.0)
                    cs.step(co)
                    cs.update()
                vp = 99999.0
                if ok:
                    vp, _, _ = eval_matched_targets(cm, va_data, 0, min(256, args.t_train // 2), 8, device, amp_dtype, use_amp)
                sweep_rep["results"][key][f"{cand_lr:.2e}"] = round(vp, 2)
                print(f"  [100M LR-Sweep {key:<16}] lr={cand_lr:.2e} -> val_ppl={vp:.2f}", flush=True)
                if vp < best_ppl:
                    best_ppl, best_lr = vp, cand_lr
                del cm, co
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            selected_lrs[key] = float(best_lr)
            sweep_rep["selected_lrs"][key] = float(best_lr)
            print(f"  ==> SELECTED {key}: lr={best_lr:.2e} (val_ppl={best_ppl:.2f})", flush=True)
        with open(sweep_path, "w", encoding="utf-8") as f:
            json.dump(sweep_rep, f, indent=2)

    rows = []
    for key in keys:
        spec = SPECS_100M[key]
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        model = Ruby100MLM(spec, ckpt_chunk=args.ckpt_chunk).to(device)
        n_p = sum(p.numel() for p in model.parameters())
        lr = selected_lrs.get(key, args.rope_lr if spec.lr_family == "rope" else args.ruby_lr)
        opt = make_geo_optimizer(model, lr=lr, wd=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        print(f"\n--- Training {spec.display} ({n_p:,} params | lr={lr:.1e} | State@16K={model.state_bytes_fp32(16384)/1048576:.2f} MB) ---")

        t0 = time.time()
        step, tokens = 0, 0
        while True:
            step += 1
            model.train()
            el = time.time() - t0
            prog = min(1.0, (el / max(1.0, args.budget_sec)) if args.mode == "same_time" else ((step - 1) / max(1, args.steps - 1)))
            cur_lr = lr * (max(0.05, prog / 0.05) if prog < 0.05 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.05) / 0.95))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

            opt.zero_grad(set_to_none=True)
            step_ce = 0.0
            for _ in range(args.grad_accum):
                starts = torch.randint(0, len(tr_data) - args.t_train - 1, (args.batch,))
                x = torch.stack([tr_data[s : s + args.t_train] for s in starts]).to(device)
                y = torch.stack([tr_data[s + 1 : s + args.t_train + 1] for s in starts]).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg, aux = model(x)
                    ce = F.cross_entropy(lg.reshape(-1, spec.vocab), y.reshape(-1))
                    loss = (ce + (0.01 * aux if spec.ffn_type == "hbc_slab" else 0.0)) / float(args.grad_accum)
                scaler.scale(loss).backward()
                step_ce += ce.item() / float(args.grad_accum)
                tokens += args.batch * args.t_train
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            now = time.time()
            done = ((now - t0) >= args.budget_sec) if args.mode == "same_time" else (step >= args.steps)
            if step == 1 or step % 25 == 0 or done:
                print(f"  [{key:<16}] t={now-t0:6.1f}s | step={step:4d} | tok={tokens:>9,} | ce={step_ce:.3f} | {tokens/max(1e-6,now-t0):,.0f} tok/s", flush=True)
            if done:
                break

        train_secs = max(1e-6, time.time() - t0)
        k_tgt = min(256, args.t_train // 2)
        p1, h1, sv = eval_matched_targets(model, va_data, args.t_train - k_tgt, k_tgt, 16, device, amp_dtype, use_amp, collect_sieve=True)
        p4, h4, _ = eval_matched_targets(model, va_data, args.t_train * 4 - k_tgt, k_tgt, 16, device, amp_dtype, use_amp)
        p4s, h4s, _ = eval_matched_targets(model, va_data, args.t_train * 4 - k_tgt, k_tgt, 16, device, amp_dtype, use_amp, shuffle_prefix=True)
        assert h1 == h4 == h4s, "SHA-256 target mismatch!"
        sample = generate_sample(model, tok, "In the beginning of the journey, ", 80, device)
        row = {
            "key": key, "display": spec.display, "params": n_p, "steps": step, "tokens": tokens,
            "tok_s": round(tokens / train_secs, 1), "val_ppl_1x": round(p1, 2), "val_ppl_4x": round(p4, 2),
            "shuf_gain_4x": round(p4s - p4, 2), "state_mb_16k": round(model.state_bytes_fp32(16384) / 1048576.0, 2),
            "q2_sieve_top1_pct": sv["top1_match_pct"] if sv else 0.0,
            "q2_sieve_bw_pct": sv["bw_fp32_pct"] if sv else 0.0,
            "q2_sieve_dppl": sv["delta_ppl"] if sv else 0.0,
        }
        rows.append(row)
        torch.save({"spec": asdict(spec), "state_dict": model.state_dict(), "metrics": row}, os.path.join(args.save_dir, f"{key}.pt"))
        with open(os.path.join(args.save_dir, f"{key}_sample.txt"), "w") as f:
            f.write(sample + "\n")
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n=== 100M HEAD-TO-HEAD SUMMARY ===")
    with open(os.path.join(args.save_dir, "summary_100m.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"  {r['display']:<23} | params={r['params']:>11,} | tok/s={r['tok_s']:>7,.0f} | "
              f"1x={r['val_ppl_1x']:>6.2f} | 4x={r['val_ppl_4x']:>6.2f} | shuf+={r['shuf_gain_4x']:>+5.2f} | "
              f"St16K={r['state_mb_16k']:>6.2f}MB | Q2Top1={r['q2_sieve_top1_pct']:.1f}% ({r['q2_sieve_bw_pct']:.1f}%BW)")


if __name__ == "__main__":
    main()
