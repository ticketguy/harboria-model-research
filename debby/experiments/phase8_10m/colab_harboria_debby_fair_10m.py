"""
Harboria Labs (Debby + Sloane Anchor) — Rigorous 10M Full-Parameter GPU Benchmark (Google Colab)

Built directly on Sloane's latest fair 10M protocol (`colab_harboria_v04_fair_10m`, commit db0cc07):
  - Same-Time wall-clock budget (--mode same_time --budget_sec 180) OR Same-Data (--mode same_data --steps 800)
  - Separate fair LR for RoPE (--rope_lr 5e-4; RoPE performs much better at 5e-4 or 2.5e-4 at 10M scale) vs recurrent/KHL/Harboria models (--hb_lr 1e-3), plus optional --lr_sweep pre-flight tune on independent seed=99
  - Fixed std=0.02 init on embeddings & linear projections (step-1 CE ~ ln(256) = 5.545; zero explosion)
  - Exact same-target-byte evaluation across 1x / 2x / 4x / 8x context lengths (256 / 512 / 1024 / 2048)
  - Crash-proof per-(model, seed) checkpoint & JSON saving with automatic --resume

Models (24 parameter-matched architectures — 3 RoPE anchors + 2 Sloane anchors + 9 Debby individual + 9 Debby combined + Claire RF-LM):
  [RoPE Transformer Anchors — answering Parameter Matching & Schedule Fairness]
    1. rope_8m          : RoPE-TF (7.98M SwiG)   — Modern SwiGLU RoPE matched to Sloane v0.4b (+B) (~7.98M params)
    2. rope             : RoPE-TF (9.75M Tanh)   — Exact Sloane db0cc07 RoPE baseline (9,747,968 params)
    3. rope_99m         : RoPE-TF (9.90M SwiG)   — Modern SwiGLU RoPE at ~9.90M params (upper Transformer anchor)

  [Sloane Latest Fair Anchors (db0cc07)]
    4. sloane_v04b_nb   : Sloane v0.4b (No B)    — OA-2 (Wave-KQ + 16x16 WY) + Givens-CRF FFN (7.90M)
    5. sloane_v04b      : Sloane v0.4b (+B)      — OA-2 + 256-slot Organ B (chunkwise) + Givens-CRF FFN (7.98M)

  [Debby Individual Paths — every standalone mechanism isolated at ~9.75M params, SwiGLU FFN]
    6. laplace_only     : Debby: Laplace-1D      — Phase 1: Complex 1D damped-oscillator bank ONLY (O(T log T) FFT)
    7. householder_delta: Debby: Householder-D   — Phase 1/4: S_0=s0*I Householder-Delta + W_bind (chunkwise WY)
    8. gdn_d16          : Debby: Gated-Delta d16 — Phase 6A: Pure Gated-DeltaNet H=24, d=16 (chunkwise WY)
    9. gdn_d32          : Debby: Gated-Delta d32 — Phase 6B-2: Wider Gated-DeltaNet H=12, d=32 (chunkwise WY)
   10. kalman_only      : Debby: Kalman-RLS Only — Phase 1: Pure Sherman-Morrison Kalman (S,P, tau=0, no Lap)
   11. khl_core         : Debby: KHL-Core (noL)  — Pure H*P*H^T Kalman+Householder + W_bind (no 1D Laplace)
   12. comb_set         : Debby: Comb-Set 6/64   — Phase 5 Cand 1: Sparse r=6 of M=64 Set-Delta (chunkwise WY)
   13. spec_only        : Debby: Spec-Lap M64    — Phase 5 Cand 2: Bochner Cauchy-Laplace/RBF M=64 (chunkwise WY)
   14. thermo_slot      : Debby: Thermo-Slot M32 — Phase 5 Cand 3: Helmholtz Free-Energy Metric-Slot Memory

  [Debby Combined Versions — full multi-path lineage from Phase 1 to Phase 8 Gate at ~9.75M params, SwiGLU FFN]
   15. kalman_laplace   : Debby: Kalman+Laplace  — Phase 1 Winner: Sherman-Morrison Kalman + 1D Laplace (tau=0)
   16. khl_v1           : Debby: KHL-v1 (noHPH)  — Phase 2 v1: Reflective Kalman gain (pre-H*P*H^T fix) + Laplace
   17. khl_v3_u         : Debby: KHL-v3 (Unif)   — Phase 2–4: Full H*P*H^T + 1D Laplace, uniform b_g3=3.0
   18. khl_v3_s         : Debby: KHL-v3 (Stag)*  — Phase 7A PROTECTED FROZEN 10M CONTROL: KHL-v3 d=16 + staggered b_g3 [1.5..6.0]
   19. khl_v3_rsln_p4   : Debby: KHLv3+RSLN+P4*  — Phase 8 5/5 Gate Winner (Combo A): KHL-v3 + within-head wrap + RSLN v1 (2 scalars/site) + Geo-AdamW v1 (3x LR / 0 WD)
   20. ruby_v1_hbc      : Ruby-v1 (HBC 9.7M)*    — Main 100% Harboria-Native Dense Stack (param-matched 9.72M): KHL-v3 + RSLN v1 + HBC v1 + Geo-AdamW v1
   21. ruby_v1_hbc_50   : Ruby-v1 (HBC 50%)      — 50%-FFN Efficiency Ablation (7.62M): KHL-v3 + RSLN v1 + HBC v1 (50% FFN) + Geo-AdamW v1
   22. ruby_v1_hbc_slab : Ruby-v1 (HBC-Slab)     — Storage-Native MoE Stack (9.73M stored / ~47% active): 25% Hot HBC + M=8 Top-2 Cold Slabs (2-Bit Router Sieve + Switch Balance)
   23. khl_v3_d32       : Debby: KHL-v3 (d=32)   — Phase 6B-2: Wider state H=12, d=32 + staggered b_g3 + Laplace
   24. khl_v4           : Debby: KHL-v4 (Spec)   — Phase 5 Stage 2: Bochner Spectral M=48 + Diag Kalman + Laplace
   25. khl_hybrid       : Debby: KHL-Hybrid 50/50— Phase 6A: 50% KHL-v3 heads + 50% Spec-Laplace M=64 + Laplace
   26. khl_specadd      : Debby: KHL-v3+SpecAdd  — Phase 6B-1: 100% KHL-v3 + parallel additive Spec-Laplace + Laplace
   27. rf_lm            : Claire: RF-LM (10M)    — Register-Fabric LM (zero attention)

Publishable 6-Area Investigation Suite (5–10 Independent Seeds + Paired Significance Tests):
  Area 1 — WikiText-2 Matched-Target LM & Full Learning Curves (warmup + cosine, vBPB/trBPB vs time & tokens)
  Area 2 — Strict Long-Context Audit (independent non-overlapping sequences, explicit zero-state reset per seq,
           SHA-256 verification that 1x/2x/4x/8x score IDENTICAL target bytes, + 4x Real-vs-Shuffled Prefix Causal Control)
  Area 3 — Cross-Domain Unseen Books Zero-Shot (Project Gutenberg Alice + Kant, SHA-256 verified 1x & 4x BPB)
  Area 4 — In-Context Associative Copy / Recall Gain (real-text [span A] + [gap G] + [span A], Delta-BPB at G=64/256/512)
  Area 5 — Exact State(1x/4x/8x/4K) Formula & Live-Tensor Allocation Accounting + Speed Latency (ms/tok)
  Area 6 — Held-Out Qualitative + Quantitative Generation Audit (400-byte completions on 4 unseen validation prompts +
           2 open prompts: English vocab hit rate, distinct-4 diversity, 4-gram repetition loop rate, full raw transcripts)
  Stats  — All per-seed rows saved (per_seed_results.csv) + Paired two-sided t-test p-value, Cohen's d_z, 95% CI & win-rate vs RoPE

Usage:
  !python3 colab_harboria_debby_fair_10m.py --verify
  !python3 colab_harboria_debby_fair_10m.py --models ruby10m --lr_sweep --mode same_time --budget_sec 300 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models gate10m --lr_sweep --mode same_time --budget_sec 300 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models all --mode same_time --budget_sec 300 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models finalists --mode same_data --steps 2000 --seeds 5 --resume
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

USE_TRITON_KHL = True

WT2_BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
GUTENBERG_OOD_BOOKS = [
    (11, "pg11_alice.txt", "https://www.gutenberg.org/cache/epub/11/pg11.txt"),
    (4280, "pg4280_kant.txt", "https://www.gutenberg.org/cache/epub/4280/pg4280.txt"),
]
TARGET_PARAMS = 9_747_968   # Exact parameter count of Sloane's RoPE-TF (10M) anchor
TARGET_PARAMS_8M = 7_979_001  # Exact parameter count of Sloane's v0.4b (+B)
TARGET_PARAMS_99M = 9_900_000 # Reviewer-requested ~9.9M modern SwiGLU RoPE anchor
DEFAULT_SEEDS = [42, 123, 999, 2025, 7777, 31415, 27182, 16180, 10007, 65537]
T_CRIT_95 = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


# ============================================================================
# DATA LOADING: WIKITEXT-2 (PRIMARY) + UNSEEN PROJECT GUTENBERG BOOKS (OOD)
# ============================================================================
def download_wikitext2(data_dir: str = "data_wt2") -> Tuple[str, str]:
    os.makedirs(data_dir, exist_ok=True)
    paths = {}
    for split in ("train", "valid"):
        p = os.path.join(data_dir, f"{split}.txt")
        if not os.path.exists(p):
            url = WT2_BASE + f"{split}.txt"
            print(f"[Data] Downloading {url} ...")
            urllib.request.urlretrieve(url, p)
        paths[split] = p
    return paths["train"], paths["valid"]


def download_ood_books(data_dir: str = "data_wt2") -> Optional[torch.Tensor]:
    """Download 2 unseen Project Gutenberg books (Alice + Kant) for Test Area 3 (zero-shot OOD)."""
    os.makedirs(data_dir, exist_ok=True)
    merged_path = os.path.join(data_dir, "ood_books_valid.txt")
    if not os.path.exists(merged_path):
        parts = []
        for _, fname, url in GUTENBERG_OOD_BOOKS:
            p = os.path.join(data_dir, fname)
            if not os.path.exists(p):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "HarboriaResearch/1.0"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        raw = resp.read().decode("utf-8", errors="ignore")
                    s = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
                    if s:
                        raw = raw[s.end():]
                    e = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
                    if e:
                        raw = raw[:e.start()]
                    raw = re.sub(r"[^\x20-\x7e\n]", " ", raw)
                    raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(raw)
                except Exception as exc:
                    print(f"[Data] Warning: could not download OOD book {fname} ({exc}); skipping Area 3 if empty.")
                    continue
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            if len(txt) > 10_000:
                parts.append(txt[:250_000])
        if parts:
            with open(merged_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(parts))
    if not os.path.exists(merged_path):
        return None
    with open(merged_path, "rb") as f:
        data = torch.tensor(list(f.read()), dtype=torch.long)
    if len(data) < 20_000:
        return None
    print(f"[Data] OOD Books (Zero-Shot Area 3): {len(data):,} B (~{len(data)/1e6:.2f} MB)")
    return data


def load_byte_corpus(train_path: str, val_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    with open(train_path, "rb") as f:
        tr = torch.tensor(list(f.read()), dtype=torch.long)
    with open(val_path, "rb") as f:
        va = torch.tensor(list(f.read()), dtype=torch.long)
    print(
        f"[Data] Raw bytes: train={len(tr):,} B (~{len(tr)/1e6:.2f} MB) | "
        f"val={len(va):,} B | vocab=256 | ln(256)={math.log(256):.3f}"
    )
    return tr, va


# ============================================================================
# SHARED PRIMITIVES (RMSNORM, SWIGLU, CAUSAL EMA FFT, LAPLACE-1D FFT, BIND-NORM)
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g * (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps))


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
    """Rational Soft-L1 Normalization (Phase 8N Winner, Doc 23):
    y = g * x / (softplus(c) + 1e-7 + mean(|x|)), 2 scalars/site, 0 sqrt, 0 tanh.
    Init fix (v2): c=-6.0 (delta~0.00248), g=0.85 so emb std=0.02 outputs std~0.92
    at Step 1 (matching RMSNorm 0.99 instead of crushing signal 7x at delta=0.127).
    """
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(0.85))
        self.c = nn.Parameter(torch.tensor(-6.0))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and x.shape[-1] <= 4096:
            return _RSLNTritonFn.apply(x, self.g, self.c, self.eps)
        return rsln_ref(x, self.g, self.c, self.eps)


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def causal_ema_prev_ref(x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Exact shifted causal EMA c_prev[t] (p5_engine.c:880-887) via O(T log T) FFT."""
    b, t, d = x.shape
    if t <= 1:
        return torch.zeros_like(x)
    x_shift = F.pad(x[:, :-1, :], (0, 0, 1, 0))
    dtype = x.dtype
    xf = x_shift.float()
    rf = rho.float().clamp(1e-6, 1.0 - 1e-6)
    idx = torch.arange(t, device=x.device, dtype=torch.float32)
    kern = (1.0 - rf) * torch.pow(rf, idx)
    n_fft = 1 << (2 * t - 1).bit_length()
    X_f = torch.fft.rfft(xf, n=n_fft, dim=1)
    K_f = torch.fft.rfft(kern, n=n_fft).view(1, -1, 1)
    out = torch.fft.irfft(X_f * K_f, n=n_fft, dim=1)[:, :t, :]
    return out.to(dtype)


def causal_ema_prev(x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Exact shifted causal EMA using register-only zero-atomic Triton scan on CUDA."""
    b, t, d = x.shape
    if t <= 1:
        return torch.zeros_like(x)
    if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and rho.numel() == 1:
        return _CausalEMATritonFn.apply(x, rho.float().clamp(1e-6, 1.0 - 1e-6))
    return causal_ema_prev_ref(x, rho)


def bind_norm_vec(
    v0: torch.Tensor, m: torch.Tensor, n_heads: int, dh: int,
    within_head_wrap: bool = False,
) -> torch.Tensor:
    """Exact bilinear context binding + per-head L2 norm (p5_engine.c:664-677;
    within_head_wrap=True matches p8g_engine.c:188-196)."""
    if within_head_wrap:
        v0_h = v0.view(v0.shape[0], v0.shape[1], n_heads, dh)
        m_h = m.view(m.shape[0], m.shape[1], n_heads, dh)
        vt = v0_h * (1.0 + m_h) + torch.roll(v0_h, shifts=-1, dims=-1) * m_h
    else:
        v0_roll = torch.roll(v0, shifts=-1, dims=-1)
        vt = v0 * (1.0 + m) + v0_roll * m
        vt = vt.view(v0.shape[0], v0.shape[1], n_heads, dh)
    inv = torch.rsqrt((vt * vt).sum(dim=-1, keepdim=True) + 1e-5)
    return vt * inv


class Laplace1DBank(nn.Module):
    """Exact 1D complex damped oscillator bank (p5_engine.c:909-921).
    Uses register-only zero-atomic Triton scan on CUDA, exact causal FFT fallback on CPU."""
    def __init__(self, d: int):
        super().__init__()
        c = d // 2
        self.c = c
        frac = torch.linspace(0.0, 1.0, c) if c > 1 else torch.zeros(1)
        self.a_raw = nn.Parameter(-3.0 + 3.5 * frac)
        self.w = nn.Parameter(0.1 + 1.2 * frac)
        self.mix = nn.Parameter(torch.full((c,), 0.25))

    def forward_ref(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c = self.c
        dtype = x.dtype
        xf = x.float().view(b, t, c, 2)
        xc = torch.complex(xf[..., 0], xf[..., 1])

        r = torch.exp(-(F.softplus(self.a_raw.float()) + 1e-4))
        b_sc = 1.0 - r
        idx = torch.arange(t, device=x.device, dtype=torch.float32).view(t, 1)
        mag = torch.exp(idx * torch.log(r.clamp(min=1e-7)).view(1, c))
        ang = idx * self.w.float().view(1, c)
        kern = torch.complex(mag * torch.cos(ang), mag * torch.sin(ang)) * b_sc.view(1, c)

        n_fft = 1 << (2 * t - 1).bit_length()
        Xc = torch.fft.fft(xc, n=n_fft, dim=1)
        Kc = torch.fft.fft(kern, n=n_fft, dim=0).unsqueeze(0)
        hc = torch.fft.ifft(Xc * Kc, n=n_fft, dim=1)[:, :t, :]

        mix = self.mix.float().view(1, 1, c)
        out = torch.stack([hc.real * mix, hc.imag * mix], dim=-1).reshape(b, t, d)
        return out.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and x.shape[1] > 0:
            r = torch.exp(-(F.softplus(self.a_raw.float()) + 1e-4))
            return _Laplace1DTritonFn.apply(x, r, self.w, self.mix)
        return self.forward_ref(x)


# ============================================================================
# EXACT CHUNKWISE PARALLEL WY DELTA ENGINE (GDN, SPEC-LAPLACE, KHL-v4)
# ============================================================================
def chunkwise_delta_wy(
    q: torch.Tensor,    # [B, H, T, M]
    k: torch.Tensor,    # [B, H, T, M]
    u: torch.Tensor,    # [B, H, T, M]
    v: torch.Tensor,    # [B, H, T, d]
    gam: torch.Tensor,  # [B, H, T]
    eta: torch.Tensor,  # [B, H, T]
    chunk: int = 32,
    s0: Optional[torch.Tensor] = None,  # [H] optional diagonal init S_0 = s0 * I (when d == M)
) -> torch.Tensor:
    """Exact chunkwise parallel WY solver (zero Python token loop, strict FP32 state)."""
    b, h, t, m = k.shape
    d = v.shape[-1]
    dtype = v.dtype
    qf, kf, uf, vf = q.float(), k.float(), u.float(), v.float()
    gf, ef = gam.float().clamp(1e-6, 1.0 - 1e-6), eta.float()

    if s0 is not None and d == m:
        eye_d = torch.eye(d, device=v.device, dtype=torch.float32).view(1, 1, d, d)
        S = eye_d * s0.float().view(1, h, 1, 1).expand(b, h, 1, 1)
    else:
        S = torch.zeros(b, h, d, m, device=v.device, dtype=torch.float32)
    ys = []
    for cs in range(0, t, chunk):
        ce = min(t, cs + chunk)
        cl = ce - cs
        qc = qf[:, :, cs:ce, :]
        kc = kf[:, :, cs:ce, :]
        uc = uf[:, :, cs:ce, :]
        vc = vf[:, :, cs:ce, :]
        gc = gf[:, :, cs:ce]
        ec = ef[:, :, cs:ce]

        g_cum = torch.cumsum(torch.log(gc), dim=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        strict_mask = torch.tril(torch.ones(cl, cl, device=v.device, dtype=torch.bool), diagonal=-1)
        incl_mask = torch.tril(torch.ones(cl, cl, device=v.device, dtype=torch.bool), diagonal=0)
        dec_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9)) * strict_mask
        dec_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9)) * incl_mask
        eg = torch.exp(g_cum)

        kut = torch.matmul(kc, uc.transpose(-1, -2))
        Lmat = (ec.unsqueeze(-1) * dec_strict) * kut
        eye = torch.eye(cl, device=v.device, dtype=torch.float32)
        sk = torch.matmul(kc, S.transpose(-1, -2))
        Rmat = ec.unsqueeze(-1) * (vc - eg.unsqueeze(-1) * sk)

        M = torch.linalg.solve_triangular(eye + Lmat, Rmat, upper=False, unitriangular=True)

        sq = torch.matmul(qc, S.transpose(-1, -2))
        qut = torch.matmul(qc, uc.transpose(-1, -2))
        yc = eg.unsqueeze(-1) * sq + torch.matmul(qut * dec_incl, M)
        ys.append(yc)

        g_last = g_cum[:, :, -1:]
        e_last = torch.exp(g_last)
        m_scale = torch.exp((g_last - g_cum).clamp(max=0.0))
        S = e_last.unsqueeze(-1) * S + torch.matmul((M * m_scale.unsqueeze(-1)).transpose(-1, -2), uc)

    return torch.cat(ys, dim=2).to(dtype)


# ============================================================================
# GPU-OPTIMIZED STACKED-[S; P] KALMAN / KHL-v1 / KHL-v3 SCANS & KHL-v4 DIAG-P
# ============================================================================
def kalman_rls_scan(
    q: torch.Tensor,    # [T, BH, d]
    k: torch.Tensor,    # [T, BH, d]
    v: torch.Tensor,    # [T, BH, d]
    lam: torch.Tensor,  # [T, BH, 1]
    wg: torch.Tensor,   # [T, BH, 1]
    gam: torch.Tensor,  # [T, BH, 1] (ones for KHL-v1 / Phase 1 Kalman)
    beta: torch.Tensor, # [T, BH, 1] (ones for pure Kalman; 2*sig for KHL-v1 reflective gain)
    s0: torch.Tensor,   # [BH]
) -> torch.Tensor:
    """Exact stacked-[S; P] Sherman-Morrison Kalman/RLS & KHL-v1 scan (no H*P*H^T rotation).
    Covers:
      - Phase 1 Kalman-Only & Kalman+Laplace (beta = 1, gam = 1)
      - Phase 2 KHL-v1 pre-congruence fix    (beta in (0,2) reflective S gain, P unrotated, gam = 1)
    """
    t_len, bh, d = q.shape
    eye = torch.eye(d, device=q.device, dtype=torch.float32).unsqueeze(0)
    S0 = eye * s0.float().view(bh, 1, 1)
    P0 = eye.expand(bh, d, d).clone()
    SP = torch.cat([S0, P0], dim=1)  # [BH, 2d, d]
    outs: List[torch.Tensor] = []

    qf, kf, vf = q.float(), k.float(), v.float()
    lf, wf, gf, bf = lam.float(), wg.float(), gam.float(), beta.float()

    for t in range(t_len):
        qt = qf[t].unsqueeze(2)
        kt = kf[t].unsqueeze(2)
        vt = vf[t].unsqueeze(2)
        lt = lf[t].unsqueeze(2)
        wt = wf[t].unsqueeze(2)
        gt = gf[t].unsqueeze(2)
        bt = bf[t].unsqueeze(2)

        p_pk = torch.bmm(SP, kt)
        p = p_pk[:, :d, :]
        u = lt * p_pk[:, d:, :] + (1.0 - lt) * kt
        alpha = (kt * u).sum(dim=1, keepdim=True)
        eta = wt / (1.0 + wt * alpha)
        gm = bt * eta

        S_prev = SP[:, :d, :]
        Pt = lt * SP[:, d:, :] + (1.0 - lt) * eye
        SP_base = torch.cat([gt * S_prev, Pt], dim=1)
        rhs_u = torch.cat([(vt - gt * p) * gm, -u * eta], dim=1)
        SP = SP_base + torch.bmm(rhs_u, u.transpose(1, 2))
        outs.append(torch.bmm(SP[:, :d, :], qt).squeeze(2))

    return torch.stack(outs, dim=0).to(q.dtype)


def khl_v3_hph_scan_ref(
    q: torch.Tensor,    # [T, BH, d]
    k: torch.Tensor,    # [T, BH, d]
    v: torch.Tensor,    # [T, BH, d]
    lam: torch.Tensor,  # [T, BH, 1]
    wg: torch.Tensor,   # [T, BH, 1]
    gam: torch.Tensor,  # [T, BH, 1]
    tau: torch.Tensor,  # [T, BH, 1]
    s0: torch.Tensor,   # [BH]
    return_state: bool = False,
):
    """Exact PyTorch reference for KHL-v3 coupled (S, P) Kalman + Householder (H*P*H^T) recurrence.
    Stacks [S; P] into [BH, 2d, d] to fuse S@k and P@k (and rank-1 updates) into single
    batched BMM calls with bit-exact FP32 math.
    When return_state=True, also returns live [T, BH, 3] summary [tr(P)/d, ||S||_F/sqrt(d), ||o||_2/sqrt(d)].
    """
    t_len, bh, d = q.shape
    eye = torch.eye(d, device=q.device, dtype=torch.float32).unsqueeze(0)  # [1, d, d]
    S0 = eye * s0.float().view(bh, 1, 1)
    P0 = eye.expand(bh, d, d).clone()
    SP = torch.cat([S0, P0], dim=1)  # [BH, 2d, d]
    outs: List[torch.Tensor] = []
    states: List[torch.Tensor] = []

    qf, kf, vf = q.float(), k.float(), v.float()
    lf, wf, gf, tf = lam.float(), wg.float(), gam.float(), tau.float()
    inv_d = 1.0 / float(d)

    for t in range(t_len):
        qt = qf[t].unsqueeze(2)  # [BH, d, 1]
        kt = kf[t].unsqueeze(2)  # [BH, d, 1]
        vt = vf[t].unsqueeze(2)  # [BH, d, 1]
        lt = lf[t].unsqueeze(2)  # [BH, 1, 1]
        wt = wf[t].unsqueeze(2)
        gt = gf[t].unsqueeze(2)
        tt = tf[t].unsqueeze(2)

        # 1. Single BMM computes p = S@k and pk = P@k; u = lam*(P@k) + (1-lam)*k
        p_pk = torch.bmm(SP, kt)                                # [BH, 2d, 1]
        p = p_pk[:, :d, :]
        u = lt * p_pk[:, d:, :] + (1.0 - lt) * kt
        alpha = (kt * u).sum(dim=1, keepdim=True)               # [BH, 1, 1]
        eta = wt / (1.0 + wt * alpha)

        # 2. Combined rank-1 Kalman update for [S_mid; P_mid] in a single BMM
        S_prev = SP[:, :d, :]
        Pt = lt * SP[:, d:, :] + (1.0 - lt) * eye
        SP_base = torch.cat([gt * S_prev, Pt], dim=1)
        rhs_u = torch.cat([(vt - gt * p) * eta, -u * eta], dim=1)  # [BH, 2d, 1]
        SP_mid = SP_base + torch.bmm(rhs_u, u.transpose(1, 2))

        # 3. Single BMM computes qS = S_mid@k and z = P_mid@k
        qS_z = torch.bmm(SP_mid, kt)                            # [BH, 2d, 1]
        qS = qS_z[:, :d, :]
        z = qS_z[:, d:, :]
        zeta = (kt * z).sum(dim=1, keepdim=True)
        kt_t = kt.transpose(1, 2)

        # 4. Exact Householder update: S_new = Sm - tt*qS*k^T, P_new = Pm - tt*(z*k^T + k*z^T) + tt^2*zeta*k*k^T
        S_new = SP_mid[:, :d, :] - tt * torch.bmm(qS, kt_t)
        P_new = (
            SP_mid[:, d:, :]
            - tt * (torch.bmm(z, kt_t) + torch.bmm(kt, z.transpose(1, 2)))
            + (tt * tt * zeta) * torch.bmm(kt, kt_t)
        )
        SP = torch.cat([S_new, P_new], dim=1)
        ot = torch.bmm(S_new, qt).squeeze(2)
        outs.append(ot)
        if return_state:
            tr_p = P_new.diagonal(dim1=1, dim2=2).sum(dim=1) * inv_d
            n_s = torch.sqrt((S_new * S_new).sum(dim=(1, 2)) * inv_d + 1e-6)
            n_o = torch.sqrt((ot * ot).sum(dim=1) * inv_d + 1e-6)
            states.append(torch.stack([tr_p, n_s, n_o], dim=-1))

    o_stack = torch.stack(outs, dim=0).to(q.dtype)
    if return_state:
        return o_stack, torch.stack(states, dim=0).to(q.dtype)
    return o_stack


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


def khl_v3_hph_scan(
    q: torch.Tensor,    # [T, BH, d]
    k: torch.Tensor,    # [T, BH, d]
    v: torch.Tensor,    # [T, BH, d]
    lam: torch.Tensor,  # [T, BH, 1]
    wg: torch.Tensor,   # [T, BH, 1]
    gam: torch.Tensor,  # [T, BH, 1]
    tau: torch.Tensor,  # [T, BH, 1]
    s0: torch.Tensor,   # [BH]
    return_state: bool = False,
):
    """Exact KHL-v3 coupled (S, P) Kalman + Householder (H*P*H^T) recurrence.
    Uses fused on-chip FP32 Triton forward + checkpointed backward kernels on CUDA (d in {8, 16, 32}),
    falling back seamlessly to bit-exact PyTorch reference on CPU or unsupported dims.
    """
    t_len, bh, d = q.shape
    if HAS_TRITON and USE_TRITON_KHL and q.is_cuda and d in (8, 16, 32) and t_len > 0:
        o_stack, st_stack = _KHLv3TritonFn.apply(q, k, v, lam, wg, gam, tau, s0, return_state)
        if return_state:
            return o_stack, st_stack
        return o_stack
    return khl_v3_hph_scan_ref(q, k, v, lam, wg, gam, tau, s0, return_state=return_state)



def khl_v4_diag_p_scan(
    phi_k: torch.Tensor,  # [T, BH, M]
    lam: torch.Tensor,    # [T, BH, 1]
    wg: torch.Tensor,     # [T, BH, 1]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact O(M) diagonal spectral Kalman precision scan (p5_engine.c:2092-2104)."""
    t_len, bh, m = phi_k.shape
    P = torch.ones(bh, m, device=phi_k.device, dtype=torch.float32)
    u_list: List[torch.Tensor] = []
    eta_list: List[torch.Tensor] = []
    pkf, lf, wf = phi_k.float(), lam.float(), wg.float()
    for t in range(t_len):
        pk = pkf[t]
        lt = lf[t]
        wf_t = wf[t]
        pt = lt * P + (1.0 - lt)
        u = pt * pk
        alpha = (pk * u).sum(dim=-1, keepdim=True)
        eta = wf_t / (1.0 + wf_t * alpha)
        P = pt - eta * u * u
        u_list.append(u)
        eta_list.append(eta.squeeze(-1))
    return torch.stack(u_list, dim=0), torch.stack(eta_list, dim=0)


# ============================================================================
# SLOANE LATEST ANCHOR COMPONENTS (EXACT MATCH TO db0cc07 colab_harboria_v04)
# ============================================================================
_ORTHO_MAT_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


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
            if (n & (n - 1)) == 0:
                mat = fwht_last(eye).to(dtype).contiguous()
            else:
                mat = _wave_fwd_ref(eye).to(dtype).contiguous()
        _ORTHO_MAT_CACHE[key] = mat
    return mat


def ortho_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Zero-parameter symmetric orthogonal self-inverse Hadamard mixing (Q^T=Q, Q^2=I).
    Uses cached Kronecker Tensor-Core GEMMs for D in {384, 768, 1024} (bit-exact
    within FP32 eps, eliminating HBM torch.cat round-trips), exact FWHT fallback otherwise."""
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


def wave_fwd(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    if d in (384, 768):
        return ortho_hadamard(x)
    return _wave_fwd_ref(x)


class WaveProj(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.d1 = nn.Parameter(1.0 + 0.05 * torch.randn(d))
        self.d2 = nn.Parameter(1.0 + 0.05 * torch.randn(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d2 * wave_fwd(self.d1 * x)


# ============================================================================
# RUBY-V1 NATIVE FFNs: HBC v1 (DENSE) & HBC-SLAB v1 (STORAGE-NATIVE MoE)
# ============================================================================
class HBCFFN(nn.Module):
    """HBC v1 (Hadamard Butterfly Coordinator — Doc 28 main Ruby-v1 Dense FFN).
    Two butterfly stages of G=4 disjoint parallel slice-chunks fused via orthogonal
    Hadamard mixing + live KHL state-conditioned bilinear Cross-Coordinator.
    v2 fix: weight init matched to SwiGLU/RoPE (std=0.02, hbc_res, w_as=0) +
    fused gate+up strided batched Tensor-Core torch.bmm (zero atomic_add contention)."""
    def __init__(self, d: int, n_heads: int, n_groups: int = 4, r_group: int = 248, n_layers: int = 7):
        super().__init__()
        assert d % n_groups == 0
        self.d = d
        self.n_heads = n_heads
        self.state_dim = 3 * n_heads
        self.n_groups = n_groups
        self.dg = d // n_groups
        self.r_group = r_group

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

    def _run_stage(self, x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xt = x.view(b * t, self.n_groups, self.dg).transpose(0, 1).contiguous()   # [G, N, dg]
        w_gu = torch.cat([wg, wu], dim=1).transpose(1, 2)                        # [G, dg, 2*rg]
        gu = torch.bmm(xt, w_gu)                                                 # [G, N, 2*rg]
        g, u = gu.chunk(2, dim=-1)
        h = F.silu(g) * u                                                        # [G, N, rg]
        y = torch.bmm(h, wd.transpose(1, 2)).transpose(0, 1).contiguous()        # [N, G, dg]
        return y.view(b, t, d)

    def forward(self, x: torch.Tensor, state_feat: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x0 = ortho_hadamard(x)
        u1 = self._run_stage(x0, self.s1_wg, self.s1_wu, self.s1_wd)
        h1 = x + ortho_hadamard(u1)
        u2 = self._run_stage(h1, self.s2_wg, self.s2_wu, self.s2_wd)
        s2 = ortho_hadamard(u2)
        if state_feat is not None:
            a_eff = self.alpha1.view(1, 1, self.d) + F.linear(state_feat, self.w_as)
        else:
            a_eff = self.alpha1.view(1, 1, self.d)
        y = ortho_hadamard(u1 + s2 + a_eff * F.silu(u1) * s2)
        return y, x.new_tensor(0.0)


class HBCSlabFFN(nn.Module):
    """HBC-Slab v1 (Storage-Native MoE — Doc 28 Kestrel Track).
    25% Hot RAM-pinned HBC Butterfly Core + M contiguous Cold Slabs (Top-k active
    via 2-Bit Coarse-to-Fine Router Sieve + Switch Load-Balancing Loss) fused via
    the Unified KHL State-Conditioned Cross-Coordinator.
    v2 fix: weight init matched to SwiGLU/RoPE (std=0.02, hbc_res, w_rs=w_as=0) +
    fused gate+up bmm for hot core + zero-loop batched Tensor-Core bmm cold-slab dispatch."""
    def __init__(self, d: int, n_heads: int, n_groups: int = 4, r_group: int = 59,
                 n_chunks: int = 8, top_k: int = 2, r_chunk: int = 47,
                 sieve_short: int = 4, router_bits: int = 2, n_layers: int = 7):
        super().__init__()
        assert d % n_groups == 0
        self.d = d
        self.n_heads = n_heads
        self.state_dim = 3 * n_heads
        self.n_groups = n_groups
        self.dg = d // n_groups
        self.r_group = r_group
        self.n_chunks = n_chunks
        self.top_k = top_k
        self.r_chunk = r_chunk
        self.sieve_short = min(n_chunks, max(top_k, sieve_short))
        self.router_bits = router_bits

        std = 0.02
        hbc_res = (std / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)

        # 25% Hot RAM Butterfly Core
        self.s1_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s1_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)
        self.s2_wg = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wu = nn.Parameter(torch.randn(n_groups, r_group, self.dg) * std)
        self.s2_wd = nn.Parameter(torch.randn(n_groups, self.dg, r_group) * hbc_res)

        # M Contiguous Cold Slabs (each slab = [Wg, Wu, Wd] contiguous in memory / Kestrel 256 KiB wafers)
        self.c_wg = nn.Parameter(torch.randn(n_chunks, r_chunk, d) * std)
        self.c_wu = nn.Parameter(torch.randn(n_chunks, r_chunk, d) * std)
        self.c_wd = nn.Parameter(torch.randn(n_chunks, d, r_chunk) * hbc_res)

        # 2-Bit Coarse-to-Fine Sieve Router (Wrx + live KHL state bias Wrs + br)
        self.w_rx = nn.Parameter(torch.randn(n_chunks, d) * std)
        self.w_rs = nn.Parameter(torch.zeros(n_chunks, self.state_dim))
        self.b_r = nn.Parameter(torch.zeros(n_chunks))

        # Unified State-Conditioned Coordinator
        self.alpha1 = nn.Parameter(torch.full((d,), 0.1))
        self.alpha2 = nn.Parameter(torch.full((d,), 0.1))
        self.w_as = nn.Parameter(torch.zeros(d, self.state_dim))

    def _run_hot_stage(self, x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xt = x.view(b * t, self.n_groups, self.dg).transpose(0, 1).contiguous()
        w_gu = torch.cat([wg, wu], dim=1).transpose(1, 2)
        gu = torch.bmm(xt, w_gu)
        g, u = gu.chunk(2, dim=-1)
        h = F.silu(g) * u
        return torch.bmm(h, wd.transpose(1, 2)).transpose(0, 1).contiguous().view(b, t, d)

    def _run_hot(self, x: torch.Tensor) -> torch.Tensor:
        x0 = ortho_hadamard(x)
        u1 = self._run_hot_stage(x0, self.s1_wg, self.s1_wu, self.s1_wd)
        h1 = x + ortho_hadamard(u1)
        u2 = self._run_hot_stage(h1, self.s2_wg, self.s2_wu, self.s2_wd)
        return u1 + ortho_hadamard(u2)

    @torch.no_grad()
    def _quantized_shortlist(self, x_flat: torch.Tensor, s_part: torch.Tensor) -> torch.Tensor:
        """2-Bit (or 1-Bit) Coarse-to-Fine Sieve shortlist of sieve_short slabs out of M."""
        w = self.w_rx.float()
        if self.router_bits == 1:
            q = torch.where(w >= 0, 1.0, -1.0)
            sc = w.abs().mean(dim=-1, keepdim=True)
        else:
            sigma = torch.sqrt((w * w).mean(dim=-1, keepdim=True) + 1e-12)
            thr = 0.9816 * sigma
            q = torch.where(w >= thr, 3.0, torch.where(w >= 0.0, 1.0, torch.where(w <= -thr, -3.0, -1.0)))
            sc = (w * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        z_coarse = F.linear(x_flat.float(), q * sc) + s_part.float()
        return torch.topk(z_coarse, k=self.sieve_short, dim=-1).indices  # [N, sieve_short]

    def _dispatch_cold_slabs_bmm(self, x_flat: torch.Tensor, tk_idx: torch.Tensor) -> torch.Tensor:
        """Zero-loop, zero-drop, zero-atomic batched Tensor-Core bmm cold-slab dispatch."""
        n, d = x_flat.shape
        routes = tk_idx.reshape(-1)                                     # [NK]
        tok_ids = torch.arange(n, device=x_flat.device).unsqueeze(1).expand(n, self.top_k).reshape(-1)
        oh = F.one_hot(routes, num_classes=self.n_chunks).to(torch.int32)
        counts = oh.sum(dim=0)
        cap = int(counts.max().item())
        if cap == 0:
            return x_flat.new_zeros(n, self.top_k, d)
        slot_pos = (oh.cumsum(dim=0) - 1).gather(1, routes.unsqueeze(1)).squeeze(1).to(torch.long)
        x_pad = x_flat.new_zeros(self.n_chunks, cap, d)
        x_pad[routes, slot_pos] = x_flat[tok_ids]
        w_gu = torch.cat([self.c_wg, self.c_wu], dim=1).transpose(1, 2) # [M, D, 2*rc]
        gu = torch.bmm(x_pad, w_gu)                                     # [M, cap, 2*rc]
        gm, um = gu.chunk(2, dim=-1)
        cm_pad = torch.bmm(F.silu(gm) * um, self.c_wd.transpose(1, 2))  # [M, cap, D]
        cm_sel = cm_pad[routes, slot_pos]                               # [NK, D]
        return ortho_hadamard(cm_sel).view(n, self.top_k, d)

    def _dispatch_cold_slabs_ref(self, x_flat: torch.Tensor, tk_idx: torch.Tensor) -> torch.Tensor:
        """Exact loop reference oracle for cold-slab parity tests."""
        n, d = x_flat.shape
        c_hat = x_flat.new_zeros(n, self.top_k, d)
        for m in range(self.n_chunks):
            mask = (tk_idx == m)
            if not mask.any():
                continue
            tok_i, slot_j = mask.nonzero(as_tuple=True)
            xm = x_flat[tok_i]
            gm = F.linear(xm, self.c_wg[m])
            um = F.linear(xm, self.c_wu[m])
            cm = F.linear(F.silu(gm) * um, self.c_wd[m])
            c_hat[tok_i, slot_j] = ortho_hadamard(cm)
        return c_hat

    def forward(self, x: torch.Tensor, state_feat: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        n = b * t
        s_hot = self._run_hot(x)
        x_flat = x.reshape(n, d)
        if state_feat is not None:
            s_flat = state_feat.reshape(n, self.state_dim)
            s_part = F.linear(s_flat, self.w_rs, self.b_r)
        else:
            s_part = self.b_r.view(1, self.n_chunks).expand(n, self.n_chunks)

        # Stage 1: 2-Bit Coarse Shortlist -> Stage 2: Exact scores on shortlist -> Top-k
        short_idx = self._quantized_shortlist(x_flat, s_part)           # [N, M_short]
        z_exact_all = F.linear(x_flat, self.w_rx) + s_part              # [N, M]
        z_short = z_exact_all.gather(1, short_idx)                      # [N, M_short]
        tk_rel = torch.topk(z_short, k=self.top_k, dim=-1)
        tk_idx = short_idx.gather(1, tk_rel.indices)                    # [N, k]
        tk_p = F.softmax(tk_rel.values.float(), dim=-1).to(x.dtype)     # [N, k]

        # Switch-style load-balancing auxiliary loss so cold slabs never starve
        probs_full = F.softmax(z_exact_all.float(), dim=-1)             # [N, M]
        one_hot = F.one_hot(tk_idx, num_classes=self.n_chunks).float().sum(dim=1) / float(self.top_k)
        aux_balance = float(self.n_chunks) * (probs_full.mean(dim=0) * one_hot.mean(dim=0)).sum()

        # Execute active cold slabs via zero-loop batched Tensor-Core bmm
        c_hat = self._dispatch_cold_slabs_bmm(x_flat, tk_idx)

        # Unified State-Conditioned Cross-Coordinator + pairwise slab cross-talk
        w_c = tk_p.unsqueeze(-1) * c_hat                                # [N, k, D]
        u_cold = w_c.sum(dim=1).view(b, t, d)
        q_raw = 0.5 * (u_cold * u_cold - (w_c * w_c).sum(dim=1).view(b, t, d))
        q_hat = q_raw / (1.0 + q_raw.abs().mean(dim=-1, keepdim=True))
        if state_feat is not None:
            a_eff = self.alpha1.view(1, 1, d) + F.linear(state_feat, self.w_as)
        else:
            a_eff = self.alpha1.view(1, 1, d)
        y = ortho_hadamard(s_hot + u_cold + a_eff * F.silu(s_hot) * u_cold + self.alpha2.view(1, 1, d) * q_hat)
        return y, aux_balance



# ============================================================================
# SLOANE v0.5 TRITON CUDA KERNELS (Contractive Householder-Delta + Local-Givens)
# ============================================================================
def _sloane_hdelta_wy_ref(
    kf: torch.Tensor,   # [B, H, T, dh] fp32
    vf: torch.Tensor,   # [B, H, T, dh] fp32
    qf: torch.Tensor,   # [B, H, T, dh] fp32
    alf: torch.Tensor,  # [B, H, T] fp32
    bef: torch.Tensor,  # [B, H, T] fp32
    gaf: torch.Tensor,  # [B, H, T] fp32
    chunk: int = 32,
) -> torch.Tensor:
    b, h, t, dh = kf.shape
    s = torch.zeros(b, h, dh, dh, device=kf.device, dtype=torch.float32)
    ys = []
    for cs in range(0, t, chunk):
        ce = min(t, cs + chunk)
        cl = ce - cs
        kc, vc, qc = kf[:, :, cs:ce, :], vf[:, :, cs:ce, :], qf[:, :, cs:ce, :]
        alc = alf[:, :, cs:ce].clamp(1e-6, 1.0 - 1e-6)
        bec, gac = bef[:, :, cs:ce], gaf[:, :, cs:ce]
        g_cum = torch.cumsum(torch.log(alc), dim=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        strict_mask = torch.tril(torch.ones(cl, cl, device=kf.device, dtype=torch.bool), diagonal=-1)
        incl_mask = torch.tril(torch.ones(cl, cl, device=kf.device, dtype=torch.bool), diagonal=0)
        dec_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9)) * strict_mask
        dec_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9)) * incl_mask
        eg = torch.exp(g_cum)

        kkt = torch.matmul(kc, kc.transpose(-1, -2))
        Lmat = (bec.unsqueeze(-1) * dec_strict) * kkt
        eye = torch.eye(cl, device=kf.device, dtype=torch.float32)
        sk = torch.matmul(kc, s.transpose(-1, -2))
        Rmat = gac.unsqueeze(-1) * vc - (bec * eg).unsqueeze(-1) * sk
        M = torch.linalg.solve_triangular(eye + Lmat, Rmat, upper=False, unitriangular=True)

        sq = torch.matmul(qc, s.transpose(-1, -2))
        qkt = torch.matmul(qc, kc.transpose(-1, -2))
        yc = eg.unsqueeze(-1) * sq + torch.matmul(qkt * dec_incl, M)
        ys.append(yc)

        g_last = g_cum[:, :, -1:]
        e_last = torch.exp(g_last)
        m_scale = torch.exp((g_last - g_cum).clamp(max=0.0))
        s = e_last.unsqueeze(-1) * s + torch.matmul((M * m_scale.unsqueeze(-1)).transpose(-1, -2), kc)
    return torch.cat(ys, dim=2)


def sloane_givens2_ref(
    x: torch.Tensor,
    theta0: torch.Tensor,
    gu: torch.Tensor,
    gv: torch.Tensor,
    gsc: torch.Tensor,
) -> torch.Tensor:
    h = x
    half = x.shape[-1] // 2
    for gl in range(2):
        u, v = (h[..., 0::2], h[..., 1::2]) if gl == 0 else (h[..., :half], h[..., half:])
        th = theta0[gl] + torch.tanh(gu[gl] * u + gv[gl] * v)
        co, si = torch.cos(th), torch.sin(th)
        u_n, v_n = co * u - si * v, si * u + co * v
        h = torch.stack([u_n, v_n], dim=-1).flatten(-2) if gl == 0 else torch.cat([u_n, v_n], dim=-1)
    return gsc * h


if HAS_TRITON:
    @triton.jit
    def _sloane_hdelta_fwd_kernel(
        q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, g_ptr,
        S_ckpt_ptr, y_ptr,
        T, BH, n_chunks,
        D: tl.constexpr, CHUNK_SIZE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if bh >= BH:
            return
        d_offs = tl.arange(0, D)
        mat_offs = d_offs[:, None] * D + d_offs[None, :]
        S = tl.zeros((D, D), dtype=tl.float32)

        stride_vec_t = BH * D
        base_vec = bh * D + d_offs
        dd = D * D

        for c in range(0, n_chunks):
            ckpt_base = (bh * n_chunks + c) * dd + mat_offs
            tl.store(S_ckpt_ptr + ckpt_base, S)
            t_start = c * CHUNK_SIZE
            for j in range(0, CHUNK_SIZE):
                t = t_start + j
                if t < T:
                    v_off = t * stride_vec_t + base_vec
                    s_off = t * BH + bh
                    qt = tl.load(q_ptr + v_off).to(tl.float32)
                    kt = tl.load(k_ptr + v_off).to(tl.float32)
                    vt = tl.load(v_ptr + v_off).to(tl.float32)
                    at = tl.load(a_ptr + s_off).to(tl.float32)
                    bt = tl.load(b_ptr + s_off).to(tl.float32)
                    gt = tl.load(g_ptr + s_off).to(tl.float32)

                    p = tl.sum(S * kt[None, :], axis=1)
                    u = gt * vt - bt * p
                    S = at * S + u[:, None] * kt[None, :]
                    yt = tl.sum(S * qt[None, :], axis=1)
                    tl.store(y_ptr + v_off, yt)

    @triton.jit
    def _sloane_hdelta_bwd_kernel(
        q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, g_ptr,
        S_ckpt_ptr, S_buf_ptr, dy_ptr,
        dq_ptr, dk_ptr, dv_ptr, da_ptr, db_ptr, dg_ptr,
        T, BH, n_chunks,
        D: tl.constexpr, CHUNK_SIZE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if bh >= BH:
            return
        d_offs = tl.arange(0, D)
        mat_offs = d_offs[:, None] * D + d_offs[None, :]
        dS = tl.zeros((D, D), dtype=tl.float32)

        stride_vec_t = BH * D
        base_vec = bh * D + d_offs
        dd = D * D

        for c_rev in range(0, n_chunks):
            c = n_chunks - 1 - c_rev
            ckpt_base = (bh * n_chunks + c) * dd + mat_offs
            S = tl.load(S_ckpt_ptr + ckpt_base)
            t_start = c * CHUNK_SIZE

            for j in range(0, CHUNK_SIZE):
                t = t_start + j
                if t < T:
                    buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                    tl.store(S_buf_ptr + buf_base, S)
                    v_off = t * stride_vec_t + base_vec
                    s_off = t * BH + bh
                    kt = tl.load(k_ptr + v_off).to(tl.float32)
                    vt = tl.load(v_ptr + v_off).to(tl.float32)
                    at = tl.load(a_ptr + s_off).to(tl.float32)
                    bt = tl.load(b_ptr + s_off).to(tl.float32)
                    gt = tl.load(g_ptr + s_off).to(tl.float32)
                    p = tl.sum(S * kt[None, :], axis=1)
                    u = gt * vt - bt * p
                    S = at * S + u[:, None] * kt[None, :]

            for j_rev in range(0, CHUNK_SIZE):
                j = CHUNK_SIZE - 1 - j_rev
                t = t_start + j
                if t < T:
                    buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                    S_in = tl.load(S_buf_ptr + buf_base)
                    v_off = t * stride_vec_t + base_vec
                    s_off = t * BH + bh

                    qt = tl.load(q_ptr + v_off).to(tl.float32)
                    kt = tl.load(k_ptr + v_off).to(tl.float32)
                    vt = tl.load(v_ptr + v_off).to(tl.float32)
                    at = tl.load(a_ptr + s_off).to(tl.float32)
                    bt = tl.load(b_ptr + s_off).to(tl.float32)
                    gt = tl.load(g_ptr + s_off).to(tl.float32)
                    dy_t = tl.load(dy_ptr + v_off).to(tl.float32)

                    p = tl.sum(S_in * kt[None, :], axis=1)
                    u = gt * vt - bt * p
                    S_new = at * S_in + u[:, None] * kt[None, :]

                    dq_t = tl.sum(S_new * dy_t[:, None], axis=0)
                    dS = dS + dy_t[:, None] * qt[None, :]

                    da_t = tl.sum(tl.sum(dS * S_in, axis=1), axis=0)
                    du = tl.sum(dS * kt[None, :], axis=1)
                    dk_t = tl.sum(dS * u[:, None], axis=0)
                    dS_prev = at * dS

                    dg_t = tl.sum(du * vt, axis=0)
                    dv_t = gt * du
                    db_t = -tl.sum(du * p, axis=0)
                    dp = -bt * du

                    dS_prev = dS_prev + dp[:, None] * kt[None, :]
                    dk_t = dk_t + tl.sum(S_in * dp[:, None], axis=0)
                    dS = dS_prev

                    tl.store(dq_ptr + v_off, dq_t)
                    tl.store(dk_ptr + v_off, dk_t)
                    tl.store(dv_ptr + v_off, dv_t)
                    tl.store(da_ptr + s_off, da_t)
                    tl.store(db_ptr + s_off, db_t)
                    tl.store(dg_ptr + s_off, dg_t)

    class _SloaneHDeltaTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, alpha, beta, gamma):
            # q, k, v: [T, BH, D], alpha, beta, gamma: [T, BH]
            t_len, bh, d = q.shape
            chunk_size = 16
            n_chunks = (t_len + chunk_size - 1) // chunk_size

            qf, kf, vf = q.float().contiguous(), k.float().contiguous(), v.float().contiguous()
            af = alpha.float().clamp(1e-6, 1.0 - 1e-6).contiguous()
            bf = beta.float().contiguous()
            gf = gamma.float().contiguous()

            S_ckpt = torch.empty((bh, n_chunks, d, d), device=q.device, dtype=torch.float32)
            y = torch.empty_like(qf)

            num_warps = 2 if d <= 16 else 4
            _sloane_hdelta_fwd_kernel[(bh,)](
                qf, kf, vf, af, bf, gf,
                S_ckpt, y,
                t_len, bh, n_chunks,
                D=d, CHUNK_SIZE=chunk_size,
                num_warps=num_warps,
            )
            ctx.save_for_backward(qf, kf, vf, af, bf, gf, S_ckpt)
            ctx.orig_dtypes = (q.dtype, k.dtype, v.dtype, alpha.dtype, beta.dtype, gamma.dtype)
            ctx.chunk_size = chunk_size
            ctx.n_chunks = n_chunks
            return y.to(q.dtype)

        @staticmethod
        def backward(ctx, dy):
            qf, kf, vf, af, bf, gf, S_ckpt = ctx.saved_tensors
            t_len, bh, d = qf.shape
            chunk_size, n_chunks = ctx.chunk_size, ctx.n_chunks
            dy_f = dy.float().contiguous()

            S_buf = torch.empty((bh, chunk_size, d, d), device=qf.device, dtype=torch.float32)
            dq = torch.empty_like(qf)
            dk = torch.empty_like(kf)
            dv = torch.empty_like(vf)
            da = torch.empty_like(af)
            db = torch.empty_like(bf)
            dg = torch.empty_like(gf)

            num_warps = 2 if d <= 16 else 4
            _sloane_hdelta_bwd_kernel[(bh,)](
                qf, kf, vf, af, bf, gf,
                S_ckpt, S_buf, dy_f,
                dq, dk, dv, da, db, dg,
                t_len, bh, n_chunks,
                D=d, CHUNK_SIZE=chunk_size,
                num_warps=num_warps,
            )
            dt_q, dt_k, dt_v, dt_a, dt_b, dt_g = ctx.orig_dtypes
            return dq.to(dt_q), dk.to(dt_k), dv.to(dt_v), da.to(dt_a), db.to(dt_b), dg.to(dt_g)

    @triton.jit
    def _sloane_givens_layer_fwd_kernel(
        X_ptr, TH0_ptr, GU_ptr, GV_ptr, GSC_ptr, Y_ptr,
        N, HALF,
        BLOCK_H: tl.constexpr, INTERLEAVE: tl.constexpr, APPLY_GSC: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HALF
        base = row * (2 * HALF)
        if INTERLEAVE:
            idx_u = base + 2 * offs
            idx_v = base + 2 * offs + 1
        else:
            idx_u = base + offs
            idx_v = base + HALF + offs

        u = tl.load(X_ptr + idx_u, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(X_ptr + idx_v, mask=mask, other=0.0).to(tl.float32)
        th0 = tl.load(TH0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gu = tl.load(GU_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(GV_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        z = gu * u + gv * v
        th = th0 + (2.0 * tl.sigmoid(2.0 * z) - 1.0)
        co = tl.cos(th)
        si = tl.sin(th)
        un = co * u - si * v
        vn = si * u + co * v

        if APPLY_GSC:
            if INTERLEAVE:
                su = tl.load(GSC_ptr + 2 * offs, mask=mask, other=1.0).to(tl.float32)
                sv = tl.load(GSC_ptr + 2 * offs + 1, mask=mask, other=1.0).to(tl.float32)
            else:
                su = tl.load(GSC_ptr + offs, mask=mask, other=1.0).to(tl.float32)
                sv = tl.load(GSC_ptr + HALF + offs, mask=mask, other=1.0).to(tl.float32)
            un = un * su
            vn = vn * sv

        tl.store(Y_ptr + idx_u, un, mask=mask)
        tl.store(Y_ptr + idx_v, vn, mask=mask)

    @triton.jit
    def _sloane_givens_layer_bwd_kernel(
        X_ptr, TH0_ptr, GU_ptr, GV_ptr, GSC_ptr, DY_ptr,
        DX_ptr, DTH0_row_ptr, DGU_row_ptr, DGV_row_ptr, DGSC_row_ptr,
        N, HALF,
        BLOCK_H: tl.constexpr, INTERLEAVE: tl.constexpr, APPLY_GSC: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HALF
        base = row * (2 * HALF)
        if INTERLEAVE:
            idx_u = base + 2 * offs
            idx_v = base + 2 * offs + 1
        else:
            idx_u = base + offs
            idx_v = base + HALF + offs

        u = tl.load(X_ptr + idx_u, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(X_ptr + idx_v, mask=mask, other=0.0).to(tl.float32)
        th0 = tl.load(TH0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gu = tl.load(GU_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(GV_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_u = tl.load(DY_ptr + idx_u, mask=mask, other=0.0).to(tl.float32)
        dy_v = tl.load(DY_ptr + idx_v, mask=mask, other=0.0).to(tl.float32)

        z = gu * u + gv * v
        th_nl = 2.0 * tl.sigmoid(2.0 * z) - 1.0
        th = th0 + th_nl
        co = tl.cos(th)
        si = tl.sin(th)
        un = co * u - si * v
        vn = si * u + co * v

        if APPLY_GSC:
            if INTERLEAVE:
                su = tl.load(GSC_ptr + 2 * offs, mask=mask, other=1.0).to(tl.float32)
                sv = tl.load(GSC_ptr + 2 * offs + 1, mask=mask, other=1.0).to(tl.float32)
                tl.store(DGSC_row_ptr + base + 2 * offs, dy_u * un, mask=mask)
                tl.store(DGSC_row_ptr + base + 2 * offs + 1, dy_v * vn, mask=mask)
            else:
                su = tl.load(GSC_ptr + offs, mask=mask, other=1.0).to(tl.float32)
                sv = tl.load(GSC_ptr + HALF + offs, mask=mask, other=1.0).to(tl.float32)
                tl.store(DGSC_row_ptr + base + offs, dy_u * un, mask=mask)
                tl.store(DGSC_row_ptr + base + HALF + offs, dy_v * vn, mask=mask)
            dun = dy_u * su
            dvn = dy_v * sv
        else:
            dun = dy_u
            dvn = dy_v

        # R(th) [u; v] -> [un; vn]
        # dth = dun * (-si*u - co*v) + dvn * (co*u - si*v) = -dun*vn + dvn*un
        dth = -dun * vn + dvn * un
        dz = dth * (1.0 - th_nl * th_nl)
        du = co * dun + si * dvn + dz * gu
        dv = -si * dun + co * dvn + dz * gv

        tl.store(DX_ptr + idx_u, du, mask=mask)
        tl.store(DX_ptr + idx_v, dv, mask=mask)
        r_base = row * HALF + offs
        tl.store(DTH0_row_ptr + r_base, dth, mask=mask)
        tl.store(DGU_row_ptr + r_base, dz * u, mask=mask)
        tl.store(DGV_row_ptr + r_base, dz * v, mask=mask)

    class _SloaneGivens2TritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, theta0, gu, gv, gsc):
            orig_shape = x.shape
            d = orig_shape[-1]
            half = d // 2
            n = x.numel() // d
            x2 = x.reshape(n, d).float().contiguous()
            th_f = theta0.float().contiguous()
            gu_f = gu.float().contiguous()
            gv_f = gv.float().contiguous()
            gsc_f = gsc.float().contiguous()

            h1 = torch.empty_like(x2)
            y = torch.empty_like(x2)
            block_h = triton.next_power_of_2(half)
            num_warps = 2 if block_h <= 128 else 4

            _sloane_givens_layer_fwd_kernel[(n,)](
                x2, th_f[0], gu_f[0], gv_f[0], gsc_f, h1,
                n, half, BLOCK_H=block_h, INTERLEAVE=True, APPLY_GSC=False,
                num_warps=num_warps,
            )
            _sloane_givens_layer_fwd_kernel[(n,)](
                h1, th_f[1], gu_f[1], gv_f[1], gsc_f, y,
                n, half, BLOCK_H=block_h, INTERLEAVE=False, APPLY_GSC=True,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x2, h1, th_f, gu_f, gv_f, gsc_f)
            ctx.orig_shape = orig_shape
            ctx.orig_dtypes = (x.dtype, theta0.dtype, gu.dtype, gv.dtype, gsc.dtype)
            ctx.block_h = block_h
            ctx.num_warps = num_warps
            return y.reshape(orig_shape).to(x.dtype)

        @staticmethod
        def backward(ctx, dy):
            x2, h1, th_f, gu_f, gv_f, gsc_f = ctx.saved_tensors
            n, d = x2.shape
            half = d // 2
            dy2 = dy.reshape(n, d).float().contiguous()
            dh1 = torch.empty_like(x2)
            dx2 = torch.empty_like(x2)

            dth_rows = torch.empty((2, n, half), device=x2.device, dtype=torch.float32)
            dgu_rows = torch.empty((2, n, half), device=x2.device, dtype=torch.float32)
            dgv_rows = torch.empty((2, n, half), device=x2.device, dtype=torch.float32)
            dgsc_rows = torch.empty_like(x2)

            _sloane_givens_layer_bwd_kernel[(n,)](
                h1, th_f[1], gu_f[1], gv_f[1], gsc_f, dy2,
                dh1, dth_rows[1], dgu_rows[1], dgv_rows[1], dgsc_rows,
                n, half, BLOCK_H=ctx.block_h, INTERLEAVE=False, APPLY_GSC=True,
                num_warps=ctx.num_warps,
            )
            _sloane_givens_layer_bwd_kernel[(n,)](
                x2, th_f[0], gu_f[0], gv_f[0], gsc_f, dh1,
                dx2, dth_rows[0], dgu_rows[0], dgv_rows[0], dgsc_rows,
                n, half, BLOCK_H=ctx.block_h, INTERLEAVE=True, APPLY_GSC=False,
                num_warps=ctx.num_warps,
            )
            dt_x, dt_th, dt_gu, dt_gv, dt_gsc = ctx.orig_dtypes
            return (
                dx2.reshape(ctx.orig_shape).to(dt_x),
                dth_rows.sum(dim=1).to(dt_th),
                dgu_rows.sum(dim=1).to(dt_gu),
                dgv_rows.sum(dim=1).to(dt_gv),
                dgsc_rows.sum(dim=0).to(dt_gsc),
            )


def sloane_hdelta_scan(
    k: torch.Tensor,      # [B, H, T, dh]
    v: torch.Tensor,      # [B, H, T, dh]
    q: torch.Tensor,      # [B, H, T, dh]
    alpha: torch.Tensor,  # [B, H, T]
    beta: torch.Tensor,   # [B, H, T]
    gamma: torch.Tensor,  # [B, H, T]
    chunk: int = 32,
) -> torch.Tensor:
    b, h, t, dh = k.shape
    if HAS_TRITON and USE_TRITON_KHL and k.is_cuda and dh == 16 and t > 0:
        qt = q.permute(2, 0, 1, 3).reshape(t, b * h, dh)
        kt = k.permute(2, 0, 1, 3).reshape(t, b * h, dh)
        vt = v.permute(2, 0, 1, 3).reshape(t, b * h, dh)
        at = alpha.permute(2, 0, 1).reshape(t, b * h)
        bt = beta.permute(2, 0, 1).reshape(t, b * h)
        gt = gamma.permute(2, 0, 1).reshape(t, b * h)
        yt = _SloaneHDeltaTritonFn.apply(qt, kt, vt, at, bt, gt)
        return yt.reshape(t, b, h, dh).permute(1, 2, 0, 3).contiguous()
    return _sloane_hdelta_wy_ref(
        k.float(), v.float(), q.float(), alpha.float(), beta.float(), gamma.float(), chunk=chunk
    ).to(k.dtype)


def sloane_givens2(
    x: torch.Tensor,
    theta0: torch.Tensor,
    gu: torch.Tensor,
    gv: torch.Tensor,
    gsc: torch.Tensor,
) -> torch.Tensor:
    if HAS_TRITON and USE_TRITON_KHL and x.is_cuda and (x.shape[-1] % 2 == 0) and (x.shape[-1] // 2) <= 1024:
        return _SloaneGivens2TritonFn.apply(x, theta0, gu, gv, gsc)
    return sloane_givens2_ref(x, theta0, gu, gv, gsc)


class SloaneOrganA(nn.Module):
    """Exact chunkwise parallel WY Organ A / OA-2 from Sloane's db0cc07."""
    def __init__(self, d: int, n_heads: int, use_oa2: bool = True, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.use_oa2, self.chunk = d, n_heads, d // n_heads, use_oa2, chunk
        self.wc = nn.Parameter(torch.tensor([0.8, 0.15, 0.05]).view(3, 1).expand(3, d).clone())
        if use_oa2:
            self.pk, self.pq = WaveProj(d), WaveProj(d)
        else:
            self.wk = nn.Linear(d, d, bias=False)
            self.wq = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 3 * n_heads, bias=True)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.gate.bias.zero_()
            for h in range(self.n_heads):
                self.gate.bias[h] = 2.8 if h < self.n_heads // 3 else (1.5 if h < (2 * self.n_heads) // 3 else 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xc = self.wc[0] * x
        if t > 1:
            xc[:, 1:, :] = xc[:, 1:, :] + self.wc[1] * x[:, :-1, :]
        if t > 2:
            xc[:, 2:, :] = xc[:, 2:, :] + self.wc[2] * x[:, :-2, :]
        k_raw = self.pk(xc) if self.use_oa2 else self.wk(xc)
        q = self.pq(xc) if self.use_oa2 else self.wq(xc)
        v = self.wv(xc)

        g = self.gate(xc)
        alpha = torch.sigmoid(g[..., : self.n_heads]).transpose(1, 2).contiguous()
        beta = (2.0 * torch.sigmoid(g[..., self.n_heads : 2 * self.n_heads])).transpose(1, 2).contiguous()
        gamma = torch.sigmoid(g[..., 2 * self.n_heads :]).transpose(1, 2).contiguous()

        k = F.normalize(k_raw.view(b, t, self.n_heads, self.dh), dim=-1, eps=1e-6).transpose(1, 2).contiguous()
        v = v.view(b, t, self.n_heads, self.dh).transpose(1, 2).contiguous()
        q = q.view(b, t, self.n_heads, self.dh).transpose(1, 2).contiguous()

        dtype = x.dtype
        kf, vf, qf = k.float(), v.float(), q.float()
        alf, bef, gaf = alpha.float(), beta.float(), gamma.float()
        s = torch.zeros(b, self.n_heads, self.dh, self.dh, device=x.device, dtype=torch.float32)
        ys = []
        for cs in range(0, t, self.chunk):
            ce = min(t, cs + self.chunk)
            cl = ce - cs
            kc, vc, qc = kf[:, :, cs:ce, :], vf[:, :, cs:ce, :], qf[:, :, cs:ce, :]
            alc = alf[:, :, cs:ce].clamp(1e-6, 1.0 - 1e-6)
            bec, gac = bef[:, :, cs:ce], gaf[:, :, cs:ce]
            g_cum = torch.cumsum(torch.log(alc), dim=-1)
            g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
            strict_mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=-1)
            incl_mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=0)
            dec_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9)) * strict_mask
            dec_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9)) * incl_mask
            eg = torch.exp(g_cum)

            kkt = torch.matmul(kc, kc.transpose(-1, -2))
            Lmat = (bec.unsqueeze(-1) * dec_strict) * kkt
            eye = torch.eye(cl, device=x.device, dtype=torch.float32)
            sk = torch.matmul(kc, s.transpose(-1, -2))
            Rmat = gac.unsqueeze(-1) * vc - (bec * eg).unsqueeze(-1) * sk
            M = torch.linalg.solve_triangular(eye + Lmat, Rmat, upper=False, unitriangular=True)

            sq = torch.matmul(qc, s.transpose(-1, -2))
            qkt = torch.matmul(qc, kc.transpose(-1, -2))
            yc = eg.unsqueeze(-1) * sq + torch.matmul(qkt * dec_incl, M)
            ys.append(yc)

            g_last = g_cum[:, :, -1:]
            e_last = torch.exp(g_last)
            m_scale = torch.exp((g_last - g_cum).clamp(max=0.0))
            s = e_last.unsqueeze(-1) * s + torch.matmul((M * m_scale.unsqueeze(-1)).transpose(-1, -2), kc)

        y = torch.cat(ys, dim=2).transpose(1, 2).contiguous().reshape(b, t, d).to(dtype)
        return self.wo(y)


class SloaneOrganB(nn.Module):
    """Exact chunkwise parallel Organ B from Sloane's db0cc07."""
    def __init__(self, d: int, m_slots: int = 256, d_fab: int = 48, k_active: int = 8, chunk: int = 32):
        super().__init__()
        self.m_slots, self.d_fab, self.k_active, self.chunk = m_slots, d_fab, k_active, chunk
        self.gn = RMSNorm(d)
        self.wfk = nn.Linear(d, d_fab, bias=False)
        self.wfv = nn.Linear(d, d_fab, bias=False)
        self.wfq = nn.Linear(d, d_fab, bias=False)
        self.wg = nn.Linear(d, 1, bias=True)
        self.wfo = nn.Linear(d_fab, d, bias=False)
        self.register_buffer("k_bank", F.normalize(torch.randn(m_slots, d_fab), dim=-1))
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.wg.bias.fill_(-0.5)

    def forward(self, x: torch.Tensor):
        b, t, _ = x.shape
        dtype = x.dtype
        xn = self.gn(x)
        fq = F.normalize(self.wfq(xn).float(), dim=-1, eps=1e-6)
        fk = F.normalize(self.wfk(xn).float(), dim=-1, eps=1e-6)
        fv = self.wfv(xn).float()
        fg = torch.sigmoid(self.wg(xn).float()).squeeze(-1)
        kb = self.k_bank.float()
        beta = 12.0

        rq_val, r_idx = torch.topk(torch.matmul(fq, kb.t()) * beta, self.k_active, dim=-1)
        wk_val, w_idx = torch.topk(torch.matmul(fk, kb.t()) * beta, self.k_active, dim=-1)
        rw_all = F.softmax(rq_val, dim=-1)
        ww_all = F.softmax(wk_val, dim=-1) * fg.unsqueeze(-1)

        mem = torch.zeros(b, self.m_slots, self.d_fab, device=x.device, dtype=torch.float32)
        outs = []
        for cs in range(0, t, self.chunk):
            ce = min(t, cs + self.chunk)
            cl = ce - cs
            a = torch.zeros(b, cl, self.m_slots, device=x.device, dtype=torch.float32)
            a.scatter_add_(2, w_idx[:, cs:ce, :], ww_all[:, cs:ce, :])
            a = a.clamp(0.0, 1.0 - 1e-6)
            rw = torch.zeros(b, cl, self.m_slots, device=x.device, dtype=torch.float32)
            rw.scatter_add_(2, r_idx[:, cs:ce, :], rw_all[:, cs:ce, :])

            g = torch.cumsum(torch.log(1.0 - a), dim=1)
            g_prev = torch.cat([torch.zeros_like(g[:, :1, :]), g[:, :-1, :]], dim=1)
            eg_prev = torch.exp(g_prev)
            mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=-1)
            g_diff = g_prev.unsqueeze(2) - g.unsqueeze(1)
            dec = torch.exp(g_diff.masked_fill(~mask[None, :, :, None], -1e9)) * mask[None, :, :, None]

            w_eff = ((rw.unsqueeze(2) * dec) * a.unsqueeze(1)).sum(dim=-1)
            y_init = torch.matmul(rw * eg_prev, mem)
            y_intra = torch.matmul(w_eff, fv[:, cs:ce, :])
            outs.append(y_init + y_intra)

            g_last = g[:, -1:, :]
            dec_end = torch.exp((g_last - g).clamp(max=0.0)) * a
            mem = torch.exp(g_last.squeeze(1)).unsqueeze(-1) * mem + torch.matmul(dec_end.transpose(1, 2), fv[:, cs:ce, :])

        return x + self.wfo(torch.cat(outs, dim=1).to(dtype)), fg.mean()


class SloaneGivensFFN(nn.Module):
    def __init__(self, d: int, e_atoms: int, k_res: int = 64, giv_layers: int = 2):
        super().__init__()
        self.d, self.e_atoms, self.k_res, self.giv_layers = d, e_atoms, k_res, giv_layers
        pairs = d // 2
        self.theta0 = nn.Parameter(0.3 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gu = nn.Parameter(0.2 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gv = nn.Parameter(0.2 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gsc = nn.Parameter(torch.full((d,), 0.05))
        self.U = nn.Parameter(torch.randn(e_atoms, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(e_atoms))
        self.V = nn.Parameter(torch.randn(e_atoms, d) * (0.02 / math.sqrt(max(1, k_res))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        half = self.d // 2
        for gl in range(self.giv_layers):
            u, v = (h[..., 0::2], h[..., 1::2]) if gl == 0 else (h[..., :half], h[..., half:])
            th = self.theta0[gl] + torch.tanh(self.gu[gl] * u + self.gv[gl] * v)
            co, si = torch.cos(th), torch.sin(th)
            u_n, v_n = co * u - si * v, si * u + co * v
            h = torch.stack([u_n, v_n], dim=-1).flatten(-2) if gl == 0 else torch.cat([u_n, v_n], dim=-1)
        y = self.gsc * h
        with torch.no_grad():
            scores = torch.matmul(x, self.U.t()).abs()
            _, idx = torch.topk(scores, self.k_res, dim=-1)
        mask = torch.zeros_like(scores).scatter_(-1, idx, 1.0)
        act = torch.tanh(F.linear(x, self.U, self.b)) * mask
        return y + F.linear(act, self.V.t())




class WaveLowRankProj(nn.Module):
    """Sloane OA-3 projection: Orthogonal WaveProj backbone + compact learned low-rank residual."""
    def __init__(self, d: int, rank: int = 48):
        super().__init__()
        self.wave = WaveProj(d)
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wave(x) + self.up(self.down(x))


class SloaneOrganA_v05(nn.Module):
    """Sloane v0.5 OA-3 Organ A: WaveLowRank K/Q + Triton-accelerated 16x16 Householder-Delta."""
    def __init__(self, d: int, n_heads: int, rank: int = 48, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.chunk = d, n_heads, d // n_heads, chunk
        self.wc = nn.Parameter(torch.tensor([0.8, 0.15, 0.05]).view(3, 1).expand(3, d).clone())
        self.pk = WaveLowRankProj(d, rank=rank)
        self.pq = WaveLowRankProj(d, rank=rank)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 3 * n_heads, bias=True)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.gate.bias.zero_()
            for h in range(self.n_heads):
                self.gate.bias[h] = 2.8 if h < self.n_heads // 3 else (1.5 if h < (2 * self.n_heads) // 3 else 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xc = self.wc[0] * x
        if t > 1:
            xc[:, 1:, :] = xc[:, 1:, :] + self.wc[1] * x[:, :-1, :]
        if t > 2:
            xc[:, 2:, :] = xc[:, 2:, :] + self.wc[2] * x[:, :-2, :]
        k_raw = self.pk(xc)
        q = self.pq(xc)
        v = self.wv(xc)

        g = self.gate(xc)
        alpha = torch.sigmoid(g[..., : self.n_heads]).transpose(1, 2).contiguous()
        beta = (2.0 * torch.sigmoid(g[..., self.n_heads : 2 * self.n_heads])).transpose(1, 2).contiguous()
        gamma = torch.sigmoid(g[..., 2 * self.n_heads :]).transpose(1, 2).contiguous()

        k = F.normalize(k_raw.view(b, t, self.n_heads, self.dh), dim=-1, eps=1e-6).transpose(1, 2).contiguous()
        v = v.view(b, t, self.n_heads, self.dh).transpose(1, 2).contiguous()
        q = q.view(b, t, self.n_heads, self.dh).transpose(1, 2).contiguous()

        y_h = sloane_hdelta_scan(k, v, q, alpha, beta, gamma, chunk=self.chunk)
        y = y_h.transpose(1, 2).contiguous().reshape(b, t, d)
        return self.wo(y)


class SloaneGivensFFN_v2(nn.Module):
    """Givens-CRF v2: Triton-fused 2-layer Local-Givens + SiLU-gated sparse resonant atoms (50% active)."""
    def __init__(self, d: int, d_ff: int, active_frac: float = 0.5, giv_layers: int = 2):
        super().__init__()
        self.d, self.d_ff = d, d_ff
        self.k_res = max(64, min(d_ff, int(round(d_ff * active_frac))))
        pairs = d // 2
        self.theta0 = nn.Parameter(0.3 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gu = nn.Parameter(0.2 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gv = nn.Parameter(0.2 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gsc = nn.Parameter(torch.full((d,), 0.05))
        self.wg = nn.Linear(d, d_ff, bias=False)
        self.wu = nn.Linear(d, d_ff, bias=False)
        self.wv = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = sloane_givens2(x, self.theta0, self.gu, self.gv, self.gsc)
        g = self.wg(x)
        if self.k_res < self.d_ff:
            with torch.no_grad():
                _, idx = torch.topk(g.abs(), self.k_res, dim=-1)
            mask = torch.zeros_like(g).scatter_(-1, idx, 1.0)
            act = F.silu(g) * mask * self.wu(x)
        else:
            act = F.silu(g) * self.wu(x)
        return y + self.wv(act)


# ============================================================================
# DEBBY SPECTRAL LIFT & MIXERS (ANCHOR + 4 INDIVIDUAL + 6 COMBINED)
# ============================================================================
class SpectralLift(nn.Module):
    def __init__(self, n_heads: int, dh: int, m_feat: int):
        super().__init__()
        self.n_heads, self.dh, self.m_feat = n_heads, dh, m_feat
        self.f_half = m_feat // 2
        self.inv_sf = 1.0 / math.sqrt(self.f_half)
        self.omega = nn.Parameter(torch.empty(n_heads, self.f_half, dh))
        self.phase = nn.Parameter(torch.empty(n_heads, self.f_half))
        self.bw_raw = nn.Parameter(torch.full((n_heads,), 0.5))
        self.reset_spectral_params()

    def reset_spectral_params(self):
        with torch.no_grad():
            fh = self.f_half
            u = torch.empty(self.n_heads, fh // 2, self.dh).uniform_(0.05, 0.95)
            cauchy = 0.6 * torch.tan(math.pi * (u - 0.5))
            rbf = 1.2 * torch.randn(self.n_heads, fh - fh // 2, self.dh)
            self.omega.copy_(torch.cat([cauchy, rbf], dim=1))
            self.phase.uniform_(0.0, 2.0 * math.pi)
            self.bw_raw.fill_(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bw = (F.softplus(self.bw_raw) + 0.5).view(1, self.n_heads, 1, 1)
        xh = x.transpose(1, 2)
        proj = torch.einsum("bhtd,hfd->bhtf", xh, self.omega)
        th = bw * proj + self.phase.view(1, self.n_heads, 1, self.f_half)
        return torch.cat([torch.cos(th), torch.sin(th)], dim=-1) * self.inv_sf


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    _, _, t, dh = q.shape
    half = dh // 2
    freqs = 10000.0 ** (-torch.arange(0, half, device=q.device, dtype=torch.float32) * 2.0 / dh)
    ang = torch.outer(torch.arange(t, device=q.device, dtype=torch.float32), freqs)
    co = torch.cos(ang).to(q.dtype)[None, None, :, :]
    si = torch.sin(ang).to(q.dtype)[None, None, :, :]
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack([q0 * co - q1 * si, q0 * si + q1 * co], dim=-1).flatten(-2)
    k_rot = torch.stack([k0 * co - k1 * si, k0 * si + k1 * co], dim=-1).flatten(-2)
    return q_rot, k_rot


class RoPEAttnMixer(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(b, t, d))


class LaplaceOnlyMixer(nn.Module):
    """Individual Path 1: Complex 1D damped-oscillator Laplace bank ONLY."""
    def __init__(self, d: int):
        super().__init__()
        self.w_in = nn.Linear(d, d, bias=False)
        self.lap = Laplace1DBank(d)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(self.lap(self.w_in(x)))


class GatedDeltaNetMixer(nn.Module):
    """Individual Path 2: Pure Gated DeltaNet + bilinear context binding (chunkwise WY)."""
    def __init__(self, d: int, n_heads: int, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.chunk = d, n_heads, d // n_heads, chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_beta = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.g_beta.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)
            self.rho_raw.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, self.n_heads, self.dh).transpose(1, 2)
        k = bind_norm_vec(self.wk(x), m, self.n_heads, self.dh).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.g_beta(x))).transpose(1, 2)
        gam = torch.sigmoid(self.g_gam(x)).transpose(1, 2)
        o = chunkwise_delta_wy(q, k, k, v, gam, beta, chunk=self.chunk)
        return self.wo(o.transpose(1, 2).contiguous().view(b, t, d))


class SpecLaplaceOnlyMixer(nn.Module):
    """Individual Path 4: Pure Bochner Cauchy-Laplace/RBF Spectral M=64 (chunkwise WY)."""
    def __init__(self, d: int, n_heads: int, m_feat: int = 64, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.m_feat, self.chunk = d, n_heads, d // n_heads, m_feat, chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_beta = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.spec = SpectralLift(n_heads, self.dh, m_feat)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.g_beta.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)
            self.rho_raw.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, self.n_heads, self.dh)
        k = bind_norm_vec(self.wk(x), m, self.n_heads, self.dh)
        v = self.wv(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        phi_q = self.spec(q)
        phi_k = self.spec(k)
        beta = (2.0 * torch.sigmoid(self.g_beta(x))).transpose(1, 2)
        gam = torch.sigmoid(self.g_gam(x)).transpose(1, 2)
        o = chunkwise_delta_wy(phi_q, phi_k, phi_k, v, gam, beta, chunk=self.chunk)
        return self.wo(o.transpose(1, 2).contiguous().view(b, t, d))


class HouseholderDeltaMixer(nn.Module):
    """Phase 1/4 Individual Path: Householder-Delta (S_0 = s0*I, beta in (0,2), W_bind, chunkwise WY)."""
    def __init__(self, d: int, n_heads: int, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.chunk = d, n_heads, d // n_heads, chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_beta = nn.Linear(d, n_heads, bias=True)
        self.g_lam = nn.Linear(d, n_heads, bias=True)
        self.s0 = nn.Parameter(torch.full((n_heads,), 0.2))
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.g_beta.bias.fill_(0.0)
            self.g_lam.bias.fill_(3.0)
            self.rho_raw.fill_(0.0)
            self.s0.fill_(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, self.n_heads, self.dh).transpose(1, 2)
        k = bind_norm_vec(self.wk(x), m, self.n_heads, self.dh).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.g_beta(x))).transpose(1, 2)
        lam = torch.sigmoid(self.g_lam(x)).transpose(1, 2)
        o = chunkwise_delta_wy(q, k, k, v, lam, beta, chunk=self.chunk, s0=self.s0)
        return self.wo(o.transpose(1, 2).contiguous().view(b, t, d))


class KalmanRLSMixer(nn.Module):
    """Covers Phase 1 Kalman-Only, Phase 1 Kalman+Laplace, and Phase 2 KHL-v1 (pre-H*P*H^T)."""
    def __init__(self, d: int, n_heads: int, use_laplace: bool = False, v1_reflective: bool = False):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.use_laplace = use_laplace
        self.v1_reflective = v1_reflective
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_lam = nn.Linear(d, n_heads, bias=True)
        self.g_w = nn.Linear(d, n_heads, bias=True)
        self.g_beta = nn.Linear(d, n_heads, bias=True) if v1_reflective else None
        self.s0 = nn.Parameter(torch.full((n_heads,), 0.2))
        self.lap = Laplace1DBank(d) if use_laplace else None
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            if self.g_beta is not None:
                self.g_beta.bias.fill_(0.0)
            self.s0.fill_(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh)
        v = self.wv(x).view(b, t, h, dh)

        lam = torch.sigmoid(self.g_lam(x))
        raw_w = self.g_w(x)
        if self.v1_reflective:
            wg = torch.exp(6.0 * torch.tanh(raw_w / 6.0))
            beta = 2.0 * torch.sigmoid(self.g_beta(x))
        else:
            wg = torch.sigmoid(raw_w)
            beta = torch.ones_like(wg)
        gam = torch.ones_like(wg)

        q_t = q.transpose(0, 1).reshape(t, b * h, dh)
        k_t = k.transpose(0, 1).reshape(t, b * h, dh)
        v_t = v.transpose(0, 1).reshape(t, b * h, dh)
        lam_t = lam.transpose(0, 1).reshape(t, b * h, 1)
        wg_t = wg.transpose(0, 1).reshape(t, b * h, 1)
        gam_t = gam.transpose(0, 1).reshape(t, b * h, 1)
        beta_t = beta.transpose(0, 1).reshape(t, b * h, 1)
        s0_bh = self.s0.unsqueeze(0).expand(b, h).reshape(b * h)

        o_kal = kalman_rls_scan(q_t, k_t, v_t, lam_t, wg_t, gam_t, beta_t, s0_bh)
        o_tot = o_kal.reshape(t, b, d).transpose(0, 1).contiguous()
        if self.lap is not None:
            o_tot = o_tot + self.lap(x)
        return self.wo(o_tot)


class CombSetDeltaMixer(nn.Module):
    """Phase 5 Cand 1 (Sets & Combinatorics): r=6 of M=64 Sparse-Set Delta (exact chunkwise WY)."""
    def __init__(self, d: int, n_heads: int, m_slots: int = 64, r_active: int = 6, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.m_slots, self.r_active, self.chunk = m_slots, r_active, chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_beta = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.proto_A = nn.Parameter(torch.empty(n_heads, m_slots, self.dh))
        self.alpha_raw = nn.Parameter(torch.full((n_heads,), 1.0))
        self.reset_gate_biases()
        self.reset_spectral_params()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.g_beta.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)
            self.rho_raw.fill_(0.0)

    def reset_spectral_params(self):
        with torch.no_grad():
            self.proto_A.normal_(0.0, 1.0)
            self.proto_A.copy_(F.normalize(self.proto_A, dim=-1, eps=1e-8))
            self.alpha_raw.fill_(1.0)

    def sparse_set_lift(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H, dh] -> phi: [B, H, T, M] with exact r-sparse squared-margin activation
        alpha = (F.softplus(self.alpha_raw.float()) + 1.0).view(1, self.n_heads, 1, 1)
        xh = x.float().transpose(1, 2)  # [B, H, T, dh]
        z = alpha * torch.einsum("bhtd,hmd->bhtm", xh, self.proto_A.float())
        vals, idx = torch.topk(z, self.r_active + 1, dim=-1)
        tau = vals[..., self.r_active : self.r_active + 1]
        df = (vals[..., : self.r_active] - tau).clamp(min=0.0)
        g = df * df
        invn = torch.rsqrt((g * g).sum(dim=-1, keepdim=True) + 1e-6)
        phi_vals = g * invn
        phi = torch.zeros_like(z)
        phi.scatter_(-1, idx[..., : self.r_active], phi_vals)
        return phi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, self.n_heads, self.dh)
        k = bind_norm_vec(self.wk(x), m, self.n_heads, self.dh)
        v = self.wv(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        phi_q = self.sparse_set_lift(q)
        phi_k = self.sparse_set_lift(k)
        beta = (2.0 * torch.sigmoid(self.g_beta(x))).transpose(1, 2)
        gam = torch.sigmoid(self.g_gam(x)).transpose(1, 2)
        o = chunkwise_delta_wy(phi_q, phi_k, phi_k, v, gam, beta, chunk=self.chunk)
        return self.wo(o.transpose(1, 2).contiguous().view(b, t, d))


class ThermoMetricSlotMixer(nn.Module):
    """Phase 5 Cand 3 (Statistical Physics): Fixed-M=32 Helmholtz Free-Energy Metric-Slot Memory."""
    def __init__(self, d: int, n_heads: int, m_slots: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.m_slots = d, n_heads, d // n_heads, m_slots
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_w = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.bw_raw = nn.Parameter(torch.full((n_heads,), 2.0))
        self.bq_raw = nn.Parameter(torch.full((n_heads,), 2.0))
        self.bu_raw = nn.Parameter(torch.full((n_heads,), 3.0))
        self.mu_raw = nn.Parameter(torch.full((n_heads,), 3.0))
        self.tau_hit = nn.Parameter(torch.full((n_heads,), 0.5))
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_w.bias.fill_(-0.5)
            self.g_gam.bias.fill_(3.5)
            self.bw_raw.fill_(2.0)
            self.bq_raw.fill_(2.0)
            self.bu_raw.fill_(3.0)
            self.mu_raw.fill_(3.0)
            self.tau_hit.fill_(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh, m_sl = self.n_heads, self.dh, self.m_slots
        bh = b * h
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh).float().transpose(0, 1).reshape(t, bh, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh).float().transpose(0, 1).reshape(t, bh, dh)
        v = self.wv(x).view(b, t, h, dh).float().transpose(0, 1).reshape(t, bh, dh)
        wg = torch.sigmoid(self.g_w(x)).float().transpose(0, 1).reshape(t, bh, 1)
        gam = torch.sigmoid(self.g_gam(x)).float().transpose(0, 1).reshape(t, bh, 1)

        bw = (F.softplus(self.bw_raw.float()) + 0.5).unsqueeze(0).expand(b, h).reshape(bh, 1)
        bq = (F.softplus(self.bq_raw.float()) + 0.5).unsqueeze(0).expand(b, h).reshape(bh, 1)
        bu = (F.softplus(self.bu_raw.float()) + 1.0).unsqueeze(0).expand(b, h).reshape(bh, 1)
        mu = (F.softplus(self.mu_raw.float()) + 1.0).unsqueeze(0).expand(b, h).reshape(bh, 1)
        th = self.tau_hit.float().unsqueeze(0).expand(b, h).reshape(bh, 1)
        slot_bias = (0.05 * torch.arange(m_sl, device=x.device, dtype=torch.float32) / m_sl).unsqueeze(0)

        K_st = torch.zeros(bh, m_sl, dh, device=x.device, dtype=torch.float32)
        V_st = torch.zeros(bh, m_sl, dh, device=x.device, dtype=torch.float32)
        u_st = torch.zeros(bh, m_sl, device=x.device, dtype=torch.float32)
        outs: List[torch.Tensor] = []

        for step in range(t):
            kt = k[step].unsqueeze(1)  # [BH, 1, dh]
            qt = q[step].unsqueeze(1)
            vt = v[step].unsqueeze(1)
            wt = wg[step]              # [BH, 1]
            gt = gam[step]

            dist = ((kt - K_st) ** 2).sum(dim=-1)
            occ = u_st / (u_st + 0.25)
            e_sc = -bw * dist - mu * (1.0 - occ)
            za_sc = -bu * (u_st + slot_bias)
            f_hit = torch.logsumexp(e_sc, dim=-1, keepdim=True)
            phit = torch.sigmoid(f_hit + th)
            ah = F.softmax(e_sc, dim=-1)
            aa = F.softmax(za_sc, dim=-1)

            am = phit * ah + (1.0 - phit) * aa
            gm = wt * am
            gm_u = gm.unsqueeze(-1)
            K_st = (1.0 - gm_u) * K_st + gm_u * kt
            V_st = (1.0 - gm_u) * V_st + gm_u * vt
            u_st = gt * u_st + gm

            dist_r = ((qt - K_st) ** 2).sum(dim=-1)
            occ_c = u_st / (u_st + 0.25)
            rs_sc = -bq * dist_r - mu * (1.0 - occ_c)
            rv = F.softmax(rs_sc, dim=-1)
            outs.append(torch.bmm(rv.unsqueeze(1), V_st).squeeze(1))

        o = torch.stack(outs, dim=0).reshape(t, b, d).transpose(0, 1).contiguous().to(x.dtype)
        return self.wo(o)


class KHLv3Mixer(nn.Module):
    """KHL-v3 (H*P*H^T Kalman+Householder + optional 1D Laplace + optional staggered b_g3 / within-head wrap)."""
    def __init__(self, d: int, n_heads: int, use_laplace: bool = True, stagger_decay: bool = False,
                 within_head_wrap: bool = False, return_state: bool = False):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.use_laplace, self.stagger_decay = use_laplace, stagger_decay
        self.within_head_wrap = within_head_wrap
        self.return_state = return_state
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
        self.lap = Laplace1DBank(d) if use_laplace else None
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            self.g_tau.bias.fill_(0.0)
            self.s0.fill_(0.2)
            if self.stagger_decay:
                vals = torch.linspace(1.5, 6.0, self.n_heads) if self.n_heads > 1 else torch.tensor([3.0])
                self.g_gam.bias.copy_(vals)
            else:
                self.g_gam.bias.fill_(3.0)

    def forward(self, x: torch.Tensor):
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh, within_head_wrap=self.within_head_wrap)
        k = bind_norm_vec(self.wk(x), m, h, dh, within_head_wrap=self.within_head_wrap)
        v = self.wv(x).view(b, t, h, dh)

        lam = torch.sigmoid(self.g_lam(x))
        wg = torch.sigmoid(self.g_w(x))
        gam = torch.sigmoid(self.g_gam(x))
        tau = 2.0 * torch.sigmoid(self.g_tau(x))

        q_t = q.transpose(0, 1).reshape(t, b * h, dh)
        k_t = k.transpose(0, 1).reshape(t, b * h, dh)
        v_t = v.transpose(0, 1).reshape(t, b * h, dh)
        lam_t = lam.transpose(0, 1).reshape(t, b * h, 1)
        wg_t = wg.transpose(0, 1).reshape(t, b * h, 1)
        gam_t = gam.transpose(0, 1).reshape(t, b * h, 1)
        tau_t = tau.transpose(0, 1).reshape(t, b * h, 1)
        s0_bh = self.s0.unsqueeze(0).expand(b, h).reshape(b * h)

        if self.return_state:
            o_khl, st_bh = khl_v3_hph_scan(q_t, k_t, v_t, lam_t, wg_t, gam_t, tau_t, s0_bh, return_state=True)
            st_feat = st_bh.reshape(t, b, h, 3).permute(1, 0, 3, 2).reshape(b, t, 3 * h).contiguous()
        else:
            o_khl = khl_v3_hph_scan(q_t, k_t, v_t, lam_t, wg_t, gam_t, tau_t, s0_bh, return_state=False)
            st_feat = None
        o_tot = o_khl.reshape(t, b, d).transpose(0, 1).contiguous()
        if self.lap is not None:
            o_tot = o_tot + self.lap(x)
        out = self.wo(o_tot)
        if self.return_state:
            return out, st_feat
        return out


class KHLv4Mixer(nn.Module):
    """Combined (Phase 5): Bochner Spectral M=48 + Diag Kalman + 1D Laplace."""
    def __init__(self, d: int, n_heads: int, m_feat: int = 48, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.m_feat, self.chunk = d, n_heads, d // n_heads, m_feat, chunk
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_lam = nn.Linear(d, n_heads, bias=True)
        self.g_w = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.spec = SpectralLift(n_heads, self.dh, m_feat)
        self.lap = Laplace1DBank(d)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh, m_feat = self.n_heads, self.dh, self.m_feat
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh)
        v = self.wv(x).view(b, t, h, dh).transpose(1, 2)

        phi_q = self.spec(q)
        phi_k = self.spec(k)
        lam = torch.sigmoid(self.g_lam(x))
        wg = 4.0 * torch.sigmoid(self.g_w(x))
        gam = torch.sigmoid(self.g_gam(x)).transpose(1, 2)

        pk_t = phi_k.permute(2, 0, 1, 3).reshape(t, b * h, m_feat)
        lam_t = lam.transpose(0, 1).reshape(t, b * h, 1)
        wg_t = wg.transpose(0, 1).reshape(t, b * h, 1)
        u_t, eta_t = khl_v4_diag_p_scan(pk_t, lam_t, wg_t)
        u = u_t.reshape(t, b, h, m_feat).permute(1, 2, 0, 3)
        eta = eta_t.reshape(t, b, h).permute(1, 2, 0)

        o = chunkwise_delta_wy(phi_q, phi_k, u, v, gam, eta, chunk=self.chunk)
        o_tot = o.transpose(1, 2).contiguous().view(b, t, d) + self.lap(x)
        return self.wo(o_tot)


class KHLHybridMixer(nn.Module):
    """Combined (Phase 6A): 50% KHL-v3 heads + 50% Spec-Laplace M=64 heads + 1D Laplace."""
    def __init__(self, d: int, n_heads: int, m_feat: int = 64, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.m_feat, self.chunk = d, n_heads, d // n_heads, m_feat, chunk
        self.h_v3 = n_heads // 2
        self.h_sp = n_heads - self.h_v3
        self.w_bind = nn.Linear(d, d, bias=False)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.g_lam = nn.Linear(d, self.h_v3, bias=True)
        self.g_w = nn.Linear(d, n_heads, bias=True)
        self.g_gam = nn.Linear(d, n_heads, bias=True)
        self.g_tau = nn.Linear(d, self.h_v3, bias=True)
        self.s0 = nn.Parameter(torch.full((self.h_v3,), 0.2))
        self.spec = SpectralLift(self.h_sp, self.dh, m_feat)
        self.lap = Laplace1DBank(d)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)
            self.g_tau.bias.fill_(0.0)
            self.s0.fill_(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh, hv, hs = self.n_heads, self.dh, self.h_v3, self.h_sp
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh)
        v = self.wv(x).view(b, t, h, dh)

        w_all = torch.sigmoid(self.g_w(x))
        g_all = torch.sigmoid(self.g_gam(x))

        qv = q[:, :, :hv, :].transpose(0, 1).reshape(t, b * hv, dh)
        kv = k[:, :, :hv, :].transpose(0, 1).reshape(t, b * hv, dh)
        vv = v[:, :, :hv, :].transpose(0, 1).reshape(t, b * hv, dh)
        lam_t = torch.sigmoid(self.g_lam(x)).transpose(0, 1).reshape(t, b * hv, 1)
        wg_t = w_all[:, :, :hv].transpose(0, 1).reshape(t, b * hv, 1)
        gam_t = g_all[:, :, :hv].transpose(0, 1).reshape(t, b * hv, 1)
        tau_t = (2.0 * torch.sigmoid(self.g_tau(x))).transpose(0, 1).reshape(t, b * hv, 1)
        s0_bh = self.s0.unsqueeze(0).expand(b, hv).reshape(b * hv)
        o_v3 = khl_v3_hph_scan(qv, kv, vv, lam_t, wg_t, gam_t, tau_t, s0_bh).reshape(t, b, hv, dh).transpose(0, 1)

        phi_q = self.spec(q[:, :, hv:, :])
        phi_k = self.spec(k[:, :, hv:, :])
        v_sp = v[:, :, hv:, :].transpose(1, 2)
        beta_sp = (2.0 * w_all[:, :, hv:]).transpose(1, 2)
        gam_sp = g_all[:, :, hv:].transpose(1, 2)
        o_sp = chunkwise_delta_wy(phi_q, phi_k, phi_k, v_sp, gam_sp, beta_sp, chunk=self.chunk).transpose(1, 2)

        o_tot = torch.cat([o_v3, o_sp], dim=2).contiguous().view(b, t, d) + self.lap(x)
        return self.wo(o_tot)


class KHLv3SpecAddMixer(nn.Module):
    """Combined (Phase 6B-1): 100% KHL-v3 + parallel additive Spec-Laplace M=64 + 1D Laplace."""
    def __init__(self, d: int, n_heads: int, m_feat: int = 64, chunk: int = 32):
        super().__init__()
        self.d, self.n_heads, self.dh, self.m_feat, self.chunk = d, n_heads, d // n_heads, m_feat, chunk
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
        self.g_bsp = nn.Linear(d, n_heads, bias=True)
        self.g_gsp = nn.Linear(d, n_heads, bias=True)
        self.s0 = nn.Parameter(torch.full((n_heads,), 0.2))
        self.sp_mix = nn.Parameter(torch.full((n_heads,), 0.5))
        self.spec = SpectralLift(n_heads, self.dh, m_feat)
        self.lap = Laplace1DBank(d)
        self.reset_gate_biases()

    def reset_gate_biases(self):
        with torch.no_grad():
            self.rho_raw.fill_(0.0)
            self.g_lam.bias.fill_(2.5)
            self.g_w.bias.fill_(0.0)
            self.g_gam.bias.fill_(3.0)
            self.g_tau.bias.fill_(0.0)
            self.g_bsp.bias.fill_(0.0)
            self.g_gsp.bias.fill_(3.0)
            self.s0.fill_(0.2)
            self.sp_mix.fill_(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh)
        v = self.wv(x).view(b, t, h, dh)

        q_t = q.transpose(0, 1).reshape(t, b * h, dh)
        k_t = k.transpose(0, 1).reshape(t, b * h, dh)
        v_t = v.transpose(0, 1).reshape(t, b * h, dh)
        lam_t = torch.sigmoid(self.g_lam(x)).transpose(0, 1).reshape(t, b * h, 1)
        wg_t = torch.sigmoid(self.g_w(x)).transpose(0, 1).reshape(t, b * h, 1)
        gam_t = torch.sigmoid(self.g_gam(x)).transpose(0, 1).reshape(t, b * h, 1)
        tau_t = (2.0 * torch.sigmoid(self.g_tau(x))).transpose(0, 1).reshape(t, b * h, 1)
        s0_bh = self.s0.unsqueeze(0).expand(b, h).reshape(b * h)
        o_khl = khl_v3_hph_scan(q_t, k_t, v_t, lam_t, wg_t, gam_t, tau_t, s0_bh).reshape(t, b, h, dh).transpose(0, 1)

        phi_q = self.spec(q)
        phi_k = self.spec(k)
        beta_sp = (2.0 * torch.sigmoid(self.g_bsp(x))).transpose(1, 2)
        gam_sp = torch.sigmoid(self.g_gsp(x)).transpose(1, 2)
        o_sp = chunkwise_delta_wy(phi_q, phi_k, phi_k, v.transpose(1, 2), gam_sp, beta_sp, chunk=self.chunk).transpose(1, 2)

        o_seq = (o_khl + self.sp_mix.view(1, 1, h, 1) * o_sp).contiguous().view(b, t, d)
        return self.wo(o_seq + self.lap(x))


# ============================================================================
# UNIFIED 10M MODEL WRAPPER (SUPPORTS SLOANE ANCHORS + ALL DEBBY VARIANTS)
# ============================================================================
class HarboriaBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, variant: str, ffn_type: str,
                 chunk: int = 32, n_layers: int = 7):
        super().__init__()
        use_rsln = variant in ("khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab")
        self.need_state = ffn_type in ("hbc", "hbc_slab")
        self.n1 = RSLN() if use_rsln else RMSNorm(d)
        if variant in ("rope", "rope_8m", "rope_99m"):
            self.mixer = RoPEAttnMixer(d, n_heads)
        elif variant in ("sloane_v04b_nb", "sloane_v04b"):
            self.mixer = SloaneOrganA(d, n_heads, use_oa2=True, chunk=chunk)
        elif variant in ("sloane_v05", "sloane_v05_b"):
            self.mixer = SloaneOrganA_v05(d, n_heads, rank=48, chunk=chunk)
        elif variant == "laplace_only":
            self.mixer = LaplaceOnlyMixer(d)
        elif variant == "householder_delta":
            self.mixer = HouseholderDeltaMixer(d, n_heads, chunk=chunk)
        elif variant in ("gdn_d16", "gdn_d32"):
            self.mixer = GatedDeltaNetMixer(d, n_heads, chunk=chunk)
        elif variant == "kalman_only":
            self.mixer = KalmanRLSMixer(d, n_heads, use_laplace=False, v1_reflective=False)
        elif variant == "khl_core":
            self.mixer = KHLv3Mixer(d, n_heads, use_laplace=False, stagger_decay=False)
        elif variant == "comb_set":
            self.mixer = CombSetDeltaMixer(d, n_heads, m_slots=64, r_active=6, chunk=chunk)
        elif variant == "spec_only":
            self.mixer = SpecLaplaceOnlyMixer(d, n_heads, m_feat=64, chunk=chunk)
        elif variant == "thermo_slot":
            self.mixer = ThermoMetricSlotMixer(d, n_heads, m_slots=32)
        elif variant == "kalman_laplace":
            self.mixer = KalmanRLSMixer(d, n_heads, use_laplace=True, v1_reflective=False)
        elif variant == "khl_v1":
            self.mixer = KalmanRLSMixer(d, n_heads, use_laplace=True, v1_reflective=True)
        elif variant == "khl_v3_u":
            self.mixer = KHLv3Mixer(d, n_heads, use_laplace=True, stagger_decay=False)
        elif variant in ("khl_v3_s", "khl_v3_d32"):
            self.mixer = KHLv3Mixer(d, n_heads, use_laplace=True, stagger_decay=True)
        elif variant in ("khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab"):
            self.mixer = KHLv3Mixer(
                d, n_heads, use_laplace=True, stagger_decay=True,
                within_head_wrap=True, return_state=self.need_state,
            )
        elif variant == "khl_v4":
            self.mixer = KHLv4Mixer(d, n_heads, m_feat=48, chunk=chunk)
        elif variant == "khl_hybrid":
            self.mixer = KHLHybridMixer(d, n_heads, m_feat=64, chunk=chunk)
        elif variant == "khl_specadd":
            self.mixer = KHLv3SpecAddMixer(d, n_heads, m_feat=64, chunk=chunk)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.n2 = RSLN() if use_rsln else RMSNorm(d)
        self.ffn_type = ffn_type
        if ffn_type == "tanh":
            self.w1 = nn.Linear(d, d_ff)
            self.w2 = nn.Linear(d_ff, d)
        elif ffn_type == "givens":
            self.ffn = SloaneGivensFFN(d, e_atoms=d_ff, k_res=64)
        elif ffn_type == "givens_v2":
            self.ffn = SloaneGivensFFN_v2(d, d_ff=d_ff, active_frac=0.5)
        elif ffn_type == "hbc":
            self.ffn = HBCFFN(d, n_heads, n_groups=4, r_group=d_ff, n_layers=n_layers)
        elif ffn_type == "hbc_slab":
            self.ffn = HBCSlabFFN(
                d, n_heads, n_groups=4, r_group=max(16, d_ff // 2),
                n_chunks=8, top_k=2, r_chunk=max(16, (d_ff * 2) // 5),
                sieve_short=4, router_bits=2, n_layers=n_layers,
            )
        else:
            self.ffn = SwiGLUFFN(d, d_ff)

    def forward(self, x: torch.Tensor):
        if self.need_state:
            seq_out, st_feat = self.mixer(self.n1(x))
            x = x + seq_out
            h = self.n2(x)
            ffn_out, aux = self.ffn(h, st_feat)
            return x + ffn_out, aux
        x = x + self.mixer(self.n1(x))
        h = self.n2(x)
        if self.ffn_type == "tanh":
            return x + self.w2(torch.tanh(self.w1(h))), x.new_tensor(0.0)
        return x + self.ffn(h), x.new_tensor(0.0)


def init_model_weights(model: nn.Module, n_layers: int, std: float = 0.02):
    resid_std = std / math.sqrt(2.0 * max(1, n_layers))
    for name, m in model.named_modules():
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Linear):
            if name.endswith(("wo", "w2", "w_down", "wfo")):
                nn.init.normal_(m.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for m in model.modules():
        if hasattr(m, "reset_gate_biases"):
            m.reset_gate_biases()
        if hasattr(m, "reset_spectral_params"):
            m.reset_spectral_params()


class HarboriaFairLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, d_ff: int,
                 variant: str, ffn_type: str = "swiglu", use_organ_b: bool = False, chunk: int = 32):
        super().__init__()
        self.vocab, self.d, self.n_layers, self.n_heads = vocab, d, n_layers, n_heads
        self.dh, self.variant, self.use_organ_b = d // n_heads, variant, use_organ_b
        self.use_rsln = variant in ("khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab")
        self.use_geo_adamw = variant in ("khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab")
        self.use_aux_balance = (variant == "ruby_v1_hbc_slab")
        self.fab_layer = n_layers // 2
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            HarboriaBlock(d, n_heads, d_ff, variant=variant, ffn_type=ffn_type, chunk=chunk, n_layers=n_layers)
            for _ in range(n_layers)
        ])
        self.organ_b = SloaneOrganB(d, m_slots=256, d_fab=48, k_active=8, chunk=chunk) if use_organ_b else None
        self.norm_f = RSLN() if self.use_rsln else RMSNorm(d)
        self.bout = nn.Parameter(torch.zeros(vocab))
        init_model_weights(self, n_layers=n_layers, std=0.02)

    def forward(self, toks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(toks)
        g_mean = x.new_tensor(0.0)
        aux_sum = x.new_tensor(0.0)
        for l, blk in enumerate(self.blocks):
            x, blk_aux = blk(x)
            aux_sum = aux_sum + blk_aux
            if self.organ_b is not None and l == self.fab_layer:
                x, g_mean = self.organ_b(x)
        if self.use_aux_balance:
            g_mean = aux_sum / float(self.n_layers)
        return F.linear(self.norm_f(x), self.emb.weight, self.bout), g_mean

    def state_accounting(self, seq_len: int) -> dict:
        """Exact formula, tensor shapes, and per-component FP32 (4B) persistent inference state accounting."""
        d, h, dh, nl = self.d, self.n_heads, self.dh, self.n_layers
        v = self.variant
        tensors: List[Tuple[str, Tuple[int, ...]]] = []
        if v in ("rope", "rope_8m", "rope_99m"):
            formula = f"L*(2*T*D)*4B = {nl}*(2*{seq_len}*{d})*4B [O(T) growing KV cache]"
            scaling = "O(T)"
            tensors.append(("KV_cache(K,V)", (nl, 2, h, seq_len, dh)))
        elif v in ("sloane_v04b_nb", "sloane_v04b", "sloane_v05", "sloane_v05_b"):
            sym = "L*(H*d^2 + 2*D)*4B"
            num = f"{nl}*({h}*{dh}^2 + 2*{d})*4B"
            tensors.append(("OrganA_S", (nl, h, dh, dh)))
            tensors.append(("ShortConv_buf(2*D)", (nl, 2, d)))
            if self.use_organ_b:
                formula = f"{sym} + (M_B*d_fab)*4B = {num} + (256*48)*4B"
                tensors.append(("OrganB_slots", (256, 48)))
            else:
                formula = f"{sym} = {num}"
            scaling = "O(1)"
        elif v == "laplace_only":
            formula = f"L*(2*C)*4B = L*D*4B = {nl}*{d}*4B [complex oscillator bank]"
            scaling = "O(1)"
            tensors.append(("Laplace1D_h(re,im)", (nl, d // 2, 2)))
        elif v in ("householder_delta", "gdn_d16", "gdn_d32"):
            formula = f"L*(D + H*d^2)*4B = {nl}*({d} + {h}*{dh}^2)*4B [EMA c + S]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Delta_S", (nl, h, dh, dh)))
        elif v in ("kalman_only", "khl_core"):
            formula = f"L*(D + 2*H*d^2)*4B = {nl}*({d} + 2*{h}*{dh}^2)*4B [EMA c + S + P]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Kalman_S", (nl, h, dh, dh)))
            tensors.append(("Kalman_P", (nl, h, dh, dh)))
        elif v in ("comb_set", "spec_only"):
            formula = f"L*(D + H*d*64)*4B = {nl}*({d} + {h}*{dh}*64)*4B [EMA c + S_lift]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Lifted_S(M=64)", (nl, h, dh, 64)))
        elif v == "thermo_slot":
            formula = f"L*(D + H*(2*32*d + 32))*4B = {nl}*({d} + {h}*(2*32*{dh} + 32))*4B [EMA + K,V,u slots]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Thermo_K", (nl, h, 32, dh)))
            tensors.append(("Thermo_V", (nl, h, 32, dh)))
            tensors.append(("Thermo_u", (nl, h, 32)))
        elif v in ("kalman_laplace", "khl_v1", "khl_v3_u", "khl_v3_s", "khl_v3_d32",
                   "khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab"):
            formula = f"L*(2*D + 2*H*d^2)*4B = {nl}*(2*{d} + 2*{h}*{dh}^2)*4B [EMA + Lap1D + S + P]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Laplace1D_h(re,im)", (nl, d // 2, 2)))
            tensors.append(("KHL_S", (nl, h, dh, dh)))
            tensors.append(("KHL_P", (nl, h, dh, dh)))
        elif v == "khl_v4":
            formula = f"L*(2*D + H*(d+1)*48)*4B = {nl}*(2*{d} + {h}*({dh}+1)*48)*4B [EMA + Lap1D + S_48 + diagP_48]"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Laplace1D_h(re,im)", (nl, d // 2, 2)))
            tensors.append(("Spec_S(M=48)", (nl, h, dh, 48)))
            tensors.append(("DiagKalman_P(M=48)", (nl, h, 48)))
        elif v == "khl_hybrid":
            hv, hs = h // 2, h - h // 2
            formula = f"L*(2*D + 2*Hv*d^2 + Hs*d*64)*4B = {nl}*(2*{d} + 2*{hv}*{dh}^2 + {hs}*{dh}*64)*4B"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Laplace1D_h(re,im)", (nl, d // 2, 2)))
            tensors.append(("KHLv3_S_P", (nl, 2, hv, dh, dh)))
            tensors.append(("Spec_S(M=64)", (nl, hs, dh, 64)))
        elif v == "khl_specadd":
            formula = f"L*(2*D + 2*H*d^2 + H*d*64)*4B = {nl}*(2*{d} + 2*{h}*{dh}^2 + {h}*{dh}*64)*4B"
            scaling = "O(1)"
            tensors.append(("EMA_c", (nl, d)))
            tensors.append(("Laplace1D_h(re,im)", (nl, d // 2, 2)))
            tensors.append(("KHLv3_S_P", (nl, 2, h, dh, dh)))
            tensors.append(("SpecAdd_S(M=64)", (nl, h, dh, 64)))
        else:
            formula, scaling = "unknown", "unknown"

        breakdown = {}
        total_bytes = 0
        for name, shape in tensors:
            n_el = 1
            for dim in shape:
                n_el *= dim
            n_b = n_el * 4  # strict FP32 state
            breakdown[name] = {"shape": list(shape), "bytes": n_b}
            total_bytes += n_b

        return {
            "seq_len": seq_len,
            "scaling": scaling,
            "formula": formula,
            "total_bytes": total_bytes,
            "total_kb": round(total_bytes / 1024.0, 2),
            "tensors": breakdown,
        }

    def allocate_state_tensors_bytes(self, seq_len: int) -> int:
        """Instantiates exact FP32 persistent state tensors for batch=1 and sums live tensor bytes."""
        acc = self.state_accounting(seq_len)
        live = 0
        for info in acc["tensors"].values():
            t = torch.empty(info["shape"], dtype=torch.float32)
            live += t.numel() * t.element_size()
        return live

    def state_bytes(self, seq_len: int) -> int:
        return self.state_accounting(seq_len)["total_bytes"]


def solve_dff(variant: str, d: int, n_layers: int, n_heads: int, ffn_type: str,
              use_organ_b: bool, target_params: int = TARGET_PARAMS) -> int:
    if variant in ("rope", "sloane_v04b_nb", "sloane_v04b"):
        return 1024  # Exact match to Sloane's db0cc07 fair 10M notebook
    if variant == "ruby_v1_hbc":
        return 248   # Exact ~100.1% FFN match to Combo A (599,424 vs 599,040 p/L -> 9,718,445 total params!)
    if variant in ("ruby_v1_hbc_50", "ruby_v1_hbc_slab"):
        return 118   # 50.1% efficiency ablation (7.62M) & HBC-Slab (9.73M stored / 46.9% active)
    if variant == "rope_8m":
        target_params = TARGET_PARAMS_8M
    elif variant == "rope_99m":
        target_params = TARGET_PARAMS_99M
    m0 = HarboriaFairLM(256, d, n_layers, n_heads, 512, variant, ffn_type=ffn_type, use_organ_b=use_organ_b)
    m1 = HarboriaFairLM(256, d, n_layers, n_heads, 520, variant, ffn_type=ffn_type, use_organ_b=use_organ_b)
    p0 = sum(p.numel() for p in m0.parameters())
    p1 = sum(p.numel() for p in m1.parameters())
    steps8 = round((target_params - p0) / max(1, p1 - p0))
    return max(64, 512 + 8 * steps8)


# (key, display_name, group, n_heads, ffn_type, use_organ_b, lr_kind)
MODEL_SPECS = [
    ("rope_8m",           "RoPE-TF (7.98M SwiG)", "anchor",     8, "swiglu", False, "rope"),
    ("rope",              "RoPE-TF (9.75M Tanh)", "anchor",     8, "tanh",   False, "rope"),
    ("rope_99m",          "RoPE-TF (9.90M SwiG)", "anchor",     8, "swiglu", False, "rope"),
    ("sloane_v04b_nb",    "Sloane v0.4b (No B)",  "sloane",    24, "givens", False, "hb"),
    ("sloane_v04b",       "Sloane v0.4b (+B)",    "sloane",    24, "givens", True,  "hb"),
    ("sloane_v05",        "Sloane v0.5 (No B)*",  "sloane",    24, "givens_v2", False, "hb"),
    ("sloane_v05_b",      "Sloane v0.5 (+B)",     "sloane",    24, "givens_v2", True,  "hb"),
    ("laplace_only",      "Debby: Laplace-1D",    "individual",24, "swiglu", False, "hb"),
    ("householder_delta", "Debby: Householder-D", "individual",24, "swiglu", False, "hb"),
    ("gdn_d16",           "Debby: Gated-D d16",   "individual",24, "swiglu", False, "hb"),
    ("gdn_d32",           "Debby: Gated-D d32",   "individual",12, "swiglu", False, "hb"),
    ("kalman_only",       "Debby: Kalman-Only",   "individual",24, "swiglu", False, "hb"),
    ("khl_core",          "Debby: KHL-Core(noL)", "individual",24, "swiglu", False, "hb"),
    ("comb_set",          "Debby: Comb-Set 6/64", "individual",24, "swiglu", False, "hb"),
    ("spec_only",         "Debby: Spec-Lap M64",  "individual",24, "swiglu", False, "hb"),
    ("thermo_slot",       "Debby: Thermo-Slot",   "individual",24, "swiglu", False, "hb"),
    ("kalman_laplace",    "Debby: Kalman+Lap",    "combined",  24, "swiglu", False, "hb"),
    ("khl_v1",            "Debby: KHL-v1(noHPH)", "combined",  24, "swiglu", False, "hb"),
    ("khl_v3_u",          "Debby: KHL-v3 Unif",   "combined",  24, "swiglu", False, "hb"),
    ("khl_v3_s",          "Debby: KHL-v3 Stag*",  "combined",  24, "swiglu", False, "hb"),
    ("khl_v3_rsln_p4",    "Debby: KHLv3+RSLN+P4*", "combined", 24, "swiglu", False, "hb"),
    ("ruby_v1_hbc",       "Ruby-v1 (HBC 9.7M)*",  "combined",  24, "hbc",    False, "hb"),
    ("ruby_v1_hbc_50",    "Ruby-v1 (HBC 50%)",    "combined",  24, "hbc",    False, "hb"),
    ("ruby_v1_hbc_slab",  "Ruby-v1 (HBC-Slab)",   "combined",  24, "hbc_slab", False, "hb"),
    ("khl_v3_d32",        "Debby: KHL-v3 d=32",   "combined",  12, "swiglu", False, "hb"),
    ("khl_v4",            "Debby: KHL-v4 Spec",   "combined",  24, "swiglu", False, "hb"),
    ("khl_hybrid",        "Debby: KHL-Hybrid",    "combined",  24, "swiglu", False, "hb"),
    ("khl_specadd",       "Debby: KHL+ SpecAdd",   "combined", 24, "swiglu", False, "hb"),
    ("rf_lm",             "Claire: RF-LM (10M)", "individual", 1,  "tanh",   False, "hb"),
]




# ============================================================================
# CLAIRE: RF-LM (Register-Fabric Language Model) — zero attention, 23rd model
# ============================================================================
class ClaireRFLMBlock(nn.Module):
    """One RF-LM block: register file M[K,m] (soft overwrite + content read),
    diagonal gated working register h[H], tanh FFN with residual. No attention."""
    def __init__(self, d, K=64, m=96, H=256, F=941):
        super().__init__()
        self.d, self.K, self.m, self.H, self.F = d, K, m, H, F
        self.Wa = nn.Linear(d, K, bias=True)
        self.Wg = nn.Linear(d, 1, bias=True)
        self.Wv = nn.Linear(d, m, bias=True)
        self.Wq = nn.Linear(d, m, bias=False)
        self.Wha = nn.Linear(d, H, bias=True)
        self.Whar = nn.Linear(m, H, bias=False)
        self.Whc = nn.Linear(d, H, bias=True)
        self.Whcr = nn.Linear(m, H, bias=False)
        self.Wf1 = nn.Linear(d + m + H, F, bias=True)
        self.Wf2 = nn.Linear(F, d, bias=False)

    def forward(self, x, M, h, mask, chunk):
        B, T, _ = x.shape
        in_dtype = x.dtype
        outs = []
        for c0 in range(0, T, chunk):
            xc = x[:, c0:c0 + chunk]
            Cc = xc.shape[1]
            msk_bool = mask[:Cc, :Cc]
            msk = msk_bool.float()
            # --- register file write + parallel scan (strict FP32, autocast OFF to prevent T4 FP16 exp overflow) ---
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xc_f = xc.float()
                sa = F.softmax(self.Wa(xc_f), dim=-1)
                g = torch.sigmoid(self.Wg(xc_f))
                v = torch.tanh(self.Wv(xc_f))
                p = g * sa
                a = (1.0 - p).clamp(min=1e-6)
                logA = torch.cumsum(torch.log(a), dim=1)                 # (B,C,K)
                A = torch.exp(logA)
                diff_a = (logA.unsqueeze(2) - logA.unsqueeze(1)).masked_fill(~msk_bool[None, :, :, None], -1e9)
                W = torch.exp(diff_a) * msk[None, :, :, None]
                pv = p.unsqueeze(-1) * v.unsqueeze(2)                    # (B,C,K,m)
                Bterm = torch.einsum('btsk,bski->btki', W, pv)
                M_seq = A.unsqueeze(-1) * M.float().unsqueeze(1) + Bterm # (B,C,K,m)
                M = M_seq[:, -1].to(in_dtype)
                # --- content-addressed read over K registers ---
                q = self.Wq(xc_f)
                sc = torch.einsum('bcm,bckm->bck', q, M_seq) / math.sqrt(self.m)
                alpha = F.softmax(sc, dim=-1)
                r_f = torch.einsum('bck,bckm->bcm', alpha, M_seq)
                r = r_f.to(in_dtype)
                # --- diagonal gated working register: parallel scan (strict FP32) ---
                ah = torch.sigmoid(self.Wha(xc_f) + self.Whar(r_f))
                c = torch.tanh(self.Whc(xc_f) + self.Whcr(r_f))
                b = (1.0 - ah) * c
                logAh = torch.cumsum(torch.log(ah.clamp(min=1e-6)), dim=1)
                Ah = torch.exp(logAh)
                diff_h = (logAh.unsqueeze(2) - logAh.unsqueeze(1)).masked_fill(~msk_bool[None, :, :, None], -1e9)
                Wh = torch.exp(diff_h) * msk[None, :, :, None]
                h_seq = Ah * h.float().unsqueeze(1) + torch.einsum('btsh,bsh->bth', Wh, b)
                h = h_seq[:, -1].to(in_dtype)
                h_seq = h_seq.to(in_dtype)
            # --- FFN on z = [x; r; h] with residual ---
            z = torch.cat([xc, r, h_seq], dim=-1)
            f = torch.tanh(self.Wf1(z))
            y = xc + self.Wf2(f)
            outs.append(y)
        return torch.cat(outs, dim=1), M, h


class ClaireRFLM(nn.Module):
    def __init__(self, vocab=256, d=384, n_layers=7, K=64, m=96, H=256, F=941, chunk=32):
        super().__init__()
        self.d, self.n_layers = d, n_layers
        self.K, self.m, self.H, self.chunk = K, m, H, chunk
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([ClaireRFLMBlock(d, K, m, H, F) for _ in range(n_layers)])
        self.Wo = nn.Linear(d, vocab, bias=True)
        self.apply(self._init)

    @staticmethod
    def _init(mod):
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, toks):
        B, T = toks.shape
        x = self.emb(toks)
        mask = torch.tril(torch.ones(T, T, device=toks.device, dtype=torch.bool))
        M = [torch.zeros(B, self.K, self.m, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        h = [torch.zeros(B, self.H, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        for l, blk in enumerate(self.blocks):
            x, M[l], h[l] = blk(x, M[l], h[l], mask, self.chunk)
        return self.Wo(x)


class ClaireRFLMAdapter(nn.Module):
    """Wraps ClaireRFLM in the HarboriaFairLM interface used by this harness."""
    def __init__(self, vocab=256, d=384, n_layers=7, K=64, m=96, H=256, F=941, chunk=32):
        super().__init__()
        self.vocab, self.d, self.n_layers, self.n_heads = vocab, d, n_layers, 1
        self.variant, self.use_organ_b = "rf_lm", False
        self.K, self.m, self.H = K, m, H
        self.inner = ClaireRFLM(vocab, d, n_layers, K, m, H, F, chunk)

    def forward(self, toks):
        return self.inner(toks), toks.new_tensor(0.0)

    def state_accounting(self, seq_len):
        tensors = {
            "Registers_M": {"shape": [self.n_layers, self.K, self.m], "bytes": self.n_layers * self.K * self.m * 4},
            "Working_h":   {"shape": [self.n_layers, self.H],        "bytes": self.n_layers * self.H * 4},
        }
        total = sum(v["bytes"] for v in tensors.values())
        return {
            "seq_len": seq_len, "scaling": "O(1)",
            "formula": f"L*(K*m + H)*4B = {self.n_layers}*({self.K}*{self.m} + {self.H})*4B [register file + working register, constant]",
            "total_bytes": total, "total_kb": round(total / 1024.0, 2), "tensors": tensors,
        }

    def allocate_state_tensors_bytes(self, seq_len):
        acc = self.state_accounting(seq_len)
        live = 0
        for info in acc["tensors"].values():
            t = torch.empty(info["shape"], dtype=torch.float32)
            live += t.numel() * t.element_size()
        return live

    def state_bytes(self, seq_len):
        return self.state_accounting(seq_len)["total_bytes"]


def build_variant(key: str, d: int = 384, n_layers: int = 7, chunk: int = 32):
    if key == "rf_lm":
        return ("Claire: RF-LM (10M)", "individual", "hb",
                ClaireRFLMAdapter(256, d, n_layers, chunk=chunk))
    for k, disp, grp, nh, ffn_t, ob, lrk in MODEL_SPECS:
        if k == key:
            dff = solve_dff(k, d, n_layers, nh, ffn_t, ob)
            return disp, grp, lrk, HarboriaFairLM(256, d, n_layers, nh, dff, k, ffn_type=ffn_t, use_organ_b=ob, chunk=chunk)
    raise ValueError(f"Unknown model key: {key}")


# ============================================================================
# EXACT NUMERICAL SELF-VERIFICATION (--verify)
# ============================================================================
@torch.no_grad()
def verify_all_models():
    print("=== Harboria 10M Fair Suite: Exact Equivalence & Parameter Verification ===")
    torch.manual_seed(0)

    # 1. causal_ema_prev FFT vs sequential
    x = torch.randn(2, 48, 32)
    rho = torch.tensor(0.87)
    fast_c = causal_ema_prev(x, rho)
    ref_c = torch.zeros_like(x)
    c = torch.zeros(2, 32)
    for t in range(48):
        ref_c[:, t, :] = c
        c = rho * c + (1.0 - rho) * x[:, t, :]
    d_ema = (fast_c - ref_c).abs().max().item()
    print(f"  [Check 1] causal_ema_prev FFT vs sequential   : max_diff={d_ema:.3e} {'PASS' if d_ema < 1e-5 else 'FAIL'}")
    assert d_ema < 1e-5

    # 2. Laplace1DBank FFT vs sequential
    lap = Laplace1DBank(32)
    fast_l = lap(x)
    ref_l = torch.zeros_like(x)
    r = torch.exp(-(F.softplus(lap.a_raw) + 1e-4))
    a_re, a_im, b_sc = r * torch.cos(lap.w), r * torch.sin(lap.w), 1.0 - r
    hr, hi = torch.zeros(2, 16), torch.zeros(2, 16)
    for t in range(48):
        nr = a_re * hr - a_im * hi + b_sc * x[:, t, 0::2]
        ni = a_im * hr + a_re * hi + b_sc * x[:, t, 1::2]
        hr, hi = nr, ni
        ref_l[:, t, 0::2] = lap.mix * hr
        ref_l[:, t, 1::2] = lap.mix * hi
    d_lap = (fast_l - ref_l).abs().max().item()
    print(f"  [Check 2] Laplace1D FFT vs sequential         : max_diff={d_lap:.3e} {'PASS' if d_lap < 1e-5 else 'FAIL'}")
    assert d_lap < 1e-5

    # 3. chunkwise_delta_wy vs sequential (general u, S_0 = 0)
    B, H, T, M, dh = 2, 3, 50, 12, 8
    q = F.normalize(torch.randn(B, H, T, M), dim=-1)
    k = F.normalize(torch.randn(B, H, T, M), dim=-1)
    u = torch.randn(B, H, T, M) * 0.3
    v = torch.randn(B, H, T, dh)
    gam = torch.sigmoid(torch.randn(B, H, T) + 2.5)
    eta = torch.sigmoid(torch.randn(B, H, T)) * 1.5
    fast_wy = chunkwise_delta_wy(q, k, u, v, gam, eta, chunk=16)
    S = torch.zeros(B, H, dh, M)
    ref_wy = torch.zeros(B, H, T, dh)
    for t in range(T):
        gt = gam[:, :, t].unsqueeze(-1).unsqueeze(-1)
        et = eta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        kt = k[:, :, t, :].unsqueeze(-1)
        ut = u[:, :, t, :].unsqueeze(-2)
        vt = v[:, :, t, :].unsqueeze(-1)
        qt = q[:, :, t, :].unsqueeze(-1)
        p = torch.matmul(S, kt)
        S = gt * S + et * torch.matmul(vt - gt * p, ut)
        ref_wy[:, :, t, :] = torch.matmul(S, qt).squeeze(-1)
    d_wy = (fast_wy - ref_wy).abs().max().item()
    print(f"  [Check 3] chunkwise_delta_wy vs sequential    : max_diff={d_wy:.3e} {'PASS' if d_wy < 1e-4 else 'FAIL'}")
    assert d_wy < 1e-4

    # 4. chunkwise_delta_wy with S_0 = s0*I (Householder-Delta) vs sequential
    qh = F.normalize(torch.randn(B, H, T, dh), dim=-1)
    kh = F.normalize(torch.randn(B, H, T, dh), dim=-1)
    s0h = torch.tensor([0.2, 0.35, -0.1])
    fast_hd = chunkwise_delta_wy(qh, kh, kh, v, gam, eta, chunk=16, s0=s0h)
    Sh = torch.eye(dh).view(1, 1, dh, dh) * s0h.view(1, H, 1, 1).expand(B, H, 1, 1)
    ref_hd = torch.zeros(B, H, T, dh)
    for t in range(T):
        gt = gam[:, :, t].unsqueeze(-1).unsqueeze(-1)
        et = eta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        kt = kh[:, :, t, :].unsqueeze(-1)
        vt = v[:, :, t, :].unsqueeze(-1)
        qt = qh[:, :, t, :].unsqueeze(-1)
        p = torch.matmul(Sh, kt)
        Sh = gt * Sh + et * torch.matmul(vt - gt * p, kt.transpose(-1, -2))
        ref_hd[:, :, t, :] = torch.matmul(Sh, qt).squeeze(-1)
    d_hd = (fast_hd - ref_hd).abs().max().item()
    print(f"  [Check 4] Householder-Delta (s0*I) WY vs seq  : max_diff={d_hd:.3e} {'PASS' if d_hd < 1e-4 else 'FAIL'}")
    assert d_hd < 1e-4

    # 5. Comb-Set-Delta sparse_set_lift + chunkwise WY vs sequential
    cs_mix = CombSetDeltaMixer(32, 4, m_slots=16, r_active=4, chunk=12)
    fast_cs = cs_mix(x)
    c_p = causal_ema_prev(x, torch.sigmoid(cs_mix.rho_raw))
    m_cs = torch.tanh(cs_mix.w_bind(c_p))
    q_cs = bind_norm_vec(cs_mix.wq(x), m_cs, 4, 8)
    k_cs = bind_norm_vec(cs_mix.wk(x), m_cs, 4, 8)
    v_cs = cs_mix.wv(x).view(2, 48, 4, 8).transpose(1, 2)
    pq_cs, pk_cs = cs_mix.sparse_set_lift(q_cs), cs_mix.sparse_set_lift(k_cs)
    bt_cs = (2.0 * torch.sigmoid(cs_mix.g_beta(x))).transpose(1, 2)
    gt_cs = torch.sigmoid(cs_mix.g_gam(x)).transpose(1, 2)
    Scs = torch.zeros(2, 4, 8, 16)
    ref_cs_o = torch.zeros(2, 4, 48, 8)
    for t in range(48):
        g_t = gt_cs[:, :, t].unsqueeze(-1).unsqueeze(-1)
        b_t = bt_cs[:, :, t].unsqueeze(-1).unsqueeze(-1)
        kp = pk_cs[:, :, t, :].unsqueeze(-1)
        qp = pq_cs[:, :, t, :].unsqueeze(-1)
        vt = v_cs[:, :, t, :].unsqueeze(-1)
        pa = torch.matmul(Scs, kp)
        Scs = g_t * Scs + b_t * torch.matmul(vt - g_t * pa, kp.transpose(-1, -2))
        ref_cs_o[:, :, t, :] = torch.matmul(Scs, qp).squeeze(-1)
    ref_cs = cs_mix.wo(ref_cs_o.transpose(1, 2).contiguous().view(2, 48, 32))
    d_cs = (fast_cs - ref_cs).abs().max().item()
    print(f"  [Check 5] Comb-Set-Delta WY vs sequential     : max_diff={d_cs:.3e} {'PASS' if d_cs < 1e-4 else 'FAIL'}")
    assert d_cs < 1e-4

    # 6. Stacked-[S; P] kalman_rls_scan (Kalman & KHL-v1) vs unstacked reference
    T2, BH2, d2 = 24, 6, 8
    q2 = F.normalize(torch.randn(T2, BH2, d2), dim=-1)
    k2 = F.normalize(torch.randn(T2, BH2, d2), dim=-1)
    v2 = torch.randn(T2, BH2, d2)
    l2 = torch.sigmoid(torch.randn(T2, BH2, 1) + 2.5)
    w2 = torch.sigmoid(torch.randn(T2, BH2, 1))
    g2 = torch.sigmoid(torch.randn(T2, BH2, 1) + 3.0)
    t2 = 2.0 * torch.sigmoid(torch.randn(T2, BH2, 1))
    s02 = torch.full((BH2,), 0.2)
    fast_kal = kalman_rls_scan(q2, k2, v2, l2, w2, torch.ones_like(g2), t2, s02)
    eye = torch.eye(d2).unsqueeze(0)
    Sk, Pk = eye * s02.view(BH2, 1, 1), eye.expand(BH2, d2, d2).clone()
    ref_kal = []
    for t in range(T2):
        qt, kt, vt = q2[t].unsqueeze(2), k2[t].unsqueeze(2), v2[t].unsqueeze(2)
        lt, wt, bt = l2[t].unsqueeze(2), w2[t].unsqueeze(2), t2[t].unsqueeze(2)
        Pt = lt * Pk + (1.0 - lt) * eye
        uv = torch.bmm(Pt, kt)
        pv = torch.bmm(Sk, kt)
        et = wt / (1.0 + wt * (kt * uv).sum(1, keepdim=True))
        Sk = Sk + torch.bmm((vt - pv) * (bt * et), uv.transpose(1, 2))
        Pk = Pt - torch.bmm(uv * et, uv.transpose(1, 2))
        ref_kal.append(torch.bmm(Sk, qt).squeeze(2))
    d_kal = (fast_kal - torch.stack(ref_kal, dim=0)).abs().max().item()
    print(f"  [Check 6] Stacked-[S;P] Kalman/v1 vs unstacked: max_diff={d_kal:.3e} {'PASS' if d_kal < 1e-5 else 'FAIL'}")
    assert d_kal < 1e-5

    # 7. Stacked-[S; P] khl_v3_hph_scan vs unstacked reference
    fast_khl = khl_v3_hph_scan(q2, k2, v2, l2, w2, g2, t2, s02)
    Sr = eye * s02.view(BH2, 1, 1)
    Pr = eye.expand(BH2, d2, d2).clone()
    ref_khl = []
    for t in range(T2):
        qt, kt, vt = q2[t].unsqueeze(2), k2[t].unsqueeze(2), v2[t].unsqueeze(2)
        lt, wt, gt, tt = l2[t].unsqueeze(2), w2[t].unsqueeze(2), g2[t].unsqueeze(2), t2[t].unsqueeze(2)
        Pt = lt * Pr + (1.0 - lt) * eye
        uv = torch.bmm(Pt, kt)
        pv = torch.bmm(Sr, kt)
        et = wt / (1.0 + wt * (kt * uv).sum(1, keepdim=True))
        Sm = gt * Sr + torch.bmm((vt - gt * pv) * et, uv.transpose(1, 2))
        Pm = Pt - torch.bmm(uv * et, uv.transpose(1, 2))
        qS = torch.bmm(Sm, kt)
        zv = torch.bmm(Pm, kt)
        ze = (kt * zv).sum(1, keepdim=True)
        Sr = Sm - tt * torch.bmm(qS, kt.transpose(1, 2))
        Pr = Pm - tt * (torch.bmm(zv, kt.transpose(1, 2)) + torch.bmm(kt, zv.transpose(1, 2))) + (tt * tt * ze) * torch.bmm(kt, kt.transpose(1, 2))
        ref_khl.append(torch.bmm(Sr, qt).squeeze(2))
    d_khl = (fast_khl - torch.stack(ref_khl, dim=0)).abs().max().item()
    print(f"  [Check 7] Stacked-[S;P] KHL-v3 vs unstacked   : max_diff={d_khl:.3e} {'PASS' if d_khl < 1e-5 else 'FAIL'}")
    assert d_khl < 1e-5

    # 8. RSLN exact C11 formula parity, within_head_wrap parity, and Geo-AdamW (P4) group verification
    with torch.enable_grad():
        xr = torch.randn(2, 16, 32, requires_grad=True)
        rsln_m = RSLN()
        yr = rsln_m(xr)
        gr = torch.randn_like(yr)
        yr.backward(gr)
    with torch.no_grad():
        xr_d = xr.detach()
        delta_ref = F.softplus(rsln_m.c.detach()) + 1e-7
        inv_ref = 1.0 / (delta_ref + xr_d.abs().mean(dim=-1, keepdim=True))
        yr_ref = rsln_m.g.detach() * xr_d * inv_ref
        dot_ref = (gr * (xr_d * inv_ref)).sum(dim=-1, keepdim=True)
        dg_ref = dot_ref.sum()
        dc_ref = (-(rsln_m.g.detach() * inv_ref) * dot_ref * torch.sigmoid(rsln_m.c.detach())).sum()
        sgn_ref = torch.sign(xr_d)
        dx_ref = (rsln_m.g.detach() * inv_ref) * (gr - (dot_ref / 32.0) * sgn_ref)
        d_rsln = max(
            (yr.detach() - yr_ref).abs().max().item(),
            (xr.grad - dx_ref).abs().max().item(),
            (rsln_m.g.grad - dg_ref).abs().item() / max(1.0, dg_ref.abs().item()),
            (rsln_m.c.grad - dc_ref).abs().item() / max(1.0, dc_ref.abs().item()),
        )
    v0_w = torch.randn(2, 4, 32)
    m_w = torch.tanh(torch.randn(2, 4, 32))
    out_wh = bind_norm_vec(v0_w, m_w, 4, 8, within_head_wrap=True)
    out_leg = bind_norm_vec(v0_w, m_w, 4, 8, within_head_wrap=False)
    ref_wh = torch.zeros_like(out_wh)
    for hh in range(4):
        base = hh * 8
        vt_h = torch.zeros(2, 4, 8)
        for jj in range(8):
            ii = base + jj
            ip = base + (0 if jj + 1 == 8 else jj + 1)
            vt_h[..., jj] = v0_w[..., ii] * (1.0 + m_w[..., ii]) + v0_w[..., ip] * m_w[..., ii]
        ref_wh[:, :, hh, :] = vt_h * torch.rsqrt((vt_h * vt_h).sum(dim=-1, keepdim=True) + 1e-5)
    d_wh = (out_wh - ref_wh).abs().max().item()
    wh_diff_leg = (out_wh - out_leg).abs().max().item()
    _, _, _, m_base = build_variant("khl_v3_s")
    _, _, _, m_gate = build_variant("khl_v3_rsln_p4")
    norm_base = sum(p.numel() for n, p in m_base.named_parameters() if n.endswith((".n1.g", ".n2.g", "norm_f.g")))
    norm_gate = sum(p.numel() for n, p in m_gate.named_parameters() if n in ("norm_f.g", "norm_f.c") or n.endswith((".n1.g", ".n1.c", ".n2.g", ".n2.c")))
    opt_base = make_optimizer(m_base, 1e-3, 0.05)
    opt_gate = make_optimizer(m_gate, 1e-3, 0.05)
    n_geo = sum(p.numel() for p in opt_gate.param_groups[1]["params"])
    p_base_tot = sum(p.numel() for p in m_base.parameters())
    p_gate_tot = sum(p.numel() for p in m_gate.parameters())
    assert d_rsln < 1e-5 and d_wh < 1e-6 and wh_diff_leg > 1e-3
    assert norm_base == 5760 and norm_gate == 30 and (p_base_tot - p_gate_tot) == 5730
    assert len(opt_base.param_groups) == 1 and len(opt_gate.param_groups) == 2
    assert n_geo == 4909 and opt_gate.param_groups[1]["weight_decay"] == 0.0 and opt_gate.param_groups[1]["lr_scale"] == 3.0
    assert abs(opt_gate.param_groups[1]["lr"] - 3.0 * opt_gate.param_groups[0]["lr"]) < 1e-12
    print(
        f"  [Check 8] RSLN/Wrap/Geo-AdamW parity          : d_rsln={d_rsln:.3e} d_wh={d_wh:.3e} "
        f"norm={norm_base}->{norm_gate} (-99.48%) geo={n_geo} PASS"
    )

    # 9a. Ruby-v1 (HBC 9.72M matched, HBC 50% ablation, HBC-Slab 9.73M): ortho_hadamard, ratios, RSLN volume, bmm parity, geo protection
    for d_test in (128, 384, 512, 768, 1024):
        xh = torch.randn(2, 4, d_test)
        inv_err = (ortho_hadamard(ortho_hadamard(xh)) - xh).abs().max().item()
        norm_err = (ortho_hadamard(xh).norm(dim=-1) - xh.norm(dim=-1)).abs().max().item()
        assert inv_err < 1e-5 and norm_err < 1e-5, f"ortho_hadamard failed for D={d_test}"
    # Verify RSLN init gives full volume (~0.92) for emb std=0.02 (not 0.14!)
    rsln_probe = RSLN()
    xr_probe = torch.randn(4, 32, 384) * 0.02
    rsln_out_std = rsln_probe(xr_probe).std().item()
    assert 0.70 <= rsln_out_std <= 1.25, f"RSLN init volume out of range: {rsln_out_std:.4f}"

    _, _, _, m_hbc = build_variant("ruby_v1_hbc")
    _, _, _, m_hbc50 = build_variant("ruby_v1_hbc_50")
    _, _, _, m_slab = build_variant("ruby_v1_hbc_slab")
    ffn_combo = sum(p.numel() for p in m_gate.blocks[0].ffn.parameters())
    ffn_hbc = sum(p.numel() for p in m_hbc.blocks[0].ffn.parameters())
    ffn_hbc50 = sum(p.numel() for p in m_hbc50.blocks[0].ffn.parameters())
    ffn_slab = sum(p.numel() for p in m_slab.blocks[0].ffn.parameters())
    hbc_ratio = ffn_hbc / float(ffn_combo)
    hbc50_ratio = ffn_hbc50 / float(ffn_combo)
    assert 0.99 <= hbc_ratio <= 1.01, f"Expected matched HBC ratio ~1.00, got {hbc_ratio:.4f}"
    assert 0.49 <= hbc50_ratio <= 0.52, f"Expected HBC@50% ratio ~0.50, got {hbc50_ratio:.4f}"

    # Verify HBC-Slab zero-loop batched bmm == reference loop oracle
    slab0 = m_slab.blocks[0].ffn
    xf_s = torch.randn(24, 384)
    tk_s = torch.randint(0, slab0.n_chunks, (24, slab0.top_k))
    slab_diff = (slab0._dispatch_cold_slabs_bmm(xf_s, tk_s) - slab0._dispatch_cold_slabs_ref(xf_s, tk_s)).abs().max().item()
    assert slab_diff < 1e-5, f"HBC-Slab bmm vs ref mismatch: {slab_diff:.3e}"

    # Verify coordinator & router biases protected from weight decay in Geo-AdamW
    opt_hbc = make_optimizer(m_hbc, 1e-3, 0.05)
    opt_slab = make_optimizer(m_slab, 1e-3, 0.05)
    geo_hbc_ids = {id(p) for p in opt_hbc.param_groups[1]["params"]}
    geo_slab_ids = {id(p) for p in opt_slab.param_groups[1]["params"]}
    assert id(m_hbc.blocks[0].ffn.alpha1) in geo_hbc_ids
    assert id(slab0.alpha1) in geo_slab_ids and id(slab0.alpha2) in geo_slab_ids and id(slab0.b_r) in geo_slab_ids
    print(
        f"  [Check 9] Ruby-v1 (9.7M / 50% / Slab) parity  : rsln_std={rsln_out_std:.2f} "
        f"HBC={ffn_hbc:,} ({hbc_ratio*100:.1f}%) HBC50={ffn_hbc50:,} ({hbc50_ratio*100:.1f}%) "
        f"Slab={ffn_slab:,} bmm_diff={slab_diff:.2e} geo_prot=OK PASS"
    )

    # 10. Fused Triton CUDA fwd/bwd parity checks: KHL-v3, RSLN, causal_ema_prev, Laplace1DBank
    if torch.cuda.is_available() and HAS_TRITON and USE_TRITON_KHL:
        dev = torch.device("cuda")
        # 10a. KHL-v3 (T=37 tests partial chunks!)
        Tt, BHt, dt = 37, 8, 16
        max_fwd, max_bwd = 0.0, 0.0
        for rs in (False, True):
            qt_b = F.normalize(torch.randn(Tt, BHt, dt, device=dev), dim=-1)
            kt_b = F.normalize(torch.randn(Tt, BHt, dt, device=dev), dim=-1)
            vt_b = torch.randn(Tt, BHt, dt, device=dev) * 0.5
            lt_b = torch.sigmoid(torch.randn(Tt, BHt, 1, device=dev) + 2.5)
            wt_b = torch.sigmoid(torch.randn(Tt, BHt, 1, device=dev))
            gt_b = torch.sigmoid(torch.randn(Tt, BHt, 1, device=dev) + 3.0)
            tt_b = 2.0 * torch.sigmoid(torch.randn(Tt, BHt, 1, device=dev))
            s0_b = torch.full((BHt,), 0.2, device=dev)
            do_b = torch.randn(Tt, BHt, dt, device=dev) * 0.2
            dst_b = torch.randn(Tt, BHt, 3, device=dev) * 0.2

            in_ref = [t.clone().detach().requires_grad_(True) for t in (qt_b, kt_b, vt_b, lt_b, wt_b, gt_b, tt_b, s0_b)]
            in_tri = [t.clone().detach().requires_grad_(True) for t in (qt_b, kt_b, vt_b, lt_b, wt_b, gt_b, tt_b, s0_b)]
            with torch.enable_grad():
                out_ref = khl_v3_hph_scan_ref(*in_ref, return_state=rs)
                out_tri = khl_v3_hph_scan(*in_tri, return_state=rs)
                if rs:
                    o_r, st_r = out_ref
                    o_t, st_t = out_tri
                    max_fwd = max(max_fwd, (o_r - o_t).abs().max().item(), (st_r - st_t).abs().max().item())
                    ((o_r * do_b).sum() + (st_r * dst_b).sum()).backward()
                    ((o_t * do_b).sum() + (st_t * dst_b).sum()).backward()
                else:
                    max_fwd = max(max_fwd, (out_ref - out_tri).abs().max().item())
                    (out_ref * do_b).sum().backward()
                    (out_tri * do_b).sum().backward()
            for r_t, t_t in zip(in_ref, in_tri):
                max_bwd = max(max_bwd, (r_t.grad - t_t.grad).abs().max().item())
        assert max_fwd < 1e-5 and max_bwd < 5e-5, f"Triton KHL-v3 fail: fwd={max_fwd} bwd={max_bwd}"

        # 10b. Triton RSLN fwd/bwd parity (relative grad tol; RSLN dx_max ~ 200 at eps=1e-7!)
        xr_c = torch.randn(4, 16, 384, device=dev) * 0.02
        gr_c = torch.randn_like(xr_c)
        xr_r, g_r, c_r = xr_c.clone().requires_grad_(True), torch.tensor(0.85, device=dev, requires_grad=True), torch.tensor(-6.0, device=dev, requires_grad=True)
        xr_t, g_t, c_t = xr_c.clone().requires_grad_(True), torch.tensor(0.85, device=dev, requires_grad=True), torch.tensor(-6.0, device=dev, requires_grad=True)
        with torch.enable_grad():
            yr_r = rsln_ref(xr_r, g_r, c_r, 1e-7); (yr_r * gr_c).sum().backward()
            yr_t = _RSLNTritonFn.apply(xr_t, g_t, c_t, 1e-7); (yr_t * gr_c).sum().backward()
        yr_d = (yr_r - yr_t).abs().max().item()
        dx_rel = (xr_r.grad - xr_t.grad).abs().max().item() / max(1.0, xr_r.grad.abs().max().item())
        dg_rel = (g_r.grad - g_t.grad).abs().item() / max(1.0, g_r.grad.abs().item())
        dc_rel = (c_r.grad - c_t.grad).abs().item() / max(1.0, c_r.grad.abs().item())
        rsln_d = max(yr_d, dx_rel, dg_rel, dc_rel)
        assert rsln_d < 2e-5, f"Triton RSLN fail: y={yr_d:.2e} dx_rel={dx_rel:.2e} dg_rel={dg_rel:.2e} dc_rel={dc_rel:.2e}"

        # 10c. Triton causal_ema_prev fwd/bwd parity
        xe_c = torch.randn(3, 37, 128, device=dev)
        ge_c = torch.randn_like(xe_c)
        xe_r, rh_r = xe_c.clone().requires_grad_(True), torch.tensor(0.73, device=dev, requires_grad=True)
        xe_t, rh_t = xe_c.clone().requires_grad_(True), torch.tensor(0.73, device=dev, requires_grad=True)
        with torch.enable_grad():
            ye_r = causal_ema_prev_ref(xe_r, rh_r); (ye_r * ge_c).sum().backward()
            ye_t = causal_ema_prev(xe_t, rh_t); (ye_t * ge_c).sum().backward()
        ema_y = (ye_r - ye_t).abs().max().item()
        ema_dx = (xe_r.grad - xe_t.grad).abs().max().item() / max(1.0, xe_r.grad.abs().max().item())
        ema_dr = (rh_r.grad - rh_t.grad).abs().item() / max(1.0, rh_r.grad.abs().item())
        ema_d = max(ema_y, ema_dx, ema_dr)
        assert ema_d < 5e-5, f"Triton EMA fail: y={ema_y:.2e} dx_rel={ema_dx:.2e} dr_rel={ema_dr:.2e}"

        # 10d. Triton Laplace1DBank fwd/bwd parity
        lap_m = Laplace1DBank(128).to(dev)
        xl_c = torch.randn(2, 37, 128, device=dev)
        gl_c = torch.randn_like(xl_c)
        xl_r, xl_t = xl_c.clone().requires_grad_(True), xl_c.clone().requires_grad_(True)
        with torch.enable_grad():
            lap_m.zero_grad(); yl_r = lap_m.forward_ref(xl_r); (yl_r * gl_c).sum().backward()
            ga_r, gw_r, gm_r = lap_m.a_raw.grad.clone(), lap_m.w.grad.clone(), lap_m.mix.grad.clone()
            lap_m.zero_grad(); yl_t = lap_m(xl_t); (yl_t * gl_c).sum().backward()
        lap_y = (yl_r - yl_t).abs().max().item()
        lap_dx = (xl_r.grad - xl_t.grad).abs().max().item() / max(1.0, xl_r.grad.abs().max().item())
        lap_ga = (ga_r - lap_m.a_raw.grad).abs().max().item() / max(1.0, ga_r.abs().max().item())
        lap_gw = (gw_r - lap_m.w.grad).abs().max().item() / max(1.0, gw_r.abs().max().item())
        lap_gm = (gm_r - lap_m.mix.grad).abs().max().item() / max(1.0, gm_r.abs().max().item())
        lap_d = max(lap_y, lap_dx, lap_ga, lap_gw, lap_gm)
        assert lap_d < 1e-4, f"Triton Laplace1D fail: y={lap_y:.2e} dx_rel={lap_dx:.2e} ga={lap_ga:.2e} gw={lap_gw:.2e} gm={lap_gm:.2e}"

        # 10f. Sloane v0.5 Triton Householder-Delta + Local-Givens forward & backward parity
        sk_c = F.normalize(torch.randn(2, 4, 48, 16, device="cuda"), dim=-1)
        sv_c = torch.randn(2, 4, 48, 16, device="cuda")
        sq_c = torch.randn(2, 4, 48, 16, device="cuda")
        sa_c = torch.sigmoid(torch.randn(2, 4, 48, device="cuda") + 2.0)
        sb_c = 2.0 * torch.sigmoid(torch.randn(2, 4, 48, device="cuda"))
        sg_c = torch.sigmoid(torch.randn(2, 4, 48, device="cuda"))
        sgy_c = torch.randn(2, 4, 48, 16, device="cuda")
        with torch.enable_grad():
            sk_r, sv_r, sq_r = sk_c.clone().requires_grad_(True), sv_c.clone().requires_grad_(True), sq_c.clone().requires_grad_(True)
            sa_r, sb_r, sg_r = sa_c.clone().requires_grad_(True), sb_c.clone().requires_grad_(True), sg_c.clone().requires_grad_(True)
            sy_r = _sloane_hdelta_wy_ref(sk_r, sv_r, sq_r, sa_r, sb_r, sg_r, chunk=16)
            (sy_r * sgy_c).sum().backward()

            sk_t, sv_t, sq_t = sk_c.clone().requires_grad_(True), sv_c.clone().requires_grad_(True), sq_c.clone().requires_grad_(True)
            sa_t, sb_t, sg_t = sa_c.clone().requires_grad_(True), sb_c.clone().requires_grad_(True), sg_c.clone().requires_grad_(True)
            sy_t = sloane_hdelta_scan(sk_t, sv_t, sq_t, sa_t, sb_t, sg_t, chunk=16)
            (sy_t * sgy_c).sum().backward()
        shd_fwd = (sy_r - sy_t).abs().max().item()
        shd_bwd = max(
            (sk_r.grad - sk_t.grad).abs().max().item() / max(1.0, sk_r.grad.abs().max().item()),
            (sv_r.grad - sv_t.grad).abs().max().item() / max(1.0, sv_r.grad.abs().max().item()),
            (sq_r.grad - sq_t.grad).abs().max().item() / max(1.0, sq_r.grad.abs().max().item()),
            (sa_r.grad - sa_t.grad).abs().max().item() / max(1.0, sa_r.grad.abs().max().item()),
            (sb_r.grad - sb_t.grad).abs().max().item() / max(1.0, sb_r.grad.abs().max().item()),
            (sg_r.grad - sg_t.grad).abs().max().item() / max(1.0, sg_r.grad.abs().max().item()),
        )
        assert shd_fwd < 1e-4 and shd_bwd < 1e-3, f"Sloane HDelta Triton fail: fwd={shd_fwd:.2e} bwd={shd_bwd:.2e}"

        gx_c = torch.randn(8, 384, device="cuda")
        gth_c = torch.randn(2, 192, device="cuda") * 0.3
        ggu_c = torch.randn(2, 192, device="cuda") * 0.2
        ggv_c = torch.randn(2, 192, device="cuda") * 0.2
        ggsc_c = torch.randn(384, device="cuda") * 0.1
        ggy_c = torch.randn(8, 384, device="cuda")
        with torch.enable_grad():
            gx_r, gth_r, ggu_r, ggv_r, ggsc_r = [t.clone().requires_grad_(True) for t in (gx_c, gth_c, ggu_c, ggv_c, ggsc_c)]
            gy_r = sloane_givens2_ref(gx_r, gth_r, ggu_r, ggv_r, ggsc_r)
            (gy_r * ggy_c).sum().backward()
            gx_t, gth_t, ggu_t, ggv_t, ggsc_t = [t.clone().requires_grad_(True) for t in (gx_c, gth_c, ggu_c, ggv_c, ggsc_c)]
            gy_t = sloane_givens2(gx_t, gth_t, ggu_t, ggv_t, ggsc_t)
            (gy_t * ggy_c).sum().backward()
        sgiv_fwd = (gy_r - gy_t).abs().max().item()
        sgiv_bwd = max(
            (gx_r.grad - gx_t.grad).abs().max().item() / max(1.0, gx_r.grad.abs().max().item()),
            (gth_r.grad - gth_t.grad).abs().max().item() / max(1.0, gth_r.grad.abs().max().item()),
            (ggu_r.grad - ggu_t.grad).abs().max().item() / max(1.0, ggu_r.grad.abs().max().item()),
            (ggv_r.grad - ggv_t.grad).abs().max().item() / max(1.0, ggv_r.grad.abs().max().item()),
            (ggsc_r.grad - ggsc_t.grad).abs().max().item() / max(1.0, ggsc_r.grad.abs().max().item()),
        )
        assert sgiv_fwd < 1e-5 and sgiv_bwd < 1e-4, f"Sloane Givens2 Triton fail: fwd={sgiv_fwd:.2e} bwd={sgiv_bwd:.2e}"

        print(
            f"  [Check 10] Triton CUDA (KHL/RSLN/EMA/Lap/Sloane): "
            f"khl=({max_fwd:.2e},{max_bwd:.2e}) rsln_rel={rsln_d:.2e} ema_rel={ema_d:.2e} lap_rel={lap_d:.2e} "
            f"sloane_hd=({shd_fwd:.2e},{shd_bwd:.2e}) giv2=({sgiv_fwd:.2e},{sgiv_bwd:.2e}) PASS"
        )
    else:
        print(f"  [Check 10] Triton CUDA (KHL/RSLN/EMA/Lap)     : SKIPPED (cuda={torch.cuda.is_available()}, triton={HAS_TRITON})")

    # 10e. Claire RF-LM T=256 chunk=32 finiteness & gradient check (guards T4 FP16 exp overflow)
    with torch.enable_grad():
        _, _, _, rf_m = build_variant("rf_lm", chunk=32)
        rf_x = torch.randint(0, 256, (2, 256))
        rf_y = torch.randint(0, 256, (2, 256))
        rf_lg, _ = rf_m(rf_x)
        assert torch.isfinite(rf_lg).all().item(), "rf_lm T=256 produced non-finite logits!"
        F.cross_entropy(rf_lg.reshape(-1, 256), rf_y.reshape(-1)).backward()
        assert all(torch.isfinite(p.grad).all().item() for p in rf_m.parameters() if p.grad is not None), "rf_lm T=256 non-finite grad!"
    print("  [Check 10e] Claire RF-LM (T=256, chunk=32)    : FP32 masked-exp finiteness & grads PASS")


    # 9. All models: params, exact formula == live allocated State(1x/4x/4K), step-1 CE ~ 5.545, finite grads
    print(f"\n  {'Key':<17} | {'Display Name':<22} | {'Group':<10} | {'Params':>10} | {'St(1x)':>8} | {'St(4x)':>9} | {'St(4K)':>9} | {'Alloc':>5} | {'CE1':>5} | {'Grad':>4}")
    print("  " + "-" * 124)
    toks = torch.randint(0, 256, (2, 16))
    tgts = torch.randint(0, 256, (2, 16))
    for k, disp, grp, _, _, _, _ in MODEL_SPECS:
        with torch.enable_grad():
            _, _, _, model = build_variant(k)
            n_p = sum(p.numel() for p in model.parameters())
            logits, gm = model(toks)
            ce = F.cross_entropy(logits.reshape(-1, 256), tgts.reshape(-1))
            (ce + 0.01 * gm).backward()
            grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
            alloc_ok = all(
                model.state_bytes(L) == model.allocate_state_tensors_bytes(L)
                for L in (256, 1024, 4096)
            )
            st1 = model.state_bytes(256) / 1024.0
            st4 = model.state_bytes(1024) / 1024.0
            st4k = model.state_bytes(4096) / 1024.0
            print(
                f"  {k:<17} | {disp:<22} | {grp:<10} | {n_p:>10,} | {st1:>6.1f}KB | {st4:>7.1f}KB | "
                f"{st4k:>7.1f}KB | {'OK' if alloc_ok else 'FAIL':>5} | {ce.item():>5.2f} | {'OK' if grads_ok else 'FAIL':>4}"
            )
            assert grads_ok and alloc_ok and 4.5 < ce.item() < 6.5

    print(f"\n  [Check 9] Exact State(4x = 1024) Formula & Allocation Accounting (all {len(MODEL_SPECS)} models):")
    for k, disp, _, _, _, _, _ in MODEL_SPECS:
        _, _, _, m = build_variant(k)
        acc = m.state_accounting(1024)
        print(f"    {k:<17} ({acc['scaling']:>4}, {acc['total_kb']:>8.1f} KB @4x): {acc['formula']}")
    print(f"\n[ALL {len(MODEL_SPECS)} MODELS, 8 KERNEL CHECKS & LIVE STATE ALLOCATION ACCOUNTING PASSED]")


# ============================================================================
# EXACT PAIRED STATISTICAL SIGNIFICANCE (ZERO SCIPY DEPENDENCY)
# ============================================================================
def _betacf(a: float, b: float, x: float) -> float:
    max_it, eps, fpmin = 200, 3.0e-12, 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_ttest_stats(vals_a: List[float], vals_b: List[float]) -> dict:
    """Exact paired two-sided Student t-test & Cohen's d_z for (A - B) across matched seeds.
    For BPB (lower=better), negative mean_diff and wins_a > n/2 mean A beats B.
    """
    n = min(len(vals_a), len(vals_b))
    if n < 2:
        d0 = (vals_a[0] - vals_b[0]) if n == 1 else 0.0
        return {"n": n, "mean_diff": d0, "std_diff": 0.0, "ci95": 0.0, "cohen_dz": 0.0, "t_stat": 0.0, "p_two_sided": 1.0, "wins": int(d0 < 0.0)}
    diffs = [vals_a[i] - vals_b[i] for i in range(n)]
    mu = sum(diffs) / n
    var = sum((d - mu) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    wins = sum(1 for d in diffs if d < 0.0)
    tcrit = T_CRIT_95.get(n, 1.96)
    ci95 = tcrit * sd / math.sqrt(n)
    if sd < 1e-12:
        t_stat = 0.0 if abs(mu) < 1e-12 else math.copysign(1e6, mu)
        p_val = 1.0 if abs(mu) < 1e-12 else 0.0
        dz = 0.0 if abs(mu) < 1e-12 else math.copysign(99.0, mu)
    else:
        t_stat = mu / (sd / math.sqrt(n))
        df = n - 1
        x = df / (df + t_stat * t_stat)
        p_val = _betainc(0.5 * df, 0.5, x)
        dz = mu / sd
    return {
        "n": n, "mean_diff": round(mu, 4), "std_diff": round(sd, 4),
        "ci95": round(ci95, 4), "cohen_dz": round(dz, 3),
        "t_stat": round(t_stat, 3), "p_two_sided": round(p_val, 6), "wins": wins,
    }


# ============================================================================
# RIGOROUS 6-AREA EVALUATION SUITE (STRICT LONG-CONTEXT + HELD-OUT GEN AUDIT)
# ============================================================================
@torch.no_grad()
def eval_same_targets_bpb(
    model: nn.Module, data: torch.Tensor, ctx_len: int, score_len: int,
    n_windows: int, batch_size: int, device: torch.device,
    max_prefix: int = 2048, use_amp: bool = True, shuffle_prefix: bool = False,
) -> Tuple[float, str, int, int, bool]:
    """Strict, auditable matched-target evaluation across 1x/2x/4x/8x context lengths.
    Guarantees:
      1. Exact same held-out target bytes at every length (verified by SHA-256 hash).
      2. Strictly independent non-overlapping sequences (stride >= max_prefix + score_len when corpus allows).
      3. Strict zero-state reset per independent window (every batch calls fresh model(x) from zero state).
      4. Optional `shuffle_prefix=True` causal control: replaces only the distant `ctx_len` prefix bytes
         with an unrelated validation span while preserving the identical scored target bytes!
    Returns: (bpb, target_sha256_hex16, n_windows_scored, stride, non_overlapping)
    """
    model.eval()
    usable = len(data) - max_prefix - score_len - 2
    full_stride = max_prefix + score_len
    if usable >= max(1, n_windows) * full_stride:
        stride = full_stride
        non_overlapping = True
    else:
        stride = max(score_len, usable // max(1, n_windows))
        non_overlapping = stride >= full_stride
    anchors = [max_prefix + w * stride for w in range(n_windows)]
    anchors = [a for a in anchors if a + score_len < len(data)]

    total_nll, total_toks = 0.0, 0
    sha = hashlib.sha256()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    half_shift = max(full_stride * 2, len(data) // 2)

    for i in range(0, len(anchors), batch_size):
        batch_a = anchors[i : i + batch_size]
        ys = [data[a : a + score_len] for a in batch_a]
        xs = []
        for a in batch_a:
            if shuffle_prefix and ctx_len > 0:
                alt = (a + half_shift) % max(1, len(data) - ctx_len - 2)
                pfx = data[alt : alt + ctx_len]
                tail = data[a - 1 : a + score_len - 1]
                xs.append(torch.cat([pfx, tail], dim=0))
            else:
                xs.append(data[a - ctx_len - 1 : a + score_len - 1])
        for y_seq in ys:
            sha.update(bytes(y_seq.tolist()))
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, _ = model(x)
        pred = logits[:, -score_len:, :].float()
        loss = F.cross_entropy(pred.reshape(-1, pred.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()

    bpb = (total_nll / max(1, total_toks)) / math.log(2.0)
    return bpb, sha.hexdigest()[:16], len(anchors), stride, non_overlapping


@torch.no_grad()
def eval_incontext_copy_gain(model: nn.Module, va_data: torch.Tensor, gaps: Tuple[int, ...] = (64, 256, 512),
                             span_len: int = 64, n_eps: int = 16, batch_size: int = 8,
                             device: torch.device = torch.device("cpu"), use_amp: bool = True) -> Dict[int, float]:
    """Test Area 4 — In-Context Associative Copy / Recall Gain on Real Unseen English Text."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    results: Dict[int, float] = {}
    stride = max(span_len + 1024, (len(va_data) - 4096) // max(1, n_eps))

    for gap in gaps:
        nll1, nll2, cnt = 0.0, 0.0, 0
        xs, ys = [], []
        for e in range(n_eps):
            p_span = (2048 + e * stride) % max(1, len(va_data) - span_len - 2)
            p_dist = (p_span + 1536) % max(1, len(va_data) - gap - 2)
            seq = torch.cat([
                va_data[p_span : p_span + span_len],
                va_data[p_dist : p_dist + gap],
                va_data[p_span : p_span + span_len],
            ])
            xs.append(seq[:-1])
            ys.append(seq[1:])
        for i in range(0, len(xs), batch_size):
            xb = torch.stack(xs[i : i + batch_size]).to(device)
            yb = torch.stack(ys[i : i + batch_size]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                logits, _ = model(xb)
            lf = logits.float()
            s1, e1 = span_len // 2 - 1, span_len - 1
            s2, e2 = span_len + gap + span_len // 2 - 1, 2 * span_len + gap - 1
            nll1 += F.cross_entropy(lf[:, s1:e1, :].reshape(-1, lf.size(-1)), yb[:, s1:e1].reshape(-1), reduction="sum").item()
            nll2 += F.cross_entropy(lf[:, s2:e2, :].reshape(-1, lf.size(-1)), yb[:, s2:e2].reshape(-1), reduction="sum").item()
            cnt += yb[:, s1:e1].numel()
        bpb1 = (nll1 / max(1, cnt)) / math.log(2.0)
        bpb2 = (nll2 / max(1, cnt)) / math.log(2.0)
        results[gap] = bpb1 - bpb2
    return results


@torch.no_grad()
def measure_infer_ms_per_tok(model: nn.Module, seq_len: int, device: torch.device, use_amp: bool = True) -> float:
    """Test Area 5 — Prefill/forward latency (ms per token at batch=1, seq_len)."""
    model.eval()
    x = torch.randint(0, 256, (1, seq_len), device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 3
    for _ in range(iters):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    el_ms = 1000.0 * (time.perf_counter() - t0) / iters
    return el_ms / seq_len


def build_english_vocab(tr_data: torch.Tensor) -> set:
    raw = bytes(tr_data[: min(len(tr_data), 2_000_000)].tolist()).decode("utf-8", errors="ignore")
    return {w.lower() for w in re.findall(r"[A-Za-z]{2,}", raw)}


def extract_heldout_prompts(va_data: torch.Tensor, n_heldout: int = 4, prompt_len: int = 128) -> List[Tuple[str, str]]:
    """Extracts deterministic unseen prompts from the tail of valid.txt (disjoint from scored eval windows)."""
    prompts: List[Tuple[str, str]] = [
        ("open_science", "The history of science shows that "),
        ("open_century", "In the early twentieth century, "),
    ]
    tail_start = max(0, len(va_data) - 16_384)
    tail_text = bytes(va_data[tail_start:].tolist()).decode("utf-8", errors="ignore")
    paras = [p.strip() for p in tail_text.split("\n") if len(p.strip()) >= prompt_len + 64 and not p.strip().startswith("=")]
    for idx in range(min(n_heldout, len(paras))):
        p_txt = paras[idx][:prompt_len]
        # Cleanly end at word boundary if possible
        sp = p_txt.rfind(" ")
        if sp > prompt_len // 2:
            p_txt = p_txt[: sp + 1]
        prompts.append((f"heldout_val_{idx+1}", p_txt))
    return prompts


@torch.no_grad()
def generate_text(
    model: nn.Module, prompt: str, gen_len: int, device: torch.device,
    temperature: float = 0.8, top_p: float = 0.9,
) -> str:
    """Nucleus (top-p) byte generation for clean qualitative & quantitative audits."""
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    for _ in range(gen_len):
        logits, _ = model(toks[:, -512:])
        lg = logits[0, -1, :].float() / max(1e-5, temperature)
        probs = F.softmax(lg, dim=-1)
        if 0.0 < top_p < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(s_probs, dim=-1)
            mask = cdf - s_probs > top_p
            s_probs = s_probs.masked_fill(mask, 0.0)
            s_probs = s_probs / s_probs.sum().clamp(min=1e-9)
            nxt = s_idx[torch.multinomial(s_probs, num_samples=1)]
        else:
            nxt = torch.multinomial(probs, num_samples=1)
        toks = torch.cat([toks, nxt.unsqueeze(0)], dim=1)
    return bytes(toks[0].tolist()).decode("utf-8", errors="replace")


@torch.no_grad()
def generate_batch(
    model: nn.Module, prompts: List[str], gen_len: int, device: torch.device,
    temperature: float = 0.8, top_p: float = 0.9, use_amp: bool = True,
) -> List[str]:
    """Batched nucleus (top-p) byte generation: runs all prompts in parallel (~6x faster on GPU)."""
    model.eval()
    raws = [list(p.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")] for p in prompts]
    max_p = max(len(r) for r in raws)
    # Left-pad shorter prompts with space so all prompts align at the final generation position
    padded = [[32] * (max_p - len(r)) + r for r in raws]
    toks = torch.tensor(padded, dtype=torch.long, device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for _ in range(gen_len):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, _ = model(toks[:, -512:])
        lg = logits[:, -1, :].float() / max(1e-5, temperature)
        probs = F.softmax(lg, dim=-1)
        if 0.0 < top_p < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(s_probs, dim=-1)
            mask = cdf - s_probs > top_p
            s_probs = s_probs.masked_fill(mask, 0.0)
            s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            picked = torch.multinomial(s_probs, num_samples=1)
            nxt = torch.gather(s_idx, -1, picked)
        else:
            nxt = torch.multinomial(probs, num_samples=1)
        toks = torch.cat([toks, nxt], dim=1)

    out_conts = []
    for i in range(len(prompts)):
        cont_bytes = bytes(toks[i, max_p:].tolist()).decode("utf-8", errors="replace")
        out_conts.append(cont_bytes)
    return out_conts


@torch.no_grad()
def eval_generation_quality(
    model: nn.Module, prompts: List[Tuple[str, str]], vocab_set: set,
    gen_len: int, device: torch.device, seed: int, use_amp: bool = True,
) -> Tuple[dict, List[Tuple[str, str, str]]]:
    """Test Area 6 — Held-Out Qualitative + Quantitative Generation Audit (batched on GPU)."""
    torch.manual_seed(seed + 100_000)
    labels = [p[0] for p in prompts]
    p_texts = [p[1] for p in prompts]
    conts = generate_batch(model, p_texts, gen_len, device, temperature=0.8, top_p=0.9, use_amp=use_amp)

    transcripts: List[Tuple[str, str, str]] = []
    tot_words, hit_words = 0, 0
    tot_4g, uniq_4g_set = 0, set()
    tot_chars, ascii_chars = 0, 0

    for label, prompt, cont in zip(labels, p_texts, conts):
        transcripts.append((label, prompt, cont))
        words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", cont)]
        tot_words += len(words)
        hit_words += sum(1 for w in words if w in vocab_set)
        if len(words) >= 4:
            grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            tot_4g += len(grams)
            uniq_4g_set.update(grams)
        tot_chars += len(cont)
        ascii_chars += sum(1 for ch in cont if (32 <= ord(ch) <= 126) or ch in ("\n", "\t"))

    distinct_4 = (len(uniq_4g_set) / tot_4g) if tot_4g > 0 else 0.0
    metrics = {
        "vocab_hit_rate": round(hit_words / max(1, tot_words), 4),
        "distinct_4": round(distinct_4, 4),
        "rep_4_rate": round(max(0.0, 1.0 - distinct_4), 4) if tot_4g > 0 else 0.0,
        "ascii_rate": round(ascii_chars / max(1, tot_chars), 4),
        "n_prompts": len(prompts),
        "gen_bytes_per_prompt": gen_len,
    }
    return metrics, transcripts


# ============================================================================
# OPTIMIZER (STANDARD ADAMW vs GEO-ADAMW v1 / P4 FOR khl_v3_rsln_p4)
# ============================================================================
GEO_PARAM_SUFFIXES = (
    ".n1.g", ".n1.c", ".n2.g", ".n2.c",
    ".norm_f.g", ".norm_f.c",
    ".g_lam.bias", ".g_w.bias", ".g_gam.bias", ".g_tau.bias",
    ".rho_raw", ".s0",
    ".lap.a_raw", ".lap.w", ".lap.mix",
    ".alpha1", ".alpha2", ".b_r",
)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.05) -> torch.optim.Optimizer:
    """Standard AdamW for all baseline models; Geo-AdamW v1 (P4: 3x LR, 0 WD on
    RSLN scalars, gate biases, rho_raw, s0, and Laplace poles/mix) for khl_v3_rsln_p4."""
    if not getattr(model, "use_geo_adamw", False):
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    base_params, geo_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("norm_f.g", "norm_f.c") or name.endswith(GEO_PARAM_SUFFIXES):
            geo_params.append(p)
        else:
            base_params.append(p)
    assert len(geo_params) > 0, "Geo-AdamW enabled but matched 0 geometric parameters"
    return torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr, "weight_decay": weight_decay, "lr_scale": 1.0},
            {"params": geo_params, "lr": lr * 3.0, "weight_decay": 0.0, "lr_scale": 3.0},
        ]
    )


# ============================================================================
# TRAINING LOOP (WARMUP + COSINE + FULL LEARNING CURVES + 6-AREA AUDIT)
# ============================================================================
def run_one(
    key: str, name: str, builder, tr_data: torch.Tensor, va_data: torch.Tensor,
    ood_data: Optional[torch.Tensor], vocab_set: set, gen_prompts: List[Tuple[str, str]],
    mode: str, budget_sec: float, max_steps: int, eval_every: int, warmup_frac: float,
    batch_size: int, t_train: int, lr: float, seed: int, device: torch.device,
    use_amp: bool, do_compile: bool, n_val_win: int = 32, gen_len: int = 400,
    run_gen_audit: bool = True,
):
    print(f"[Model] START build name={name} key={key} seed={seed} device={device}", flush=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    raw_model = builder().to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"[Model] READY name={name} params={n_params:,}; preparing training", flush=True)
    model = raw_model
    if do_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
        except Exception as exc:
            print(f"  [Warn] torch.compile skipped ({exc})")

    opt = make_optimizer(raw_model, lr=lr, weight_decay=0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    if do_compile and device.type == "cuda":
        with torch.no_grad():
            xw = torch.randint(0, 256, (batch_size, t_train), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _ = model(xw)
        torch.cuda.synchronize()

    t_start = time.time()
    log_interval = max(15.0, budget_sec / 6.0)
    next_log = t_start + log_interval
    step = 0
    toks_seen = 0
    step1_ce = 0.0
    last_tr_bpb = 0.0
    best_val_bpb = 99.0
    best_val_step = 0
    best_state_dict = None
    curve: List[dict] = []

    while True:
        step += 1
        model.train()
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,))
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)

        el = time.time() - t_start
        prog = min(1.0, (el / max(1.0, budget_sec)) if mode == "same_time" else ((step - 1) / max(1, max_steps - 1)))
        if warmup_frac > 0.0 and prog < warmup_frac:
            cur_lr = lr * max(0.05, prog / warmup_frac)
        else:
            cos_p = (prog - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cos_p))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, g_mean = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            lam = (0.010 * prog) if raw_model.use_organ_b else (0.010 if getattr(raw_model, "use_aux_balance", False) else 0.0)
            loss = ce + lam * g_mean
        if step == 1:
            step1_ce = ce.item()
        last_tr_bpb = ce.item() / math.log(2.0)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        toks_seen += batch_size * t_train

        now = time.time()
        done = ((now - t_start) >= budget_sec) if mode == "same_time" else (step >= max_steps)
        should_log = (step == 1) or done or ((now >= next_log) if mode == "same_time" else (step % eval_every == 0))
        if should_log:
            print(f"[Train] {name} seed={seed}: validation starting at step={step}, elapsed={now-t_start:.1f}s", flush=True)
            va_bpb, _, _, _, _ = eval_same_targets_bpb(
                raw_model, va_data, 0, t_train, min(16, n_val_win), max(1, batch_size // 2), device,
                max_prefix=t_train * 8, use_amp=use_amp,
            )
            if va_bpb < best_val_bpb:
                best_val_bpb = va_bpb
                best_val_step = step
                best_state_dict = {pn: pt.detach().cpu().clone() for pn, pt in raw_model.state_dict().items()}
            curve.append({
                "step": step, "secs": round(now - t_start, 2), "tokens": toks_seen,
                "lr": round(cur_lr, 6), "tr_bpb": round(last_tr_bpb, 4), "val_bpb": round(va_bpb, 4),
            })
            print(
                f"  [{name:<21} s={seed}] t={now-t_start:5.1f}s | step={step:4d} | "
                f"ce={ce.item():.3f} | trBPB={last_tr_bpb:.3f} | vBPB={va_bpb:.3f} | "
                f"{toks_seen/max(1e-6,now-t_start):,.0f} tok/s",
                flush=True,
            )
            next_log = now + log_interval
        if done:
            break

    train_secs = max(1e-6, time.time() - t_start)
    tps = toks_seen / train_secs

    # --- AREA 1 & 2: STRICT LONG-CONTEXT AUDIT (SHA-256 VERIFIED + INDEPENDENT WINDOWS + 4x SHUFFLED CONTROL) ---
    eval_bs = max(1, batch_size // 2)
    max_pfx = t_train * 8
    wt2_bpb: Dict[int, float] = {}
    wt2_hashes: Dict[int, str] = {}
    n_win_actual, stride_actual, non_ov_actual = 0, 0, False
    for mult in (1, 2, 4, 8):
        L = t_train * mult
        prefix = L - t_train
        bs_m = max(1, eval_bs // (2 if mult >= 8 else 1))
        bpb_m, h_m, nw_m, st_m, nov_m = eval_same_targets_bpb(
            raw_model, va_data, prefix, t_train, n_val_win, bs_m, device, max_prefix=max_pfx, use_amp=use_amp
        )
        wt2_bpb[L] = bpb_m
        wt2_hashes[L] = h_m
        n_win_actual, stride_actual, non_ov_actual = nw_m, st_m, nov_m

    # Causal prefix control: exact same scored targets, unrelated 3x prefix at 4x context
    bpb_4x_shuf, h_shuf, _, _, _ = eval_same_targets_bpb(
        raw_model, va_data, t_train * 3, t_train, n_val_win, eval_bs, device,
        max_prefix=max_pfx, use_amp=use_amp, shuffle_prefix=True,
    )
    assert len(set(wt2_hashes.values())) == 1 and h_shuf == wt2_hashes[t_train], (
        f"Target hash mismatch across context lengths: {wt2_hashes} vs shuf={h_shuf}"
    )
    prefix_benefit_4x = bpb_4x_shuf - wt2_bpb[t_train * 4]

    # --- AREA 3: CROSS-DOMAIN UNSEEN BOOKS ZERO-SHOT ---
    ood_bpb: Dict[int, float] = {}
    ood_hash = ""
    if ood_data is not None and len(ood_data) > max_pfx + t_train * 4:
        o_hashes = set()
        for mult in (1, 4):
            L = t_train * mult
            ob, oh, _, _, _ = eval_same_targets_bpb(
                raw_model, ood_data, L - t_train, t_train, n_val_win, eval_bs, device, max_prefix=max_pfx, use_amp=use_amp
            )
            ood_bpb[L] = ob
            o_hashes.add(oh)
        assert len(o_hashes) == 1
        ood_hash = next(iter(o_hashes))

    # --- AREA 4: IN-CONTEXT ASSOCIATIVE COPY GAIN ---
    copy_gaps = (64, 256, 512) if t_train >= 128 else (16, 32)
    copy_gain = eval_incontext_copy_gain(
        raw_model, va_data, gaps=copy_gaps, span_len=min(64, t_train // 2),
        n_eps=16, batch_size=eval_bs, device=device, use_amp=use_amp,
    )

    # --- AREA 5: EXACT STATE ACCOUNTING & LATENCY ---
    lat_1x = measure_infer_ms_per_tok(raw_model, t_train, device, use_amp=use_amp)
    lat_4x = measure_infer_ms_per_tok(raw_model, t_train * 4, device, use_amp=use_amp)
    st_1x = raw_model.state_accounting(t_train)
    st_4x = raw_model.state_accounting(t_train * 4)
    st_8x = raw_model.state_accounting(t_train * 8)
    st_4k = raw_model.state_accounting(4096)

    # --- AREA 6: HELD-OUT QUALITATIVE + QUANTITATIVE GENERATION AUDIT ---
    gen_metrics, transcripts = ({}, [])
    if run_gen_audit and gen_prompts:
        gen_metrics, transcripts = eval_generation_quality(
            raw_model, gen_prompts, vocab_set, gen_len=gen_len, device=device, seed=seed, use_amp=use_amp
        )

    record = {
        "key": key, "name": name, "seed": seed, "params": n_params,
        "steps": step, "tokens": toks_seen, "train_secs": round(train_secs, 2), "tps": round(tps, 1),
        "step1_ce": round(step1_ce, 4), "final_tr_bpb": round(last_tr_bpb, 4),
        "best_val_bpb": round(best_val_bpb, 4),
        "best_val_step": int(best_val_step),
        "gen_gap": round(wt2_bpb[t_train] - last_tr_bpb, 4),
        "curve": curve,
        "eval_audit": {
            "target_sha256_16": wt2_hashes[t_train],
            "n_windows": n_win_actual, "stride": stride_actual,
            "non_overlapping": non_ov_actual, "state_reset": "fresh_zero_per_window",
            "ood_sha256_16": ood_hash,
        },
        "wt2_bpb": {str(k): round(v, 4) for k, v in wt2_bpb.items()},
        "wt2_4x_shuffled_bpb": round(bpb_4x_shuf, 4),
        "prefix_benefit_4x": round(prefix_benefit_4x, 4),
        "delta_4x_1x": round(wt2_bpb[t_train * 4] - wt2_bpb[t_train], 4),
        "delta_8x_1x": round(wt2_bpb[t_train * 8] - wt2_bpb[t_train], 4),
        "ood_bpb": {str(k): round(v, 4) for k, v in ood_bpb.items()},
        "copy_gain": {str(k): round(v, 4) for k, v in copy_gain.items()},
        "state_kb_1x": st_1x["total_kb"],
        "state_kb_4x": st_4x["total_kb"],
        "state_kb_8x": st_8x["total_kb"],
        "state_kb_1k": round(raw_model.state_bytes(1024) / 1024.0, 2),
        "state_kb_4k": st_4k["total_kb"],
        "state_formula_4x": st_4x["formula"],
        "state_scaling": st_4x["scaling"],
        "infer_ms_tok_1x": round(lat_1x, 4),
        "infer_ms_tok_4x": round(lat_4x, 4),
        "gen_quality": gen_metrics,
    }
    return raw_model, record, transcripts, best_state_dict


def select_models(spec: str):
    if spec == "all":
        return list(MODEL_SPECS)
    if spec == "harboria10m":
        # All active Harboria research lines param-matched around ~9.7-9.9M:
        # RoPE + Sloane (+B) + Claire RF-LM + Combo A + Ruby Dense (9.72M) + Ruby Slab (9.73M)
        keep = {"rope_99m", "sloane_v04b", "sloane_v05", "rf_lm", "khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_slab"}
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "foundation10m":
        keep = {"rope_99m", "sloane_v04b_nb", "sloane_v04b", "sloane_v05", "sloane_v05_b", "ruby_v1_hbc", "ruby_v1_hbc_slab", "rf_lm"}
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "ruby_native10m":
        keep = {"rope_99m", "ruby_v1_hbc", "ruby_v1_hbc_slab"}
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "gate10m":
        keep = {"rope_99m", "khl_v3_s", "khl_v3_rsln_p4"}
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "ruby10m":
        keep = {"rope_99m", "khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_slab"}
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "debby":
        return [s for s in MODEL_SPECS if s[2] in ("anchor", "individual", "combined")]
    if spec == "individual":
        return [s for s in MODEL_SPECS if s[2] in ("anchor", "individual")]
    if spec == "combined":
        return [s for s in MODEL_SPECS if s[2] in ("anchor", "combined")]
    if spec == "sloane":
        return [s for s in MODEL_SPECS if s[2] in ("anchor", "sloane")]
    if spec == "fast_gpu":
        keep = {
            "rope_8m", "rope", "rope_99m", "sloane_v04b_nb", "sloane_v04b", "sloane_v05", "sloane_v05_b",
            "laplace_only", "householder_delta", "gdn_d16", "gdn_d32",
            "comb_set", "spec_only", "khl_v4", "rf_lm",
        }
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "finalists":
        keep = {
            "rope_8m", "rope", "rope_99m", "sloane_v04b_nb", "sloane_v04b", "sloane_v05", "sloane_v05_b",
            "laplace_only", "gdn_d16", "gdn_d32", "khl_core", "spec_only",
            "khl_v3_s", "khl_v3_rsln_p4", "ruby_v1_hbc", "ruby_v1_hbc_50", "ruby_v1_hbc_slab",
            "khl_v3_d32", "khl_v4", "khl_hybrid", "khl_specadd", "rf_lm",
        }
        return [s for s in MODEL_SPECS if s[0] in keep]
    wanted = {x.strip() for x in spec.split(",") if x.strip()}
    out = [s for s in MODEL_SPECS if s[0] in wanted]
    if not out:
        raise ValueError(f"No models matched '{spec}'. Valid keys: {', '.join(s[0] for s in MODEL_SPECS)}")
    return out


def mean_std_ci(vals: List[float]) -> Tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mu = sum(vals) / n
    if n == 1:
        return (mu, 0.0, 0.0)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    tcrit = T_CRIT_95.get(n, 1.96)
    return (mu, sd, tcrit * sd / math.sqrt(n))


ROPE_LR_SWEEP_GRID = [2.5e-4, 5.0e-4, 1.0e-3, 2.0e-3]
KHL_LR_SWEEP_GRID = [5.0e-4, 1.0e-3, 1.5e-3]
LR_SWEEP_SEED = 99  # Independent tuning seed (disjoint from DEFAULT_SEEDS)


def _eval_lr_candidate(
    model_key: str,
    lr: float,
    tr_data: torch.Tensor,
    va_data: torch.Tensor,
    steps: int,
    warmup_frac: float,
    batch_size: int,
    t_train: int,
    chunk: int,
    device: torch.device,
    use_amp: bool,
    n_val_win: int,
    seed: int = LR_SWEEP_SEED,
) -> float:
    """Short pre-flight training probe on independent tuning seed for LR fairness selection."""
    candidate_t0 = time.time()
    print(f"[LR-Sweep] START model={model_key} lr={lr:.2e} seed={seed} steps={steps} device={device}", flush=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    data_gen = torch.Generator(device="cpu").manual_seed(seed + 1000003)
    print(f"[LR-Sweep] building {model_key}...", flush=True)
    _, _, _, model = build_variant(model_key, chunk=chunk)
    model = model.to(device)
    print(f"[LR-Sweep] model ready; starting training steps...", flush=True)
    opt = make_optimizer(model, lr=lr, weight_decay=0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    model.train()
    step_t0 = time.time()
    for step in range(1, steps + 1):
        if step == 1:
            print(f"[LR-Sweep] {model_key} lr={lr:.2e}: first forward/backward starting", flush=True)
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,), generator=data_gen)
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)
        prog = (step - 1) / max(1, steps - 1)
        if warmup_frac > 0.0 and prog < warmup_frac:
            cur_lr = lr * max(0.05, prog / warmup_frac)
        else:
            cos_p = (prog - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cos_p))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, g_mean = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            lam = (0.010 * prog) if model.use_organ_b else (0.010 if getattr(model, "use_aux_balance", False) else 0.0)
            loss = ce + lam * g_mean
        if not torch.isfinite(loss):
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return 99.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step == 1 or step % 10 == 0 or step == steps:
            elapsed = time.time() - step_t0
            print(f"[LR-Sweep] {model_key} lr={lr:.2e}: step={step}/{steps} elapsed={elapsed:.1f}s", flush=True)

    print(f"[LR-Sweep] {model_key} lr={lr:.2e}: validation starting (up to {min(16, n_val_win)} windows, prefix={t_train * 8})", flush=True)
    val_bpb, _, _, _, _ = eval_same_targets_bpb(
        model, va_data, 0, t_train, min(16, n_val_win), max(1, batch_size // 2),
        device, max_prefix=t_train * 8, use_amp=use_amp,
    )
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[LR-Sweep] DONE model={model_key} lr={lr:.2e} val_bpb={val_bpb:.4f} total={time.time()-candidate_t0:.1f}s", flush=True)
    return float(val_bpb)


def run_lr_fairness_sweep(
    chosen,
    args,
    tr_data: torch.Tensor,
    va_data: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float, dict]:
    """Run short pre-flight LR fairness tune on independent tuning seed=99.
    Grid: RoPE in {2.5e-4, 5.0e-4, 1.0e-3, 2.0e-3}; KHL in {5.0e-4, 1.0e-3, 1.5e-3}.
    Returns (best_rope_lr, best_hb_lr, report_dict).
    """
    chosen_keys = [s[0] for s in chosen]
    rope_keys = [s[0] for s in chosen if s[6] == "rope"]
    hb_keys = [s[0] for s in chosen if s[6] != "rope"]

    rope_rep = next((k for k in ("rope_99m", "rope", "rope_8m") if k in rope_keys), rope_keys[0] if rope_keys else None)
    hb_rep = next((k for k in ("khl_v3_s", "khl_v3_rsln_p4", "khl_v3_u", "khl_v3_d32") if k in hb_keys),
                  next((k for k in hb_keys if k.startswith("khl")), hb_keys[0] if hb_keys else None))

    sweep_path = os.path.join(args.save_dir, "lr_sweep_seed99.json")
    if args.resume and os.path.exists(sweep_path):
        with open(sweep_path) as f:
            cached = json.load(f)
        if (
            cached.get("seed") == LR_SWEEP_SEED
            and cached.get("steps") == args.lr_sweep_steps
            and cached.get("rope_rep") == rope_rep
            and cached.get("hb_rep") == hb_rep
        ):
            print(
                f"[LR-Sweep RESUME] seed={LR_SWEEP_SEED} | "
                f"RoPE({rope_rep}) best_lr={cached['best_rope_lr']:.2e} | "
                f"KHL({hb_rep}) best_lr={cached['best_hb_lr']:.2e}"
            )
            return float(cached["best_rope_lr"]), float(cached["best_hb_lr"]), cached

    print(
        f"\n==================== PRE-FLIGHT LR FAIRNESS SWEEP (seed={LR_SWEEP_SEED}, steps={args.lr_sweep_steps}) ====================", flush=True
    )
    print(f"[LR-Sweep] representatives: RoPE={rope_rep or 'none'} | KHL/Harboria={hb_rep or 'none'}", flush=True)
    report = {
        "seed": LR_SWEEP_SEED,
        "steps": int(args.lr_sweep_steps),
        "chosen_models": chosen_keys,
        "rope_rep": rope_rep,
        "hb_rep": hb_rep,
        "rope_grid": {},
        "khl_grid": {},
        "best_rope_lr": float(args.rope_lr),
        "best_hb_lr": float(args.hb_lr),
    }

    best_rope_lr = float(args.rope_lr)
    if rope_rep is not None:
        best_val = 999.0
        for lr in ROPE_LR_SWEEP_GRID:
            print(f"[LR-Sweep] launching RoPE candidate {rope_rep} at lr={lr:.2e}", flush=True)
            v = _eval_lr_candidate(
                rope_rep, lr, tr_data, va_data, args.lr_sweep_steps, args.warmup_frac,
                args.batch, args.t_train, args.chunk, device, (not args.no_amp), args.n_val_win,
            )
            report["rope_grid"][f"{lr:.2e}"] = round(v, 4)
            print(f"  [LR-Sweep RoPE | {rope_rep:<12}] lr={lr:.2e} -> val_bpb={v:.4f}", flush=True)
            if v < best_val:
                best_val = v
                best_rope_lr = lr
        report["best_rope_lr"] = best_rope_lr
        print(f"  ==> Selected RoPE LR = {best_rope_lr:.2e} (val_bpb={best_val:.4f})")

    best_hb_lr = float(args.hb_lr)
    if hb_rep is not None:
        best_val = 999.0
        for lr in KHL_LR_SWEEP_GRID:
            print(f"[LR-Sweep] launching KHL/Harboria candidate {hb_rep} at lr={lr:.2e}", flush=True)
            v = _eval_lr_candidate(
                hb_rep, lr, tr_data, va_data, args.lr_sweep_steps, args.warmup_frac,
                args.batch, args.t_train, args.chunk, device, (not args.no_amp), args.n_val_win,
            )
            report["khl_grid"][f"{lr:.2e}"] = round(v, 4)
            print(f"  [LR-Sweep KHL  | {hb_rep:<12}] lr={lr:.2e} -> val_bpb={v:.4f}", flush=True)
            if v < best_val:
                best_val = v
                best_hb_lr = lr
        report["best_hb_lr"] = best_hb_lr
        print(f"  ==> Selected KHL/HB LR = {best_hb_lr:.2e} (val_bpb={best_val:.4f})")

    with open(sweep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  [Saved] Pre-flight LR fairness sweep report -> {sweep_path}\n")
    return best_rope_lr, best_hb_lr, report


ROPE_PER_MODEL_GRID = [2.5e-4, 5.0e-4, 1.0e-3, 1.5e-3, 2.0e-3]
SLOANE_PER_MODEL_GRID = [3.0e-4, 5.0e-4, 7.5e-4, 1.0e-3, 1.5e-3]
CLAIRE_PER_MODEL_GRID = [3.0e-4, 5.0e-4, 7.5e-4, 1.0e-3, 1.5e-3]
DEBBY_RUBY_PER_MODEL_GRID = [3.0e-4, 5.0e-4, 7.5e-4, 1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3]
RUN_CONFIG_SCHEMA = "v2_rsln_hbc_9.7m_fix"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_model_lr_sweep(
    chosen,
    args,
    tr_data: torch.Tensor,
    va_data: torch.Tensor,
    device: torch.device,
    data_fingerprint: Optional[dict] = None,
) -> Dict[str, float]:
    """Tune EVERY selected model independently on held-out seed=99 with strict cache signature."""
    grids: Dict[str, List[float]] = {}
    for item in chosen:
        k = item[0]
        if k in ("rope", "rope_8m", "rope_99m"):
            grids[k] = list(ROPE_PER_MODEL_GRID)
        elif k.startswith("sloane_"):
            grids[k] = list(SLOANE_PER_MODEL_GRID)
        elif k == "rf_lm":
            grids[k] = list(CLAIRE_PER_MODEL_GRID)
        else:
            grids[k] = list(DEBBY_RUBY_PER_MODEL_GRID)

    triton_on = bool(HAS_TRITON and USE_TRITON_KHL and device.type == "cuda")
    signature = {
        "schema": "harboria-model-lr-sweep-v2-rsln-fix",
        "seed": LR_SWEEP_SEED,
        "steps": int(args.lr_sweep_steps),
        "batch": int(args.batch),
        "t_train": int(args.t_train),
        "chunk": int(args.chunk),
        "warmup_frac": float(args.warmup_frac),
        "amp": not args.no_amp,
        "triton": triton_on,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "models": [item[0] for item in chosen],
        "grids": grids,
        "data_fingerprint": data_fingerprint or {},
    }
    cache_path = os.path.join(args.save_dir, "model_lr_sweep_seed99.json")
    os.makedirs(args.save_dir, exist_ok=True)
    report = {"signature": signature, "results": {}, "selected_lrs": {}}
    if args.resume and os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("signature") == signature:
                for ck, cv in (cached.get("results") or {}).items():
                    if isinstance(cv, dict):
                        report["results"][ck] = dict(cv)
                for ck, clr in (cached.get("selected_lrs") or {}).items():
                    cvals = report["results"].get(ck, {})
                    if (
                        isinstance(clr, (int, float))
                        and math.isfinite(float(clr))
                        and cvals
                        and min(float(x) for x in cvals.values()) < 99.0
                    ):
                        report["selected_lrs"][ck] = float(clr)
                if report["selected_lrs"]:
                    print(
                        f"[Model LR Sweep RESUME] Reusing {len(report['selected_lrs'])}/{len(chosen)} completed model sweeps "
                        f"(seed={LR_SWEEP_SEED}): {report['selected_lrs']}",
                        flush=True,
                    )
                if all(item[0] in report["selected_lrs"] for item in chosen):
                    return {item[0]: float(report["selected_lrs"][item[0]]) for item in chosen}
        except (OSError, ValueError, TypeError) as exc:
            print(f"[Model LR Sweep RESUME] Ignoring unreadable cache ({exc}); starting fresh.", flush=True)

    def _save_sweep_cache():
        tmp_path = cache_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp_path, cache_path)

    print(
        f"\n==================== INDEPENDENT PER-MODEL LR SWEEP (seed={LR_SWEEP_SEED}, steps={args.lr_sweep_steps}) ====================",
        flush=True,
    )
    for item in chosen:
        k, disp = item[0], item[1]
        if k in report["selected_lrs"]:
            print(f"\n[LR-Sweep] Skipping {disp} ({k}) — already tuned: lr={report['selected_lrs'][k]:.2e}", flush=True)
            continue
        best_lr, best_val = None, float("inf")
        prev_res = report["results"].get(k, {}) if args.resume else {}
        report["results"][k] = {}
        print(f"\n[LR-Sweep] Tuning {disp} ({k}) on {len(grids[k])} LRs: {grids[k]}", flush=True)
        for lr in grids[k]:
            lr_key = f"{lr:.2e}"
            if lr_key in prev_res and math.isfinite(float(prev_res[lr_key])) and float(prev_res[lr_key]) < 99.0:
                v = float(prev_res[lr_key])
                print(f"  [LR-Sweep {k:<16}] lr={lr:.2e} -> val_bpb={v:.5f} (cached)", flush=True)
            else:
                v = _eval_lr_candidate(
                    k, lr, tr_data, va_data, args.lr_sweep_steps, args.warmup_frac,
                    args.batch, args.t_train, args.chunk, device, (not args.no_amp), args.n_val_win,
                )
                if not math.isfinite(v):
                    v = 99.0
                print(f"  [LR-Sweep {k:<16}] lr={lr:.2e} -> val_bpb={v:.5f}", flush=True)
            report["results"][k][lr_key] = round(v, 5)
            _save_sweep_cache()
            if v < best_val:
                best_val = v
                best_lr = lr
        if best_lr is None or best_val >= 99.0:
            raise RuntimeError(f"All LR candidates failed/diverged for {k}; inspect before training.")
        report["selected_lrs"][k] = float(best_lr)
        _save_sweep_cache()
        print(f"  ==> SELECTED {k}: lr={best_lr:.2e} (val_bpb={best_val:.5f})", flush=True)

    _save_sweep_cache()
    print(f"\n[Model LR Sweep] Saved per-model results -> {cache_path}\n", flush=True)
    return report["selected_lrs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="all",
                    help="all | harboria10m | foundation10m | ruby10m | ruby_native10m | gate10m | debby | individual | combined | sloane | fast_gpu | finalists | comma-separated keys")
    ap.add_argument("--mode", type=str, default="same_time", choices=("same_time", "same_data"))
    ap.add_argument("--budget_sec", type=float, default=300.0, help="Seconds per (model, seed) in same_time mode")
    ap.add_argument("--steps", type=int, default=2000, help="Steps per (model, seed) in same_data mode")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--warmup_frac", type=float, default=0.05, help="Linear LR warmup fraction (important for RoPE)")
    ap.add_argument("--seeds", type=int, default=5, help="Number of independent seeds (5 recommended; supports up to 10+)")
    ap.add_argument("--n_val_win", type=int, default=32, help="Independent non-overlapping long-context windows")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--rope_lr", type=float, default=5.0e-4,
                    help="Fallback RoPE Transformer LR (default 5e-4)")
    ap.add_argument("--hb_lr", type=float, default=1.0e-3,
                    help="Fallback KHL/Harboria/Sloane/Claire LR (default 1e-3)")
    ap.add_argument("--lr_sweep", action="store_true",
                    help="Legacy 2-family pre-flight LR sweep on seed=99 (superseded by --model_lr_sweep)")
    ap.add_argument("--model_lr_sweep", action="store_true",
                    help="Independently tune EVERY selected model (RoPE, Sloane, Claire, Combo A, Ruby HBC, Ruby HBC-Slab) on held-out seed=99")
    ap.add_argument("--lr_sweep_steps", type=int, default=200,
                    help="Steps per LR candidate during pre-flight LR tuning (default 200)")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_triton", action="store_true", help="Disable fused Triton CUDA kernels (KHL-v3, RSLN, EMA, Laplace-1D)")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    ap.add_argument("--resume", action="store_true", help="Skip only completed (model, seed) runs whose config & artifacts match v2 schema")
    ap.add_argument("--skip_ood", action="store_true", help="Skip downloading Project Gutenberg OOD books")
    ap.add_argument("--skip_gen_audit", action="store_true", help="Skip Area 6 held-out generation quality audit")
    ap.add_argument("--gen_all_seeds", action="store_true", help="Run Area 6 generation audit on every seed (default: final seed)")
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="harboria_debby_10m_runs")
    ap.add_argument("--gen_len", type=int, default=400, help="Bytes generated per prompt in Area 6 audit")
    ap.add_argument("--verify", action="store_true", help="Run exact math, param & state allocation verification")
    args = ap.parse_args()

    global USE_TRITON_KHL
    if args.no_triton:
        USE_TRITON_KHL = False

    if args.verify:
        verify_all_models()
        return

    runs_dir = os.path.join(args.save_dir, "runs")
    gen_dir = os.path.join(args.save_dir, "generations")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(gen_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    triton_on = bool(HAS_TRITON and USE_TRITON_KHL and device.type == "cuda")
    print(f"=== Harboria Labs: Publishable {len(MODEL_SPECS)}-Model 10M Investigation Suite ({args.mode}, {device}) ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | AMP={'OFF' if args.no_amp else 'ON'} | compile={args.compile} | Triton(KHL/RSLN/EMA/Lap)={'ON' if triton_on else 'OFF'}")

    tr_path, va_path = (args.train_file, args.val_file) if (args.train_file and args.val_file) else download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)
    data_fp = {"train_sha256": _sha256_file(tr_path), "valid_sha256": _sha256_file(va_path)}
    ood_data = None if args.skip_ood else download_ood_books()
    vocab_set = build_english_vocab(tr_data)
    gen_prompts = extract_heldout_prompts(va_data, n_heldout=4, prompt_len=min(128, max(32, args.t_train // 2)))
    print(f"[Audit] English vocab={len(vocab_set):,} words | Held-out + open gen prompts={len(gen_prompts)} | Seeds={args.seeds}")

    chosen = select_models(args.models)
    model_lrs: Dict[str, float] = {}
    if args.model_lr_sweep:
        model_lrs = run_model_lr_sweep(chosen, args, tr_data, va_data, device, data_fingerprint=data_fp)
    elif args.lr_sweep:
        args.rope_lr, args.hb_lr, _ = run_lr_fairness_sweep(chosen, args, tr_data, va_data, device)
    print(f"[LR Config] per-model={model_lrs if model_lrs else 'OFF'} | RoPE fallback={args.rope_lr:.2e} | HB fallback={args.hb_lr:.2e}", flush=True)
    seeds = DEFAULT_SEEDS[: args.seeds] if args.seeds <= len(DEFAULT_SEEDS) else [42 + 100 * i for i in range(args.seeds)]
    all_records: Dict[str, List[dict]] = {s[0]: [] for s in chosen}

    for seed in seeds:
        print(f"\n==================== SEED {seed} ({len(chosen)} models) ====================")
        for k, disp, grp, _, _, _, lrk in chosen:
            rec_path = os.path.join(runs_dir, f"{k}_s{seed}.json")
            ckpt_path = os.path.join(args.save_dir, f"{k}.pt")
            best_ckpt_path = os.path.join(args.save_dir, f"{k}_best_s{seed}.pt")
            lr = model_lrs.get(k, args.rope_lr if lrk == "rope" else args.hb_lr)
            do_gen = (not args.skip_gen_audit) and (args.gen_all_seeds or seed == seeds[-1])
            run_config = {
                "schema": RUN_CONFIG_SCHEMA,
                "model": k,
                "seed": int(seed),
                "mode": args.mode,
                "budget_sec": float(args.budget_sec) if args.mode == "same_time" else None,
                "steps": int(args.steps) if args.mode == "same_data" else None,
                "eval_every": int(args.eval_every),
                "warmup_frac": float(args.warmup_frac),
                "batch": int(args.batch),
                "t_train": int(args.t_train),
                "lr": float(lr),
                "amp": not args.no_amp,
                "compile": bool(args.compile),
                "triton": triton_on,
                "chunk": int(args.chunk),
                "n_val_win": int(args.n_val_win),
                "run_gen_audit": bool(do_gen),
                "skip_ood": bool(args.skip_ood),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                **data_fp,
            }
            if args.resume and os.path.exists(rec_path):
                with open(rec_path, encoding="utf-8") as f:
                    rec = json.load(f)
                if rec.get("run_config") == run_config and os.path.exists(best_ckpt_path):
                    all_records[k].append(rec)
                    print(f"  [RESUME SKIP] {disp:<21} s={seed} | matching v2 config | T={args.t_train} vBPB={rec['wt2_bpb'][str(args.t_train)]:.3f}")
                    continue
                print(f"  [RESUME RE-RUN] {disp:<21} s={seed} | old/mismatched cache (schema/LR/params/runtime changed)")
            builder = lambda kk=k: build_variant(kk, chunk=args.chunk)[3]
            model, rec, transcripts, best_state_dict = run_one(
                k, disp, builder, tr_data, va_data, ood_data, vocab_set, gen_prompts,
                args.mode, args.budget_sec, args.steps, args.eval_every, args.warmup_frac,
                args.batch, args.t_train, lr, seed, device,
                use_amp=(not args.no_amp), do_compile=args.compile,
                n_val_win=args.n_val_win, gen_len=args.gen_len, run_gen_audit=do_gen,
            )
            rec["group"] = grp
            rec["lr"] = lr
            rec["run_config"] = run_config
            with open(rec_path, "w") as f:
                json.dump(rec, f, indent=2)
            if best_state_dict is not None:
                torch.save(
                    {
                        "state_dict": best_state_dict,
                        "model": k,
                        "seed": seed,
                        "best_step": rec["best_val_step"],
                        "best_val_bpb": rec["best_val_bpb"],
                        "lr": lr,
                    },
                    best_ckpt_path,
                )
            if transcripts:
                with open(os.path.join(gen_dir, f"{k}_s{seed}.txt"), "w", encoding="utf-8") as gf:
                    gf.write(f"=== {disp} ({k}) | seed={seed} | metrics={rec['gen_quality']} ===\n\n")
                    for label, prompt, cont in transcripts:
                        gf.write(f"--- [{label}] ---\n[PROMPT] {prompt}\n[CONTINUATION]\n{cont}\n\n")
            all_records[k].append(rec)
            if seed == seeds[-1]:
                torch.save(model.state_dict(), ckpt_path)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    L1, L2, L4, L8 = str(args.t_train), str(args.t_train * 2), str(args.t_train * 4), str(args.t_train * 8)

    # --- TABLE 1: AREA 1 & 2 (MATCHED-TARGET LM + STRICT LONG-CONTEXT + 4x PREFIX CAUSAL CONTROL) ---
    aud0 = all_records[chosen[0][0]][0]["eval_audit"]
    print("\n" + "=" * 154)
    print(
        f"AREA 1 & 2 — {len(seeds)}-SEED WIKITEXT-2 STRICT LONG-CONTEXT AUDIT "
        f"({args.mode}, T={L1}, n_win={aud0['n_windows']}, non_overlap={aud0['non_overlapping']}, "
        f"state={aud0['state_reset']}, target_sha256={aud0['target_sha256_16']})"
    )
    print("=" * 154)
    print(
        f"{'Model':<22} | {'Group':<10} | {'Params':>9} | {'Stp':>4} | {'State(4x)':>9} | "
        f"{f'T={L1} vBPB':>14} | {f'T={L4} vBPB':>14} | {f'T={L8} vBPB':>14} | {'d(8x-1x)':>8} | {'PfxBen4x':>8} | {'tok/s':>7}"
    )
    print("-" * 154)

    csv_rows, per_seed_rows, state_rows = [], [], []
    for k, disp, grp, _, _, _, _ in chosen:
        recs = all_records[k]
        m1, s1, c1 = mean_std_ci([r["wt2_bpb"][L1] for r in recs])
        m2, s2, c2 = mean_std_ci([r["wt2_bpb"][L2] for r in recs])
        m4, s4, c4 = mean_std_ci([r["wt2_bpb"][L4] for r in recs])
        m8, s8, c8 = mean_std_ci([r["wt2_bpb"][L8] for r in recs])
        d8, _, _ = mean_std_ci([r["delta_8x_1x"] for r in recs])
        pb4, _, _ = mean_std_ci([r["prefix_benefit_4x"] for r in recs])
        stp_m = int(round(sum(r["steps"] for r in recs) / len(recs)))
        tps_m = sum(r["tps"] for r in recs) / len(recs)
        s_m1, s_m4, s_m8 = f"{m1:.3f}+-{s1:.3f}", f"{m4:.3f}+-{s4:.3f}", f"{m8:.3f}+-{s8:.3f}"
        print(
            f"{disp:<22} | {grp:<10} | {recs[0]['params']:>9,} | {stp_m:>4d} | {recs[0]['state_kb_4x']:>7.1f}KB | "
            f"{s_m1:>14} | {s_m4:>14} | {s_m8:>14} | {d8:>+8.3f} | {pb4:>+8.3f} | {tps_m:>7,.0f}"
        )

        # Save every single seed-level row for full transparency
        for r in recs:
            gq = r.get("gen_quality") or {}
            per_seed_rows.append({
                "key": k, "model": disp, "group": grp, "seed": r["seed"], "params": r["params"],
                "lr": r.get("lr", 0.0), "steps": r["steps"], "tokens": r["tokens"], "tps": r["tps"],
                "step1_ce": r["step1_ce"], "final_tr_bpb": r["final_tr_bpb"], "best_val_bpb": r["best_val_bpb"],
                f"wt2_{L1}": r["wt2_bpb"][L1], f"wt2_{L2}": r["wt2_bpb"][L2],
                f"wt2_{L4}": r["wt2_bpb"][L4], f"wt2_{L8}": r["wt2_bpb"][L8],
                "wt2_4x_shuffled": r["wt2_4x_shuffled_bpb"], "prefix_benefit_4x": r["prefix_benefit_4x"],
                "delta_4x_1x": r["delta_4x_1x"], "delta_8x_1x": r["delta_8x_1x"],
                "target_sha256_16": r["eval_audit"]["target_sha256_16"],
                "ood_1x": r["ood_bpb"].get(L1, ""), "ood_4x": r["ood_bpb"].get(L4, ""),
                "gen_vocab_hit": gq.get("vocab_hit_rate", ""), "gen_distinct_4": gq.get("distinct_4", ""),
                "gen_rep_4": gq.get("rep_4_rate", ""),
            })

        state_rows.append({
            "key": k, "model": disp, "group": grp, "params": recs[0]["params"],
            "scaling": recs[0]["state_scaling"],
            "state_kb_1x": recs[0]["state_kb_1x"], "state_kb_4x": recs[0]["state_kb_4x"],
            "state_kb_8x": recs[0]["state_kb_8x"], "state_kb_4k": recs[0]["state_kb_4k"],
            "exact_formula_4x": recs[0]["state_formula_4x"],
        })

        gq_recs = [r["gen_quality"] for r in recs if r.get("gen_quality")]
        row = {
            "key": k, "model": disp, "group": grp, "params": recs[0]["params"], "n_seeds": len(recs),
            "steps_mean": stp_m, "tps_mean": round(tps_m, 1),
            "state_kb_1x": recs[0]["state_kb_1x"], "state_kb_4x": recs[0]["state_kb_4x"],
            "state_kb_8x": recs[0]["state_kb_8x"], "state_kb_4k": recs[0]["state_kb_4k"],
            f"wt2_{L1}_mean": round(m1, 4), f"wt2_{L1}_std": round(s1, 4), f"wt2_{L1}_ci95": round(c1, 4),
            f"wt2_{L2}_mean": round(m2, 4), f"wt2_{L4}_mean": round(m4, 4), f"wt2_{L4}_std": round(s4, 4),
            f"wt2_{L8}_mean": round(m8, 4), f"wt2_{L8}_std": round(s8, 4),
            "delta_8x_1x": round(d8, 4), "prefix_benefit_4x": round(pb4, 4),
            "gen_gap_mean": round(sum(r["gen_gap"] for r in recs) / len(recs), 4),
            "infer_ms_tok_1x": round(sum(r["infer_ms_tok_1x"] for r in recs) / len(recs), 4),
            "infer_ms_tok_4x": round(sum(r["infer_ms_tok_4x"] for r in recs) / len(recs), 4),
            "gen_vocab_hit": round(sum(g["vocab_hit_rate"] for g in gq_recs) / len(gq_recs), 4) if gq_recs else 0.0,
            "gen_distinct_4": round(sum(g["distinct_4"] for g in gq_recs) / len(gq_recs), 4) if gq_recs else 0.0,
            "gen_rep_4": round(sum(g["rep_4_rate"] for g in gq_recs) / len(gq_recs), 4) if gq_recs else 0.0,
        }
        if recs[0]["ood_bpb"]:
            o1, _, _ = mean_std_ci([r["ood_bpb"][L1] for r in recs])
            o4, _, _ = mean_std_ci([r["ood_bpb"][L4] for r in recs])
            row[f"ood_{L1}_mean"], row[f"ood_{L4}_mean"] = round(o1, 4), round(o4, 4)
        for gk in recs[0]["copy_gain"]:
            cg_m, _, _ = mean_std_ci([r["copy_gain"][gk] for r in recs])
            row[f"copy_gain_g{gk}_mean"] = round(cg_m, 4)
        csv_rows.append(row)

    # --- TABLE 2: AREA 3, 4, 5 & 6 (OOD BOOKS + COPY GAIN + GENERATION QUALITY + LATENCY) ---
    print("\n" + "=" * 148)
    print("AREA 3, 4, 5 & 6 — OOD BOOKS · IN-CONTEXT COPY GAIN · HELD-OUT GENERATION QUALITY · INFERENCE LATENCY")
    print("=" * 148)
    c_keys = list(all_records[chosen[0][0]][0]["copy_gain"].keys())
    c_hdr = " | ".join(f"{'Copy@'+g:>8}" for g in c_keys)
    print(f"{'Model':<22} | {'OOD@1x':>7} | {'OOD@4x':>7} | {c_hdr} | {'VocHit':>6} | {'Dist4':>6} | {'Rep4':>6} | {'ms/t@1x':>7} | {'ms/t@4x':>7}")
    print("-" * 148)
    for row in csv_rows:
        o1s = f"{row[f'ood_{L1}_mean']:7.3f}" if f"ood_{L1}_mean" in row else "    n/a"
        o4s = f"{row[f'ood_{L4}_mean']:7.3f}" if f"ood_{L4}_mean" in row else "    n/a"
        c_vals = " | ".join(f"{row[f'copy_gain_g{g}_mean']:>+8.3f}" for g in c_keys)
        print(
            f"{row['model']:<22} | {o1s} | {o4s} | {c_vals} | "
            f"{row['gen_vocab_hit']:>6.3f} | {row['gen_distinct_4']:>6.3f} | {row['gen_rep_4']:>6.3f} | "
            f"{row['infer_ms_tok_1x']:>7.3f} | {row['infer_ms_tok_4x']:>7.3f}"
        )

    # --- TABLE 3: EXACT STATE(4x) FORMULA & ALLOCATION ACCOUNTING ---
    print("\n" + "=" * 136)
    print("STATE ACCOUNTING — EXACT FORMULA & LIVE-VERIFIED ALLOCATION (FP32 = 4B, batch=1)")
    print("=" * 136)
    print(f"{'Model':<22} | {'Scale':>5} | {'St(1x)':>8} | {'St(4x)':>9} | {'St(8x)':>9} | {'St(4K)':>9} | Exact Formula @ 4x")
    print("-" * 136)
    for sr in state_rows:
        print(
            f"{sr['model']:<22} | {sr['scaling']:>5} | {sr['state_kb_1x']:>6.1f}KB | {sr['state_kb_4x']:>7.1f}KB | "
            f"{sr['state_kb_8x']:>7.1f}KB | {sr['state_kb_4k']:>7.1f}KB | {sr['exact_formula_4x']}"
        )

    # --- TABLE 4: PAIRED STATISTICAL SIGNIFICANCE VS ROPE ANCHORS ---
    paired_rows = []
    anchors_present = [ak for ak in ("rope", "rope_99m", "rope_8m") if ak in all_records and len(all_records[ak]) >= 2]
    if anchors_present:
        ref_k = anchors_present[0]
        print("\n" + "=" * 132)
        print(f"PAIRED STATISTICAL SIGNIFICANCE VS {ref_k.upper()} (n={len(seeds)} matched seeds; negative Delta = Model beats {ref_k})")
        print("=" * 132)
        print(f"{'Model':<22} | {'Anchor':<8} | {'d(1x)+-CI95':>14} | {'p(1x)':>8} | {'W/N':>4} | {'d(4x)+-CI95':>14} | {'p(4x)':>8} | {'d_z(4x)':>7} | {'d(8x)+-CI95':>14} | {'p(8x)':>8}")
        print("-" * 132)
        for ak in anchors_present:
            ref_recs = all_records[ak]
            for k, disp, _, _, _, _, _ in chosen:
                if k == ak:
                    continue
                recs = all_records[k]
                st1 = paired_ttest_stats([r["wt2_bpb"][L1] for r in recs], [r["wt2_bpb"][L1] for r in ref_recs])
                st4 = paired_ttest_stats([r["wt2_bpb"][L4] for r in recs], [r["wt2_bpb"][L4] for r in ref_recs])
                st8 = paired_ttest_stats([r["wt2_bpb"][L8] for r in recs], [r["wt2_bpb"][L8] for r in ref_recs])
                paired_rows.append({
                    "key": k, "model": disp, "anchor": ak, "n_seeds": st1["n"],
                    "diff_1x": st1["mean_diff"], "ci95_1x": st1["ci95"], "p_1x": st1["p_two_sided"], "dz_1x": st1["cohen_dz"], "wins_1x": st1["wins"],
                    "diff_4x": st4["mean_diff"], "ci95_4x": st4["ci95"], "p_4x": st4["p_two_sided"], "dz_4x": st4["cohen_dz"], "wins_4x": st4["wins"],
                    "diff_8x": st8["mean_diff"], "ci95_8x": st8["ci95"], "p_8x": st8["p_two_sided"], "dz_8x": st8["cohen_dz"], "wins_8x": st8["wins"],
                })
                if ak == ref_k:
                    s1d = f"{st1['mean_diff']:+.3f}+-{st1['ci95']:.3f}"
                    s4d = f"{st4['mean_diff']:+.3f}+-{st4['ci95']:.3f}"
                    s8d = f"{st8['mean_diff']:+.3f}+-{st8['ci95']:.3f}"
                    print(
                        f"{disp:<22} | {ak:<8} | {s1d:>14} | {st1['p_two_sided']:>8.4f} | {st1['wins']}/{st1['n']:<2} | "
                        f"{s4d:>14} | {st4['p_two_sided']:>8.4f} | {st4['cohen_dz']:>+7.2f} | {s8d:>14} | {st8['p_two_sided']:>8.4f}"
                    )

    # --- WRITE ALL 5 PUBLICATION-READY ARTIFACTS ---
    def write_csv(path: str, rows: List[dict]):
        if not rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(args.save_dir, "summary_all_areas.csv"), csv_rows)
    write_csv(os.path.join(args.save_dir, "per_seed_results.csv"), per_seed_rows)
    write_csv(os.path.join(args.save_dir, "state_accounting.csv"), state_rows)
    write_csv(os.path.join(args.save_dir, "paired_significance.csv"), paired_rows)
    with open(os.path.join(args.save_dir, "summary_all_areas.json"), "w") as f:
        json.dump({
            "args": vars(args), "seeds": seeds, "rows": csv_rows,
            "state_accounting": state_rows, "paired_significance": paired_rows,
            "per_seed": all_records,
        }, f, indent=2)

    print(
        f"\n[Saved] All artifacts written to ./{args.save_dir}/:\n"
        f"  - summary_all_areas.csv & .json (all 6 areas + learning curves)\n"
        f"  - per_seed_results.csv          (every individual seed row preserved)\n"
        f"  - state_accounting.csv          (exact formulas + verified byte allocations)\n"
        f"  - paired_significance.csv       (paired Delta, 95% CI, Cohen's d_z, two-sided p)\n"
        f"  - generations/*.txt             (400B held-out & open prompt transcripts)"
    )


if __name__ == "__main__":
    main()
