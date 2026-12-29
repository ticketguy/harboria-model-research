"""
Harboria Labs (Debby + Sloane Anchor) — Rigorous 10M Full-Parameter GPU Benchmark (Google Colab)

Built directly on Sloane's latest fair 10M protocol (`colab_harboria_v04_fair_10m`, commit db0cc07):
  - Same-Time wall-clock budget (--mode same_time --budget_sec 180) OR Same-Data (--mode same_data --steps 800)
  - Separate fair LR for RoPE (--rope_lr 2e-3) vs recurrent/KHL/Harboria models (--lr 1e-3)
  - Fixed std=0.02 init on embeddings & linear projections (step-1 CE ~ ln(256) = 5.545; zero explosion)
  - Exact same-target-byte evaluation across 1x / 2x / 4x / 8x context lengths (256 / 512 / 1024 / 2048)
  - Crash-proof per-(model, seed) checkpoint & JSON saving with automatic --resume

Models (20 parameter-matched ~9.75M architectures — Sloane anchors + 9 Debby individual paths + 8 Debby combined):
  [Sloane Latest Fair Anchors (db0cc07)]
    1. rope             : RoPE-TF (10M)          — Standard Causal Transformer (growing KV cache, lr=rope_lr)
    2. sloane_v04b_nb   : Sloane v0.4b (No B)    — OA-2 (Wave-KQ + 16x16 WY) + Givens-CRF FFN
    3. sloane_v04b      : Sloane v0.4b (+B)      — OA-2 + 256-slot Organ B (chunkwise) + Givens-CRF FFN

  [Debby Individual Paths — every standalone mechanism isolated at ~9.75M params, SwiGLU FFN]
    4. laplace_only     : Debby: Laplace-1D      — Phase 1: Complex 1D damped-oscillator bank ONLY (O(T log T) FFT)
    5. householder_delta: Debby: Householder-D   — Phase 1/4: S_0=s0*I Householder-Delta + W_bind (chunkwise WY)
    6. gdn_d16          : Debby: Gated-Delta d16 — Phase 6A: Pure Gated-DeltaNet H=24, d=16 (chunkwise WY)
    7. gdn_d32          : Debby: Gated-Delta d32 — Phase 6B-2: Wider Gated-DeltaNet H=12, d=32 (chunkwise WY)
    8. kalman_only      : Debby: Kalman-RLS Only — Phase 1: Pure Sherman-Morrison Kalman (S,P, tau=0, no Lap)
    9. khl_core         : Debby: KHL-Core (noL)  — Pure H*P*H^T Kalman+Householder + W_bind (no 1D Laplace)
   10. comb_set         : Debby: Comb-Set 6/64   — Phase 5 Cand 1: Sparse r=6 of M=64 Set-Delta (chunkwise WY)
   11. spec_only        : Debby: Spec-Lap M64    — Phase 5 Cand 2: Bochner Cauchy-Laplace/RBF M=64 (chunkwise WY)
   12. thermo_slot      : Debby: Thermo-Slot M32 — Phase 5 Cand 3: Helmholtz Free-Energy Metric-Slot Memory

  [Debby Combined Versions — full multi-path lineage from Phase 1 to Phase 7A at ~9.75M params, SwiGLU FFN]
   13. kalman_laplace   : Debby: Kalman+Laplace  — Phase 1 Winner: Sherman-Morrison Kalman + 1D Laplace (tau=0)
   14. khl_v1           : Debby: KHL-v1 (noHPH)  — Phase 2 v1: Reflective Kalman gain (pre-H*P*H^T fix) + Laplace
   15. khl_v3_u         : Debby: KHL-v3 (Unif)   — Phase 2–4: Full H*P*H^T + 1D Laplace, uniform b_g3=3.0
   16. khl_v3_s         : Debby: KHL-v3 (Stag)*  — Phase 7A FROZEN 10M RECIPE: KHL-v3 d=16 + staggered b_g3 [1.5..6.0]
   17. khl_v3_d32       : Debby: KHL-v3 (d=32)   — Phase 6B-2: Wider state H=12, d=32 + staggered b_g3 + Laplace
   18. khl_v4           : Debby: KHL-v4 (Spec)   — Phase 5 Stage 2: Bochner Spectral M=48 + Diag Kalman + Laplace
   19. khl_hybrid       : Debby: KHL-Hybrid 50/50— Phase 6A: 50% KHL-v3 heads + 50% Spec-Laplace M=64 + Laplace
   20. khl_specadd      : Debby: KHL-v3+SpecAdd  — Phase 6B-1: 100% KHL-v3 + parallel additive Spec-Laplace + Laplace

Rigorous Evaluation (5 Seeds by default [42, 123, 999, 2025, 7777] + 5 Test Areas):
  Area 1 — WikiText-2 Matched-Target LM (T=256 vBPB, trBPB, best vBPB, overfitting gap val - tr)
  Area 2 — Long-Context Extrapolation (exact same final 256 target bytes at T=256 / 512 / 1024 / 2048 + Delta 4x-1x & 8x-1x)
  Area 3 — Cross-Domain Unseen Books Zero-Shot (Project Gutenberg Alice + Kant, exact same-target T=256 & T=1024 BPB)
  Area 4 — In-Context Associative Copy / Recall Gain (real-text [span A] + [gap G] + [span A], Delta-BPB at G=64 / 256 / 512)
  Area 5 — Memory & Speed Accounting (Params, Step-1 CE, persistent state KB at 1K & 4K, train tok/s, decode ms/tok @256 & @1024)

GPU Optimization (works on PyTorch 2.x including 2.14–2.16+ on Colab T4/L4/A100, zero deprecated torch.jit):
  - Mixed precision AMP (bf16/fp16) on CUDA for all GEMM/FFN projections, strict FP32 recurrent states & triangular solves
  - Exact O(T log T) FFT causal convolutions for Laplace-1D and context EMA c_t (zero Python loop)
  - Exact chunkwise parallel WY (chunk=32) for Householder-Delta, Gated-DeltaNet (d16/d32), Comb-Set, Spec-Laplace, KHL-v4, Sloane A & B
  - Fused stacked-[S; P] batched BMM scan for Kalman-Only, Kalman+Laplace, KHL-v1, KHL-v3 (cuts CUDA launches ~2.5x, bit-exact FP32)
  - Optional --compile (torch.compile on CUDA) for further fusion once winning candidates are shortlisted

Usage:
  !python3 colab_harboria_debby_fair_10m.py --verify
  !python3 colab_harboria_debby_fair_10m.py --models all --mode same_time --budget_sec 180 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models individual --mode same_time --budget_sec 180 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models combined --mode same_time --budget_sec 180 --seeds 5 --resume
  !python3 colab_harboria_debby_fair_10m.py --models fast_gpu --mode same_time --budget_sec 180 --seeds 5 --resume
"""

import argparse
import csv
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

WT2_BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
GUTENBERG_OOD_BOOKS = [
    (11, "pg11_alice.txt", "https://www.gutenberg.org/cache/epub/11/pg11.txt"),
    (4280, "pg4280_kant.txt", "https://www.gutenberg.org/cache/epub/4280/pg4280.txt"),
]
TARGET_PARAMS = 9_747_968  # Exact parameter count of Sloane's RoPE-TF (10M) anchor
DEFAULT_SEEDS = [42, 123, 999, 2025, 7777]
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


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def causal_ema_prev(x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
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


def bind_norm_vec(v0: torch.Tensor, m: torch.Tensor, n_heads: int, dh: int) -> torch.Tensor:
    """Exact bilinear context binding + per-head L2 norm (p5_engine.c:664-677)."""
    v0_roll = torch.roll(v0, shifts=-1, dims=-1)
    vt = v0 * (1.0 + m) + v0_roll * m
    vt = vt.view(v0.shape[0], v0.shape[1], n_heads, dh)
    inv = torch.rsqrt((vt * vt).sum(dim=-1, keepdim=True) + 1e-5)
    return vt * inv


class Laplace1DBank(nn.Module):
    """Exact 1D complex damped oscillator bank (p5_engine.c:909-921) via causal FFT."""
    def __init__(self, d: int):
        super().__init__()
        c = d // 2
        self.c = c
        frac = torch.linspace(0.0, 1.0, c) if c > 1 else torch.zeros(1)
        self.a_raw = nn.Parameter(-3.0 + 3.5 * frac)
        self.w = nn.Parameter(0.1 + 1.2 * frac)
        self.mix = nn.Parameter(torch.full((c,), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


def khl_v3_hph_scan(
    q: torch.Tensor,    # [T, BH, d]
    k: torch.Tensor,    # [T, BH, d]
    v: torch.Tensor,    # [T, BH, d]
    lam: torch.Tensor,  # [T, BH, 1]
    wg: torch.Tensor,   # [T, BH, 1]
    gam: torch.Tensor,  # [T, BH, 1]
    tau: torch.Tensor,  # [T, BH, 1]
    s0: torch.Tensor,   # [BH]
) -> torch.Tensor:
    """Exact KHL-v3 coupled (S, P) Kalman + Householder (H*P*H^T) recurrence.
    Stacks [S; P] into [BH, 2d, d] to fuse S@k and P@k (and rank-1 updates) into single
    batched BMM calls, cutting per-step GPU kernel launches ~2.5x with bit-exact FP32 math.
    """
    t_len, bh, d = q.shape
    eye = torch.eye(d, device=q.device, dtype=torch.float32).unsqueeze(0)  # [1, d, d]
    S0 = eye * s0.float().view(bh, 1, 1)
    P0 = eye.expand(bh, d, d).clone()
    SP = torch.cat([S0, P0], dim=1)  # [BH, 2d, d]
    outs: List[torch.Tensor] = []

    qf, kf, vf = q.float(), k.float(), v.float()
    lf, wf, gf, tf = lam.float(), wg.float(), gam.float(), tau.float()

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
        outs.append(torch.bmm(S_new, qt).squeeze(2))

    return torch.stack(outs, dim=0).to(q.dtype)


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


def wave_fwd(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    p = d // 3
    y = fwht_last(x.view(*x.shape[:-1], 3, p))
    y = y - (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)
    return y.reshape(*x.shape[:-1], d)


class WaveProj(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.d1 = nn.Parameter(1.0 + 0.05 * torch.randn(d))
        self.d2 = nn.Parameter(1.0 + 0.05 * torch.randn(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d2 * wave_fwd(self.d1 * x)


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
    """KHL-v3 (H*P*H^T Kalman+Householder + optional 1D Laplace + optional staggered b_g3)."""
    def __init__(self, d: int, n_heads: int, use_laplace: bool = True, stagger_decay: bool = False):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.use_laplace, self.stagger_decay = use_laplace, stagger_decay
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.n_heads, self.dh
        c_prev = causal_ema_prev(x, torch.sigmoid(self.rho_raw))
        m = torch.tanh(self.w_bind(c_prev))
        q = bind_norm_vec(self.wq(x), m, h, dh)
        k = bind_norm_vec(self.wk(x), m, h, dh)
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

        o_khl = khl_v3_hph_scan(q_t, k_t, v_t, lam_t, wg_t, gam_t, tau_t, s0_bh)
        o_tot = o_khl.reshape(t, b, d).transpose(0, 1).contiguous()
        if self.lap is not None:
            o_tot = o_tot + self.lap(x)
        return self.wo(o_tot)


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
    def __init__(self, d: int, n_heads: int, d_ff: int, variant: str, ffn_type: str, chunk: int = 32):
        super().__init__()
        self.n1 = RMSNorm(d)
        if variant == "rope":
            self.mixer = RoPEAttnMixer(d, n_heads)
        elif variant in ("sloane_v04b_nb", "sloane_v04b"):
            self.mixer = SloaneOrganA(d, n_heads, use_oa2=True, chunk=chunk)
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
        elif variant == "khl_v4":
            self.mixer = KHLv4Mixer(d, n_heads, m_feat=48, chunk=chunk)
        elif variant == "khl_hybrid":
            self.mixer = KHLHybridMixer(d, n_heads, m_feat=64, chunk=chunk)
        elif variant == "khl_specadd":
            self.mixer = KHLv3SpecAddMixer(d, n_heads, m_feat=64, chunk=chunk)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.n2 = RMSNorm(d)
        self.ffn_type = ffn_type
        if ffn_type == "tanh":
            self.w1 = nn.Linear(d, d_ff)
            self.w2 = nn.Linear(d_ff, d)
        elif ffn_type == "givens":
            self.ffn = SloaneGivensFFN(d, e_atoms=d_ff, k_res=64)
        else:
            self.ffn = SwiGLUFFN(d, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.n1(x))
        h = self.n2(x)
        if self.ffn_type == "tanh":
            return x + self.w2(torch.tanh(self.w1(h)))
        return x + self.ffn(h)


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
        self.fab_layer = n_layers // 2
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            HarboriaBlock(d, n_heads, d_ff, variant=variant, ffn_type=ffn_type, chunk=chunk)
            for _ in range(n_layers)
        ])
        self.organ_b = SloaneOrganB(d, m_slots=256, d_fab=48, k_active=8, chunk=chunk) if use_organ_b else None
        self.norm_f = RMSNorm(d)
        self.bout = nn.Parameter(torch.zeros(vocab))
        init_model_weights(self, n_layers=n_layers, std=0.02)

    def forward(self, toks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(toks)
        g_mean = x.new_tensor(0.0)
        for l, blk in enumerate(self.blocks):
            x = blk(x)
            if self.organ_b is not None and l == self.fab_layer:
                x, g_mean = self.organ_b(x)
        return F.linear(self.norm_f(x), self.emb.weight, self.bout), g_mean

    def state_bytes(self, seq_len: int) -> int:
        d, h, dh, nl = self.d, self.n_heads, self.dh, self.n_layers
        v = self.variant
        if v == "rope":
            fl = 2 * seq_len * d
        elif v in ("sloane_v04b_nb", "sloane_v04b"):
            fl = h * dh * dh + 2 * d
        elif v == "laplace_only":
            fl = d
        elif v in ("householder_delta", "gdn_d16", "gdn_d32"):
            fl = d + h * dh * dh
        elif v in ("kalman_only", "khl_core"):
            fl = d + 2 * h * dh * dh
        elif v in ("comb_set", "spec_only"):
            fl = d + h * dh * 64
        elif v == "thermo_slot":
            fl = d + h * (2 * 32 * dh + 32)
        elif v in ("kalman_laplace", "khl_v1", "khl_v3_u", "khl_v3_s", "khl_v3_d32"):
            fl = 2 * d + 2 * h * dh * dh
        elif v == "khl_v4":
            fl = 2 * d + h * (dh + 1) * 48
        elif v == "khl_hybrid":
            hv = h // 2
            hs = h - hv
            fl = 2 * d + 2 * hv * dh * dh + hs * dh * 64
        elif v == "khl_specadd":
            fl = 2 * d + 2 * h * dh * dh + h * dh * 64
        else:
            fl = 0
        sb = nl * fl * 4
        if self.use_organ_b:
            sb += 256 * 48 * 4
        return sb


def solve_dff(variant: str, d: int, n_layers: int, n_heads: int, ffn_type: str,
              use_organ_b: bool, target_params: int = TARGET_PARAMS) -> int:
    if variant in ("rope", "sloane_v04b_nb", "sloane_v04b"):
        return 1024  # Exact match to Sloane's db0cc07 fair 10M notebook
    m0 = HarboriaFairLM(256, d, n_layers, n_heads, 512, variant, ffn_type=ffn_type, use_organ_b=use_organ_b)
    m1 = HarboriaFairLM(256, d, n_layers, n_heads, 520, variant, ffn_type=ffn_type, use_organ_b=use_organ_b)
    p0 = sum(p.numel() for p in m0.parameters())
    p1 = sum(p.numel() for p in m1.parameters())
    steps8 = round((target_params - p0) / max(1, p1 - p0))
    return max(64, 512 + 8 * steps8)


# (key, display_name, group, n_heads, ffn_type, use_organ_b, lr_kind)
MODEL_SPECS = [
    ("rope",              "RoPE-TF (10M)",        "anchor",     8, "tanh",   False, "rope"),
    ("sloane_v04b_nb",    "Sloane v0.4b (No B)",  "sloane",    24, "givens", False, "hb"),
    ("sloane_v04b",       "Sloane v0.4b (+B)",    "sloane",    24, "givens", True,  "hb"),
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
    ("khl_v3_d32",        "Debby: KHL-v3 d=32",   "combined",  12, "swiglu", False, "hb"),
    ("khl_v4",            "Debby: KHL-v4 Spec",   "combined",  24, "swiglu", False, "hb"),
    ("khl_hybrid",        "Debby: KHL-Hybrid",    "combined",  24, "swiglu", False, "hb"),
    ("khl_specadd",       "Debby: KHL+SpecAdd",   "combined",  24, "swiglu", False, "hb"),
]


def build_variant(key: str, d: int = 384, n_layers: int = 7, chunk: int = 32) -> Tuple[str, str, str, HarboriaFairLM]:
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

    # 8. All 20 10M models: params, state@1K, step-1 CE ~ 5.545, finite backward grads
    print(f"\n  {'Key':<17} | {'Display Name':<22} | {'Group':<10} | {'Params':>10} | {'State(1K)':>9} | {'Step1 CE':>8} | {'Grad':>4}")
    print("  " + "-" * 98)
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
            st_kb = model.state_bytes(1024) / 1024.0
            print(f"  {k:<17} | {disp:<22} | {grp:<10} | {n_p:>10,} | {st_kb:>7.1f}KB | {ce.item():>8.3f} | {'OK' if grads_ok else 'FAIL':>4}")
            assert grads_ok and 4.5 < ce.item() < 6.5
    print(f"\n[ALL {len(MODEL_SPECS)} MODELS & 7 KERNEL EQUIVALENCE CHECKS PASSED]")


# ============================================================================
# RIGOROUS 5-AREA EVALUATION SUITE
# ============================================================================
@torch.no_grad()
def eval_same_targets_bpb(model: nn.Module, data: torch.Tensor, ctx_len: int, score_len: int,
                          n_windows: int, batch_size: int, device: torch.device,
                          max_prefix: int = 2048, use_amp: bool = True) -> float:
    """Exact matched-target evaluation (extends Sloane's fair protocol up to 8x = 2048).
    Always scores the IDENTICAL final `score_len` target bytes regardless of `ctx_len`.
    """
    model.eval()
    total_nll, total_toks = 0.0, 0
    anchors = [max_prefix + w * score_len for w in range(n_windows)]
    anchors = [a for a in anchors if a + score_len < len(data)]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for i in range(0, len(anchors), batch_size):
        batch_a = anchors[i : i + batch_size]
        ys = [data[a : a + score_len] for a in batch_a]
        xs = [data[a - ctx_len - 1 : a + score_len - 1] for a in batch_a]
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, _ = model(x)
        pred = logits[:, -score_len:, :].float()
        loss = F.cross_entropy(pred.reshape(-1, pred.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()
    return (total_nll / max(1, total_toks)) / math.log(2.0)


@torch.no_grad()
def eval_incontext_copy_gain(model: nn.Module, va_data: torch.Tensor, gaps: Tuple[int, ...] = (64, 256, 512),
                             span_len: int = 64, n_eps: int = 16, batch_size: int = 8,
                             device: torch.device = torch.device("cpu"), use_amp: bool = True) -> Dict[int, float]:
    """Test Area 4 — In-Context Associative Copy / Recall Gain on Real Unseen English Text.
    Constructs `[span A (64B)] + [unrelated distractor (gap G)] + [span A (64B)]` from validation bytes.
    Returns `Delta-BPB = BPB(1st occurrence) - BPB(2nd occurrence)` (higher = stronger in-context recall!).
    """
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
            # Score second half of span A (32 bytes) on 1st vs 2nd occurrence so context inside span matches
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
    """Test Area 5 — Prefill/forward latency (ms per 1,000 tokens at batch=1, seq_len)."""
    model.eval()
    x = torch.randint(0, 256, (1, seq_len), device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
        _ = model(x)  # warmup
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
    return el_ms / seq_len  # ms per token


@torch.no_grad()
def generate_text(model: nn.Module, prompt: str, gen_len: int, device: torch.device, temperature: float = 0.8) -> str:
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    for _ in range(gen_len):
        logits, _ = model(toks[:, -512:])
        probs = F.softmax(logits[0, -1, :].float() / max(1e-5, temperature), dim=-1)
        toks = torch.cat([toks, torch.multinomial(probs, num_samples=1).unsqueeze(0)], dim=1)
    return bytes(toks[0].tolist()).decode("utf-8", errors="replace")


# ============================================================================
# TRAINING LOOP (BOTH SAME-TIME AND SAME-DATA MODES + 5-AREA RIGOROUS EVAL)
# ============================================================================
def run_one(
    key: str, name: str, builder, tr_data: torch.Tensor, va_data: torch.Tensor,
    ood_data: Optional[torch.Tensor], mode: str, budget_sec: float, max_steps: int,
    eval_every: int, batch_size: int, t_train: int, lr: float, seed: int,
    device: torch.device, use_amp: bool, do_compile: bool, n_val_win: int = 16,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    raw_model = builder().to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = raw_model
    if do_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
        except Exception as exc:
            print(f"  [Warn] torch.compile skipped ({exc})")

    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    # Untimed 1-step warmup when compiling so compile latency doesn't distort same-time budget
    if do_compile and device.type == "cuda":
        with torch.no_grad():
            xw = torch.randint(0, 256, (batch_size, t_train), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _ = model(xw)
        torch.cuda.synchronize()

    t_start = time.time()
    next_log = t_start + max(15.0, budget_sec / 4.0)
    step = 0
    toks_seen = 0
    step1_ce = 0.0
    last_tr_bpb = 0.0
    best_val_bpb = 99.0

    while True:
        step += 1
        model.train()
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,))
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)

        el = time.time() - t_start
        prog = min(1.0, (el / max(1.0, budget_sec)) if mode == "same_time" else ((step - 1) / max(1, max_steps - 1)))
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, g_mean = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            lam = (0.010 * prog) if raw_model.use_organ_b else 0.0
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
            va_bpb = eval_same_targets_bpb(
                raw_model, va_data, 0, t_train, n_val_win, max(1, batch_size // 2), device,
                max_prefix=t_train * 8, use_amp=use_amp,
            )
            best_val_bpb = min(best_val_bpb, va_bpb)
            print(
                f"  [{name:<21} s={seed}] t={now-t_start:5.1f}s | step={step:4d} | "
                f"ce={ce.item():.3f} | trBPB={last_tr_bpb:.3f} | vBPB={va_bpb:.3f} | "
                f"{toks_seen/max(1e-6,now-t_start):,.0f} tok/s",
                flush=True,
            )
            next_log = now + max(15.0, budget_sec / 4.0)
        if done:
            break

    train_secs = max(1e-6, time.time() - t_start)
    tps = toks_seen / train_secs

    # --- 5-AREA RIGOROUS EVALUATION ---
    eval_bs = max(1, batch_size // 2)
    max_pfx = t_train * 8  # supports up to 8x context (2048 when t_train=256)
    wt2_bpb = {}
    for mult in (1, 2, 4, 8):
        L = t_train * mult
        prefix = L - t_train
        bs_m = max(1, eval_bs // (2 if mult >= 8 else 1))
        wt2_bpb[L] = eval_same_targets_bpb(
            raw_model, va_data, prefix, t_train, n_val_win, bs_m, device, max_prefix=max_pfx, use_amp=use_amp
        )

    ood_bpb = {}
    if ood_data is not None and len(ood_data) > max_pfx + t_train * 4:
        for mult in (1, 4):
            L = t_train * mult
            ood_bpb[L] = eval_same_targets_bpb(
                raw_model, ood_data, L - t_train, t_train, n_val_win, eval_bs, device, max_prefix=max_pfx, use_amp=use_amp
            )

    copy_gaps = (64, 256, 512) if t_train >= 128 else (16, 32)
    copy_gain = eval_incontext_copy_gain(
        raw_model, va_data, gaps=copy_gaps, span_len=min(64, t_train // 2),
        n_eps=16, batch_size=eval_bs, device=device, use_amp=use_amp,
    )

    lat_1x = measure_infer_ms_per_tok(raw_model, t_train, device, use_amp=use_amp)
    lat_4x = measure_infer_ms_per_tok(raw_model, t_train * 4, device, use_amp=use_amp)

    record = {
        "key": key, "name": name, "seed": seed, "params": n_params,
        "steps": step, "tokens": toks_seen, "train_secs": round(train_secs, 2), "tps": round(tps, 1),
        "step1_ce": round(step1_ce, 4), "final_tr_bpb": round(last_tr_bpb, 4),
        "best_val_bpb": round(best_val_bpb, 4),
        "gen_gap": round(wt2_bpb[t_train] - last_tr_bpb, 4),
        "state_kb_1k": round(raw_model.state_bytes(1024) / 1024.0, 2),
        "state_kb_4k": round(raw_model.state_bytes(4096) / 1024.0, 2),
        "wt2_bpb": {str(k): round(v, 4) for k, v in wt2_bpb.items()},
        "delta_4x_1x": round(wt2_bpb[t_train * 4] - wt2_bpb[t_train], 4),
        "delta_8x_1x": round(wt2_bpb[t_train * 8] - wt2_bpb[t_train], 4),
        "ood_bpb": {str(k): round(v, 4) for k, v in ood_bpb.items()},
        "copy_gain": {str(k): round(v, 4) for k, v in copy_gain.items()},
        "infer_ms_tok_1x": round(lat_1x, 4),
        "infer_ms_tok_4x": round(lat_4x, 4),
    }
    return raw_model, record


def select_models(spec: str):
    if spec == "all":
        return list(MODEL_SPECS)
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
            "rope", "sloane_v04b_nb", "sloane_v04b",
            "laplace_only", "householder_delta", "gdn_d16", "gdn_d32",
            "comb_set", "spec_only", "khl_v4",
        }
        return [s for s in MODEL_SPECS if s[0] in keep]
    if spec == "finalists":
        keep = {
            "rope", "sloane_v04b_nb", "sloane_v04b",
            "laplace_only", "gdn_d16", "gdn_d32", "khl_core", "spec_only",
            "khl_v3_s", "khl_v3_d32", "khl_v4", "khl_hybrid", "khl_specadd",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="all",
                    help="all | debby | individual | combined | sloane | fast_gpu | finalists | comma-separated keys")
    ap.add_argument("--mode", type=str, default="same_time", choices=("same_time", "same_data"))
    ap.add_argument("--budget_sec", type=float, default=180.0, help="Seconds per (model, seed) in same_time mode")
    ap.add_argument("--steps", type=int, default=800, help="Steps per (model, seed) in same_data mode")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5, help="Number of independent seeds (up to 5 default)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--rope_lr", type=float, default=2.0e-3)
    ap.add_argument("--hb_lr", type=float, default=1.0e-3)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    ap.add_argument("--resume", action="store_true", help="Skip already-finished (model, seed) JSON logs")
    ap.add_argument("--skip_ood", action="store_true", help="Skip downloading Project Gutenberg OOD books")
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="harboria_debby_10m_runs")
    ap.add_argument("--prompt", type=str, default="The history of science shows that ")
    ap.add_argument("--gen_len", type=int, default=200)
    ap.add_argument("--verify", action="store_true", help="Run exact math & param verification and exit")
    args = ap.parse_args()

    if args.verify:
        verify_all_models()
        return

    runs_dir = os.path.join(args.save_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Harboria Labs (Debby + Sloane Anchor): Rigorous 10M Fair Suite ({args.mode}, {device}) ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | AMP={'OFF' if args.no_amp else 'ON'} | compile={args.compile}")

    tr_path, va_path = (args.train_file, args.val_file) if (args.train_file and args.val_file) else download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)
    ood_data = None if args.skip_ood else download_ood_books()

    chosen = select_models(args.models)
    seeds = DEFAULT_SEEDS[: args.seeds] if args.seeds <= len(DEFAULT_SEEDS) else [42 + 100 * i for i in range(args.seeds)]
    all_records: Dict[str, List[dict]] = {s[0]: [] for s in chosen}
    last_models = {}

    for seed in seeds:
        print(f"\n==================== SEED {seed} ({len(chosen)} models) ====================")
        for k, disp, grp, _, _, _, lrk in chosen:
            rec_path = os.path.join(runs_dir, f"{k}_s{seed}.json")
            ckpt_path = os.path.join(args.save_dir, f"{k}.pt")
            if args.resume and os.path.exists(rec_path):
                with open(rec_path) as f:
                    rec = json.load(f)
                all_records[k].append(rec)
                print(f"  [RESUME SKIP] {disp:<21} s={seed} | T={args.t_train} vBPB={rec['wt2_bpb'][str(args.t_train)]:.3f}")
                continue
            lr = args.rope_lr if lrk == "rope" else args.hb_lr
            builder = lambda kk=k: build_variant(kk, chunk=args.chunk)[3]
            model, rec = run_one(
                k, disp, builder, tr_data, va_data, ood_data,
                args.mode, args.budget_sec, args.steps, args.eval_every,
                args.batch, args.t_train, lr, seed, device,
                use_amp=(not args.no_amp), do_compile=args.compile,
            )
            rec["group"] = grp
            rec["lr"] = lr
            with open(rec_path, "w") as f:
                json.dump(rec, f, indent=2)
            all_records[k].append(rec)
            if seed == seeds[-1]:
                last_models[disp] = model
                torch.save(model.state_dict(), ckpt_path)
            else:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    L1, L2, L4, L8 = str(args.t_train), str(args.t_train * 2), str(args.t_train * 4), str(args.t_train * 8)
    print("\n" + "=" * 142)
    print(f"AREA 1 & 2 — {len(seeds)}-SEED WIKITEXT-2 MATCHED-TARGET vBPB ({args.mode}, budget={args.budget_sec if args.mode=='same_time' else args.steps}, T_train={L1})")
    print("=" * 142)
    print(
        f"{'Model':<22} | {'Group':<10} | {'Params':>9} | {'Stp':>4} | {'State@1K':>9} | "
        f"{f'T={L1} vBPB':>14} | {f'T={L4} vBPB':>14} | {f'T={L8} vBPB':>14} | {'d(8x-1x)':>8} | {'tok/s':>7}"
    )
    print("-" * 142)

    csv_rows = []
    for k, disp, grp, _, _, _, _ in chosen:
        recs = all_records[k]
        m1, s1, c1 = mean_std_ci([r["wt2_bpb"][L1] for r in recs])
        m2, s2, c2 = mean_std_ci([r["wt2_bpb"][L2] for r in recs])
        m4, s4, c4 = mean_std_ci([r["wt2_bpb"][L4] for r in recs])
        m8, s8, c8 = mean_std_ci([r["wt2_bpb"][L8] for r in recs])
        d8, _, _ = mean_std_ci([r["delta_8x_1x"] for r in recs])
        stp_m = int(round(sum(r["steps"] for r in recs) / len(recs)))
        tps_m = sum(r["tps"] for r in recs) / len(recs)
        s_m1 = f"{m1:.3f}+-{s1:.3f}"
        s_m4 = f"{m4:.3f}+-{s4:.3f}"
        s_m8 = f"{m8:.3f}+-{s8:.3f}"
        print(
            f"{disp:<22} | {grp:<10} | {recs[0]['params']:>9,} | {stp_m:>4d} | {recs[0]['state_kb_1k']:>7.1f}KB | "
            f"{s_m1:>14} | {s_m4:>14} | {s_m8:>14} | {d8:>+8.3f} | {tps_m:>7,.0f}"
        )
        row = {
            "key": k, "model": disp, "group": grp, "params": recs[0]["params"], "n_seeds": len(recs),
            "steps_mean": stp_m, "tps_mean": round(tps_m, 1),
            "state_kb_1k": recs[0]["state_kb_1k"], "state_kb_4k": recs[0]["state_kb_4k"],
            f"wt2_{L1}_mean": round(m1, 4), f"wt2_{L1}_std": round(s1, 4), f"wt2_{L1}_ci95": round(c1, 4),
            f"wt2_{L2}_mean": round(m2, 4), f"wt2_{L4}_mean": round(m4, 4), f"wt2_{L4}_std": round(s4, 4),
            f"wt2_{L8}_mean": round(m8, 4), f"wt2_{L8}_std": round(s8, 4),
            "delta_8x_1x": round(d8, 4),
            "gen_gap_mean": round(sum(r["gen_gap"] for r in recs) / len(recs), 4),
            "infer_ms_tok_1x": round(sum(r["infer_ms_tok_1x"] for r in recs) / len(recs), 4),
            "infer_ms_tok_4x": round(sum(r["infer_ms_tok_4x"] for r in recs) / len(recs), 4),
        }
        if recs[0]["ood_bpb"]:
            o1, os1, _ = mean_std_ci([r["ood_bpb"][L1] for r in recs])
            o4, os4, _ = mean_std_ci([r["ood_bpb"][L4] for r in recs])
            row[f"ood_{L1}_mean"], row[f"ood_{L4}_mean"] = round(o1, 4), round(o4, 4)
        for gk in recs[0]["copy_gain"]:
            cg_m, cg_s, _ = mean_std_ci([r["copy_gain"][gk] for r in recs])
            row[f"copy_gain_g{gk}_mean"] = round(cg_m, 4)
        csv_rows.append(row)

    print("\n" + "=" * 124)
    print("AREA 3, 4 & 5 — OOD BOOKS ZERO-SHOT · IN-CONTEXT COPY GAIN (Delta-BPB, higher=better) · INFERENCE LATENCY")
    print("=" * 124)
    c_keys = list(all_records[chosen[0][0]][0]["copy_gain"].keys())
    c_hdr = " | ".join(f"{'Copy@'+g:>9}" for g in c_keys)
    print(f"{'Model':<22} | {'OOD@1x':>7} | {'OOD@4x':>7} | {c_hdr} | {'GenGap':>7} | {'ms/t@1x':>7} | {'ms/t@4x':>7}")
    print("-" * 124)
    for row in csv_rows:
        o1s = f"{row[f'ood_{L1}_mean']:7.3f}" if f"ood_{L1}_mean" in row else "    n/a"
        o4s = f"{row[f'ood_{L4}_mean']:7.3f}" if f"ood_{L4}_mean" in row else "    n/a"
        c_vals = " | ".join(f"{row[f'copy_gain_g{g}_mean']:>+9.3f}" for g in c_keys)
        print(f"{row['model']:<22} | {o1s} | {o4s} | {c_vals} | {row['gen_gap_mean']:>+7.3f} | {row['infer_ms_tok_1x']:>7.3f} | {row['infer_ms_tok_4x']:>7.3f}")

    with open(os.path.join(args.save_dir, "summary_all_areas.json"), "w") as f:
        json.dump({"args": vars(args), "seeds": seeds, "rows": csv_rows, "per_seed": all_records}, f, indent=2)
    with open(os.path.join(args.save_dir, "summary_all_areas.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    if last_models:
        print(f"\n=== SIDE-BY-SIDE SAMPLE GENERATION (prompt: {args.prompt!r}) ===")
        for disp, model in last_models.items():
            print(f"\n--- {disp} ---\n{generate_text(model, args.prompt, args.gen_len, device)}")
    print(f"\n[Saved] Checkpoints + per-seed JSON + 5-area CSV/JSON written to ./{args.save_dir}/")


if __name__ == "__main__":
    main()
