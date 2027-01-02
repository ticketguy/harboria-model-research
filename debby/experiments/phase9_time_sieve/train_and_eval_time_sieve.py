#!/usr/bin/env python3
"""
Phase 9 — Ruby Time-Sieve v1 (RTS-1): Parallel Multi-Token Decode Study
Harboria Labs (Agent Debby)

Part A: Trains real Ruby-v1 models (HBC v1, HBC-Slab v1, HBC-Slab cold_dropout=0.15)
across 3 seeds (42, 43, 44) on real Gutenberg BPE books (train_tokens.bin), evaluates
in-domain (test_tokens.bin) and unseen OOD (milestone_vault_books.txt) PPL, and proves
100.00% lossless multi-token decode + exact O(1) KHL-v3 zero-rollback state parity
across all Time-Sieve tiers:
  - B1_serial            : Exact 1-token-at-a-time oracle
  - T0_ngram             : Suffix n-gram lookup (K=4, Lila current baseline)
  - T1A_hot_core         : HBC-Slab Hot-Core-only self-speculation (0 extra params!)
  - T1B_mtp_parallel     : Blind Medusa-style parallel K=4 Hadamard heads (detached)
  - T1C_mtp_stepper      : Token-conditioned Hadamard-Gated Latent Stepper (K=4, detached)
  - T1C_mtp_stepper_q2   : Stepper drafting with Q2-Sieve 2-bit LM-head (still 100% lossless!)
  - T1D_hybrid_w1        : Tier 0 N-gram + Tier 1C Stepper fallback (W=1, K=4)
  - T1E_hybrid_beam2     : Rectangular W=2 beam-tree [2, 5] parallel verify (K=4)
  - T1F_hybrid_beam4     : Rectangular W=4 beam-tree [4, 5] parallel verify (K=4)
  - T1G_hot_plus_ngram   : Tier 0 N-gram + Tier 1A Hot-Core fallback (0 extra params!)

Also runs a stochastic (T=0.8) Leviathan/Chen lossless rejection-sampling verification
and exports exact 3-separate-cost-axes tables + ts_summary.json for Part B (C11 AVX-512
+ O_DIRECT SSD streaming benchmark).
"""

import argparse
import csv
import json
import math
import os
import random
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. REAL BPE DATA LOADER (exact match to phase3_scale/include/bpe_codec.hpp)
# ==============================================================================
DATA_DIR = "debby/experiments/phase3_scale/data"
OOD_TXT = "debby/experiments/milestone_vault/data/milestone_vault_books.txt"
OOD_CACHE = "/tmp/milestone_bpe_cache.bin"


def load_u16_tokens_bin(path: str) -> torch.Tensor:
    with open(path, "rb") as f:
        raw = f.read()
    n = struct.unpack_from("<Q", raw, 0)[0]
    vals = struct.unpack_from(f"<{n}H", raw, 8)
    return torch.tensor(vals, dtype=torch.long)


def load_or_encode_ood_bpe(vocab_path: str, txt_path: str, cache_path: str, max_chars: int = 60000) -> torch.Tensor:
    if os.path.exists(cache_path):
        return load_u16_tokens_bin(cache_path)
    with open(vocab_path, "rb") as f:
        v, nm = struct.unpack("<II", f.read(8))
        pair_rank: Dict[Tuple[int, int], int] = {}
        for i in range(nm):
            a, b = struct.unpack("<HH", f.read(4))
            pair_rank[(a, b)] = i
    base_v = 96
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read(max_chars)

    def char_to_base(ch: str) -> int:
        o = ord(ch)
        if o == 10:
            return 0
        if 32 <= o <= 126:
            return o - 31
        return 1

    out: List[int] = []
    buf: List[int] = []

    def flush_chunk() -> None:
        nonlocal buf
        if not buf:
            return
        while len(buf) >= 2:
            best_rank = 1 << 30
            best_pair = None
            for i in range(len(buf) - 1):
                rk = pair_rank.get((buf[i], buf[i + 1]))
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = (buf[i], buf[i + 1])
            if best_pair is None:
                break
            ba, bb = best_pair
            new_tok = base_v + best_rank
            nb: List[int] = []
            i = 0
            n_b = len(buf)
            while i < n_b:
                if i + 1 < n_b and buf[i] == ba and buf[i + 1] == bb:
                    nb.append(new_tok)
                    i += 2
                else:
                    nb.append(buf[i])
                    i += 1
            buf = nb
        out.extend(buf)
        buf = []

    for ch in text:
        buf.append(char_to_base(ch))
        if len(buf) >= 256 and ch in (" ", "\n"):
            flush_chunk()
    flush_chunk()

    with open(cache_path, "wb") as f:
        f.write(struct.pack("<Q", len(out)))
        f.write(struct.pack(f"<{len(out)}H", *out))
    return torch.tensor(out, dtype=torch.long)


# ==============================================================================
# 2. RUBY-v1 CORE MATH (RSLN v1, Kronecker Hadamard, KHL-v3, HBC, HBC-Slab, Q2-Sieve)
# ==============================================================================
_SYLVESTER_CACHE: Dict[Tuple[int, int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _build_sylvester_h(n: int) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32)
    cur = 1
    while cur < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        cur <<= 1
    return h * (1.0 / math.sqrt(float(n)))


def _get_kron_h(n: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    k = n.bit_length() - 1
    a = 1 << (k // 2)
    b = n // a
    key = (a, b, str(device), str(dtype))
    cached = _SYLVESTER_CACHE.get(key)
    if cached is not None:
        return cached
    ha = _build_sylvester_h(a).to(device=device, dtype=dtype).contiguous()
    hb = _build_sylvester_h(b).to(device=device, dtype=dtype).contiguous()
    _SYLVESTER_CACHE[key] = (ha, hb)
    return ha, hb


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    y = x
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h <<= 1
    return y * (1.0 / math.sqrt(float(n)))


def ortho_hadamard(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if (n & (n - 1)) == 0:
        if n <= 4:
            return fwht_last(x)
        ha, hb = _get_kron_h(n, x.device, x.dtype)
        xm = x.reshape(-1, ha.shape[0], hb.shape[0])
        return torch.matmul(torch.matmul(ha, xm), hb).reshape(*x.shape)
    assert n % 3 == 0 and ((n // 3) & ((n // 3) - 1)) == 0, f"Unsupported D={n}"
    m = n // 3
    ha, hb = _get_kron_h(m, x.device, x.dtype)
    xm = x.reshape(-1, 3, ha.shape[0], hb.shape[0])
    y = torch.matmul(torch.matmul(ha, xm), hb).reshape(*x.shape[:-1], 3, m)
    return (y - y.sum(dim=-2, keepdim=True) * (2.0 / 3.0)).reshape(*x.shape)


class RSLN(nn.Module):
    """Fixed v2 RSLN v1: g=0.85, c=-6.0 (Step-1 std ~ 0.92, 2 learned scalars/site)."""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.tensor(0.85))
        self.c = nn.Parameter(torch.tensor(-6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_abs = xf.abs().mean(dim=-1, keepdim=True)
        delta = F.softplus(self.c.float()) + self.eps
        return (self.g.float() * xf / (mean_abs + delta)).to(x.dtype)


class Laplace1DBank(nn.Module):
    """Complex exponentially-damped 1D oscillator bank (exact chunk + O(1) step)."""
    def __init__(self, d: int):
        super().__init__()
        assert d % 2 == 0
        self.nc = d // 2
        self.lap_decay = nn.Parameter(torch.linspace(-1.5, 2.5, self.nc))
        self.lap_freq = nn.Parameter(torch.linspace(0.05, 1.5, self.nc))
        self.lap_gate = nn.Parameter(torch.full((self.nc,), -1.0))

    def _coeffs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.sigmoid(self.lap_decay.float()) * 0.995
        w = self.lap_freq.float()
        ar = r * torch.cos(w)
        ai = r * torch.sin(w)
        b_sc = 1.0 - r
        mix = torch.sigmoid(self.lap_gate.float())
        return ar, ai, b_sc, mix

    def forward(
        self,
        x: torch.Tensor,
        z_prev: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_all: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        b, t, d = x.shape
        ar, ai, b_sc, mix = self._coeffs()
        xr = x[..., 0::2].float()
        xi = x[..., 1::2].float()
        if z_prev is None and (not return_all) and t > 1:
            n_fft = 1 << (2 * t - 1).bit_length()
            p = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(0)
            r = torch.sigmoid(self.lap_decay.float()) * 0.995
            w = self.lap_freq.float()
            rp = r.unsqueeze(1) ** p
            kr = rp * torch.cos(w.unsqueeze(1) * p) * b_sc.unsqueeze(1)
            ki = rp * torch.sin(w.unsqueeze(1) * p) * b_sc.unsqueeze(1)
            z_in = torch.complex(xr.transpose(1, 2), xi.transpose(1, 2))
            z_k = torch.complex(kr, ki).unsqueeze(0)
            z_out = torch.fft.ifft(
                torch.fft.fft(z_in, n=n_fft, dim=-1) * torch.fft.fft(z_k, n=n_fft, dim=-1),
                n=n_fft, dim=-1,
            )[..., :t]
            hr_f = z_out.real[:, :, -1]
            hi_f = z_out.imag[:, :, -1]
            g_m = mix.view(1, self.nc, 1)
            out = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
            out[..., 0::2] = (z_out.real * g_m).transpose(1, 2)
            out[..., 1::2] = (z_out.imag * g_m).transpose(1, 2)
            return out.to(x.dtype), (hr_f, hi_f), None

        if z_prev is None:
            hr = x.new_zeros((b, self.nc), dtype=torch.float32)
            hi = x.new_zeros((b, self.nc), dtype=torch.float32)
        else:
            hr, hi = z_prev[0].float(), z_prev[1].float()

        out_r = []
        out_i = []
        all_r = [] if return_all else None
        all_i = [] if return_all else None
        for step_t in range(t):
            nhr = ar * hr - ai * hi + b_sc * xr[:, step_t, :]
            nhi = ar * hi + ai * hr + b_sc * xi[:, step_t, :]
            hr, hi = nhr, nhi
            out_r.append(hr * mix)
            out_i.append(hi * mix)
            if return_all:
                all_r.append(hr)
                all_i.append(hi)
        yr = torch.stack(out_r, dim=1)
        yi = torch.stack(out_i, dim=1)
        out = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
        out[..., 0::2] = yr
        out[..., 1::2] = yi
        all_z = (torch.stack(all_r, dim=1), torch.stack(all_i, dim=1)) if return_all else None
        return out.to(x.dtype), (hr, hi), all_z


def _causal_ema_seq(
    x: torch.Tensor, rho: torch.Tensor, h_prev: Optional[torch.Tensor] = None, return_all: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact shifted causal EMA: y[t] = rho * y[t-1] + (1-rho) * x[t-1],
    returning (y [B,T,D], h_after_last_token [B,D], all_h_after_t [B,T,D] optional).
    Note: state 'h_after_t' equals the EMA output that WILL feed token t+1!
    """
    b, t, d = x.shape
    rf = rho.float().clamp(1e-6, 1.0 - 1e-6)
    one_m = 1.0 - rf
    xf = x.float()
    if h_prev is None and (not return_all) and t > 1:
        x_shift = F.pad(xf[:, :-1, :], (0, 0, 1, 0))
        idx = torch.arange(t, device=x.device, dtype=torch.float32)
        kern = one_m * torch.pow(rf, idx)
        n_fft = 1 << (2 * t - 1).bit_length()
        y_f = torch.fft.irfft(
            torch.fft.rfft(x_shift, n=n_fft, dim=1) * torch.fft.rfft(kern, n=n_fft).view(1, -1, 1),
            n=n_fft, dim=1,
        )[:, :t, :]
        h_final = rf * y_f[:, -1, :] + one_m * xf[:, -1, :]
        return y_f.to(x.dtype), h_final, None

    if h_prev is None:
        h = x.new_zeros((b, d), dtype=torch.float32)
    else:
        h = h_prev.float()
    ys = []
    hs = [] if return_all else None
    for step_t in range(t):
        ys.append(h)
        h = rf * h + one_m * xf[:, step_t, :]
        if return_all:
            hs.append(h)
    y = torch.stack(ys, dim=1).to(x.dtype)
    all_h = torch.stack(hs, dim=1) if return_all else None
    return y, h, all_h


def _bind_norm_within_head(v0: torch.Tensor, m: torch.Tensor, h: int, dh: int) -> torch.Tensor:
    b, t, _ = v0.shape
    vh = v0.view(b, t, h, dh)
    mh = m.view(b, t, h, dh)
    vt = vh * (1.0 + mh) + torch.roll(vh, shifts=-1, dims=-1) * mh
    return vt * torch.rsqrt((vt.float() * vt.float()).sum(dim=-1, keepdim=True) + 1e-5).to(v0.dtype)


@dataclass
class KHLState:
    S: torch.Tensor       # [B*H, dh, dh]
    P: torch.Tensor       # [B*H, dh, dh]
    c_ema: torch.Tensor   # [B, D]
    z_re: torch.Tensor    # [B, D/2]
    z_im: torch.Tensor    # [B, D/2]


def clone_state_lane(states_list: List[KHLState], lane: int, t_idx: int, expand_b: int = 1) -> List[KHLState]:
    """Slice exact per-layer O(1) state from snapshot at (lane, t_idx) and expand to batch expand_b."""
    out: List[KHLState] = []
    for st in states_list:
        # Snapshot stores S:[B, T, H, dh, dh], P:[B, T, H, dh, dh], c_ema:[B, T, D], z_re/im:[B, T, D/2]
        s_one = st.S[lane, t_idx]        # [H, dh, dh]
        p_one = st.P[lane, t_idx]        # [H, dh, dh]
        h, dh, _ = s_one.shape
        s_ex = s_one.unsqueeze(0).expand(expand_b, h, dh, dh).reshape(expand_b * h, dh, dh).contiguous().clone()
        p_ex = p_one.unsqueeze(0).expand(expand_b, h, dh, dh).reshape(expand_b * h, dh, dh).contiguous().clone()
        c_ex = st.c_ema[lane, t_idx].unsqueeze(0).expand(expand_b, -1).contiguous().clone()
        zr_ex = st.z_re[lane, t_idx].unsqueeze(0).expand(expand_b, -1).contiguous().clone()
        zi_ex = st.z_im[lane, t_idx].unsqueeze(0).expand(expand_b, -1).contiguous().clone()
        out.append(KHLState(S=s_ex, P=p_ex, c_ema=c_ex, z_re=zr_ex, z_im=zi_ex))
    return out


class KHLv3Mixer(nn.Module):
    """Exact KHL-v3 (within-head wrap) + Laplace-1D supporting both parallel chunk and O(1) step."""
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.h = n_heads
        self.dh = d // n_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wm = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, 4 * n_heads, bias=True)

        self.c_rho = nn.Parameter(torch.tensor(2.0))
        self.a_raw = nn.Parameter(torch.full((n_heads,), 1.5))
        self.beta_raw = nn.Parameter(torch.full((n_heads,), -0.5))
        self.p_gamma = nn.Parameter(torch.linspace(0.5, 3.5, n_heads))
        self.s0 = nn.Parameter(torch.zeros(n_heads))
        self.lap = Laplace1DBank(d)

    def _init_state(self, b: int, device: torch.device) -> KHLState:
        eye = torch.eye(self.dh, device=device, dtype=torch.float32).unsqueeze(0)
        s0_bh = self.s0.float().unsqueeze(0).expand(b, self.h).reshape(b * self.h, 1, 1)
        S = (eye * s0_bh).contiguous()
        P = eye.expand(b * self.h, self.dh, self.dh).contiguous().clone()
        c_ema = torch.zeros((b, self.d), device=device, dtype=torch.float32)
        zr = torch.zeros((b, self.d // 2), device=device, dtype=torch.float32)
        zi = torch.zeros((b, self.d // 2), device=device, dtype=torch.float32)
        return KHLState(S=S, P=P, c_ema=c_ema, z_re=zr, z_im=zi)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[KHLState] = None,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, KHLState, Optional[KHLState]]:
        b, t, d = x.shape
        h, dh = self.h, self.dh
        if state is None:
            st = self._init_state(b, x.device)
        else:
            st = state

        rho = torch.sigmoid(self.c_rho.float())
        c_seq, c_final, c_all = _causal_ema_seq(
            x, rho, (None if state is None else st.c_ema), return_all=return_all_states
        )
        m_seq = self.wm(c_seq)

        q = F.normalize(self.wq(x).view(b, t, h, dh).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(self.wk(x).view(b, t, h, dh).float(), p=2, dim=-1, eps=1e-5)
        v0 = self.wv(x).float()
        v = _bind_norm_within_head(v0, m_seq.float(), h, dh)

        g4 = self.w_gate(x).float().view(b, t, 4, h)
        lam = torch.sigmoid(g4[:, :, 0, :] + self.a_raw.float().view(1, 1, h)) * 0.995
        wg = torch.sigmoid(g4[:, :, 1, :] + self.beta_raw.float().view(1, 1, h))
        gam = torch.sigmoid(g4[:, :, 2, :] + self.p_gamma.float().view(1, 1, h)) * 0.995
        tau = F.softplus(g4[:, :, 3, :]) + 0.1

        q_t = q.permute(1, 0, 2, 3).reshape(t, b * h, dh)
        k_t = k.permute(1, 0, 2, 3).reshape(t, b * h, dh)
        v_t = v.permute(1, 0, 2, 3).reshape(t, b * h, dh)
        qk_t = torch.stack([q_t, k_t], dim=-1)  # [T, B*H, dh, 2]
        lam_t = lam.permute(1, 0, 2).reshape(t, b * h, 1, 1)
        wg_t = wg.permute(1, 0, 2).reshape(t, b * h, 1, 1)
        gam_t = gam.permute(1, 0, 2).reshape(t, b * h, 1, 1)
        tau_t = tau.permute(1, 0, 2).reshape(t, b * h, 1)

        S = st.S.float()
        P = st.P.float()
        eye_bh = torch.eye(dh, device=x.device, dtype=torch.float32).unsqueeze(0)
        outs = []
        sts = []
        all_S = [] if return_all_states else None
        all_P = [] if return_all_states else None

        for step_t in range(t):
            kt = k_t[step_t]
            vt = v_t[step_t]
            sqk = torch.bmm(S, qk_t[step_t])  # [B*H, dh, 2]
            ot = sqk[..., 0]
            err = vt - sqk[..., 1]

            gt = gam_t[step_t]
            P_pred = gt * P + (1.0 - gt) * eye_bh
            Pk = torch.bmm(P_pred, kt.unsqueeze(-1)).squeeze(-1)
            kPk = (kt * Pk).sum(dim=-1, keepdim=True).clamp(min=0.0)
            kal_g = Pk / (tau_t[step_t] + kPk).clamp(min=1e-4)

            wt = wg_t[step_t]
            S = lam_t[step_t] * S + wt * torch.bmm(err.unsqueeze(-1), kal_g.unsqueeze(1))
            P_raw = P_pred - wt * torch.bmm(Pk.unsqueeze(-1), kal_g.unsqueeze(1))
            P = 0.5 * (P_raw + P_raw.transpose(-1, -2))

            outs.append(ot)
            s_n = torch.sqrt((S * S).mean(dim=(-1, -2)) + 1e-6)
            p_n = torch.sqrt((P * P).mean(dim=(-1, -2)) + 1e-6)
            u_n = torch.sqrt(kPk.squeeze(-1) + 1e-6)
            sts.append(torch.stack([s_n, p_n, u_n], dim=-1))
            if return_all_states:
                all_S.append(S.view(b, h, dh, dh))
                all_P.append(P.view(b, h, dh, dh))

        o_khl = torch.stack(outs, dim=0).reshape(t, b, d).transpose(0, 1).contiguous()
        st_feat = torch.stack(sts, dim=0).reshape(t, b, h, 3).permute(1, 0, 3, 2).reshape(b, t, 3 * h).contiguous()
        lap_out, (zr_f, zi_f), all_z = self.lap(
            x, (None if state is None else (st.z_re, st.z_im)), return_all=return_all_states
        )

        final_st = KHLState(S=S, P=P, c_ema=c_final, z_re=zr_f, z_im=zi_f)
        all_st = None
        if return_all_states:
            all_st = KHLState(
                S=torch.stack(all_S, dim=1),   # [B, T, H, dh, dh]
                P=torch.stack(all_P, dim=1),   # [B, T, H, dh, dh]
                c_ema=c_all,                   # [B, T, D]
                z_re=all_z[0],                 # [B, T, D/2]
                z_im=all_z[1],                 # [B, T, D/2]
            )
        return self.wo((o_khl + lap_out).to(x.dtype)), st_feat.to(x.dtype), final_st, all_st


class HBCFFN(nn.Module):
    """HBC v1: parallel group butterflies + cached Kronecker Hadamard + KHL state coordinator."""
    def __init__(self, d: int, r_group: int, n_groups: int, n_heads: int, n_layers: int):
        super().__init__()
        self.d = d
        self.G = n_groups
        self.dg = d // n_groups
        self.rg = r_group
        self.state_dim = 3 * n_heads

        hbc_res = (0.02 / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)
        self.w1_g = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w1_u = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w1_d = nn.Parameter(torch.randn(self.G, self.rg, self.dg) * hbc_res)
        self.w2_g = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w2_u = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w2_d = nn.Parameter(torch.randn(self.G, self.rg, self.dg) * hbc_res)

        self.alpha1 = nn.Parameter(torch.ones(d))
        self.alpha2 = nn.Parameter(torch.ones(d))
        self.w_coord = nn.Linear(self.state_dim, d, bias=False)
        nn.init.zeros_(self.w_coord.weight)

    def forward(self, x: torch.Tensor, st_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        xt = x.reshape(-1, self.G, self.dg).transpose(0, 1).contiguous()
        g1, u1 = torch.bmm(xt, torch.cat([self.w1_g, self.w1_u], dim=-1)).chunk(2, dim=-1)
        y1 = torch.bmm(F.silu(g1) * u1, self.w1_d).transpose(0, 1).contiguous().reshape(-1, self.d)
        z = ortho_hadamard(y1)
        if st_feat is not None:
            gate = torch.sigmoid(self.w_coord(st_feat.reshape(-1, self.state_dim)))
            z = z * (self.alpha1 + gate)
        else:
            z = z * self.alpha1
        zt = z.reshape(-1, self.G, self.dg).transpose(0, 1).contiguous()
        g2, u2 = torch.bmm(zt, torch.cat([self.w2_g, self.w2_u], dim=-1)).chunk(2, dim=-1)
        y2 = torch.bmm(F.silu(g2) * u2, self.w2_d).transpose(0, 1).contiguous().reshape(-1, self.d)
        return (y1 * self.alpha2 + y2).reshape(*orig_shape)


class HBCSlabFFN(nn.Module):
    """HBC-Slab v1: 25% always-on Hot HBC Core + M=8 Top-2 Cold Slabs (2-bit router sieve)."""
    def __init__(
        self,
        d: int,
        hot_r_group: int,
        n_groups: int,
        n_heads: int,
        n_layers: int,
        n_slabs: int = 8,
        top_k: int = 2,
        shortlist_m: int = 4,
        r_chunk: int = 24,
        cold_dropout: float = 0.0,
    ):
        super().__init__()
        self.d = d
        self.M = n_slabs
        self.K = top_k
        self.shortlist_m = shortlist_m
        self.rc = r_chunk
        self.cold_dropout = cold_dropout

        self.hot_core = HBCFFN(d, hot_r_group, n_groups, n_heads, n_layers)
        self.w_rx = nn.Parameter(torch.randn(self.M, d) * 0.02)
        self.w_rs = nn.Parameter(torch.zeros(self.M, 3 * n_heads))
        self.b_r = nn.Parameter(torch.zeros(self.M))

        hbc_res = (0.02 / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)
        self.slab_wg = nn.Parameter(torch.randn(self.M, d, r_chunk) * 0.02)
        self.slab_wu = nn.Parameter(torch.randn(self.M, d, r_chunk) * 0.02)
        self.slab_wd = nn.Parameter(torch.randn(self.M, r_chunk, d) * hbc_res)
        self.slab_scale = nn.Parameter(torch.tensor(0.5))

    @torch.no_grad()
    def _quant_shortlist(self, xf: torch.Tensor, s_part: torch.Tensor) -> torch.Tensor:
        w = self.w_rx.float()
        sigma = torch.sqrt((w * w).mean(dim=-1, keepdim=True) + 1e-12)
        thr = 0.9816 * sigma
        q = torch.where(w >= thr, 3.0, torch.where(w >= 0.0, 1.0, torch.where(w <= -thr, -3.0, -1.0)))
        sc = (w * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        zc = F.linear(xf.float(), q * sc) + s_part.float()
        return torch.topk(zc, k=self.shortlist_m, dim=-1).indices

    def forward(
        self,
        x: torch.Tensor,
        st_feat: Optional[torch.Tensor] = None,
        use_cold_slabs: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_hot = self.hot_core(x, st_feat)
        if not use_cold_slabs:
            return y_hot, x.new_zeros(())
        if self.training and self.cold_dropout > 0.0 and random.random() < self.cold_dropout:
            return y_hot, x.new_zeros(())

        orig_shape = x.shape
        xf = x.reshape(-1, self.d)
        n = xf.shape[0]
        if st_feat is not None:
            s_part = F.linear(st_feat.reshape(n, -1), self.w_rs, self.b_r)
        else:
            s_part = self.b_r.view(1, self.M).expand(n, self.M)

        sl_idx = self._quant_shortlist(xf, s_part)
        logits = F.linear(xf, self.w_rx) + s_part
        probs = F.softmax(logits.float(), dim=-1)
        sl_logits = torch.gather(logits, -1, sl_idx)
        top_loc = torch.topk(sl_logits, k=self.K, dim=-1)
        top_idx = torch.gather(sl_idx, -1, top_loc.indices)
        top_w = F.softmax(top_loc.values.float(), dim=-1).to(x.dtype)

        with torch.no_grad():
            onehot = F.one_hot(top_idx, num_classes=self.M).float().sum(dim=1) / float(self.K)
            frac_tok = onehot.mean(dim=0)
        aux_loss = float(self.M) * (frac_tok * probs.mean(dim=0)).sum()

        routes = top_idx.reshape(-1)
        tok_ids = torch.arange(n, device=xf.device).unsqueeze(1).expand(n, self.K).reshape(-1)
        oh = F.one_hot(routes, num_classes=self.M).to(torch.int32)
        cap = int(oh.sum(dim=0).max().item())
        if cap == 0:
            y_slab = torch.zeros_like(xf)
        else:
            slot_pos = (oh.cumsum(dim=0) - 1).gather(1, routes.unsqueeze(1)).squeeze(1).to(torch.long)
            x_pad = xf.new_zeros(self.M, cap, self.d)
            x_pad[routes, slot_pos] = xf[tok_ids]
            w_gu = torch.cat([self.slab_wg, self.slab_wu], dim=-1)
            gm, um = torch.bmm(x_pad, w_gu).chunk(2, dim=-1)
            cm_pad = torch.bmm(F.silu(gm) * um, self.slab_wd)
            cm_sel = ortho_hadamard(cm_pad[routes, slot_pos]).view(n, self.K, self.d)
            y_slab = (cm_sel * top_w.unsqueeze(-1)).sum(dim=1)

        return y_hot + self.slab_scale.to(x.dtype) * y_slab.reshape(*orig_shape), aux_loss


class Q2SieveHead:
    """Zero-retrain 2-bit symmetric coarse-to-fine LM-Head Sieve (V=2048 -> Top-K)."""
    def __init__(self, weight: torch.Tensor, top_k: int = 64):
        self.w_fp32 = weight.detach().float().contiguous()
        self.vocab_size, self.d_model = self.w_fp32.shape
        self.top_k = min(top_k, self.vocab_size)
        sigma = torch.sqrt((self.w_fp32 * self.w_fp32).mean(dim=-1, keepdim=True) + 1e-12)
        thr = 0.9816 * sigma
        q = torch.where(
            self.w_fp32 >= thr, 3.0,
            torch.where(self.w_fp32 >= 0.0, 1.0, torch.where(self.w_fp32 <= -thr, -3.0, -1.0)),
        )
        sc = (self.w_fp32 * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        self.w_q2 = (q * sc).contiguous()
        self.fp32_bytes = self.vocab_size * self.d_model * 4
        self.q2_bytes = (self.vocab_size * self.d_model) // 4 + self.vocab_size * 4

    @torch.no_grad()
    def predict_topk_and_top1(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = h.float().reshape(-1, self.d_model)
        coarse = hf @ self.w_q2.t()
        idx = torch.topk(coarse, k=self.top_k, dim=-1).indices
        w_sel = self.w_fp32[idx]
        exact = torch.einsum("nd,nkd->nk", hf, w_sel)
        best_loc = exact.argmax(dim=-1, keepdim=True)
        top1 = torch.gather(idx, -1, best_loc).squeeze(-1)
        return top1, idx, exact

    @torch.no_grad()
    def topk_candidates(self, h: torch.Tensor, k_out: int) -> torch.Tensor:
        _, idx, exact = self.predict_topk_and_top1(h)
        k_use = min(k_out, self.top_k)
        loc = torch.topk(exact, k=k_use, dim=-1).indices
        return torch.gather(idx, -1, loc)

    def bw_reduction_pct(self) -> float:
        active = self.q2_bytes + self.top_k * self.d_model * 4
        return 100.0 * (1.0 - active / float(self.fp32_bytes))


# ==============================================================================
# 3. STAGE-1 MATHEMATICAL TEMPORAL DRAFTERS (Detached — 0 Base PPL Interference!)
# ==============================================================================
class MTPParallelHead(nn.Module):
    """Tier 1B — Blind Medusa-style parallel K=4 Hadamard-gated residual heads."""
    def __init__(self, d: int, k_draft: int = 4, rank: int = 64):
        super().__init__()
        self.k_draft = k_draft
        self.norms = nn.ModuleList([RSLN() for _ in range(k_draft)])
        self.wg = nn.ModuleList([nn.Linear(d, rank, bias=False) for _ in range(k_draft)])
        self.wu = nn.ModuleList([nn.Linear(d, rank, bias=False) for _ in range(k_draft)])
        self.wd = nn.ModuleList([nn.Linear(rank, d, bias=False) for _ in range(k_draft)])
        for m in self.wd:
            nn.init.normal_(m.weight, std=0.01)

    def forward_states(self, h: torch.Tensor) -> List[torch.Tensor]:
        zs = []
        for k in range(self.k_draft):
            u = ortho_hadamard(self.norms[k](h))
            delta = self.wd[k](F.silu(self.wg[k](u)) * self.wu[k](u))
            zs.append(h + delta)
        return zs


class MTPHadamardStepper(nn.Module):
    """Tier 1C — Ruby EAGLE-style token-conditioned Hadamard-Gated Latent Stepper.
    z_k = z_{k-1} + W_d(silu(W_g(u_k)) * W_u(u_k)), u_k = RSLN(ortho_hadamard(z_{k-1} + emb(tok_k)))
    Predicts token y_{t+1+k} using the SHARED lm_head (or Q2-Sieve!).
    """
    def __init__(self, d: int, k_draft: int = 4, rank: int = 64):
        super().__init__()
        self.k_draft = k_draft
        self.norms = nn.ModuleList([RSLN() for _ in range(k_draft)])
        self.wg = nn.ModuleList([nn.Linear(d, rank, bias=False) for _ in range(k_draft)])
        self.wu = nn.ModuleList([nn.Linear(d, rank, bias=False) for _ in range(k_draft)])
        self.wd = nn.ModuleList([nn.Linear(rank, d, bias=False) for _ in range(k_draft)])
        self.emb_scale = nn.Parameter(torch.full((k_draft,), 0.5))
        for m in self.wd:
            nn.init.normal_(m.weight, std=0.01)

    def step_latent(self, z_prev: torch.Tensor, tok_emb: torch.Tensor, k_idx: int) -> torch.Tensor:
        mixed = ortho_hadamard(z_prev + self.emb_scale[k_idx] * tok_emb)
        u = self.norms[k_idx](mixed)
        return z_prev + self.wd[k_idx](F.silu(self.wg[k_idx](u)) * self.wu[k_idx](u))


# ==============================================================================
# 4. FULL RUBY-v1 MODEL
# ==============================================================================
class RubyBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, n_layers: int, ffn_mode: str, cold_dropout: float = 0.0):
        super().__init__()
        self.ffn_mode = ffn_mode
        self.n1 = RSLN()
        self.mixer = KHLv3Mixer(d, n_heads)
        self.n2 = RSLN()
        if ffn_mode == "hbc":
            self.ffn = HBCFFN(d, r_group=60, n_groups=4, n_heads=n_heads, n_layers=n_layers)
        else:
            self.ffn = HBCSlabFFN(
                d, hot_r_group=32, n_groups=4, n_heads=n_heads, n_layers=n_layers,
                n_slabs=8, top_k=2, shortlist_m=4, r_chunk=24, cold_dropout=cold_dropout,
            )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[KHLState] = None,
        return_all_states: bool = False,
        use_cold_slabs: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, KHLState, Optional[KHLState]]:
        mo, st_feat, fin_st, all_st = self.mixer(self.n1(x), state=state, return_all_states=return_all_states)
        x = x + mo
        if self.ffn_mode == "hbc":
            fo = self.ffn(self.n2(x), st_feat)
            aux = x.new_zeros(())
        else:
            fo, aux = self.ffn(self.n2(x), st_feat, use_cold_slabs=use_cold_slabs)
        return x + fo, aux, fin_st, all_st


class RubyTimeSieveLM(nn.Module):
    def __init__(
        self,
        vocab: int = 2048,
        d: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        ffn_mode: str = "hbc",
        cold_dropout: float = 0.0,
        k_draft: int = 4,
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_mode = ffn_mode
        self.k_draft = k_draft

        self.tok_emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [RubyBlock(d, n_heads, n_layers, ffn_mode, cold_dropout=cold_dropout) for _ in range(n_layers)]
        )
        self.norm_f = RSLN()
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight-tied

        # Detached Stage-1 Time-Sieve draft heads
        self.mtp_par = MTPParallelHead(d, k_draft=k_draft, rank=64)
        self.mtp_step = MTPHadamardStepper(d, k_draft=k_draft, rank=64)

        self._init_base()

    def _init_base(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        res_sc = 1.0 / math.sqrt(2.0 * self.n_layers)
        for blk in self.blocks:
            for name, p in blk.mixer.named_parameters():
                if name.endswith("wo.weight"):
                    nn.init.normal_(p, std=0.02 * res_sc)
                elif name.endswith(".weight") and p.ndim == 2:
                    nn.init.normal_(p, std=0.02)
                elif name.endswith(".bias"):
                    nn.init.zeros_(p)

    def forward(
        self,
        idx: torch.Tensor,
        states: Optional[List[KHLState]] = None,
        return_all_states: bool = False,
        use_cold_slabs: bool = True,
        return_hidden: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[KHLState], Optional[List[KHLState]], Optional[torch.Tensor]]:
        x = self.tok_emb(idx)
        aux_tot = x.new_zeros(())
        new_states: List[KHLState] = []
        all_states: Optional[List[KHLState]] = [] if return_all_states else None
        for i, blk in enumerate(self.blocks):
            st_i = None if states is None else states[i]
            x, aux, fin_i, all_i = blk(
                x, state=st_i, return_all_states=return_all_states, use_cold_slabs=use_cold_slabs
            )
            aux_tot = aux_tot + aux
            new_states.append(fin_i)
            if return_all_states:
                all_states.append(all_i)
        h = self.norm_f(x)
        logits = self.lm_head(h)
        aux_mean = aux_tot / float(self.n_layers)
        return logits, aux_mean, new_states, all_states, (h if return_hidden else None)

    def count_params(self) -> Dict[str, int]:
        draft_p = sum(p.numel() for p in self.mtp_par.parameters()) + sum(p.numel() for p in self.mtp_step.parameters())
        mtp_par_p = sum(p.numel() for p in self.mtp_par.parameters())
        mtp_step_p = sum(p.numel() for p in self.mtp_step.parameters())
        tot_all = sum(p.numel() for p in self.parameters())
        base = tot_all - draft_p
        ffn_tot = sum(p.numel() for b in self.blocks for p in b.ffn.parameters())
        hot_ffn = ffn_tot
        cold_ffn_stored = 0
        cold_ffn_active = 0
        if self.ffn_mode == "hbc_slab":
            cold_ffn_stored = sum(
                b.ffn.slab_wg.numel() + b.ffn.slab_wu.numel() + b.ffn.slab_wd.numel()
                for b in self.blocks
            )
            cold_ffn_active = cold_ffn_stored // 4  # Top-2 of M=8 = 25%
            hot_ffn = ffn_tot - cold_ffn_stored
        return {
            "base_stored": base,
            "base_active": base - cold_ffn_stored + cold_ffn_active,
            "hot_ffn": hot_ffn,
            "cold_ffn_stored": cold_ffn_stored,
            "cold_ffn_active": cold_ffn_active,
            "mtp_par_params": mtp_par_p,
            "mtp_step_params": mtp_step_p,
        }


GEO_KEYS = ("c_rho", "a_raw", "beta_raw", "p_gamma", "s0", "lap_decay", "lap_freq", "lap_gate",
            ".g", ".c", "alpha1", "alpha2", "b_r", "slab_scale", "emb_scale")


def build_optimizers(model: RubyTimeSieveLM, base_lr: float = 3e-3, wd: float = 0.02):
    draft_ids = set(id(p) for p in model.mtp_par.parameters()) | set(id(p) for p in model.mtp_step.parameters())
    geo_p, dec_p, nodec_p, draft_p = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in draft_ids:
            draft_p.append(p)
        elif any(name.endswith(k) or (k in name) for k in GEO_KEYS) and p.ndim <= 1:
            geo_p.append(p)
        elif p.ndim >= 2 and "tok_emb" not in name:
            dec_p.append(p)
        else:
            nodec_p.append(p)
    base_opt = torch.optim.AdamW([
        {"params": dec_p, "lr": base_lr, "weight_decay": wd},
        {"params": nodec_p, "lr": base_lr, "weight_decay": 0.0},
        {"params": geo_p, "lr": base_lr * 3.0, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), eps=1e-8)
    draft_opt = torch.optim.AdamW(draft_p, lr=base_lr, weight_decay=0.01, betas=(0.9, 0.95))
    return base_opt, draft_opt


# ==============================================================================
# 5. TIME-SIEVE STAGE-1 DRAFTERS & EXACT LOSSLESS PARALLEL VERIFICATION
# ==============================================================================
def ngram_draft(history: List[int], k: int = 4, max_n: int = 4, min_n: int = 2) -> Optional[List[int]]:
    """Tier 0: suffix n-gram lookup on current context (matches Lila's spec lookup)."""
    n_h = len(history)
    if n_h < min_n + 1:
        return None
    for ng in range(min(max_n, n_h - 1), min_n - 1, -1):
        pat = history[-ng:]
        for pos in range(n_h - ng - 1, -1, -1):
            if history[pos:pos + ng] == pat:
                start = pos + ng
                cand = history[start:start + k]
                if len(cand) >= 1:
                    while len(cand) < k:
                        cand.append(cand[-1])
                    return cand[:k]
    return None


@torch.no_grad()
def draft_hot_core(
    model: RubyTimeSieveLM, x0: int, st0: List[KHLState], k_draft: int = 4
) -> List[int]:
    """Tier 1A: HBC-Slab Hot-Core-only self-speculation (0 extra params, 0 cold reads!)."""
    cur_st = [KHLState(s.S.clone(), s.P.clone(), s.c_ema.clone(), s.z_re.clone(), s.z_im.clone()) for s in st0]
    tok = x0
    drafts: List[int] = []
    for _ in range(k_draft):
        inp = torch.tensor([[tok]], dtype=torch.long)
        lg, _, cur_st, _, _ = model(inp, states=cur_st, return_all_states=False, use_cold_slabs=False)
        tok = int(lg[0, 0].argmax().item())
        drafts.append(tok)
    return drafts


@torch.no_grad()
def draft_mtp_parallel(model: RubyTimeSieveLM, h0: torch.Tensor) -> List[int]:
    """Tier 1B: blind parallel K-head prediction from h0 [D]."""
    zs = model.mtp_par.forward_states(h0.unsqueeze(0))
    drafts = [int(model.lm_head(z[0]).argmax().item()) for z in zs]
    return drafts


@torch.no_grad()
def draft_mtp_stepper_lanes(
    model: RubyTimeSieveLM,
    h0: torch.Tensor,
    first_tok_override: Optional[int] = None,
    width: int = 1,
    q2_sieve: Optional[Q2SieveHead] = None,
    k_draft: int = 4,
    ng_draft: Optional[List[int]] = None,
) -> List[List[int]]:
    """Tier 1C/D/E/F: builds W draft sequences of length K using Hadamard-Gated Latent Stepper
    (and optional Q2-Sieve 2-bit head + Tier 0 N-gram priority lane).
    """
    lanes: List[List[int]] = []
    if ng_draft is not None:
        lanes.append(list(ng_draft[:k_draft]))

    if len(lanes) >= width:
        return lanes[:width]

    need = width - len(lanes)
    # Candidate first tokens (k=0 step) from h0
    if first_tok_override is not None:
        first_cands = [first_tok_override]
    elif q2_sieve is not None:
        c = q2_sieve.topk_candidates(h0.unsqueeze(0), k_out=need + 2)[0].tolist()
        first_cands = c
    else:
        lg0 = model.lm_head(h0)
        first_cands = torch.topk(lg0, k=min(need + 2, model.vocab)).indices.tolist()

    # Ensure unique lane starts when possible
    used_first = {ln[0] for ln in lanes} if lanes else set()
    chosen_first: List[int] = []
    for c in first_cands:
        if len(chosen_first) >= need:
            break
        if c not in used_first or len(first_cands) <= need:
            chosen_first.append(int(c))
            used_first.add(int(c))
    while len(chosen_first) < need:
        chosen_first.append(int(first_cands[0]))

    # Roll out all chosen lanes in parallel with the Hadamard-Gated Latent Stepper
    z = h0.unsqueeze(0).expand(need, -1).contiguous()
    seq_lanes: List[List[int]] = [[t] for t in chosen_first]
    prev_toks = torch.tensor(chosen_first, dtype=torch.long)
    for k_idx in range(k_draft - 1):
        te = model.tok_emb(prev_toks)
        z = model.mtp_step.step_latent(z, te, k_idx)
        if q2_sieve is not None:
            nxt, _, _ = q2_sieve.predict_topk_and_top1(z)
        else:
            nxt = model.lm_head(z).argmax(dim=-1)
        nxt_list = nxt.tolist()
        for wi in range(need):
            seq_lanes[wi].append(int(nxt_list[wi]))
        prev_toks = nxt

    lanes.extend(seq_lanes)
    return lanes[:width]


@torch.no_grad()
def serial_decode_oracle(
    model: RubyTimeSieveLM, prompt: List[int], gen_len: int
) -> Tuple[List[int], List[KHLState], float]:
    """Exact B=1 serial decode oracle for strict 100.00% lossless parity assertions."""
    inp = torch.tensor([prompt], dtype=torch.long)
    lg, _, states, _, h_seq = model(inp, return_hidden=True)
    next_tok = int(lg[0, -1].argmax().item())
    gen = [next_tok]
    nll_sum = -float(F.log_softmax(lg[0, -1].float(), dim=-1)[next_tok].item())
    for _ in range(gen_len - 1):
        t_in = torch.tensor([[next_tok]], dtype=torch.long)
        lg, _, states, _, _ = model(t_in, states=states)
        next_tok = int(lg[0, 0].argmax().item())
        gen.append(next_tok)
        nll_sum += -float(F.log_softmax(lg[0, 0].float(), dim=-1)[next_tok].item())
    return gen, states, nll_sum / float(gen_len)


@torch.no_grad()
def time_sieve_decode(
    model: RubyTimeSieveLM,
    prompt: List[int],
    gen_len: int,
    strategy: str,
    q2_sieve: Optional[Q2SieveHead] = None,
    k_draft: int = 4,
) -> Tuple[List[int], List[KHLState], Dict[str, float]]:
    """Exact lossless Time-Sieve parallel multi-token decoder.
    Uses single batched parallel chunk verify [W, 1 + K] + exact O(1) KHL-v3 state slicing!
    """
    history = list(prompt)
    inp = torch.tensor([prompt], dtype=torch.long)
    lg, _, states, _, h_seq = model(inp, return_hidden=True)
    h_last = h_seq[0, -1]
    next_tok = int(lg[0, -1].argmax().item())
    gen = [next_tok]
    history.append(next_tok)

    passes = 0
    drafted_tok_tot = 0
    accepted_extra_tot = 0
    ng_hits = 0
    n_emitted_after_prefill = 0
    width_sum = 0

    while len(gen) < gen_len:
        rem = gen_len - len(gen)
        # Current verified token is next_tok; state `states` reflects BEFORE next_tok.
        ng = ngram_draft(history, k=k_draft) if ("ngram" in strategy or "hybrid" in strategy) else None
        if ng is not None:
            ng_hits += 1

        if strategy == "T0_ngram":
            if ng is None:
                # Single-token exact pass (no draft)
                t_in = torch.tensor([[next_tok]], dtype=torch.long)
                lg, _, states, _, h_seq = model(t_in, states=states, return_hidden=True)
                h_last = h_seq[0, 0]
                next_tok = int(lg[0, 0].argmax().item())
                gen.append(next_tok)
                history.append(next_tok)
                passes += 1
                width_sum += 1
                n_emitted_after_prefill += 1
                continue
            lanes = [ng]
        elif strategy == "T1A_hot_core":
            # Must step next_tok through full model? NO! Feed next_tok through hot core for draft,
            # then verify [next_tok, d1..dK] in ONE parallel cold-enabled pass!
            lanes = [draft_hot_core(model, next_tok, states, k_draft=k_draft)]
        elif strategy == "T1G_hot_plus_ngram":
            if ng is not None:
                lanes = [ng]
            else:
                lanes = [draft_hot_core(model, next_tok, states, k_draft=k_draft)]
        elif strategy == "T1B_mtp_parallel":
            # Need h AFTER next_tok? We approximate using h_last + tok_emb(next_tok) -> NO, wait:
            # We already have h_after_next_tok only AFTER verifying next_tok!
            # Wait: at the END of the previous verify pass, h_last IS h_after_prev_tok (the token whose
            # argmax produced next_tok)! So mtp_par predicts [y_{t+1}, y_{t+2}, y_{t+3}, y_{t+4}] where
            # index 0 IS next_tok's successor if trained on h_{t-1} -> (y_t, y_{t+1}, ...)!
            # To make it strictly aligned with the verified token next_tok, we step the tiny draft
            # head from h_last (which sits right BEFORE next_tok) using offset k=1..K (with next_tok known!).
            zs = model.mtp_par.forward_states(h_last.unsqueeze(0))
            lanes = [[int(model.lm_head(z[0]).argmax().item()) for z in zs]]
        elif strategy == "T1C_mtp_stepper":
            lanes = draft_mtp_stepper_lanes(
                model, h_last, first_tok_override=next_tok, width=1, q2_sieve=None, k_draft=k_draft + 1
            )
            lanes = [ln[1:] for ln in lanes]  # drop known next_tok at index 0 -> drafts [d1..dK]
        elif strategy == "T1C_mtp_stepper_q2":
            lanes = draft_mtp_stepper_lanes(
                model, h_last, first_tok_override=next_tok, width=1, q2_sieve=q2_sieve, k_draft=k_draft + 1
            )
            lanes = [ln[1:] for ln in lanes]
        elif strategy in ("T1D_hybrid_w1", "T1E_hybrid_beam2", "T1F_hybrid_beam4"):
            w = 1 if strategy == "T1D_hybrid_w1" else (2 if strategy == "T1E_hybrid_beam2" else 4)
            if w == 1:
                if ng is not None:
                    lanes = [ng]
                else:
                    lns = draft_mtp_stepper_lanes(
                        model, h_last, first_tok_override=next_tok, width=1, q2_sieve=q2_sieve, k_draft=k_draft + 1
                    )
                    lanes = [lns[0][1:]]
            else:
                # Build W distinct branches of [d1..dK] conditioned on verified next_tok!
                z_base = model.mtp_step.step_latent(
                    h_last.unsqueeze(0), model.tok_emb(torch.tensor([next_tok], dtype=torch.long)), 0
                )
                lanes = []
                if ng is not None:
                    lanes.append(list(ng[:k_draft]))
                need = w - len(lanes)
                if q2_sieve is not None:
                    cands = q2_sieve.topk_candidates(z_base, k_out=need + 2)[0].tolist()
                else:
                    cands = torch.topk(model.lm_head(z_base[0]), k=min(need + 2, model.vocab)).indices.tolist()
                used = {ln[0] for ln in lanes} if lanes else set()
                d1s: List[int] = []
                for c in cands:
                    if len(d1s) >= need:
                        break
                    if c not in used or len(cands) <= need:
                        d1s.append(int(c))
                        used.add(int(c))
                while len(d1s) < need:
                    d1s.append(int(cands[0]))
                z_roll = z_base.expand(need, -1).contiguous()
                roll_lanes = [[t] for t in d1s]
                prev_t = torch.tensor(d1s, dtype=torch.long)
                for k_i in range(1, k_draft):
                    z_roll = model.mtp_step.step_latent(z_roll, model.tok_emb(prev_t), k_i)
                    if q2_sieve is not None:
                        nxt_t, _, _ = q2_sieve.predict_topk_and_top1(z_roll)
                    else:
                        nxt_t = model.lm_head(z_roll).argmax(dim=-1)
                    nl = nxt_t.tolist()
                    for wi in range(need):
                        roll_lanes[wi].append(int(nl[wi]))
                    prev_t = nxt_t
                lanes.extend(roll_lanes)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        w_act = len(lanes)
        verify_seqs = [[next_tok] + ln[:k_draft] for ln in lanes]
        v_in = torch.tensor(verify_seqs, dtype=torch.long)  # [W, 1 + K]
        st_exp = [
            KHLState(
                s.S.unsqueeze(0).expand(w_act, -1, -1, -1).reshape(w_act * model.n_heads, model.d // model.n_heads, model.d // model.n_heads).contiguous()
                if s.S.shape[0] == model.n_heads else s.S,
                s.P.unsqueeze(0).expand(w_act, -1, -1, -1).reshape(w_act * model.n_heads, model.d // model.n_heads, model.d // model.n_heads).contiguous()
                if s.P.shape[0] == model.n_heads else s.P,
                s.c_ema.expand(w_act, -1).contiguous() if s.c_ema.shape[0] == 1 else s.c_ema,
                s.z_re.expand(w_act, -1).contiguous() if s.z_re.shape[0] == 1 else s.z_re,
                s.z_im.expand(w_act, -1).contiguous() if s.z_im.shape[0] == 1 else s.z_im,
            )
            for s in states
        ]

        # ONE parallel chunk verification pass across all W lanes x (1 + K) positions!
        lg_v, _, _, all_st, h_v = model(v_in, states=st_exp, return_all_states=True, use_cold_slabs=True, return_hidden=True)
        preds_v = lg_v.argmax(dim=-1)  # [W, 1 + K]

        # Pick lane with longest exact match against verifier greedy predictions
        best_lane = 0
        best_accept = -1
        for wi in range(w_act):
            acc = 0
            for j in range(k_draft):
                if int(preds_v[wi, j].item()) == verify_seqs[wi][j + 1]:
                    acc += 1
                else:
                    break
            if acc > best_accept:
                best_accept = acc
                best_lane = wi

        emitted = [verify_seqs[best_lane][j + 1] for j in range(best_accept)]
        bonus_tok = int(preds_v[best_lane, best_accept].item())
        emitted.append(bonus_tok)

        # Clip to remaining target length & slice exact O(1) state snapshot (ZERO rollback compute!)
        if len(emitted) > rem:
            keep = rem
            emitted = emitted[:keep]
            commit_t = keep - 1
        else:
            commit_t = best_accept

        gen.extend(emitted)
        history.extend(emitted)
        states = clone_state_lane(all_st, best_lane, commit_t, expand_b=1)
        h_last = h_v[best_lane, commit_t]
        next_tok = emitted[-1]

        passes += 1
        drafted_tok_tot += k_draft
        accepted_extra_tot += max(0, len(emitted) - 1)
        n_emitted_after_prefill += len(emitted)
        width_sum += w_act

    stats = {
        "passes": float(passes),
        "emitted": float(n_emitted_after_prefill),
        "e_tok_per_pass": float(n_emitted_after_prefill) / float(max(1, passes)),
        "accept_rate": float(accepted_extra_tot) / float(max(1, drafted_tok_tot)),
        "ng_hit_rate": float(ng_hits) / float(max(1, passes)),
        "mean_width": float(width_sum) / float(max(1, passes)),
    }
    return gen, states, stats


# ==============================================================================
# 6. STOCHASTIC (T=0.8) LEVIATHAN / CHEN LOSSLESS SPECULATIVE SAMPLING AUDIT
# ==============================================================================
@torch.no_grad()
def stochastic_speculative_audit(
    model: RubyTimeSieveLM, prompts: List[List[int]], gen_len: int = 64, temp: float = 0.8, k_draft: int = 4
) -> Dict[str, float]:
    torch.manual_seed(777)
    tot_passes = 0
    tot_emitted = 0
    tot_nll_spec = 0.0
    tot_acc_prob_sum = 0.0
    tot_checks = 0

    for prompt in prompts:
        inp = torch.tensor([prompt], dtype=torch.long)
        lg, _, states, _, h_seq = model(inp, return_hidden=True)
        h_last = h_seq[0, -1]
        probs = F.softmax(lg[0, -1].float() / temp, dim=-1)
        next_tok = int(torch.multinomial(probs, 1).item())
        tot_nll_spec += -float(torch.log(probs[next_tok].clamp_min(1e-12)).item())
        gen = [next_tok]

        while len(gen) < gen_len:
            rem = gen_len - len(gen)
            # Draft K tokens with Stepper + sample from draft distribution q(x)
            z = model.mtp_step.step_latent(h_last.unsqueeze(0), model.tok_emb(torch.tensor([next_tok], dtype=torch.long)), 0)
            q_dists = []
            d_toks = []
            for k_i in range(k_draft):
                qd = F.softmax(model.lm_head(z[0]).float() / temp, dim=-1)
                dt = int(torch.multinomial(qd, 1).item())
                q_dists.append(qd)
                d_toks.append(dt)
                if k_i + 1 < k_draft:
                    z = model.mtp_step.step_latent(z, model.tok_emb(torch.tensor([dt], dtype=torch.long)), k_i + 1)

            v_seq = [next_tok] + d_toks
            lg_v, _, _, all_st, h_v = model(
                torch.tensor([v_seq], dtype=torch.long),
                states=states, return_all_states=True, use_cold_slabs=True, return_hidden=True,
            )
            p_dists = F.softmax(lg_v[0].float() / temp, dim=-1)  # [1+K, V]

            emitted: List[int] = []
            commit_t = 0
            rejected = False
            for j in range(k_draft):
                dt = d_toks[j]
                pj = float(p_dists[j, dt].item())
                qj = float(q_dists[j][dt].item())
                acc_p = min(1.0, pj / max(1e-12, qj))
                tot_acc_prob_sum += acc_p
                tot_checks += 1
                if torch.rand(()).item() < acc_p:
                    emitted.append(dt)
                    tot_nll_spec += -float(torch.log(p_dists[j, dt].clamp_min(1e-12)).item())
                    commit_t = j + 1
                else:
                    # Residual distribution norm(max(0, p - q)) — exact Leviathan/Chen!
                    res = (p_dists[j] - q_dists[j]).clamp_min(0.0)
                    s_res = float(res.sum().item())
                    if s_res > 1e-8:
                        res = res / s_res
                    else:
                        res = p_dists[j]
                    corr = int(torch.multinomial(res, 1).item())
                    emitted.append(corr)
                    tot_nll_spec += -float(torch.log(p_dists[j, corr].clamp_min(1e-12)).item())
                    commit_t = j
                    rejected = True
                    break
            if not rejected:
                bonus = int(torch.multinomial(p_dists[k_draft], 1).item())
                emitted.append(bonus)
                tot_nll_spec += -float(torch.log(p_dists[k_draft, bonus].clamp_min(1e-12)).item())
                commit_t = k_draft

            if len(emitted) > rem:
                emitted = emitted[:rem]
                commit_t = len(emitted) - 1

            gen.extend(emitted)
            states = clone_state_lane(all_st, 0, commit_t, expand_b=1)
            h_last = h_v[0, commit_t]
            next_tok = emitted[-1]
            tot_passes += 1
            tot_emitted += len(emitted)

    # Exact B=1 T=0.8 baseline NLL for distributional sanity check
    torch.manual_seed(777)
    tot_nll_b1 = 0.0
    tot_tok_b1 = 0
    for prompt in prompts:
        lg, _, states, _, _ = model(torch.tensor([prompt], dtype=torch.long))
        p = F.softmax(lg[0, -1].float() / temp, dim=-1)
        nt = int(torch.multinomial(p, 1).item())
        tot_nll_b1 += -float(torch.log(p[nt].clamp_min(1e-12)).item())
        tot_tok_b1 += 1
        for _ in range(gen_len - 1):
            lg, _, states, _, _ = model(torch.tensor([[nt]], dtype=torch.long), states=states)
            p = F.softmax(lg[0, 0].float() / temp, dim=-1)
            nt = int(torch.multinomial(p, 1).item())
            tot_nll_b1 += -float(torch.log(p[nt].clamp_min(1e-12)).item())
            tot_tok_b1 += 1

    return {
        "temp": temp,
        "e_tok_per_pass": float(tot_emitted) / float(max(1, tot_passes)),
        "mean_accept_prob": tot_acc_prob_sum / float(max(1, tot_checks)),
        "spec_mean_nll": tot_nll_spec / float(len(prompts) * gen_len),
        "b1_mean_nll": tot_nll_b1 / float(tot_tok_b1),
    }


# ==============================================================================
# 7. SELF-VERIFICATION (--verify)
# ==============================================================================
def run_verify() -> None:
    print("=== Phase 9 Ruby Time-Sieve v1 (RTS-1): Exact Parity Verification ===")
    torch.manual_seed(42)
    for d in (128, 384):
        x = torch.randn(2, 5, d)
        y1 = ortho_hadamard(x)
        y2 = ortho_hadamard(y1)
        err = (y2 - x).abs().max().item()
        assert err < 1e-5, f"Hadamard Q^2!=I at D={d}: {err}"
    print("  [Check 1] ortho_hadamard Q^2=I (128, 384): PASS")

    for mode in ("hbc", "hbc_slab"):
        torch.manual_seed(42)
        m = RubyTimeSieveLM(vocab=256, d=128, n_heads=8, n_layers=3, ffn_mode=mode)
        m.eval()
        # Check RSLN healthy std
        x_in = torch.randn(2, 16, 128) * 0.02
        r_std = m.blocks[0].n1(x_in).std().item()
        assert 0.7 < r_std < 1.2, f"Unhealthy RSLN std={r_std}"

        # Parallel chunk vs serial B=1 logit & state parity
        seq = torch.randint(0, 256, (1, 12))
        with torch.no_grad():
            lg_par, _, st_par, all_par, _ = m(seq, return_all_states=True)
            st_ser = None
            lg_ser_list = []
            for t in range(12):
                lg_t, _, st_ser, _, _ = m(seq[:, t:t + 1], states=st_ser)
                lg_ser_list.append(lg_t)
                for li in range(3):
                    dS = (all_par[li].S[0, t] - st_ser[li].S.view(8, 16, 16)).abs().max().item()
                    dP = (all_par[li].P[0, t] - st_ser[li].P.view(8, 16, 16)).abs().max().item()
                    dC = (all_par[li].c_ema[0, t] - st_ser[li].c_ema[0]).abs().max().item()
                    dZr = (all_par[li].z_re[0, t] - st_ser[li].z_re[0]).abs().max().item()
                    assert max(dS, dP, dC, dZr) < 1e-5, f"{mode} state mismatch at t={t}, li={li}: {max(dS, dP, dC, dZr)}"
            lg_ser = torch.cat(lg_ser_list, dim=1)
            ldiff = (lg_par - lg_ser).abs().max().item()
            assert ldiff < 1e-5, f"{mode} logit mismatch: {ldiff}"
            lg_fft, _, st_fft, _, _ = m(seq, states=None, return_all_states=False)
            fft_ld = (lg_fft - lg_ser).abs().max().item()
            fft_sd = max(
                (st_fft[li].c_ema - st_ser[li].c_ema).abs().max().item()
                for li in range(3)
            )
            assert fft_ld < 1e-5 and fft_sd < 1e-5, f"{mode} FFT mismatch: ld={fft_ld}, sd={fft_sd}"

        # Exact lossless multi-token decode check across every strategy
        prompt = [10, 20, 30, 40, 10, 20, 30, 40, 50, 60]
        q2 = Q2SieveHead(m.lm_head.weight, top_k=32)
        oracle_toks, oracle_st, _ = serial_decode_oracle(m, prompt, gen_len=16)
        strats = ["T0_ngram", "T1B_mtp_parallel", "T1C_mtp_stepper", "T1C_mtp_stepper_q2",
                  "T1D_hybrid_w1", "T1E_hybrid_beam2", "T1F_hybrid_beam4"]
        if mode == "hbc_slab":
            strats += ["T1A_hot_core", "T1G_hot_plus_ngram"]
        for s_name in strats:
            got_toks, got_st, st_info = time_sieve_decode(m, prompt, gen_len=16, strategy=s_name, q2_sieve=q2)
            assert got_toks == oracle_toks, f"{mode}/{s_name} token mismatch!"
            max_sd = 0.0
            for li in range(3):
                max_sd = max(
                    max_sd,
                    (got_st[li].S - oracle_st[li].S).abs().max().item(),
                    (got_st[li].P - oracle_st[li].P).abs().max().item(),
                    (got_st[li].c_ema - oracle_st[li].c_ema).abs().max().item(),
                )
            assert max_sd < 1e-4, f"{mode}/{s_name} final state mismatch: {max_sd}"
        pc = m.count_params()
        print(f"  [Check 2] {mode:8s} | rsln_std={r_std:.2f} | chunk==serial max_diff={ldiff:.2e} | "
              f"base={pc['base_stored']:,} | {len(strats)}/{len(strats)} strategies 100.00% LOSSLESS PASS")
    print("ALL TIME-SIEVE VERIFICATION CHECKS PASSED.")


# ==============================================================================
# 8. EVALUATION HELPERS & MAIN 3-SEED STUDY
# ==============================================================================
@torch.no_grad()
def eval_val_ppl(model: RubyTimeSieveLM, data: torch.Tensor, seq_len: int = 128, n_win: int = 24) -> float:
    model.eval()
    max_s = len(data) - seq_len - 1
    nw = min(n_win, max(1, max_s // seq_len))
    stride = max(1, max_s // nw)
    nll_tot = 0.0
    tok_tot = 0
    for w in range(nw):
        s = w * stride
        x = data[s:s + seq_len].unsqueeze(0)
        y = data[s + 1:s + seq_len + 1].unsqueeze(0)
        lg, _, _, _, _ = model(x)
        nll_tot += float(F.cross_entropy(lg.float().view(-1, model.vocab), y.view(-1), reduction="sum").item())
        tok_tot += y.numel()
    return math.exp(min(20.0, nll_tot / max(1, tok_tot)))


def build_eval_prompts(test_data: torch.Tensor, ood_data: torch.Tensor) -> List[Tuple[str, List[int]]]:
    prompts: List[Tuple[str, List[int]]] = []
    # 6 in-domain held-out book prompts (len 64)
    step_id = max(1, (len(test_data) - 200) // 6)
    for i in range(6):
        s = i * step_id
        prompts.append(("indomain", test_data[s:s + 64].tolist()))
    # 4 unseen OOD milestone_vault prompts (len 64)
    step_ood = max(1, (len(ood_data) - 200) // 4)
    for i in range(4):
        s = i * step_ood
        prompts.append(("ood", ood_data[s:s + 64].tolist()))
    # 2 repetitive/copy prompts (len 96: 32-token real snippet repeated 3x!)
    for i in range(2):
        s = i * 5000 + 123
        snip = test_data[s:s + 32].tolist()
        prompts.append(("repetitive", snip + snip + snip))
    return prompts


def compute_cost_axes_rows(summary_means: Dict[str, Dict[str, float]], model_meta: Dict[str, Dict[str, int]]) -> List[Dict]:
    """Analytical 3-separate-cost-axes accounting at 1M (measured params), 10M, 100M, 300M
    using ONLY the real measured E[tok/pass] from Part A!
    """
    rows: List[Dict] = []
    # Exact scaling specs (total_stored_MB in Q4/0.55B or FP16, hot_active_MB, cold_active_MB_per_pass)
    # Using FP32 for our 1M study model, and Q4_K-class (0.55 B/param) for 10M/100M/300M deployment.
    tiers = [
        ("1M_measured_FP32", 4.0,
         model_meta["ruby_hbc_slab_ts"]["base_stored"],
         model_meta["ruby_hbc_slab_ts"]["base_active"] - model_meta["ruby_hbc_slab_ts"]["cold_ffn_active"],
         model_meta["ruby_hbc_slab_ts"]["cold_ffn_active"],
         model_meta["ruby_hbc_slab_ts"]["mtp_step_params"]),
        ("10M_Q4K", 0.55, 9_730_597, 8_420_000, 1_310_597, 390_000),
        ("100M_Q4K", 0.55, 107_798_334, 84_600_000, 23_198_334, 1_200_000),
        ("300M_Q4K_Slab", 0.55, 428_771_474, 236_143_640, 58_147_962, 2_400_000),
    ]
    strat_cfg = [
        ("B1_serial", 1, 0, False),
        ("T0_ngram", 5, 0, False),
        ("T1A_hot_core", 5, 0, True),
        ("T1C_mtp_stepper", 5, 4, False),
        ("T1D_hybrid_w1", 5, 4, False),
        ("T1E_hybrid_beam2", 10, 4, False),
        ("T1F_hybrid_beam4", 20, 4, False),
    ]
    ms = summary_means.get("ruby_hbc_slab_ts", {})
    for tier_name, b_per_p, stored_p, hot_p, cold_act_p, draft_p in tiers:
        stored_mb = (stored_p + draft_p) * b_per_p / (1024.0 * 1024.0)
        for s_name, b_verify, n_draft_steps, is_hot in strat_cfg:
            if s_name == "B1_serial":
                e_tok = 1.0
                mw = 1.0
            else:
                info = ms.get(s_name, {})
                e_tok = float(info.get("e_tok_per_pass", 1.0))
                mw = float(info.get("mean_width", 1.0))
            draft_p_used = draft_p if n_draft_steps > 0 else (hot_p if is_hot else 0)
            extra_stored_mb = (draft_p if n_draft_steps > 0 else 0) * b_per_p / (1024.0 * 1024.0)
            # FLOPs/pass ~ 2 * (active_params * b_verify + draft_params * n_draft_steps)
            hot_draft_flops = 2.0 * hot_p * 4.0 if is_hot else 0.0
            flops_pass = 2.0 * (hot_p + cold_act_p) * b_verify + 2.0 * draft_p * n_draft_steps + hot_draft_flops
            flops_per_tok = flops_pass / max(1e-6, e_tok)
            # Physical cold bytes/pass = cold_act_p * b_per_p (read ONCE per verify pass regardless of B!)
            # Note: at W>1, worst-case distinct slabs could be up to 1.3-1.8x if lanes diverge; report 1.0x shared base + exact hot RAM bytes
            cold_mb_per_tok = (cold_act_p * b_per_p / (1024.0 * 1024.0)) / max(1e-6, e_tok)
            ram_mb_per_tok = ((hot_p + (draft_p if n_draft_steps > 0 else 0)) * b_per_p / (1024.0 * 1024.0)) / max(1e-6, e_tok)
            rows.append({
                "scale": tier_name,
                "strategy": s_name,
                "e_tok_per_pass": round(e_tok, 4),
                "mean_width": round(mw, 3),
                "stored_mb_total": round(stored_mb - (draft_p * b_per_p / (1024.0 * 1024.0)) + extra_stored_mb, 3),
                "mflops_per_emitted_tok": round(flops_per_tok / 1e6, 3),
                "ram_read_mb_per_tok": round(ram_mb_per_tok, 4),
                "cold_ssd_mb_per_tok_shared": round(cold_mb_per_tok, 4),
                "cold_bw_savings_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, e_tok)), 2),
            })
    return rows


def _write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _finalize_and_save(
    out_dir: str,
    models_order: List[str],
    seeds: List[int],
    steps: int,
    gen_len: int,
    n_prompts: int,
    train_rows: List[Dict],
    acc_rows: List[Dict],
    model_meta: Dict[str, Dict[str, int]],
    q2_audit_summary: Dict[str, Dict[str, float]],
    stoch_res: Optional[Dict[str, float]],
    total_sec: float,
) -> None:
    _write_csv(os.path.join(out_dir, "ts_train_quality.csv"), train_rows)
    _write_csv(os.path.join(out_dir, "ts_decode_acceptance.csv"), acc_rows)

    summary_means: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mk in models_order:
        summary_means[mk] = {}
        strats_seen = sorted({r["strategy"] for r in acc_rows if r["model"] == mk and r["regime"] == "ALL"})
        if not strats_seen:
            continue
        t_vals = [r for r in train_rows if r["model"] == mk]
        n_s = len(t_vals)
        print(f"\n=== {n_s}-Seed Summary: {mk} (ALL {n_prompts} prompts x {gen_len} tok = {n_s*n_prompts*gen_len:,} tokens) ===")
        vp = [r["val_ppl"] for r in t_vals]
        op = [r["ood_ppl"] for r in t_vals]
        print(f"  Val PPL={sum(vp)/len(vp):.2f} | Unseen OOD PPL={sum(op)/len(op):.2f} | 100.00% Exact Match")
        for sn in strats_seen:
            sr = [r for r in acc_rows if r["model"] == mk and r["strategy"] == sn and r["regime"] == "ALL"]
            es = [r["e_tok_per_pass"] for r in sr]
            ars = [r["accept_rate"] for r in sr]
            mws = [r["mean_width"] for r in sr]
            e_m = sum(es) / len(es)
            e_sd = math.sqrt(sum((x - e_m) ** 2 for x in es) / max(1, len(es) - 1)) if len(es) > 1 else 0.0
            a_m = sum(ars) / len(ars)
            mw_m = sum(mws) / len(mws)
            summary_means[mk][sn] = {"e_tok_per_pass": e_m, "e_tok_sd": e_sd, "accept_rate": a_m, "mean_width": mw_m}
            print(f"  {sn:20s} | E[tok/pass]={e_m:.3f} +/- {e_sd:.3f} | acc={100*a_m:5.1f}% | mean_W={mw_m:.2f} | 100.00% EXACT")

    cost_rows = compute_cost_axes_rows(summary_means, model_meta)
    _write_csv(os.path.join(out_dir, "ts_cost_axes.csv"), cost_rows)

    summary_json = {
        "total_sec": round(total_sec, 2),
        "seeds": seeds,
        "steps": steps,
        "gen_len": gen_len,
        "n_prompts": n_prompts,
        "model_meta": model_meta,
        "q2_audit": q2_audit_summary,
        "stochastic_t08": stoch_res,
        "summary_means": summary_means,
    }
    with open(os.path.join(out_dir, "ts_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"\n[Done] Wrote CSVs & ts_summary.json to {out_dir}/ ({summary_json['total_sec']:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--prep_cache_only", action="store_true")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4.0e-3)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--gen_len", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only_model", type=str, default="")
    ap.add_argument("--only_seed", type=int, default=-1)
    ap.add_argument("--out_shard", type=str, default="")
    ap.add_argument("--merge_dir", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="debby/experiments/phase9_time_sieve/results")
    ap.add_argument("--probe_steps", type=int, default=0, help="Quick timing probe only")
    args = ap.parse_args()

    if args.verify:
        run_verify()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    if args.prep_cache_only:
        ood_data = load_or_encode_ood_bpe(os.path.join(DATA_DIR, "bpe_vocab.bin"), OOD_TXT, OOD_CACHE, max_chars=60000)
        print(f"[Cache Ready] {OOD_CACHE}: {len(ood_data):,} tokens", flush=True)
        return

    models_cfg = [
        ("ruby_hbc_ts", "hbc", 0.0),
        ("ruby_hbc_slab_ts", "hbc_slab", 0.0),
        ("ruby_hbc_slab_cd15", "hbc_slab", 0.15),
    ]
    models_order = [mc[0] for mc in models_cfg]

    if args.merge_dir:
        train_rows: List[Dict] = []
        acc_rows: List[Dict] = []
        model_meta: Dict[str, Dict[str, int]] = {}
        q2_audit_summary: Dict[str, Dict[str, float]] = {}
        stoch_res: Optional[Dict[str, float]] = None
        seeds_seen = set()
        max_sec = 0.0
        steps_seen = args.steps
        gen_len_seen = args.gen_len
        n_prompts_seen = 12
        shard_files = sorted(f for f in os.listdir(args.merge_dir) if f.startswith("shard_") and f.endswith(".json"))
        assert shard_files, f"No shard_*.json files found in {args.merge_dir}"
        for sf in shard_files:
            sd = json.load(open(os.path.join(args.merge_dir, sf), "r", encoding="utf-8"))
            train_rows.extend(sd["train_rows"])
            acc_rows.extend(sd["acc_rows"])
            model_meta.update(sd["model_meta"])
            q2_audit_summary.update(sd["q2_audit"])
            if sd.get("stochastic_t08") is not None:
                stoch_res = sd["stochastic_t08"]
            for r in sd["train_rows"]:
                seeds_seen.add(int(r["seed"]))
            max_sec = max(max_sec, float(sd.get("elapsed_sec", 0.0)))
            steps_seen = int(sd.get("steps", steps_seen))
            gen_len_seen = int(sd.get("gen_len", gen_len_seen))
            n_prompts_seen = int(sd.get("n_prompts", n_prompts_seen))
        train_rows.sort(key=lambda r: (models_order.index(r["model"]), r["seed"]))
        acc_rows.sort(key=lambda r: (models_order.index(r["model"]), r["seed"], r["strategy"], r["regime"]))
        print(f"[Merge] Loaded {len(shard_files)} shards from {args.merge_dir}")
        _finalize_and_save(
            args.merge_dir, models_order, sorted(seeds_seen), steps_seen, gen_len_seen, n_prompts_seen,
            train_rows, acc_rows, model_meta, q2_audit_summary, stoch_res, max_sec,
        )
        return

    torch.set_num_threads(max(1, args.threads))
    train_data = load_u16_tokens_bin(os.path.join(DATA_DIR, "train_tokens.bin"))
    test_data = load_u16_tokens_bin(os.path.join(DATA_DIR, "test_tokens.bin"))
    ood_data = load_or_encode_ood_bpe(os.path.join(DATA_DIR, "bpe_vocab.bin"), OOD_TXT, OOD_CACHE, max_chars=60000)
    if not args.only_model:
        print(f"[Data] train={len(train_data):,} | test={len(test_data):,} | unseen_ood={len(ood_data):,} tokens", flush=True)

    prompts = build_eval_prompts(test_data, ood_data)
    seeds = [args.only_seed] if args.only_seed >= 0 else [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.only_model:
        models_cfg = [mc for mc in models_cfg if mc[0] == args.only_model]
        assert models_cfg, f"Unknown --only_model {args.only_model}"

    k_draft = 4
    base_lr = args.lr

    train_rows = []
    acc_rows = []
    model_meta = {}
    stoch_res = None
    q2_audit_summary = {}

    if args.probe_steps > 0:
        for mk, ffn_m, cd in models_cfg:
            torch.manual_seed(42)
            m = RubyTimeSieveLM(vocab=2048, d=128, n_heads=8, n_layers=3, ffn_mode=ffn_m, cold_dropout=cd, k_draft=k_draft)
            bo, do = build_optimizers(m, base_lr=base_lr)
            t0 = time.time()
            for stp in range(args.probe_steps):
                x = train_data[stp * 64:stp * 64 + args.batch * (args.t_train + 1)].view(args.batch, args.t_train + 1)
                inp, tgt = x[:, :-1], x[:, 1:]
                bo.zero_grad(set_to_none=True); do.zero_grad(set_to_none=True)
                lg, aux, _, _, h = m(inp, return_hidden=True)
                loss = F.cross_entropy(lg.view(-1, 2048), tgt.reshape(-1)) + 0.01 * aux
                loss.backward()
                hd = h[:, :-k_draft, :].detach()
                w_det = m.lm_head.weight.detach()
                d_loss = hd.new_zeros(())
                zs_p = m.mtp_par.forward_states(hd)
                for ki in range(k_draft):
                    d_loss = d_loss + F.cross_entropy(F.linear(zs_p[ki], w_det).reshape(-1, 2048), tgt[:, ki + 1:args.t_train - k_draft + ki + 1].reshape(-1))
                z_s = hd
                for ki in range(k_draft):
                    te = m.tok_emb(tgt[:, ki:args.t_train - k_draft + ki]).detach()
                    z_s = m.mtp_step.step_latent(z_s, te, ki)
                    d_loss = d_loss + F.cross_entropy(F.linear(z_s, w_det).reshape(-1, 2048), tgt[:, ki + 1:args.t_train - k_draft + ki + 1].reshape(-1))
                (d_loss / float(2 * k_draft)).backward()
                bo.step(); do.step()
            dt = time.time() - t0
            print(f"[Probe T={args.threads} B={args.batch} L={args.t_train}] {mk:20s}: {args.probe_steps} steps in {dt:.2f}s ({dt/args.probe_steps:.3f}s/step, est 800st={800*dt/args.probe_steps:.1f}s)")
        return

    t_global = time.time()
    for mk, ffn_m, cd in models_cfg:
        for seed in seeds:
            torch.manual_seed(seed)
            random.seed(seed)
            rng = random.Random(seed)
            model = RubyTimeSieveLM(
                vocab=2048, d=128, n_heads=8, n_layers=3, ffn_mode=ffn_m, cold_dropout=cd, k_draft=k_draft
            )
            if mk not in model_meta:
                model_meta[mk] = model.count_params()
            base_opt, draft_opt = build_optimizers(model, base_lr=base_lr, wd=0.02)
            warmup = max(10, args.steps // 10)
            hi = len(train_data) - args.t_train - 2
            t0 = time.time()
            model.train()
            last_ce = 0.0
            last_d_ce = 0.0

            for step in range(args.steps):
                if step < warmup:
                    mult = float(step + 1) / float(warmup)
                else:
                    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, args.steps - warmup))))
                    mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                lr = base_lr * mult
                base_opt.param_groups[0]["lr"] = lr
                base_opt.param_groups[1]["lr"] = lr
                base_opt.param_groups[2]["lr"] = lr * 3.0
                draft_opt.param_groups[0]["lr"] = lr

                xs, ys = [], []
                for _ in range(args.batch):
                    pos = rng.randint(0, hi)
                    xs.append(train_data[pos:pos + args.t_train])
                    ys.append(train_data[pos + 1:pos + args.t_train + 1])
                inp = torch.stack(xs, dim=0)
                tgt = torch.stack(ys, dim=0)

                base_opt.zero_grad(set_to_none=True)
                draft_opt.zero_grad(set_to_none=True)

                lg, aux, _, _, h = model(inp, return_hidden=True)
                ce = F.cross_entropy(lg.view(-1, 2048), tgt.reshape(-1))
                assert torch.isfinite(ce), f"Non-finite CE at step={step} model={mk} seed={seed}"
                loss_base = ce + 0.01 * aux
                loss_base.backward()

                # True zero-interference Stage-1 drafter training (detached h, emb, AND lm_head.weight!)
                t_eff = args.t_train - k_draft
                hd = h[:, :t_eff, :].detach()
                w_det = model.lm_head.weight.detach()
                d_loss = hd.new_zeros(())
                zs_p = model.mtp_par.forward_states(hd)
                for ki in range(k_draft):
                    yk = tgt[:, ki + 1:t_eff + ki + 1]
                    d_loss = d_loss + F.cross_entropy(F.linear(zs_p[ki], w_det).reshape(-1, 2048), yk.reshape(-1))

                z_s = hd
                d_step_ce = 0.0
                for ki in range(k_draft):
                    tok_known = tgt[:, ki:t_eff + ki]
                    tok_target = tgt[:, ki + 1:t_eff + ki + 1]
                    te = model.tok_emb(tok_known).detach()
                    z_s = model.mtp_step.step_latent(z_s, te, ki)
                    sc_ce = F.cross_entropy(F.linear(z_s, w_det).reshape(-1, 2048), tok_target.reshape(-1))
                    d_loss = d_loss + sc_ce
                    d_step_ce += float(sc_ce.item())
                (d_loss / float(2 * k_draft)).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                base_opt.step()
                draft_opt.step()
                last_ce = float(ce.item())
                last_d_ce = d_step_ce / float(k_draft)

            tr_sec = time.time() - t0
            model.eval()
            val_ppl = eval_val_ppl(model, test_data, seq_len=128, n_win=24)
            ood_ppl = eval_val_ppl(model, ood_data, seq_len=128, n_win=12)

            q2 = Q2SieveHead(model.lm_head.weight, top_k=64)
            with torch.no_grad():
                vh_x = test_data[:128].unsqueeze(0)
                _, _, _, _, vh = model(vh_x, return_hidden=True)
                full_t1 = model.lm_head(vh[0]).argmax(dim=-1)
                q2_t1, _, _ = q2.predict_topk_and_top1(vh[0])
                q2_match = float((full_t1 == q2_t1).float().mean().item()) * 100.0
                if mk not in q2_audit_summary:
                    q2_audit_summary[mk] = {
                        "q2_top1_match_pct": q2_match,
                        "q2_bw_red_pct": q2.bw_reduction_pct(),
                    }

            train_rows.append({
                "model": mk,
                "seed": seed,
                "ffn_mode": ffn_m,
                "cold_dropout": cd,
                "steps": args.steps,
                "train_sec": round(tr_sec, 2),
                "last_train_ce": round(last_ce, 4),
                "last_step_draft_ce": round(last_d_ce, 4),
                "val_ppl": round(val_ppl, 2),
                "ood_ppl": round(ood_ppl, 2),
                "q2_top1_match_pct": round(q2_match, 2),
                "base_stored": model_meta[mk]["base_stored"],
                "base_active": model_meta[mk]["base_active"],
            })
            print(
                f"[Train] {mk:20s} s={seed} | {tr_sec:5.1f}s | trCE={last_ce:.3f} | "
                f"draftCE={last_d_ce:.3f} | valPPL={val_ppl:6.2f} | oodPPL={ood_ppl:6.2f} | q2_t1={q2_match:.1f}%",
                flush=True,
            )

            oracles = [serial_decode_oracle(model, p_toks, args.gen_len) for _, p_toks in prompts]
            strats = [
                "T0_ngram", "T1B_mtp_parallel", "T1C_mtp_stepper", "T1C_mtp_stepper_q2",
                "T1D_hybrid_w1", "T1E_hybrid_beam2", "T1F_hybrid_beam4",
            ]
            if ffn_m == "hbc_slab":
                strats = ["T0_ngram", "T1A_hot_core", "T1G_hot_plus_ngram"] + strats[1:]

            for s_name in strats:
                reg_agg: Dict[str, Dict[str, float]] = {}
                max_state_err = 0.0
                tot_passes = tot_emit = tot_acc_num = tot_draft_den = tot_ng_num = tot_w_num = 0.0
                for pi, (reg, p_toks) in enumerate(prompts):
                    got_toks, got_st, si = time_sieve_decode(
                        model, p_toks, args.gen_len, s_name, q2_sieve=q2, k_draft=k_draft
                    )
                    o_toks, o_st, _ = oracles[pi]
                    assert got_toks == o_toks, f"LOSSLESS FAIL: {mk} s={seed} {s_name} prompt={pi} ({reg})"
                    for li in range(3):
                        max_state_err = max(
                            max_state_err,
                            (got_st[li].S - o_st[li].S).abs().max().item(),
                            (got_st[li].P - o_st[li].P).abs().max().item(),
                            (got_st[li].c_ema - o_st[li].c_ema).abs().max().item(),
                        )
                    assert max_state_err < 1e-4, f"STATE PARITY FAIL: {mk} s={seed} {s_name}: {max_state_err}"
                    ra = reg_agg.setdefault(reg, {"passes": 0.0, "emit": 0.0, "acc": 0.0, "draft": 0.0, "w": 0.0, "ng": 0.0})
                    ra["passes"] += si["passes"]
                    ra["emit"] += si["emitted"]
                    ra["acc"] += si["accept_rate"] * (si["passes"] * k_draft)
                    ra["draft"] += si["passes"] * k_draft
                    ra["w"] += si["mean_width"] * si["passes"]
                    ra["ng"] += si["ng_hit_rate"] * si["passes"]
                    tot_passes += si["passes"]
                    tot_emit += si["emitted"]
                    tot_acc_num += si["accept_rate"] * (si["passes"] * k_draft)
                    tot_draft_den += si["passes"] * k_draft
                    tot_ng_num += si["ng_hit_rate"] * si["passes"]
                    tot_w_num += si["mean_width"] * si["passes"]

                for reg, ra in reg_agg.items():
                    acc_rows.append({
                        "model": mk, "seed": seed, "strategy": s_name, "regime": reg,
                        "passes": int(ra["passes"]), "emitted": int(ra["emit"]),
                        "e_tok_per_pass": round(ra["emit"] / max(1.0, ra["passes"]), 4),
                        "accept_rate": round(ra["acc"] / max(1.0, ra["draft"]), 4),
                        "ng_hit_rate": round(ra["ng"] / max(1.0, ra["passes"]), 4),
                        "mean_width": round(ra["w"] / max(1.0, ra["passes"]), 3),
                        "exact_match_pct": 100.0,
                        "max_state_err": f"{max_state_err:.2e}",
                    })
                acc_rows.append({
                    "model": mk, "seed": seed, "strategy": s_name, "regime": "ALL",
                    "passes": int(tot_passes), "emitted": int(tot_emit),
                    "e_tok_per_pass": round(tot_emit / max(1.0, tot_passes), 4),
                    "accept_rate": round(tot_acc_num / max(1.0, tot_draft_den), 4),
                    "ng_hit_rate": round(tot_ng_num / max(1.0, tot_passes), 4),
                    "mean_width": round(tot_w_num / max(1.0, tot_passes), 3),
                    "exact_match_pct": 100.0,
                    "max_state_err": f"{max_state_err:.2e}",
                })

            if mk == "ruby_hbc_slab_ts" and seed == 42:
                stoch_res = stochastic_speculative_audit(
                    model, [p for _, p in prompts[:8]], gen_len=args.gen_len, temp=0.8, k_draft=k_draft
                )
                print(
                    f"[Stochastic T=0.8] e_tok={stoch_res['e_tok_per_pass']:.3f} | "
                    f"acc_p={stoch_res['mean_accept_prob']:.3f} | "
                    f"spec_nll={stoch_res['spec_mean_nll']:.3f} vs b1_nll={stoch_res['b1_mean_nll']:.3f}",
                    flush=True,
                )

    elapsed = time.time() - t_global
    if args.out_shard:
        with open(args.out_shard, "w", encoding="utf-8") as f:
            json.dump({
                "train_rows": train_rows, "acc_rows": acc_rows, "model_meta": model_meta,
                "q2_audit": q2_audit_summary, "stochastic_t08": stoch_res,
                "elapsed_sec": round(elapsed, 2), "steps": args.steps,
                "gen_len": args.gen_len, "n_prompts": len(prompts),
            }, f)
        print(f"[Shard Done] {args.out_shard} ({elapsed:.1f}s)", flush=True)
        return

    _finalize_and_save(
        args.out_dir, models_order, seeds, args.steps, args.gen_len, len(prompts),
        train_rows, acc_rows, model_meta, q2_audit_summary, stoch_res, elapsed,
    )


if __name__ == "__main__":
    main()
