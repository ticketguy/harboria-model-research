#!/usr/bin/env python3
"""
Ruby-Inception-300M — Modular Harboria-Native Model Implementation
Harboria Labs (Agent Debby)

Zero conventional Transformer components:
  1. KHL-v3 (within-head wrap) + Laplace-1D + exact C=64 checkpointed HPH scan (FP32 SPD state)
  2. RSLN v1 (Rational Smooth L1-RMS Norm: 2 learned scalars/site, zero D-vector)
  3. HBC v1 (50% Hadamard Butterfly Coordinator — Dense Main, native power-of-2 FWHT)
     OR HBC-Slab v1 (25% Hot HBC RAM Core + M=8 Top-2 Cold Slabs via 2-Bit Router Sieve + Switch Balance)
  4. Q2-Sieve v1 (Zero-retrain 2-bit coarse-to-fine LM-Head shortlist -> Top-K exact FP32 rerank)
  5. Geo-AdamW v1 (3x LR / 0.0 WD on geometric & RSLN scalars)
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import RubyInceptionConfig


# ==============================================================================
# 1. NORMALIZATION — RSLN v1 (2 Scalars/Site, -99.80% Norm Params at 300M)
# ==============================================================================
class RSLN(nn.Module):
    """Rational Smooth L1-RMS Normalization (RSLN v1).
    Only 2 scalar parameters (a, b) per site regardless of D:
      y = a * (x / rms(x)) + b * (x / (mean(|x|) + eps))
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.rsln_a = nn.Parameter(torch.tensor(0.5))
        self.rsln_b = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        l1 = 1.0 / (xf.abs().mean(dim=-1, keepdim=True) + self.eps)
        y = self.rsln_a.float() * (xf * rms) + self.rsln_b.float() * (xf * l1)
        return y.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def make_norm(cfg: RubyInceptionConfig) -> nn.Module:
    return RSLN(cfg.norm_eps) if cfg.norm_type == "rsln" else RMSNorm(cfg.d_model, cfg.norm_eps)


# ==============================================================================
# 2. EXACT ORTHOGONAL HADAMARD MIXING (Native FWHT for D=2^k, 0 Parameters)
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
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power-of-2)."""
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"fwht_last requires power-of-2, got {n}"
    y = x
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h <<= 1
    return y * (1.0 / math.sqrt(n))


def _kron_fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Exact Tensor-Core Kronecker FWHT: for n = a*b (e.g., 1024 = 32*32),
    replaces log2(n) reshape/stack launches with 2 cached matmuls (H_a @ X @ H_b).
    """
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"_kron_fwht_last requires power-of-2, got {n}"
    if n <= 4:
        return fwht_last(x)
    ha, hb = _get_kron_h(n, x.device, x.dtype)
    a, b = ha.shape[0], hb.shape[0]
    xm = x.reshape(-1, a, b)
    ym = torch.matmul(torch.matmul(ha, xm), hb)
    return ym.reshape(*x.shape)


def ortho_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Exact self-inverse symmetric orthogonal transform (Q^T=Q, Q^2=I, 0 params).
    For D=1024 (Ruby-Inception-300M), uses cached 32x32 Kronecker Tensor-Core FWHT.
    For D=3*2^k (e.g., 384/768), uses Householder (I_3 - 2/3 J_3) kron FWHT_{D/3}.
    """
    n = x.shape[-1]
    if (n & (n - 1)) == 0:
        return _kron_fwht_last(x)
    assert n % 3 == 0 and ((n // 3) & ((n // 3) - 1)) == 0, f"Unsupported D={n}"
    m = n // 3
    y = _kron_fwht_last(x.reshape(*x.shape[:-1], 3, m))
    s = y.sum(dim=-2, keepdim=True) * (2.0 / 3.0)
    return (y - s).reshape(*x.shape)


# ==============================================================================
# 3. KHL-v3 SEQUENCE MIXER (Within-Head Wrap + Laplace-1D + C=64 Checkpointing)
# ==============================================================================
def causal_ema_prev(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Exact O(T log T) FFT causal EMA shifted by 1 step: c_t = sum_{j<t} g^{t-1-j} x_j."""
    b, t, d = x.shape
    if t <= 1:
        return torch.zeros_like(x)
    n_fft = 1 << (2 * t - 1).bit_length()
    p = torch.arange(t - 1, device=x.device, dtype=torch.float32)
    g = gamma.float().clamp(1e-5, 0.99999)
    kern = torch.zeros(d, t, device=x.device, dtype=torch.float32)
    kern[:, 1:] = g.unsqueeze(1) ** p.unsqueeze(0)
    xf = torch.fft.rfft(x.float().transpose(1, 2), n=n_fft, dim=-1)
    kf = torch.fft.rfft(kern, n=n_fft, dim=-1).unsqueeze(0)
    y = torch.fft.irfft(xf * kf, n=n_fft, dim=-1)[..., :t]
    return y.transpose(1, 2).to(x.dtype)


class Laplace1DPath(nn.Module):
    """Complex exponentially-damped 1D oscillatory memory bank (D/2 complex modes)."""
    def __init__(self, d: int):
        super().__init__()
        self.nc = d // 2
        self.lap_decay = nn.Parameter(torch.linspace(-1.5, 2.5, self.nc))
        self.lap_freq = nn.Parameter(torch.linspace(0.05, 1.5, self.nc))
        self.lap_gate = nn.Parameter(torch.full((self.nc,), -1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x_re = x[..., 0::2].float()
        x_im = x[..., 1::2].float()
        xr = x_re.transpose(1, 2)
        xi = x_im.transpose(1, 2)

        r = torch.sigmoid(self.lap_decay.float()) * 0.995
        w = self.lap_freq.float()
        p = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(0)
        rp = r.unsqueeze(1) ** p
        kr = rp * torch.cos(w.unsqueeze(1) * p)
        ki = rp * torch.sin(w.unsqueeze(1) * p)

        n_fft = 1 << (2 * t - 1).bit_length()
        z_in = torch.complex(xr, xi)
        z_k = torch.complex(kr, ki).unsqueeze(0)
        zf = torch.fft.fft(z_in, n=n_fft, dim=-1) * torch.fft.fft(z_k, n=n_fft, dim=-1)
        z_out = torch.fft.ifft(zf, n=n_fft, dim=-1)[..., :t]

        g = torch.sigmoid(self.lap_gate.float()).view(1, self.nc, 1)
        out = torch.empty_like(x, dtype=torch.float32)
        out[..., 0::2] = (z_out.real * g).transpose(1, 2)
        out[..., 1::2] = (z_out.imag * g).transpose(1, 2)
        return out.to(x.dtype)

    def step(
        self, x_t: torch.Tensor, z_prev: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Exact O(1) single-token recurrent decode step."""
        b = x_t.shape[0]
        xr = x_t[..., 0::2].float()
        xi = x_t[..., 1::2].float()
        r = torch.sigmoid(self.lap_decay.float()) * 0.995
        w = self.lap_freq.float()
        ar = r * torch.cos(w)
        ai = r * torch.sin(w)
        if z_prev is None:
            zr = xr
            zi = xi
        else:
            pr, pi = z_prev
            zr = ar * pr - ai * pi + xr
            zi = ar * pi + ai * pr + xi
        g = torch.sigmoid(self.lap_gate.float())
        out = torch.empty_like(x_t, dtype=torch.float32)
        out[..., 0::2] = zr * g
        out[..., 1::2] = zi * g
        return out.to(x_t.dtype), (zr, zi)


def _khl_v3_chunk_step(
    SP: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    lam_c: torch.Tensor,
    wg_c: torch.Tensor,
    gam_c: torch.Tensor,
    tau_c: torch.Tensor,
    return_state: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 SPD-safe KHL-v3 recurrence over one C-token chunk (C=64)."""
    tc, bh, dh = q_c.shape
    outs: List[torch.Tensor] = []
    sts: List[torch.Tensor] = []
    for t in range(tc):
        S = SP[:, :dh, :]
        P = SP[:, dh:, :]
        qt = q_c[t]
        kt = k_c[t]
        vt = v_c[t]
        lt = lam_c[t].unsqueeze(-1)
        wt = wg_c[t].unsqueeze(-1)
        gt = gam_c[t].unsqueeze(-1)
        tt = tau_c[t]

        # Read & Kalman uncertainty gain
        ot = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
        kPk = (kt * Pk).sum(dim=-1, keepdim=True).clamp(min=0.0)
        denom = (tt + kPk).clamp(min=1e-4)
        kal_g = Pk / denom
        pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
        err = vt - pred

        # Exact Householder-Delta + Kalman state update
        S_new = lt * S + wt * torch.bmm(err.unsqueeze(-1), kal_g.unsqueeze(1))
        # Exact symmetric PSD covariance update
        P_new = (gt * P - wt * torch.bmm(Pk.unsqueeze(-1), kal_g.unsqueeze(1)))
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
        SP = torch.cat([S_new, P_new], dim=1)
        outs.append(ot)
        if return_state:
            s_n = S_new.pow(2).mean(dim=(-1, -2)).sqrt()
            p_n = P_new.pow(2).mean(dim=(-1, -2)).sqrt()
            u_n = kPk.squeeze(-1).sqrt()
            sts.append(torch.stack([s_n, p_n, u_n], dim=-1))

    o_stack = torch.stack(outs, dim=0)
    st_stack = torch.stack(sts, dim=0) if return_state else SP.new_zeros((1,))
    return SP, o_stack, st_stack


class KHLv3Mixer(nn.Module):
    """KHL-v3 (within-head wrap) + Laplace-1D with C=64 exact checkpointing & O(1) decode."""
    def __init__(self, cfg: RubyInceptionConfig, return_state: bool = True):
        super().__init__()
        d, h, dh = cfg.d_model, cfg.n_heads, cfg.d_head
        self.d, self.h, self.dh = d, h, dh
        self.within_head_wrap = cfg.within_head_wrap
        self.ckpt_chunk = cfg.ckpt_chunk
        self.return_state = return_state

        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wr = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, 4 * h, bias=True)

        self.a_raw = nn.Parameter(torch.full((h,), 1.5))
        self.beta_raw = nn.Parameter(torch.full((h,), -0.5))
        self.s0 = nn.Parameter(torch.zeros(h))
        self.c_gamma = nn.Parameter(torch.tensor(2.0))
        if cfg.stagger_gamma:
            g_init = torch.linspace(0.5, 3.5, h)
        else:
            g_init = torch.full((h,), 2.0)
        self.p_gamma = nn.Parameter(g_init)

        self.lap = Laplace1DPath(d)

    def _prep_qk(self, x: torch.Tensor, c_ema: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.h, self.dh)
        k = self.wk(x).view(b, t, self.h, self.dh)
        v = self.wv(x).view(b, t, self.h, self.dh)
        r = self.wr(c_ema).view(b, t, self.h, self.dh)

        if self.within_head_wrap:
            # Within-head wrap: strictly zero cross-head bleed, O(1) exact parity
            half = self.dh // 2
            ang = r[..., :half].float() * 0.5
            ca, sa = torch.cos(ang), torch.sin(ang)

            def _rot(u: torch.Tensor) -> torch.Tensor:
                uf = u.float()
                u1, u2 = uf[..., :half], uf[..., half:]
                return torch.cat([u1 * ca - u2 * sa, u1 * sa + u2 * ca], dim=-1)

            q = _rot(q)
            k = _rot(k)
        else:
            q = q.float()
            k = k.float()

        q = F.normalize(q, p=2, dim=-1, eps=1e-5)
        k = F.normalize(k, p=2, dim=-1, eps=1e-5)
        return q, k, v.float()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, d = x.shape
        h, dh = self.h, self.dh
        cg = torch.sigmoid(self.c_gamma.float()).expand(d)
        c_ema = causal_ema_prev(x, cg)
        q, k, v = self._prep_qk(x, c_ema)

        g4 = self.w_gate(x).float().view(b, t, 4, h)
        lam = torch.sigmoid(g4[:, :, 0, :] + self.a_raw.float().view(1, 1, h)) * 0.995
        wg = torch.sigmoid(g4[:, :, 1, :] + self.beta_raw.float().view(1, 1, h))
        gam = torch.sigmoid(g4[:, :, 2, :] + self.p_gamma.float().view(1, 1, h)) * 0.995
        tau = F.softplus(g4[:, :, 3, :]) + 0.1

        # Transpose to [T, B*H, ...] for chunked exact FP32 recurrence
        q_t = q.permute(1, 0, 2, 3).reshape(t, b * h, dh).contiguous()
        k_t = k.permute(1, 0, 2, 3).reshape(t, b * h, dh).contiguous()
        v_t = v.permute(1, 0, 2, 3).reshape(t, b * h, dh).contiguous()
        lam_t = lam.permute(1, 0, 2).reshape(t, b * h, 1).contiguous()
        wg_t = wg.permute(1, 0, 2).reshape(t, b * h, 1).contiguous()
        gam_t = gam.permute(1, 0, 2).reshape(t, b * h, 1).contiguous()
        tau_t = tau.permute(1, 0, 2).reshape(t, b * h, 1).contiguous()

        eye = torch.eye(dh, device=x.device, dtype=torch.float32).unsqueeze(0)
        s0_bh = self.s0.float().unsqueeze(0).expand(b, h).reshape(b * h, 1, 1)
        SP = torch.cat([eye * s0_bh, eye.expand(b * h, dh, dh).clone()], dim=1)

        o_chunks: List[torch.Tensor] = []
        st_chunks: List[torch.Tensor] = []
        use_ckpt = self.training and torch.is_grad_enabled() and (t > self.ckpt_chunk)
        for t0 in range(0, t, self.ckpt_chunk):
            t1 = min(t, t0 + self.ckpt_chunk)
            if use_ckpt:
                SP, oc, sc = checkpoint(
                    _khl_v3_chunk_step,
                    SP, q_t[t0:t1], k_t[t0:t1], v_t[t0:t1],
                    lam_t[t0:t1], wg_t[t0:t1], gam_t[t0:t1], tau_t[t0:t1],
                    self.return_state,
                    use_reentrant=False,
                )
            else:
                SP, oc, sc = _khl_v3_chunk_step(
                    SP, q_t[t0:t1], k_t[t0:t1], v_t[t0:t1],
                    lam_t[t0:t1], wg_t[t0:t1], gam_t[t0:t1], tau_t[t0:t1],
                    self.return_state,
                )
            o_chunks.append(oc)
            if self.return_state:
                st_chunks.append(sc)

        o_khl = torch.cat(o_chunks, dim=0).to(x.dtype).reshape(t, b, d).transpose(0, 1).contiguous()
        st_feat = (
            torch.cat(st_chunks, dim=0)
            .to(x.dtype)
            .reshape(t, b, h, 3)
            .permute(1, 0, 3, 2)
            .reshape(b, t, 3 * h)
            .contiguous()
            if self.return_state
            else None
        )
        return self.wo(o_khl + self.lap(x)), st_feat

    def step(
        self, x_t: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """Exact O(1) incremental single-token decode step (zero growing KV cache!)."""
        b, d = x_t.shape
        h, dh = self.h, self.dh
        if state is None:
            eye = torch.eye(dh, device=x_t.device, dtype=torch.float32).unsqueeze(0)
            s0_bh = self.s0.float().unsqueeze(0).expand(b, h).reshape(b * h, 1, 1)
            SP = torch.cat([eye * s0_bh, eye.expand(b * h, dh, dh).clone()], dim=1)
            c_ema = torch.zeros_like(x_t, dtype=torch.float32)
            z_lap = None
        else:
            SP = state["SP"]
            c_ema = state["c_ema"]
            z_lap = (state["z_re"], state["z_im"])

        x_seq = x_t.unsqueeze(1)
        c_seq = c_ema.to(x_t.dtype).unsqueeze(1)
        q, k, v = self._prep_qk(x_seq, c_seq)

        g4 = self.w_gate(x_seq).float().view(b, 1, 4, h)
        lam = torch.sigmoid(g4[:, :, 0, :] + self.a_raw.float().view(1, 1, h)) * 0.995
        wg = torch.sigmoid(g4[:, :, 1, :] + self.beta_raw.float().view(1, 1, h))
        gam = torch.sigmoid(g4[:, :, 2, :] + self.p_gamma.float().view(1, 1, h)) * 0.995
        tau = F.softplus(g4[:, :, 3, :]) + 0.1

        SP_new, oc, sc = _khl_v3_chunk_step(
            SP,
            q.reshape(1, b * h, dh),
            k.reshape(1, b * h, dh),
            v.reshape(1, b * h, dh),
            lam.reshape(1, b * h, 1),
            wg.reshape(1, b * h, 1),
            gam.reshape(1, b * h, 1),
            tau.reshape(1, b * h, 1),
            self.return_state,
        )
        # Update EMA state for next token
        cg = torch.sigmoid(self.c_gamma.float())
        c_next = cg * c_ema + x_t.float()
        lap_out, (zr, zi) = self.lap.step(x_t, z_lap)

        o_khl = oc.reshape(b, d).to(x_t.dtype)
        st_feat = (
            sc.reshape(b, h, 3).transpose(1, 2).reshape(b, 3 * h).to(x_t.dtype)
            if self.return_state
            else None
        )
        new_state = {"SP": SP_new, "c_ema": c_next, "z_re": zr, "z_im": zi}
        return self.wo(o_khl + lap_out), st_feat, new_state


# ==============================================================================
# 4. NONLINEAR COMPUTATION — HBC v1 (Dense Main) & HBC-Slab v1 (Storage-Native MoE)
# ==============================================================================
class HBCFFN(nn.Module):
    """HBC v1 — Hadamard Butterfly Coordinator (Main Dense 50% FFN).
    Stage 1: G=4 parallel group-local SwiGLU butterflies on x
    Stage 2: Zero-parameter exact orthogonal Hadamard butterfly mix Q_H
    Stage 3: G=4 parallel second-stage SwiGLU butterflies + KHL state-conditioned coordinator
    """
    def __init__(self, d: int, r_group: int, n_groups: int, n_heads: int, r_coord: int, n_layers: int = 24):
        super().__init__()
        self.d = d
        self.G = n_groups
        self.dg = d // n_groups
        self.rg = r_group
        self.n_heads = n_heads
        self.rc = r_coord

        # Batched parallel butterfly weights: [G, dg, rg] / [G, rg, dg]
        hbc_res = (0.02 / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)
        self.w1_g = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w1_u = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w1_d = nn.Parameter(torch.randn(self.G, self.rg, self.dg) * hbc_res)

        self.w2_g = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w2_u = nn.Parameter(torch.randn(self.G, self.dg, self.rg) * 0.02)
        self.w2_d = nn.Parameter(torch.randn(self.G, self.rg, self.dg) * hbc_res)

        # Residual scaling + KHL state-conditioned low-rank cross-coordinator
        self.alpha_h = nn.Parameter(torch.ones(d))
        self.w_coord = nn.Linear(3 * n_heads, d, bias=False)
        nn.init.normal_(self.w_coord.weight, std=0.02)

    def forward(self, x: torch.Tensor, st_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        # Stage 1: G parallel butterflies via fused gate+up batched Tensor-Core bmm
        xt = x.reshape(-1, self.G, self.dg).transpose(0, 1).contiguous()  # [G, N, dg]
        gu1 = torch.bmm(xt, torch.cat([self.w1_g, self.w1_u], dim=-1))    # [G, N, 2*rg]
        g1, u1 = gu1.chunk(2, dim=-1)
        y1 = torch.bmm(F.silu(g1) * u1, self.w1_d).transpose(0, 1).contiguous().reshape(-1, self.d)

        # Exact orthogonal Hadamard mix (zero params, cached Kronecker Tensor-Core GEMMs)
        z = ortho_hadamard(y1)
        if st_feat is not None:
            st2d = st_feat.reshape(-1, 3 * self.n_heads)
            gate = torch.sigmoid(self.w_coord(st2d))
            z = z * (self.alpha_h + gate)
        else:
            z = z * self.alpha_h

        # Stage 2: G parallel butterflies after cross-group Hadamard coordination
        zt = z.reshape(-1, self.G, self.dg).transpose(0, 1).contiguous()  # [G, N, dg]
        gu2 = torch.bmm(zt, torch.cat([self.w2_g, self.w2_u], dim=-1))    # [G, N, 2*rg]
        g2, u2 = gu2.chunk(2, dim=-1)
        y2 = torch.bmm(F.silu(g2) * u2, self.w2_d).transpose(0, 1).contiguous().reshape(*orig_shape)
        return y1.reshape(*orig_shape) + y2


class HBCSlabFFN(nn.Module):
    """HBC-Slab v1 — Storage-Native MoE (25% Hot HBC Core + M=8 Top-2 Cold Slabs
    routed by a 2-Bit Coarse-to-Fine Router Sieve + Switch Load-Balancing Loss).
    Designed for Lila's Kestrel 256 KiB SSD wafer streaming at multi-billion scale.
    """
    def __init__(
        self,
        d: int,
        hot_r_group: int,
        n_groups: int,
        n_heads: int,
        r_coord: int,
        n_slabs: int = 8,
        top_k: int = 2,
        shortlist_m: int = 4,
        r_chunk: int = 304,
        n_layers: int = 24,
    ):
        super().__init__()
        self.d = d
        self.M = n_slabs
        self.K = top_k
        self.shortlist_m = shortlist_m
        self.rc = r_chunk

        # 25% Always-On Hot HBC RAM Core
        self.hot_core = HBCFFN(d, hot_r_group, n_groups, n_heads, r_coord, n_layers=n_layers)

        # Router (full-precision trainable centroids, 2-bit quantized for coarse shortlist)
        self.router = nn.Linear(d, self.M, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)

        # M Contiguous Cold Slabs: [M, D, rc] x 3 (Kestrel contiguous wafer layout)
        hbc_res = (0.02 / math.sqrt(2.0 * max(1, n_layers))) / math.sqrt(2.0)
        self.slab_wg = nn.Parameter(torch.randn(self.M, d, r_chunk) * 0.02)
        self.slab_wu = nn.Parameter(torch.randn(self.M, d, r_chunk) * 0.02)
        self.slab_wd = nn.Parameter(torch.randn(self.M, r_chunk, d) * hbc_res)
        self.slab_scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _quantize_2bit_ste(w: torch.Tensor) -> torch.Tensor:
        """Per-row symmetric 2-bit quantization ({-1.5, -0.5, +0.5, +1.5}) with STE."""
        scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 1.5
        q = torch.clamp(torch.round(w.detach() / scale - 0.5) + 0.5, -1.5, 1.5) * scale
        return w + (q - w).detach()

    def forward(
        self, x: torch.Tensor, st_feat: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        y_hot = self.hot_core(x, st_feat)

        xf = x.reshape(-1, self.d)
        n_tok = xf.shape[0]

        # Stage A (2-Bit Coarse Router Sieve): shortlist M=8 -> Top-4
        w_q2 = self._quantize_2bit_ste(self.router.weight)
        coarse_scores = F.linear(xf, w_q2)
        shortlist_idx = torch.topk(coarse_scores, k=self.shortlist_m, dim=-1).indices  # [N, 4]

        # Stage B (Exact Rerank on Shortlist): rerank Top-4 -> Top-K (K=2)
        exact_logits = self.router(xf)  # [N, M]
        probs_all = F.softmax(exact_logits.float(), dim=-1)
        shortlist_logits = torch.gather(exact_logits, -1, shortlist_idx)
        top_local = torch.topk(shortlist_logits, k=self.K, dim=-1)
        top_idx = torch.gather(shortlist_idx, -1, top_local.indices)  # [N, K]
        top_w = F.softmax(top_local.values.float(), dim=-1).to(x.dtype)  # [N, K]

        # Switch-Transformer Load-Balancing Auxiliary Loss
        with torch.no_grad():
            onehot = F.one_hot(top_idx, num_classes=self.M).float().sum(dim=1) / float(self.K)
            frac_tok = onehot.mean(dim=0)
        mean_prob = probs_all.mean(dim=0)
        aux_loss = float(self.M) * (frac_tok * mean_prob).sum()

        # Zero-loop batched Tensor-Core bmm cold-slab dispatch
        routes = top_idx.reshape(-1)
        tok_ids = torch.arange(n_tok, device=xf.device).unsqueeze(1).expand(n_tok, self.K).reshape(-1)
        oh = F.one_hot(routes, num_classes=self.M).to(torch.int32)
        cap = int(oh.sum(dim=0).max().item())
        if cap == 0:
            y_slab = torch.zeros_like(xf)
        else:
            slot_pos = (oh.cumsum(dim=0) - 1).gather(1, routes.unsqueeze(1)).squeeze(1).to(torch.long)
            x_pad = xf.new_zeros(self.M, cap, self.d)
            x_pad[routes, slot_pos] = xf[tok_ids]
            w_gu = torch.cat([self.slab_wg, self.slab_wu], dim=-1)  # [M, D, 2*rc]
            gu = torch.bmm(x_pad, w_gu)                             # [M, cap, 2*rc]
            gm, um = gu.chunk(2, dim=-1)
            cm_pad = torch.bmm(F.silu(gm) * um, self.slab_wd)       # [M, cap, D]
            cm_sel = cm_pad[routes, slot_pos].view(n_tok, self.K, self.d)
            y_slab = (cm_sel * top_w.unsqueeze(-1)).sum(dim=1)

        out = y_hot + self.slab_scale.to(x.dtype) * y_slab.reshape(*orig_shape)
        return out, aux_loss


# ==============================================================================
# 5. Q2-SIEVE v1 — ZERO-RETRAIN 2-BIT COARSE-TO-FINE LM-HEAD ACCELERATOR
# ==============================================================================
class Q2SieveHead:
    """2-Bit Quantized Coarse-to-Fine LM-Head Sieve (Q2-Sieve v1).
    Stage 1: 2-bit quantized W_head scans full V=32,768 vocabulary (16x smaller than FP32)
             to shortlist Top-K survivors (default K=256).
    Stage 2: Exact FP32 dot product on ONLY the Top-K survivors.
    At V=32,768, D=1024, K=256: cuts FP32 head traffic by -93.0% (128 MB -> 9.0 MB/token).
    """
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        self.w_fp32 = weight.detach().float().contiguous()
        self.b_fp32 = bias.detach().float().contiguous() if bias is not None else None
        self.vocab_size, self.d_model = self.w_fp32.shape

        # Per-row symmetric 2-bit quantization levels {-1.5, -0.5, +0.5, +1.5}
        self.scale = self.w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 1.5
        self.w_q2 = torch.clamp(torch.round(self.w_fp32 / self.scale - 0.5) + 0.5, -1.5, 1.5) * self.scale
        self.stored_fp32_bytes = self.vocab_size * self.d_model * 4
        # 2 bits per weight + 4B FP32 scale per row
        self.q2_index_bytes = (self.vocab_size * self.d_model) // 4 + self.vocab_size * 4

    @torch.no_grad()
    def predict_topk(self, h: torch.Tensor, top_k: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (top_indices [N, K], exact_logits [N, K]) for hidden vectors h [N, D]."""
        hf = h.float().reshape(-1, self.d_model)
        k = min(top_k, self.vocab_size)
        coarse = hf @ self.w_q2.t()
        if self.b_fp32 is not None:
            coarse = coarse + self.b_fp32
        idx = torch.topk(coarse, k=k, dim=-1).indices  # [N, K]

        # Exact FP32 rerank on ONLY the K shortlisted rows
        w_sel = self.w_fp32[idx]  # [N, K, D]
        exact = torch.einsum("nd,nkd->nk", hf, w_sel)
        if self.b_fp32 is not None:
            exact = exact + self.b_fp32[idx]
        return idx, exact

    @torch.no_grad()
    def audit(self, h: torch.Tensor, targets: torch.Tensor, top_k: int = 256) -> Dict[str, float]:
        """Measure exact Top-1 match rate, target recall@K, and bandwidth reduction."""
        hf = h.float().reshape(-1, self.d_model)
        tgt = targets.reshape(-1)
        full_logits = hf @ self.w_fp32.t()
        if self.b_fp32 is not None:
            full_logits = full_logits + self.b_fp32
        full_top1 = full_logits.argmax(dim=-1)

        idx, exact = self.predict_topk(hf, top_k=top_k)
        sieve_top1 = torch.gather(idx, -1, exact.argmax(dim=-1, keepdim=True)).squeeze(-1)

        top1_match = (sieve_top1 == full_top1).float().mean().item()
        tgt_in_k = (idx == tgt.unsqueeze(-1)).any(dim=-1).float().mean().item()
        active_bytes = self.q2_index_bytes + min(top_k, self.vocab_size) * self.d_model * 4
        bw_reduction = 1.0 - (active_bytes / self.stored_fp32_bytes)
        return {
            "top1_match_pct": 100.0 * top1_match,
            "target_in_topk_pct": 100.0 * tgt_in_k,
            "bw_reduction_pct": 100.0 * bw_reduction,
            "fp32_head_mb": self.stored_fp32_bytes / (1024.0 * 1024.0),
            "sieve_read_mb": active_bytes / (1024.0 * 1024.0),
        }


# ==============================================================================
# 6. RUBY-INCEPTION BLOCK & FULL LANGUAGE MODEL
# ==============================================================================
class RubyInceptionBlock(nn.Module):
    def __init__(self, cfg: RubyInceptionConfig):
        super().__init__()
        self.ffn_mode = cfg.ffn_mode
        self.norm1 = make_norm(cfg)
        self.mixer = KHLv3Mixer(cfg, return_state=True)
        self.norm2 = make_norm(cfg)
        if cfg.ffn_mode == "hbc":
            self.ffn = HBCFFN(
                cfg.d_model, cfg.hbc_r_group, cfg.hbc_groups, cfg.n_heads, cfg.hbc_r_coord,
                n_layers=cfg.n_layers,
            )
        else:
            self.ffn = HBCSlabFFN(
                cfg.d_model,
                cfg.slab_hot_r_group,
                cfg.hbc_groups,
                cfg.n_heads,
                cfg.hbc_r_coord,
                n_slabs=cfg.slab_n_slabs,
                top_k=cfg.slab_top_k,
                shortlist_m=cfg.slab_shortlist_m,
                r_chunk=cfg.slab_r_chunk,
                n_layers=cfg.n_layers,
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mix_out, st_feat = self.mixer(self.norm1(x))
        x = x + mix_out
        if self.ffn_mode == "hbc":
            x = x + self.ffn(self.norm2(x), st_feat)
            aux = x.new_zeros(())
        else:
            ffn_out, aux = self.ffn(self.norm2(x), st_feat)
            x = x + ffn_out
        return x, aux

    def step(
        self, x_t: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        mix_out, st_feat, new_state = self.mixer.step(self.norm1(x_t), state)
        x_t = x_t + mix_out
        if self.ffn_mode == "hbc":
            x_t = x_t + self.ffn(self.norm2(x_t), st_feat)
        else:
            ffn_out, _ = self.ffn(self.norm2(x_t), st_feat)
            x_t = x_t + ffn_out
        return x_t, new_state


class RubyInceptionLM(nn.Module):
    def __init__(self, cfg: RubyInceptionConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([RubyInceptionBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        nn.init.zeros_(self.lm_head.bias)
        res_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        for blk in self.blocks:
            for name, p in blk.mixer.named_parameters():
                if name.endswith("wo.weight"):
                    nn.init.normal_(p, std=0.02 * res_scale)
                elif name.endswith(".weight") and p.ndim == 2:
                    nn.init.normal_(p, std=0.02)
                elif name.endswith(".bias"):
                    nn.init.zeros_(p)

    def forward(
        self, idx: torch.Tensor, return_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_emb(idx)
        aux_total = x.new_zeros(())
        for blk in self.blocks:
            x, aux = blk(x)
            aux_total = aux_total + aux
        h = self.norm_f(x)
        logits = self.lm_head(h)
        aux_mean = aux_total / float(len(self.blocks))
        if return_hidden:
            return logits, aux_mean, h
        return logits, aux_mean, None

    @torch.no_grad()
    def step(
        self,
        tok_id: torch.Tensor,
        states: Optional[List[Optional[Dict[str, torch.Tensor]]]] = None,
        sieve: Optional[Q2SieveHead] = None,
        top_k: int = 256,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Dict[str, torch.Tensor]]]:
        """Exact O(1) incremental single-token decode step (fixed 6.19 MB state at 300M!)."""
        x = self.tok_emb(tok_id)
        new_states: List[Dict[str, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            st_i = None if states is None else states[i]
            x, st_new = blk.step(x, st_i)
            new_states.append(st_new)
        h = self.norm_f(x)
        if sieve is not None:
            idx_k, logits_k = sieve.predict_topk(h, top_k=top_k)
            return logits_k, idx_k, new_states
        return self.lm_head(h), None, new_states

    def count_params_breakdown(self) -> Dict[str, int]:
        emb = sum(p.numel() for p in self.tok_emb.parameters())
        head = sum(p.numel() for p in self.lm_head.parameters()) if not self.cfg.tie_embeddings else self.lm_head.bias.numel()
        mixer = sum(p.numel() for b in self.blocks for p in b.mixer.parameters())
        ffn = sum(p.numel() for b in self.blocks for p in b.ffn.parameters())
        norms = sum(p.numel() for b in self.blocks for p in list(b.norm1.parameters()) + list(b.norm2.parameters()))
        norms += sum(p.numel() for p in self.norm_f.parameters())
        total = sum(p.numel() for p in self.parameters())
        # Active parameters per token (equals total for Dense HBC; subtracts inactive cold slabs for HBC-Slab)
        active = total
        if self.cfg.ffn_mode == "hbc_slab":
            inactive_frac = (self.cfg.slab_n_slabs - self.cfg.slab_top_k) / float(self.cfg.slab_n_slabs)
            slab_params_total = sum(
                b.ffn.slab_wg.numel() + b.ffn.slab_wu.numel() + b.ffn.slab_wd.numel()
                for b in self.blocks
            )
            active = int(round(total - inactive_frac * slab_params_total))
        return {
            "total": total,
            "active_per_token": active,
            "emb_and_head": emb + head,
            "khl_mixer": mixer,
            "ffn": ffn,
            "norms": norms,
        }


# ==============================================================================
# 7. GEO-ADAMW v1 OPTIMIZER BUILDER (3x LR / 0.0 WD ON GEOMETRIC & RSLN SCALARS)
# ==============================================================================
GEO_KEYWORDS = (
    "a_raw", "beta_raw", "s0", "c_gamma", "p_gamma",
    "lap_decay", "lap_freq", "lap_gate", "rsln_a", "rsln_b", "alpha_h", "slab_scale",
)


def build_geo_adamw(
    model: RubyInceptionLM,
    base_lr: float = 6e-4,
    geo_lr_mult: float = 3.0,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> Tuple[torch.optim.AdamW, Dict[str, int]]:
    geo_params, decay_params, no_decay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(kw in name for kw in GEO_KEYWORDS):
            geo_params.append(p)
        elif p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups = [
        {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay},
        {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0},
        {"params": geo_params, "lr": base_lr * geo_lr_mult, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, betas=betas, eps=1e-8)
    counts = {
        "decay_params": sum(p.numel() for p in decay_params),
        "no_decay_params": sum(p.numel() for p in no_decay_params),
        "geo_params": sum(p.numel() for p in geo_params),
    }
    return opt, counts
