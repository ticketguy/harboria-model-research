"""
Harboria Labs — Google Colab 10M Full-Parameter 3-Seed Ablation (PyTorch / GPU)
Tests 5 models on REAL English text (WikiText-2 raw bytes, vocab=256, ln(256)=5.545):
  1. RoPE-TF (10M)       : Standard Causal Transformer baseline (growing KV cache)
  2. Organ-A Only        : Householder-Delta Organ A + Dense FFN (NO Organ B)
  3. Organ-B Only        : Standard RoPE Attention + Dense FFN + 256-slot Organ B
  4. Harboria v0.2 (A+B) : Dense Organ A + 256-slot Organ B + Dense FFN
  5. Harboria v0.4b      : Leaner OA-2 (Wave-KQ + 16x16) + Organ B + Givens-CRF FFN

Scientific Hygiene:
  - Fixed std=0.02 initialization on ALL embeddings & linear layers (zero step-1 explosion;
    every model starts cleanly near ln(256) = 5.545).
  - Tracks BOTH Training BPB and Validation BPB during training to detect memorization.
  - Reports actual parameter counts, O(1) vs O(L) working memory, and 1x/2x/4x Val BPB.
  - Note: raw-byte WikiText-2 BPB is NOT directly comparable to earlier BPE-2048 PPLs.

Usage in Google Colab (T4 GPU):
  !python3 colab_harboria_v04_10m.py --steps 800 --seeds 3 --batch 16 --t_train 256
"""

import argparse
import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

WT2_BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"


def download_wikitext2(data_dir: str = "data_wt2"):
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


def load_byte_corpus(train_path: str, val_path: str):
    with open(train_path, "rb") as f:
        tr = torch.tensor(list(f.read()), dtype=torch.long)
    with open(val_path, "rb") as f:
        va = torch.tensor(list(f.read()), dtype=torch.long)
    print(f"[Data] Raw bytes: train={len(tr):,} B (~{len(tr)/1e6:.2f} MB) | val={len(va):,} B | vocab=256 | ln(256)={math.log(256):.3f}")
    return tr, va


# ============================================================================
# EXACT INITIALIZATION (FIXES STEP-1 LOSS=303 -> ~5.545!)
# ============================================================================
def init_model_weights(model: nn.Module, n_layers: int, std: float = 0.02):
    resid_std = std / math.sqrt(2.0 * max(1, n_layers))
    for name, m in model.named_modules():
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Linear):
            if name.endswith(("wo", "w2", "wfo")):
                nn.init.normal_(m.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None and not name.endswith("gate") and not name.endswith("wg"):
                nn.init.zeros_(m.bias)


# ============================================================================
# EXACT ORTHOGONAL WAVE TRANSFORM W_D (D = 3 * P, P power of 2)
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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g * (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps))


def apply_rope(q: torch.Tensor, k: torch.Tensor):
    _, _, t, dh = q.shape
    half = dh // 2
    freqs = 10000.0 ** (-torch.arange(0, half, device=q.device, dtype=torch.float32) * 2.0 / dh)
    ang = torch.outer(torch.arange(0, t, device=q.device, dtype=torch.float32), freqs)
    cos, sin = ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]
    return (
        torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).flatten(-2),
        torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2),
    )


# ============================================================================
# SHARED ATTENTION & HARBORIA BUILDING BLOCKS
# ============================================================================
class RoPEAttn(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads, self.dh = n_heads, d // n_heads
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.wqkv(x).view(b, t, 3, self.n_heads, self.dh)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(b, t, d))


class HouseholderDeltaOrganA(nn.Module):
    def __init__(self, d: int, n_heads: int, use_oa2: bool = False):
        super().__init__()
        self.d, self.n_heads, self.dh, self.use_oa2 = d, n_heads, d // n_heads, use_oa2
        self.wc = nn.Parameter(torch.tensor([0.8, 0.15, 0.05]).view(3, 1).expand(3, d).clone())
        if use_oa2:
            self.pk, self.pq = WaveProj(d), WaveProj(d)
        else:
            self.wk = nn.Linear(d, d, bias=False)
            self.wq = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 3 * n_heads, bias=True)
        with torch.no_grad():
            self.gate.bias.zero_()
            for h in range(n_heads):
                self.gate.bias[h] = 2.8 if h < n_heads // 3 else (1.5 if h < (2 * n_heads) // 3 else 0.4)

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
        alpha = torch.sigmoid(g[..., : self.n_heads])
        beta = 2.0 * torch.sigmoid(g[..., self.n_heads : 2 * self.n_heads])
        gamma = torch.sigmoid(g[..., 2 * self.n_heads :])

        k = F.normalize(k_raw.view(b, t, self.n_heads, self.dh), dim=-1, eps=1e-6)
        v = v.view(b, t, self.n_heads, self.dh)
        q = q.view(b, t, self.n_heads, self.dh)

        # Transpose to [B, H, T, dh] for fast chunkwise parallel WY math (GPU & CPU!)
        k = k.transpose(1, 2).contiguous()          # [B, H, T, dh]
        v = v.transpose(1, 2).contiguous()
        q = q.transpose(1, 2).contiguous()
        al = alpha.transpose(1, 2).contiguous()     # [B, H, T]
        be = beta.transpose(1, 2).contiguous()
        ga = gamma.transpose(1, 2).contiguous()

        chunk = 32
        s = x.new_zeros(b, self.n_heads, self.dh, self.dh)
        ys = []
        for cs in range(0, t, chunk):
            ce = min(t, cs + chunk)
            cl = ce - cs
            kc = k[:, :, cs:ce, :]                  # [B, H, C, dh]
            vc = v[:, :, cs:ce, :]
            qc = q[:, :, cs:ce, :]
            alc = al[:, :, cs:ce].clamp(1e-6, 1.0 - 1e-6)
            bec = be[:, :, cs:ce]
            gac = ga[:, :, cs:ce]

            log_a = torch.log(alc)                  # <= 0 always
            g = torch.cumsum(log_a, dim=-1)         # [B, H, C]
            g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, C, C]

            strict_mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=-1)
            incl_mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=0)
            dec_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9)) * strict_mask
            dec_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9)) * incl_mask
            eg = torch.exp(g)                       # [B, H, C]

            # (I + L) M = R where L_ij = beta_i * exp(g_i - g_j) * (k_i^T k_j) for i > j
            kkt = torch.matmul(kc, kc.transpose(-1, -2))           # [B, H, C, C]
            Lmat = (bec.unsqueeze(-1) * dec_strict) * kkt
            eye = torch.eye(cl, device=x.device, dtype=x.dtype)
            sk = torch.matmul(kc, s.transpose(-1, -2))             # [B, H, C, dh] (S0 @ k_i)^T
            Rmat = gac.unsqueeze(-1) * vc - (bec * eg).unsqueeze(-1) * sk

            M = torch.linalg.solve_triangular(
                eye + Lmat, Rmat, upper=False, unitriangular=True
            )                                                      # [B, H, C, dh]

            # Outputs inside chunk: pure parallel matmuls!
            sq = torch.matmul(qc, s.transpose(-1, -2))             # [B, H, C, dh]
            qkt = torch.matmul(qc, kc.transpose(-1, -2))           # [B, H, C, C]
            yc = eg.unsqueeze(-1) * sq + torch.matmul(qkt * dec_incl, M)
            ys.append(yc)

            # Update state at end of chunk
            g_last = g[:, :, -1:]                                  # [B, H, 1]
            e_last = torch.exp(g_last)                             # [B, H, 1]
            m_scale = torch.exp((g_last - g).clamp(max=0.0))       # [B, H, C]
            s = e_last.unsqueeze(-1) * s + torch.matmul((M * m_scale.unsqueeze(-1)).transpose(-1, -2), kc)

        y = torch.cat(ys, dim=2).transpose(1, 2).contiguous().reshape(b, t, d)
        return self.wo(y)


class OrganBFabric(nn.Module):
    def __init__(self, d: int, m_slots: int = 256, d_fab: int = 48, k_active: int = 8):
        super().__init__()
        self.m_slots, self.d_fab, self.k_active = m_slots, d_fab, k_active
        self.gn = RMSNorm(d)
        self.wfk = nn.Linear(d, d_fab, bias=False)
        self.wfv = nn.Linear(d, d_fab, bias=False)
        self.wfq = nn.Linear(d, d_fab, bias=False)
        self.wg = nn.Linear(d, 1, bias=True)
        nn.init.constant_(self.wg.bias, -0.5)
        self.wfo = nn.Linear(d_fab, d, bias=False)
        self.register_buffer("k_bank", F.normalize(torch.randn(m_slots, d_fab), dim=-1))

    def forward(self, x: torch.Tensor):
        b, t, _ = x.shape
        xn = self.gn(x)
        fq = F.normalize(self.wfq(xn), dim=-1, eps=1e-6)
        fk = F.normalize(self.wfk(xn), dim=-1, eps=1e-6)
        fv = self.wfv(xn)
        fg = torch.sigmoid(self.wg(xn)).squeeze(-1)
        beta = 12.0

        rq_val, r_idx = torch.topk(torch.matmul(fq, self.k_bank.t()) * beta, self.k_active, dim=-1)
        wk_val, w_idx = torch.topk(torch.matmul(fk, self.k_bank.t()) * beta, self.k_active, dim=-1)
        rw_all = F.softmax(rq_val, dim=-1)
        ww_all = F.softmax(wk_val, dim=-1) * fg.unsqueeze(-1)

        # Exact chunkwise parallel Organ B (chunk=32, zero 256-step Python loop!)
        # Exact per-slot recurrence: m_t[s] = (1 - a_t[s]) * m_{t-1}[s] + a_t[s] * fv_t
        chunk = 32
        mem = x.new_zeros(b, self.m_slots, self.d_fab)
        outs = []
        for cs in range(0, t, chunk):
            ce = min(t, cs + chunk)
            cl = ce - cs
            # Dense sparse-scatter write weights a: [B, C, M] & read weights rw: [B, C, M]
            a = x.new_zeros(b, cl, self.m_slots)
            a.scatter_add_(2, w_idx[:, cs:ce, :], ww_all[:, cs:ce, :])
            a = a.clamp(0.0, 1.0 - 1e-6)

            rw = x.new_zeros(b, cl, self.m_slots)
            rw.scatter_add_(2, r_idx[:, cs:ce, :], rw_all[:, cs:ce, :])

            # Per-slot cumulative log-retention (always <= 0 -> never overflows)
            # Read-before-write: read at step i uses state right after step i-1 (g_prev)
            g = torch.cumsum(torch.log(1.0 - a), dim=1)          # [B, C, M]
            g_prev = torch.cat([torch.zeros_like(g[:, :1, :]), g[:, :-1, :]], dim=1)
            eg_prev = torch.exp(g_prev)                           # [B, C, M]
            mask = torch.tril(torch.ones(cl, cl, device=x.device, dtype=torch.bool), diagonal=-1)
            # g_diff[b, i, j, m] = g_prev[b, i, m] - g[b, j, m] for i > j
            g_diff = g_prev.unsqueeze(2) - g.unsqueeze(1)         # [B, C, C, M]
            dec = torch.exp(g_diff.masked_fill(~mask[None, :, :, None], -1e9)) * mask[None, :, :, None]

            # Effective read->write coupling W[b, i, j] = sum_m rw[b, i, m] * dec[b, i, j, m] * a[b, j, m]
            # (Avoids materializing [B, C, M, D] completely!)
            rw_dec = (rw.unsqueeze(2) * dec)                      # [B, C, C, M]
            w_eff = (rw_dec * a.unsqueeze(1)).sum(dim=-1)         # [B, C, C]
            # Contribution from incoming chunk state mem:
            rw_eg = rw * eg_prev                                  # [B, C, M]
            y_init = torch.matmul(rw_eg, mem)                     # [B, C, D]
            y_intra = torch.matmul(w_eff, fv[:, cs:ce, :])        # [B, C, D]
            outs.append(y_init + y_intra)

            # Update mem at end of chunk: [B, M, D]
            g_last = g[:, -1:, :]                                 # [B, 1, M]
            dec_end = torch.exp((g_last - g).clamp(max=0.0)) * a  # [B, C, M]
            mem = torch.exp(g_last.squeeze(1)).unsqueeze(-1) * mem + torch.matmul(dec_end.transpose(1, 2), fv[:, cs:ce, :])

        return x + self.wfo(torch.cat(outs, dim=1)), fg.mean()


class GivensCRFFFN(nn.Module):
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


class UnifiedBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int, mixer: str, ffn_type: str, k_res: int):
        super().__init__()
        self.n1 = RMSNorm(d)
        if mixer == "rope":
            self.mixer = RoPEAttn(d, n_heads)
        elif mixer == "organ_a":
            self.mixer = HouseholderDeltaOrganA(d, n_heads, use_oa2=False)
        else:
            self.mixer = HouseholderDeltaOrganA(d, n_heads, use_oa2=True)
        self.n2 = RMSNorm(d)
        self.ffn_type = ffn_type
        if ffn_type == "givens":
            self.ffn = GivensCRFFFN(d, e_atoms=ff, k_res=k_res)
        else:
            self.w1 = nn.Linear(d, ff)
            self.w2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.n1(x))
        h = self.n2(x)
        return x + (self.ffn(h) if self.ffn_type == "givens" else self.w2(torch.tanh(self.w1(h))))


class UnifiedLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, ff: int,
                 mixer: str, use_organ_b: bool, ffn_type: str, k_res: int = 64, d_fab: int = 48):
        super().__init__()
        self.d, self.n_layers, self.n_heads, self.dh = d, n_layers, n_heads, d // n_heads
        self.mixer, self.use_organ_b, self.fab_layer = mixer, use_organ_b, n_layers // 2
        self.m_slots, self.d_fab = 256, d_fab

        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            UnifiedBlock(d, n_heads, ff, mixer=mixer, ffn_type=ffn_type, k_res=k_res)
            for _ in range(n_layers)
        ])
        self.organ_b = OrganBFabric(d, m_slots=256, d_fab=d_fab, k_active=8) if use_organ_b else None
        self.norm_f = RMSNorm(d)
        self.bout = nn.Parameter(torch.zeros(vocab))

        init_model_weights(self, n_layers=n_layers, std=0.02)
        if self.organ_b is not None:
            nn.init.constant_(self.organ_b.wg.bias, -0.5)

    def forward(self, toks: torch.Tensor):
        x = self.emb(toks)
        g_mean = x.new_tensor(0.0)
        for l, blk in enumerate(self.blocks):
            x = blk(x)
            if self.organ_b is not None and l == self.fab_layer:
                x, g_mean = self.organ_b(x)
        return F.linear(self.norm_f(x), self.emb.weight, self.bout), g_mean

    def state_bytes(self, seq_len: int) -> int:
        if self.mixer == "rope":
            sb = 2 * self.n_layers * seq_len * self.d * 4
        else:
            sb = self.n_layers * (self.n_heads * self.dh * self.dh + 2 * self.d) * 4
        if self.use_organ_b:
            sb += self.m_slots * self.d_fab * 4
        return sb


# ============================================================================
# EVAL, GENERATION & TRAINING
# ============================================================================
@torch.no_grad()
def eval_val_bpb(model, va_data: torch.Tensor, seq_len: int, n_batches: int, batch_size: int, device):
    model.eval()
    total_nll, total_toks = 0.0, 0
    for i in range(n_batches):
        start = (i * seq_len * batch_size) % max(1, len(va_data) - seq_len - 1)
        xs, ys = [], []
        for b in range(batch_size):
            p = (start + b * seq_len) % (len(va_data) - seq_len - 1)
            xs.append(va_data[p : p + seq_len])
            ys.append(va_data[p + 1 : p + seq_len + 1])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()
    return (total_nll / max(1, total_toks)) / math.log(2.0)


@torch.no_grad()
def generate_text(model, prompt: str, gen_len: int, device, temperature: float = 0.8) -> str:
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    for _ in range(gen_len):
        logits, _ = model(toks[:, -512:])
        probs = F.softmax(logits[0, -1, :] / max(1e-5, temperature), dim=-1)
        toks = torch.cat([toks, torch.multinomial(probs, num_samples=1).unsqueeze(0)], dim=1)
    return bytes(toks[0].tolist()).decode("utf-8", errors="replace")


def run_one(name: str, builder, tr_data, va_data, steps: int, eval_every: int,
            batch_size: int, t_train: int, lr: float, seed: int, device):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = builder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    toks_seen = 0
    best_val = 99.0
    step1_loss = 0.0

    for step in range(1, steps + 1):
        model.train()
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,))
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)

        opt.zero_grad(set_to_none=True)
        logits, g_mean = model(x)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        lam = (0.010 * (step / steps)) if model.use_organ_b else 0.0
        loss = ce + lam * g_mean
        if step == 1:
            step1_loss = ce.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        toks_seen += batch_size * t_train

        if step == 1 or step % eval_every == 0 or step == steps:
            tr_bpb = ce.item() / math.log(2.0)
            va_bpb = eval_val_bpb(model, va_data, t_train, n_batches=4, batch_size=max(1, batch_size // 2), device=device)
            if va_bpb < best_val:
                best_val = va_bpb
            el = time.time() - t0
            print(f"  [{name:<18} s={seed}] step {step:4d}/{steps} | ce={ce.item():.3f} | trBPB={tr_bpb:.3f} | valBPB={va_bpb:.3f} | {toks_seen/el:,.0f} tok/s")

    res = {}
    for L in (t_train, t_train * 2, t_train * 4):
        res[L] = eval_val_bpb(model, va_data, L, n_batches=4, batch_size=max(1, batch_size // 2), device=device)
    state_kb = model.state_bytes(t_train * 4) / 1024.0
    return model, n_params, state_kb, step1_loss, best_val, res, toks_seen / max(1e-6, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="harboria_10m_ckpts")
    ap.add_argument("--prompt", type=str, default="The history of science shows that ")
    ap.add_argument("--gen_len", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Harboria Labs: 10M Full-Parameter 3-Seed Ablation ({device}) ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tr_path, va_path = (args.train_file, args.val_file) if (args.train_file and args.val_file) else download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)

    # Full ablation matrix (all initialized with std=0.02 so step-1 CE ~ ln(256) = 5.545!)
    configs = [
        ("RoPE-TF (10M)",   lambda: UnifiedLM(256, 384, 7, 8, 1024, "rope",    False, "dense")),
        ("Organ-A Only",    lambda: UnifiedLM(256, 384, 7, 8, 1024, "organ_a", False, "dense")),
        ("Organ-B Only",    lambda: UnifiedLM(256, 384, 7, 8, 1024, "rope",    True,  "dense")),
        ("Harboria v0.2",   lambda: UnifiedLM(256, 384, 7, 8, 1024, "organ_a", True,  "dense")),
        ("Harboria v0.4b",  lambda: UnifiedLM(256, 384, 7, 24, 1024, "oa2",    True,  "givens", k_res=64)),
    ]

    seeds = [42, 123, 999][: args.seeds]
    L1, L2, L4 = args.t_train, args.t_train * 2, args.t_train * 4
    summary = {n: {"params": 0, "state_kb": 0.0, "s1": [], "best": [], "tps": [], "bpb": {L1: [], L2: [], L4: []}} for n, _ in configs}
    last_models = {}

    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        for name, builder in configs:
            model, np_, skb, s1, best_v, res, tps = run_one(
                name, builder, tr_data, va_data, args.steps, args.eval_every,
                args.batch, args.t_train, args.lr, seed, device
            )
            summary[name]["params"] = np_
            summary[name]["state_kb"] = skb
            summary[name]["s1"].append(s1)
            summary[name]["best"].append(best_v)
            summary[name]["tps"].append(tps)
            for L in (L1, L2, L4):
                summary[name]["bpb"][L].append(res[L])
            if seed == seeds[-1]:
                last_models[name] = model
                slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "").replace("-", "_")
                torch.save(model.state_dict(), os.path.join(args.save_dir, f"{slug}.pt"))

    print("\n==========================================================================================================")
    print(f"FINAL {len(seeds)}-SEED SUMMARY — VALIDATION BPB (RAW BYTES, WIKITEXT-2, {args.steps} steps, T_train={L1})")
    print("NOTE: Raw-byte BPB on WikiText-2 is NOT directly comparable to earlier BPE-2048 perplexities.")
    print("==========================================================================================================")
    print(f"{'Model':<16} | {'Params':>10} | {'Step1 CE':>8} | {'State(4x)':>9} | {f'T={L1} vBPB':>14} | {f'T={L2} vBPB':>14} | {f'T={L4} vBPB':>14} | {'tok/s':>8}")
    print("-" * 112)
    for name, _ in configs:
        s = summary[name]
        def ms(vals):
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            return f"{mu:.3f} +- {sd:.3f}"
        s1_mu = sum(s["s1"]) / len(s["s1"])
        tps_mu = sum(s["tps"]) / len(s["tps"])
        print(f"{name:<16} | {s['params']:>10,} | {s1_mu:>8.3f} | {s['state_kb']:>7.1f}KB | {ms(s['bpb'][L1]):>14} | {ms(s['bpb'][L2]):>14} | {ms(s['bpb'][L4]):>14} | {tps_mu:>8,.0f}")

    print(f"\n=== SIDE-BY-SIDE SAMPLE GENERATION (prompt: {args.prompt!r}) ===")
    for name, model in last_models.items():
        print(f"\n--- {name} ---\n{generate_text(model, args.prompt, args.gen_len, device)}")
    print(f"\n[Saved] Final checkpoints written to ./{args.save_dir}/")


if __name__ == "__main__":
    main()
