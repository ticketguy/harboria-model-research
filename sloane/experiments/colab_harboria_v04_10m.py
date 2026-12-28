"""
Harboria Labs — Google Colab 10M Full-Parameter 3-Seed Benchmark (PyTorch / GPU)
Compares 3 models head-to-head on REAL English text (auto-downloads WikiText-2
or uses uploaded text file, zero manual setup):
  1. RoPE-TF (10M)       : Standard Causal Transformer (growing KV cache)
  2. Harboria v0.2 (10M) : Dense Organ A (Householder-Delta) + Dense FFN + Organ B
  3. Harboria v0.4b      : Leaner OA-2 (Wave-KQ + 16x16 sub-heads) + Givens-CRF FFN + Organ B

Metrics (3 seeds, full-parameter AdamW training, unseen validation split):
  - Exact parameter count & model size (MB)
  - Validation Bits-Per-Byte (BPB) & Token Perplexity (PPL)
  - 1x (T=256), 2x (T=512), and 4x (T=1024) length extrapolation
  - Working state RAM (O(1) Harboria vs O(L) Transformer KV cache)
  - Training throughput (tokens/sec) & decode latency

Usage in Google Colab (T4 / L4 / A100 GPU):
  !python3 colab_harboria_v04_10m.py --steps 1500 --seeds 3
"""

import argparse
import math
import os
import time
import urllib.request
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# DATA LOADER (AUTO-DOWNLOADS WIKITEXT-2 RAW BYTES OR USES CUSTOM FILE)
# ============================================================================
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
    print(f"[Data] Loaded raw bytes: train={len(tr):,} B | val={len(va):,} B (vocab=256)")
    return tr, va


# ============================================================================
# EXACT ORTHOGONAL WAVE TRANSFORM W_D (D = 3 * P, P power of 2)
# ============================================================================
def fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Normalized radix-2 Fast Walsh-Hadamard Transform along last dim (power of 2)."""
    orig_shape = x.shape
    p = orig_shape[-1]
    h = x.reshape(-1, p)
    step = 1
    while step < p:
        h = h.view(-1, p // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=2).view(-1, p)
        step *= 2
    return (h / math.sqrt(p)).view(orig_shape)


def wave_fwd(x: torch.Tensor) -> torch.Tensor:
    """W_D = H_3 * (H_P (+) H_P (+) H_P), D = 3 * P."""
    d = x.shape[-1]
    p = d // 3
    y = x.view(*x.shape[:-1], 3, p)
    y = fwht_last(y)
    # 3-block Householder reflection: I_3 - (2/3) * 1 1^T
    s = (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)
    y = y - s
    return y.reshape(*x.shape[:-1], d)


def wave_bwd(x: torch.Tensor) -> torch.Tensor:
    """W_D^T = (H_P (+) H_P (+) H_P) * H_3."""
    d = x.shape[-1]
    p = d // 3
    y = x.view(*x.shape[:-1], 3, p)
    s = (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)
    y = y - s
    y = fwht_last(y)
    return y.reshape(*x.shape[:-1], d)


class WaveProj(nn.Module):
    """y = d2 * W_D(d1 * x) — orthogonal energy-preserving projection with 2*D knobs."""

    def __init__(self, d: int):
        super().__init__()
        self.d1 = nn.Parameter(1.0 + 0.15 * torch.randn(d))
        self.d2 = nn.Parameter(1.0 + 0.15 * torch.randn(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d2 * wave_fwd(self.d1 * x)


# ============================================================================
# SHARED RMSNORM & ROPE
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.g * (x / rms)


def apply_rope(q: torch.Tensor, k: torch.Tensor, max_t: int):
    # q, k: [B, H, T, dh]
    _, _, t, dh = q.shape
    half = dh // 2
    device = q.device
    freqs = 10000.0 ** (-torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / dh)
    pos = torch.arange(0, t, device=device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # [T, half]
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2)
    return q_rot, k_rot


# ============================================================================
# MODEL 1: MATCHED ~10M ROPE CAUSAL TRANSFORMER
# ============================================================================
class RoPEBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.n1 = RMSNorm(d)
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, ff)
        self.w2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.wqkv(self.n1(x)).view(b, t, 3, self.n_heads, self.dh)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        q, k = apply_rope(q, k, t)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.wo(y)
        x = x + self.w2(torch.tanh(self.w1(self.n2(x))))
        return x


class RoPETransformerLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, ff: int):
        super().__init__()
        self.d, self.n_layers = d, n_layers
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, n_heads, ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.bout = nn.Parameter(torch.zeros(vocab))

    def forward(self, toks: torch.Tensor):
        x = self.emb(toks)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm_f(x)
        return F.linear(h, self.emb.weight, self.bout)

    def state_bytes(self, seq_len: int) -> int:
        return 2 * self.n_layers * seq_len * self.d * 4  # FP32 KV cache


# ============================================================================
# HARBORIA COMPONENTS: ORGAN A, ORGAN B (256-SLOT TOP-8), & GIVENS-CRF FFN
# ============================================================================
class HouseholderDeltaOrganA(nn.Module):
    """
    Contractive Householder-Delta recurrent core:
      S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + gamma_t v_t k_t^T
    use_oa2=True replaces dense Wk/Wq with exact orthogonal WaveProj and uses
    smaller 16x16 sub-head state blocks (n_heads = D // 16).
    """

    def __init__(self, d: int, n_heads: int, use_oa2: bool = False):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.use_oa2 = use_oa2

        # 3-tap causal depthwise conv
        self.wc = nn.Parameter(torch.tensor([0.8, 0.15, 0.05]).view(3, 1).expand(3, d).clone())
        if use_oa2:
            self.pk = WaveProj(d)
            self.pq = WaveProj(d)
        else:
            self.wk = nn.Linear(d, d, bias=False)
            self.wq = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 3 * n_heads, bias=True)
        with torch.no_grad():
            ba = self.gate.bias[:n_heads]
            for h in range(n_heads):
                ba[h] = 2.8 if h < n_heads // 3 else (1.5 if h < (2 * n_heads) // 3 else 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        # 3-tap causal conv
        xc = self.wc[0] * x
        if t > 1:
            xc[:, 1:, :] = xc[:, 1:, :] + self.wc[1] * x[:, :-1, :]
        if t > 2:
            xc[:, 2:, :] = xc[:, 2:, :] + self.wc[2] * x[:, :-2, :]

        if self.use_oa2:
            k_raw = self.pk(xc)
            q = self.pq(xc)
        else:
            k_raw = self.wk(xc)
            q = self.wq(xc)
        v = self.wv(xc)

        g = self.gate(xc)
        alpha = torch.sigmoid(g[..., : self.n_heads])          # [B, T, H]
        beta = 2.0 * torch.sigmoid(g[..., self.n_heads : 2 * self.n_heads])
        gamma = torch.sigmoid(g[..., 2 * self.n_heads :])

        k = F.normalize(k_raw.view(b, t, self.n_heads, self.dh), dim=-1, eps=1e-6)
        v = v.view(b, t, self.n_heads, self.dh)
        q = q.view(b, t, self.n_heads, self.dh)

        # Recurrent Householder-Delta update (exact O(1) memory per sequence)
        s = x.new_zeros(b, self.n_heads, self.dh, self.dh)
        ys = []
        for ti in range(t):
            kt = k[:, ti]                         # [B, H, dh]
            vt = v[:, ti]
            qt = q[:, ti]
            al = alpha[:, ti, :, None, None]      # [B, H, 1, 1]
            be = beta[:, ti, :, None]             # [B, H, 1]
            ga = gamma[:, ti, :, None]
            proj = torch.einsum("bhij,bhj->bhi", s, kt)
            m = ga * vt - alpha[:, ti, :, None] * be * proj
            s = al * s + m.unsqueeze(-1) * kt.unsqueeze(-2)
            yt = torch.einsum("bhij,bhj->bhi", s, qt)
            ys.append(yt)
        y = torch.stack(ys, dim=1).reshape(b, t, d)
        return self.wo(y)


class OrganBFabric(nn.Module):
    """256-slot sparse Top-8 superseding Memory Fabric with Landauer write sparsity."""

    def __init__(self, d: int, m_slots: int = 256, d_fab: int = 32, k_active: int = 8):
        super().__init__()
        self.m_slots, self.d_fab, self.k_active = m_slots, d_fab, k_active
        self.gn = RMSNorm(d)
        self.wfk = nn.Linear(d, d_fab, bias=False)
        self.wfv = nn.Linear(d, d_fab, bias=False)
        self.wfq = nn.Linear(d, d_fab, bias=False)
        self.wg = nn.Linear(d, 1, bias=True)
        nn.init.constant_(self.wg.bias, -0.5)
        self.wfo = nn.Linear(d_fab, d, bias=False)
        k_bank = F.normalize(torch.randn(m_slots, d_fab), dim=-1)
        self.register_buffer("k_bank", k_bank)

    def forward(self, x: torch.Tensor):
        b, t, _ = x.shape
        xn = self.gn(x)
        fq = F.normalize(self.wfq(xn), dim=-1, eps=1e-6)
        fk = F.normalize(self.wfk(xn), dim=-1, eps=1e-6)
        fv = self.wfv(xn)
        fg = torch.sigmoid(self.wg(xn)).squeeze(-1)  # [B, T]
        beta = 12.0

        # Precompute Top-K address slots for all tokens (parallel on GPU!)
        rq_all = torch.matmul(fq, self.k_bank.t()) * beta
        wk_all = torch.matmul(fk, self.k_bank.t()) * beta
        rq_val, r_idx = torch.topk(rq_all, self.k_active, dim=-1)
        wk_val, w_idx = torch.topk(wk_all, self.k_active, dim=-1)
        rw_all = F.softmax(rq_val, dim=-1)
        ww_all = F.softmax(wk_val, dim=-1) * fg.unsqueeze(-1)

        mem = x.new_zeros(b, self.m_slots, self.d_fab)
        outs = []
        for ti in range(t):
            ri = r_idx[:, ti, :]                             # [B, K]
            rw = rw_all[:, ti, :, None]                      # [B, K, 1]
            r_vals = torch.gather(mem, 1, ri.unsqueeze(-1).expand(-1, -1, self.d_fab))
            outs.append((rw * r_vals).sum(dim=1))

            wi = w_idx[:, ti, :]
            ww = ww_all[:, ti, :, None]
            w_old = torch.gather(mem, 1, wi.unsqueeze(-1).expand(-1, -1, self.d_fab))
            w_new = (1.0 - ww) * w_old + ww * fv[:, ti, None, :]
            mem = mem.scatter(1, wi.unsqueeze(-1).expand(-1, -1, self.d_fab), w_new)

        fy = torch.stack(outs, dim=1)
        return x + self.wfo(fy), fg.mean()


class GivensCRFFFN(nn.Module):
    """
    Energy-preserving Local-Givens blender (2 staggered layers, ||h_L|| == ||x||)
    + Self-Addressed Sieve-like Top-K sparse resonant atoms (filing cabinet).
    """

    def __init__(self, d: int, e_atoms: int, k_res: int = 64, giv_layers: int = 2):
        super().__init__()
        self.d, self.e_atoms, self.k_res, self.giv_layers = d, e_atoms, k_res, giv_layers
        pairs = d // 2
        self.theta0 = nn.Parameter(0.6 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gu = nn.Parameter(0.4 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gv = nn.Parameter(0.4 * (2 * torch.rand(giv_layers, pairs) - 1))
        self.gsc = nn.Parameter(torch.full((d,), 0.25))

        self.U = nn.Parameter(torch.randn(e_atoms, d) / math.sqrt(d))
        self.b = nn.Parameter(torch.zeros(e_atoms))
        self.V = nn.Parameter(torch.randn(e_atoms, d) * (0.5 / math.sqrt(k_res)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Local-Givens energy-preserving rotations
        h = x
        half = self.d // 2
        for gl in range(self.giv_layers):
            if gl == 0:
                u, v = h[..., 0::2], h[..., 1::2]
            else:
                u, v = h[..., :half], h[..., half:]
            th = self.theta0[gl] + torch.tanh(self.gu[gl] * u + self.gv[gl] * v)
            co, si = torch.cos(th), torch.sin(th)
            u_n = co * u - si * v
            v_n = si * u + co * v
            if gl == 0:
                h = torch.stack([u_n, v_n], dim=-1).flatten(-2)
            else:
                h = torch.cat([u_n, v_n], dim=-1)
        y = self.gsc * h

        # 2. Sparse Top-K resonant atoms (exact self-addressed routing on |score|)
        with torch.no_grad():
            # Simulates 2-bit SieveD(|x . u_m|) fast resonance selection on GPU
            scores = torch.matmul(x, self.U.t()).abs()
            _, idx = torch.topk(scores, self.k_res, dim=-1)  # [B, T, K]
        # Gather active atoms cleanly
        mask = torch.zeros_like(scores).scatter_(-1, idx, 1.0)
        z = F.linear(x, self.U, self.b)
        act = torch.tanh(z) * mask
        y = y + F.linear(act, self.V.t())
        return y


class HarboriaBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int, use_oa2: bool, use_givens: bool, k_res: int):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.orga = HouseholderDeltaOrganA(d, n_heads, use_oa2=use_oa2)
        self.n2 = RMSNorm(d)
        self.use_givens = use_givens
        if use_givens:
            self.ffn = GivensCRFFFN(d, e_atoms=ff, k_res=k_res)
        else:
            self.w1 = nn.Linear(d, ff)
            self.w2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.orga(self.n1(x))
        h = self.n2(x)
        if self.use_givens:
            x = x + self.ffn(h)
        else:
            x = x + self.w2(torch.tanh(self.w1(h)))
        return x


class HarboriaLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, ff: int,
                 use_oa2: bool, use_givens: bool, k_res: int = 64, d_fab: int = 48):
        super().__init__()
        self.d, self.n_layers, self.n_heads = d, n_layers, n_heads
        self.dh = d // n_heads
        self.fab_layer = n_layers // 2
        self.m_slots, self.d_fab = 256, d_fab

        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            HarboriaBlock(d, n_heads, ff, use_oa2=use_oa2, use_givens=use_givens, k_res=k_res)
            for _ in range(n_layers)
        ])
        self.organ_b = OrganBFabric(d, m_slots=256, d_fab=d_fab, k_active=8)
        self.norm_f = RMSNorm(d)
        self.bout = nn.Parameter(torch.zeros(vocab))

    def forward(self, toks: torch.Tensor):
        x = self.emb(toks)
        g_mean = x.new_tensor(0.0)
        for l, blk in enumerate(self.blocks):
            x = blk(x)
            if l == self.fab_layer:
                x, g_mean = self.organ_b(x)
        h = self.norm_f(x)
        return F.linear(h, self.emb.weight, self.bout), g_mean

    def state_bytes(self) -> int:
        s_oa = self.n_layers * self.n_heads * self.dh * self.dh * 4
        s_conv = self.n_layers * 2 * self.d * 4
        s_ob = self.m_slots * self.d_fab * 4
        return s_oa + s_conv + s_ob


# ============================================================================
# TRAINING & EVALUATION LOOP
# ============================================================================
@torch.no_grad()
def eval_bpb(model, va_data: torch.Tensor, seq_len: int, n_batches: int, batch_size: int, device, is_harboria: bool):
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i in range(n_batches):
        start = (i * seq_len * batch_size) % max(1, len(va_data) - seq_len - 1)
        idx = torch.arange(batch_size) * seq_len
        xs, ys = [], []
        for b in range(batch_size):
            p = (start + b * seq_len) % (len(va_data) - seq_len - 1)
            xs.append(va_data[p : p + seq_len])
            ys.append(va_data[p + 1 : p + seq_len + 1])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        out = model(x)
        logits = out[0] if is_harboria else out
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()
    avg_nll = total_nll / max(1, total_toks)
    bpb = avg_nll / math.log(2.0)
    return bpb, math.exp(min(avg_nll, 20.0))


def run_one(name: str, builder, tr_data, va_data, steps: int, batch_size: int,
            t_train: int, lr: float, seed: int, device, is_harboria: bool):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = builder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    toks_seen = 0
    for step in range(1, steps + 1):
        model.train()
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,))
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)

        opt.zero_grad(set_to_none=True)
        out = model(x)
        if is_harboria:
            logits, g_mean = out
            lam = 0.010 * (step / steps)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) + lam * g_mean
        else:
            logits = out
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        toks_seen += batch_size * t_train

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            el = time.time() - t0
            print(f"  [{name} s={seed}] step {step:4d}/{steps} | loss={loss.item():.4f} | {toks_seen/el:,.0f} tok/s")

    res = {}
    for L in (t_train, t_train * 2, t_train * 4):
        bpb, ppl = eval_bpb(model, va_data, L, n_batches=4, batch_size=max(1, batch_size // 2),
                            device=device, is_harboria=is_harboria)
        res[L] = (bpb, ppl)
    state_kb = (model.state_bytes(t_train * 4) if not is_harboria else model.state_bytes()) / 1024.0
    return model, n_params, state_kb, res, toks_seen / max(1e-6, time.time() - t0)


@torch.no_grad()
def generate_text(model, prompt: str, gen_len: int, device, is_harboria: bool, temperature: float = 0.8) -> str:
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore"))
    if not raw:
        raw = [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    for _ in range(gen_len):
        ctx = toks[:, -512:]
        out = model(ctx)
        logits = (out[0] if is_harboria else out)[0, -1, :] / max(1e-5, temperature)
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).unsqueeze(0)
        toks = torch.cat([toks, nxt], dim=1)
    return bytes(toks[0].tolist()).decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="harboria_10m_ckpts")
    ap.add_argument("--prompt", type=str, default="The history of science shows that ")
    ap.add_argument("--gen_len", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Harboria Labs: 10M Full-Parameter 3-Seed Benchmark ({device}) ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.train_file and args.val_file:
        tr_path, va_path = args.train_file, args.val_file
    else:
        tr_path, va_path = download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)

    # Matched ~10M architectures (D=384, L=7, FF=1024 -> ~10.0M-10.3M params)
    configs = [
        ("RoPE-TF (10M)", lambda: RoPETransformerLM(256, 384, 7, 8, 1024), False),
        ("Harboria v0.2", lambda: HarboriaLM(256, 384, 7, 8, 1024, use_oa2=False, use_givens=False), True),
        ("Harboria v0.4b", lambda: HarboriaLM(256, 384, 7, 24, 1024, use_oa2=True, use_givens=True, k_res=64), True),
    ]

    seeds = [42, 123, 999][: args.seeds]
    summary = {name: {"params": 0, "state_kb": 0.0, "tps": [], "bpb": {L: [] for L in (args.t_train, args.t_train * 2, args.t_train * 4)}}
               for name, _, _ in configs}

    last_models = {}
    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        for name, builder, is_hb in configs:
            model, np_, skb, res, tps = run_one(
                name, builder, tr_data, va_data, args.steps, args.batch, args.t_train, args.lr, seed, device, is_hb
            )
            summary[name]["params"] = np_
            summary[name]["state_kb"] = skb
            summary[name]["tps"].append(tps)
            for L, (bpb, _) in res.items():
                summary[name]["bpb"][L].append(bpb)
            if seed == seeds[-1]:
                last_models[name] = (model, is_hb)
                slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
                torch.save(model.state_dict(), os.path.join(args.save_dir, f"{slug}.pt"))

    L1, L2, L4 = args.t_train, args.t_train * 2, args.t_train * 4
    print("\n====================================================================================")
    print(f"FINAL {len(seeds)}-SEED SUMMARY (FULL-PARAM, {args.steps} steps, T_train={L1})")
    print("====================================================================================")
    print(f"{'Model':<16} | {'Params':>10} | {'State(4x)':>9} | {f'T={L1} BPB':>14} | {f'T={L2} BPB':>14} | {f'T={L4} BPB':>14} | {'tok/s':>9}")
    print("-" * 98)
    for name, _, _ in configs:
        s = summary[name]
        def ms(vals):
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            return f"{mu:.3f} +- {sd:.3f}"
        tps_mu = sum(s["tps"]) / len(s["tps"])
        print(f"{name:<16} | {s['params']:>10,} | {s['state_kb']:>7.1f}KB | {ms(s['bpb'][L1]):>14} | {ms(s['bpb'][L2]):>14} | {ms(s['bpb'][L4]):>14} | {tps_mu:>9,.0f}")

    print(f"\n=== SIDE-BY-SIDE SAMPLE GENERATION (prompt: {args.prompt!r}) ===")
    for name, (model, is_hb) in last_models.items():
        sample = generate_text(model, args.prompt, args.gen_len, device, is_hb)
        print(f"\n--- {name} ---\n{sample}")
    print(f"\n[Saved] Final checkpoints written to ./{args.save_dir}/")


if __name__ == "__main__":
    main()
