"""
Harboria Labs — Claire's RF-LM 10M full-parameter 3-seed benchmark (Google Colab, GPU / PyTorch).

Same protocol as Sloane's colab_harboria_v04_10m.py (WikiText-2 raw bytes, vocab 256,
steps 1200, batch 16, T_train 256, AdamW lr 1.5e-3 cosine, 3 seeds 42/123/999,
validation BPB/PPL at 1x/2x/4x, state RAM, tok/s, sample generation).

GPU-parallel version (no Python loop over tokens!):
  Both recurrences in RF-LM are affine/diagonal and are computed chunk-wise with a
  cumulative-product (log-space) parallel scan, so the only Python loop is over
  T/chunk x layers (e.g. 8 x 7 = 56 iterations instead of 256 x 7 = 1,792 per-token calls):
    register file: M_t = (1-p_t) M_{t-1} + p_t v_t            (per slot k, value dim i)
    working reg  : h_t = a_t * h_{t-1} + (1-a_t) * c_t        (diagonal gated, per channel)
  Within a chunk of C tokens:
    logA_t = cumsum(log(a_t)),  W[t,s] = exp(logA_t - logA_s) for t>=s
    M_t = A_t M_start + sum_{s<=t} W[t,s] p_s v_s
  then read / FFN / head are plain batched tensor ops over (B, C, ...).

Model (RF-LM, zero attention): per block a register file M[K x m] (learned soft overwrite =
supersession, content-addressed read over K registers), a diagonal gated working register
h[H], and a tanh FFN with residual. No token attention, no KV cache; state is constant size.

~10.0M params: D=384, L=7, K=64, m=96, H=256, F=941.

Usage:  !python3 colab_rf_lm_10m.py --steps 1200 --seeds 3 --batch 16 --t_train 256
"""
import argparse, math, os, time, urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

WT2_BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"


def download_wikitext2(data_dir="data_wt2"):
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


def load_byte_corpus(train_path, val_path):
    with open(train_path, "rb") as f:
        tr = torch.tensor(list(f.read()), dtype=torch.long)
    with open(val_path, "rb") as f:
        va = torch.tensor(list(f.read()), dtype=torch.long)
    print(f"[Data] Loaded raw bytes: train={len(tr):,} B | val={len(va):,} B (vocab=256)")
    return tr, va


# ============================================================================
# RF-LM: Register-Fabric Language Model (chunked parallel scan)
# ============================================================================
def affine_scan(a, b, mask, h0=None):
    """Chunk-parallel affine recurrence over the sequence axis (dim=1).
    a: (B,C,N) multiplicative coeffs (0<a<1); b: (B,C,N) [or (B,C,C,N)] additive input.
    Returns sequence X_t = A_t * h0 + sum_{s<=t} W[t,s] b_s  (B,C,N).
    """
    logA = torch.cumsum(torch.log(a.clamp(min=1e-6)), dim=1)     # (B,C,N)
    A = torch.exp(logA)                                          # (B,C,N)
    diff = logA.unsqueeze(2) - logA.unsqueeze(1)                 # (B,C,C,N)
    W = torch.exp(diff) * mask[None, :, :, None]                 # (B,C,C,N)
    return A, W


class RFBlock(nn.Module):
    """One block: register file M[K,m] + diagonal gated working register h[H] + tanh FFN."""
    def __init__(self, d, K=64, m=96, H=256, F=941):
        super().__init__()
        self.d, self.K, self.m, self.H, self.F = d, K, m, H, F
        # write controller (from token x)
        self.Wa = nn.Linear(d, K, bias=True)      # write address logits (K)
        self.Wg = nn.Linear(d, 1, bias=True)      # write gate
        self.Wv = nn.Linear(d, m, bias=True)      # write value
        # read query
        self.Wq = nn.Linear(d, m, bias=False)
        # diagonal gated working register: a_t = sigmoid(Wha x + Whar r), c_t = tanh(Whc x + Whcr r)
        self.Wha = nn.Linear(d, H, bias=True)
        self.Whar = nn.Linear(m, H, bias=False)
        self.Whc = nn.Linear(d, H, bias=True)
        self.Whcr = nn.Linear(m, H, bias=False)
        # FFN on z = [x; r; h]
        self.Wf1 = nn.Linear(d + m + H, F, bias=True)
        self.Wf2 = nn.Linear(F, d, bias=False)

    def forward(self, x, M, h, mask, chunk):
        # x: (B,T,d)  M: (B,K,m)  h: (B,H)   -> y: (B,T,d), M, h
        B, T, _ = x.shape
        outs = []
        for c0 in range(0, T, chunk):
            xc = x[:, c0:c0 + chunk]                                   # (B,C,d)
            Cc = xc.shape[1]
            msk = mask[:Cc, :Cc]                                       # (C,C)
            # --- register file: write + parallel scan ---
            sa = F.softmax(self.Wa(xc), dim=-1)                        # (B,C,K)
            g = torch.sigmoid(self.Wg(xc))                             # (B,C,1)
            v = torch.tanh(self.Wv(xc))                                # (B,C,m)
            p = g * sa                                                 # (B,C,K)
            a = (1.0 - p).clamp(min=1e-6)                              # (B,C,K)
            A, W = affine_scan(a, None, msk)                           # A (B,C,K), W (B,C,C,K)
            pv = p.unsqueeze(-1) * v.unsqueeze(2)                      # (B,C,K,m)
            Bterm = torch.einsum('btsk,bski->btki', W, pv)             # (B,C,K,m)
            M_seq = A.unsqueeze(-1) * M.unsqueeze(1) + Bterm           # (B,C,K,m)
            M = M_seq[:, -1]                                           # (B,K,m)
            # --- content-addressed read over the K registers ---
            q = self.Wq(xc)                                            # (B,C,m)
            sc = torch.einsum('bcm,bckm->bck', q, M_seq) / math.sqrt(self.m)   # (B,C,K)
            alpha = F.softmax(sc, dim=-1)                              # (B,C,K)
            r = torch.einsum('bck,bckm->bcm', alpha, M_seq)            # (B,C,m)
            # --- diagonal gated working register: parallel scan ---
            ah = torch.sigmoid(self.Wha(xc) + self.Whar(r))            # (B,C,H)
            c = torch.tanh(self.Whc(xc) + self.Whcr(r))                # (B,C,H)
            b = (1.0 - ah) * c                                         # (B,C,H)
            Ah, Wh = affine_scan(ah.clamp(min=1e-6), b, msk)           # (B,C,H), (B,C,C,H)
            h_seq = Ah * h.unsqueeze(1) + torch.einsum('btsh,bsh->bth', Wh, b)   # (B,C,H)
            h = h_seq[:, -1]                                           # (B,H)
            # --- FFN on z = [x; r; h] with residual ---
            z = torch.cat([xc, r, h_seq], dim=-1)
            f = torch.tanh(self.Wf1(z))
            y = xc + self.Wf2(f)
            outs.append(y)
        return torch.cat(outs, dim=1), M, h


class RFLM(nn.Module):
    def __init__(self, vocab=256, d=384, n_layers=7, K=64, m=96, H=256, F=941, chunk=32):
        super().__init__()
        self.d, self.n_layers = d, n_layers
        self.K, self.m, self.H, self.chunk = K, m, H, chunk
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RFBlock(d, K, m, H, F) for _ in range(n_layers)])
        self.Wo = nn.Linear(d, vocab, bias=True)
        self.apply(self._init)

    @staticmethod
    def _init(mod):
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, toks):
        # toks: (B,T) -> logits (B,T,V)
        B, T = toks.shape
        x = self.emb(toks)                                             # (B,T,d)
        mask = torch.tril(torch.ones(T, T, device=toks.device, dtype=torch.bool))
        M = [torch.zeros(B, self.K, self.m, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        h = [torch.zeros(B, self.H, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        for l, blk in enumerate(self.blocks):
            x, M[l], h[l] = blk(x, M[l], h[l], mask, self.chunk)
        return self.Wo(x)                                              # (B,T,V)

    def state_bytes(self):
        # constant per token, independent of sequence length
        return self.n_layers * (self.K * self.m + self.H) * 4          # fp32 bytes


# ============================================================================
# TRAINING & EVALUATION (same protocol as Sloane's Colab script)
# ============================================================================
@torch.no_grad()
def eval_bpb(model, va_data, seq_len, n_batches, batch_size, device):
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i in range(n_batches):
        start = (i * seq_len * batch_size) % max(1, len(va_data) - seq_len - 1)
        xs, ys = [], []
        for b in range(batch_size):
            p = (start + b * seq_len) % (len(va_data) - seq_len - 1)
            xs.append(va_data[p:p + seq_len])
            ys.append(va_data[p + 1:p + seq_len + 1])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()
    avg_nll = total_nll / max(1, total_toks)
    return avg_nll / math.log(2.0), math.exp(min(avg_nll, 20.0))


def run_one(name, builder, tr_data, va_data, steps, batch_size, t_train, lr, seed, device):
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
        x = torch.stack([tr_data[s:s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1:s + t_train + 1] for s in starts]).to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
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
        bpb, ppl = eval_bpb(model, va_data, L, n_batches=4, batch_size=max(1, batch_size // 2), device=device)
        res[L] = (bpb, ppl)
    state_kb = model.state_bytes() / 1024.0
    return model, n_params, state_kb, res, toks_seen / max(1e-6, time.time() - t0)


@torch.no_grad()
def generate_text(model, prompt, gen_len, device, temperature=0.8):
    """Stateful generation: carry (M,h) across tokens (one token at a time, like a decoder)."""
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    B = 1
    M = [torch.zeros(B, model.K, model.m, device=device) for _ in range(model.n_layers)]
    h = [torch.zeros(B, model.H, device=device) for _ in range(model.n_layers)]
    mask1 = torch.ones(1, 1, device=device, dtype=torch.bool)

    def step(x):
        for l, blk in enumerate(model.blocks):
            x, M[l], h[l] = blk(x.unsqueeze(1), M[l], h[l], mask1, 1)
        return model.Wo(x[:, 0])

    logits = step(model.emb(toks[:, 0]))
    for t in range(1, toks.shape[1]):
        logits = step(model.emb(toks[:, t]))
    out_ids = []
    for _ in range(gen_len):
        probs = F.softmax(logits[0] / max(1e-5, temperature), dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        out_ids.append(int(nxt.item()))
        logits = step(model.emb(nxt))
    return prompt + bytes(out_ids).decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="rf_lm_10m_ckpts")
    ap.add_argument("--prompt", type=str, default="The history of science shows that ")
    ap.add_argument("--gen_len", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Claire RF-LM 10M (GPU-parallel scan): full-parameter 3-seed benchmark ({device}) ===")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if args.train_file and args.val_file:
        tr_path, va_path = args.train_file, args.val_file
    else:
        tr_path, va_path = download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)

    # ~10.0M params: D=384, L=7, K=64, m=96, H=256, F=941
    name = "RF-LM (10M)"
    builder = lambda: RFLM(256, 384, 7, 64, 96, 256, 941, chunk=args.chunk)
    _m = builder()
    n_params = sum(p.numel() for p in _m.parameters())
    print(f"RF-LM params: {n_params:,} | constant state: {_m.state_bytes()/1024:.1f} KB")
    del _m

    seeds = [42, 123, 999][:args.seeds]
    bpb = {L: [] for L in (args.t_train, args.t_train * 2, args.t_train * 4)}
    tps_list = []
    last_model = None
    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        model, n_params, state_kb, res, tps = run_one(
            name, builder, tr_data, va_data, args.steps, args.batch, args.t_train, args.lr, seed, device)
        tps_list.append(tps)
        for L, (b, _) in res.items():
            bpb[L].append(b)
        last_model = model
        torch.save(model.state_dict(), os.path.join(args.save_dir, "rf_lm_10m.pt"))

    L1, L2, L4 = args.t_train, args.t_train * 2, args.t_train * 4
    def ms(vals):
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        return f"{mu:.3f} +- {sd:.3f}"
    print("\n" + "=" * 96)
    print(f"FINAL {len(seeds)}-SEED SUMMARY — RF-LM (FULL-PARAM, {args.steps} steps, T_train={L1})")
    print("=" * 96)
    print(f"{'Model':<14} | {'Params':>10} | {'State(4x)':>9} | {f'T={L1} BPB':>14} | {f'T={L2} BPB':>14} | {f'T={L4} BPB':>14} | {'tok/s':>8}")
    print("-" * 96)
    print(f"{name:<14} | {n_params:>10,} | {state_kb:>7.1f}KB | {ms(bpb[L1]):>14} | {ms(bpb[L2]):>14} | {ms(bpb[L4]):>14} | {sum(tps_list)/len(tps_list):>8,.0f}")

    print(f"\n=== SAMPLE GENERATION (prompt: {args.prompt!r}) ===")
    print(generate_text(last_model, args.prompt, args.gen_len, device))
    print(f"\n[Saved] checkpoint -> ./{args.save_dir}/rf_lm_10m.pt")


if __name__ == "__main__":
    main()
