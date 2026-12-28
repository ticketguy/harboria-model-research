"""
Harboria Labs — Claire's RF-LM 10M full-parameter 3-seed benchmark (Google Colab, GPU / PyTorch).

Same protocol as Sloane's colab_harboria_v04_10m.py so the numbers are comparable:
  - data: WikiText-2 raw bytes (auto-downloaded), vocab = 256
  - steps 1200, batch 16, T_train 256, AdamW lr 1.5e-3, cosine to 0.1x, clip 1.0
  - 3 seeds (42, 123, 999)
  - validation Bits-Per-Byte (BPB) and PPL at 1x (256), 2x (512), 4x (1024)
  - working state RAM, training tok/s, sample generation

Model: RF-LM (Register-Fabric Language Model) — zero attention.
Each block has a register file M[K x m] (learned soft overwrite = supersession;
content-addressed read over K registers), a working register h[H], and a tanh FFN
with residual.  No token-to-token attention and no KV cache: state is constant.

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
# RF-LM: Register-Fabric Language Model
# ============================================================================
class RFBlock(nn.Module):
    """One block: register file M[K,m] + working register h[H] + tanh FFN."""
    def __init__(self, d, K=64, m=96, H=256, F=993):
        super().__init__()
        self.d, self.K, self.m, self.H, self.F = d, K, m, H, F
        # write controller
        self.Wa = nn.Linear(d, K, bias=True)        # write address logits
        self.Wg = nn.Linear(d, 1, bias=True)        # write gate
        self.Wv = nn.Linear(d, m, bias=True)        # write value
        # read query
        self.Wq = nn.Linear(d, m, bias=False)
        # working register
        self.Whx = nn.Linear(d, H, bias=False)
        self.Whr = nn.Linear(m, H, bias=False)
        self.Whh = nn.Linear(H, H, bias=True)
        # FFN on z = [x; r; h]
        self.Wf1 = nn.Linear(d + m + H, F, bias=True)
        self.Wf2 = nn.Linear(F, d, bias=False)

    def forward(self, x, M, h):
        # x: (B,d)  M: (B,K,m)  h: (B,H)
        sa = F.softmax(self.Wa(x), dim=-1)                 # (B,K)
        g = torch.sigmoid(self.Wg(x))                      # (B,1)
        v = torch.tanh(self.Wv(x))                         # (B,m)
        p = g * sa                                         # (B,K)
        M = (1.0 - p).unsqueeze(-1) * M + p.unsqueeze(-1) * v.unsqueeze(1)   # (B,K,m)
        q = self.Wq(x)                                     # (B,m)
        sc = torch.einsum('bm,bkm->bk', q, M) / math.sqrt(self.m)            # (B,K)
        alpha = F.softmax(sc, dim=-1)                      # (B,K)
        r = torch.einsum('bk,bkm->bm', alpha, M)           # (B,m)
        h = torch.tanh(self.Whx(x) + self.Whr(r) + self.Whh(h))              # (B,H)
        z = torch.cat([x, r, h], dim=-1)
        f = torch.tanh(self.Wf1(z))
        y = x + self.Wf2(f)
        return y, M, h


class RFLM(nn.Module):
    def __init__(self, vocab=256, d=384, n_layers=7, K=64, m=96, H=256, F=993):
        super().__init__()
        self.d, self.n_layers = d, n_layers
        self.K, self.m, self.H = K, m, H
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RFBlock(d, K, m, H, F) for _ in range(n_layers)])
        self.Wo = nn.Linear(d, vocab, bias=True)     # output head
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
        x = self.emb(toks[:, 0])                                       # (B,d)
        M = [torch.zeros(B, self.K, self.m, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        h = [torch.zeros(B, self.H, device=toks.device, dtype=x.dtype) for _ in range(self.n_layers)]
        outs = []
        for t in range(T):
            if t > 0:
                x = self.emb(toks[:, t])
            for l, blk in enumerate(self.blocks):
                x, M[l], h[l] = blk(x, M[l], h[l])
            outs.append(self.Wo(x))
        return torch.stack(outs, dim=1)                                # (B,T,V)

    def state_bytes(self):
        # constant per token, independent of sequence length
        return self.n_layers * (self.K * self.m + self.H) * 4         # fp32 bytes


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
    """Stateful generation: carry (M,h) across tokens so cost stays O(1) per token."""
    model.eval()
    raw = list(prompt.encode("utf-8", errors="ignore")) or [ord("T"), ord("h"), ord("e"), ord(" ")]
    toks = torch.tensor([raw], dtype=torch.long, device=device)
    B = 1
    x = model.emb(toks[:, 0])
    M = [torch.zeros(B, model.K, model.m, device=device) for _ in range(model.n_layers)]
    h = [torch.zeros(B, model.H, device=device) for _ in range(model.n_layers)]

    def step(x):
        for l, blk in enumerate(model.blocks):
            x, M[l], h[l] = blk(x, M[l], h[l])
        return model.Wo(x)

    logits = step(x)
    for t in range(1, toks.shape[1]):
        logits = step(model.emb(toks[:, t]))
    out_ids = []
    for _ in range(gen_len):
        probs = F.softmax(logits[0] / max(1e-5, temperature), dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        out_ids.append(int(nxt.item()))
        logits = step(model.emb(nxt))
    return (prompt + bytes(out_ids).decode("utf-8", errors="replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--train_file", type=str, default="")
    ap.add_argument("--val_file", type=str, default="")
    ap.add_argument("--save_dir", type=str, default="rf_lm_10m_ckpts")
    ap.add_argument("--prompt", type=str, default="The history of science shows that ")
    ap.add_argument("--gen_len", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Claire RF-LM 10M: full-parameter 3-seed benchmark ({device}) ===")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if args.train_file and args.val_file:
        tr_path, va_path = args.train_file, args.val_file
    else:
        tr_path, va_path = download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)

    # ~10.0M params: D=384, L=7, K=64, m=96, H=256, F=993
    name = "RF-LM (10M)"
    builder = lambda: RFLM(256, 384, 7, 64, 96, 256, 993)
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
