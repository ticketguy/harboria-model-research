"""
Harboria Labs — Google Colab 10M Fair Follow-Up Test (PyTorch / GPU)
Directly addresses every review point from the first 10M T4 run:
  1. Same-Time Wall-Clock Budget (--budget_sec 180): every model trains for the
     EXACT same GPU seconds (so faster RoPE-TF gets ~2.5-3x more steps!).
  2. Tests v0.4b WITH and WITHOUT Organ B (isolates whether Sieve memory helps v0.4b).
  3. Exact Same Target Bytes across T=256 / 512 / 1024 (scores the exact same
     final 256 target bytes on identical validation windows with 0/256/768 prefix).
  4. Separate --rope_lr (default 2e-3) so RoPE-TF gets a fair LR tune.
  5. Fixed std=0.02 init (all models start cleanly near ln(256) = 5.545).

Models:
  1. RoPE-TF (10M)          : Standard Causal Transformer (LR=rope_lr)
  2. Harboria v0.4b (No B)  : OA-2 (Wave-KQ + 16x16) + Givens-CRF FFN (NO Organ B)
  3. Harboria v0.4b (With B): OA-2 + 256-slot Organ B + Givens-CRF FFN

Usage:
  !python3 colab_harboria_v04_fair_10m.py --budget_sec 180 --seeds 3 --rope_lr 2e-3 --hb_lr 1e-3
"""

import argparse
import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from colab_harboria_v04_10m import UnifiedLM, download_wikitext2, load_byte_corpus, generate_text


@torch.no_grad()
def eval_same_targets_bpb(model, va_data: torch.Tensor, ctx_len: int, score_len: int,
                          n_windows: int, batch_size: int, device) -> float:
    """
    Scores the EXACT SAME final `score_len` target bytes regardless of `ctx_len`!
    Target windows start at fixed positions `anchor = 1024 + w * score_len`.
    Input feeds `va_data[anchor - ctx_len : anchor + score_len]` and only the
    last `score_len` predictions (`[anchor .. anchor + score_len - 1]`) are scored.
    """
    model.eval()
    total_nll, total_toks = 0.0, 0
    max_prefix = 1024
    anchors = [max_prefix + w * score_len for w in range(n_windows)]
    anchors = [a for a in anchors if a + score_len < len(va_data)]

    for i in range(0, len(anchors), batch_size):
        batch_a = anchors[i : i + batch_size]
        ys = [va_data[a : a + score_len] for a in batch_a]
        # Input index `t` predicts `t+1`, so target `va_data[a]` is predicted at `t = ctx_len - 1`.
        xs_s = [va_data[a - ctx_len - 1 : a + score_len - 1] for a in batch_a]
        x_s = torch.stack(xs_s).to(device)
        y = torch.stack(ys).to(device)
        logits_s, _ = model(x_s)
        pred = logits_s[:, -score_len:, :]
        loss = F.cross_entropy(pred.reshape(-1, pred.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += y.numel()
    return (total_nll / max(1, total_toks)) / math.log(2.0)


def run_timed(name: str, builder, tr_data, va_data, budget_sec: float, batch_size: int,
              t_train: int, lr: float, seed: int, device, n_val_win: int = 16):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = builder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    # First step outside timer? No, include steady-state after 1 warmup step for fair GPU timing
    t_start = time.time()
    next_log = t_start + max(15.0, budget_sec / 4.0)
    step = 0
    toks_seen = 0
    step1_ce = 0.0

    while True:
        step += 1
        model.train()
        starts = torch.randint(0, len(tr_data) - t_train - 1, (batch_size,))
        x = torch.stack([tr_data[s : s + t_train] for s in starts]).to(device)
        y = torch.stack([tr_data[s + 1 : s + t_train + 1] for s in starts]).to(device)

        opt.zero_grad(set_to_none=True)
        logits, g_mean = model(x)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        el = time.time() - t_start
        lam = (0.010 * min(1.0, el / max(1.0, budget_sec))) if model.use_organ_b else 0.0
        loss = ce + lam * g_mean
        if step == 1:
            step1_ce = ce.item()

        # Simple cosine LR schedule based on elapsed wall-clock time
        prog = min(1.0, el / max(1.0, budget_sec))
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        toks_seen += batch_size * t_train

        now = time.time()
        if step == 1 or now >= next_log or (now - t_start) >= budget_sec:
            va_bpb = eval_same_targets_bpb(model, va_data, 0, t_train, n_val_win, max(1, batch_size // 2), device)
            print(f"  [{name:<22} s={seed}] t={now-t_start:5.1f}s | step={step:4d} | ce={ce.item():.3f} | vBPB={va_bpb:.3f} | {toks_seen/max(1e-6,now-t_start):,.0f} tok/s")
            next_log = now + max(15.0, budget_sec / 4.0)
        if (now - t_start) >= budget_sec:
            break

    # Final exact same-target-byte evaluation across context lengths 256, 512, 1024
    res = {}
    for L in (256, 512, 1024):
        prefix = L - t_train
        res[L] = eval_same_targets_bpb(model, va_data, prefix, t_train, n_val_win, max(1, batch_size // 2), device)
    state_kb = model.state_bytes(1024) / 1024.0
    return model, n_params, state_kb, step1_ce, step, res, toks_seen / max(1e-6, time.time() - t_start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_sec", type=float, default=180.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t_train", type=int, default=256)
    ap.add_argument("--rope_lr", type=float, default=2e-3)
    ap.add_argument("--hb_lr", type=float, default=1e-3)
    ap.add_argument("--save_dir", type=str, default="harboria_10m_fair_ckpts")
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Harboria Labs: SAME-TIME 10M Fair Follow-Up ({args.budget_sec:.0f}s/run, {device}) ===")
    tr_path, va_path = download_wikitext2()
    tr_data, va_data = load_byte_corpus(tr_path, va_path)

    configs = [
        ("RoPE-TF (10M)",        lambda: UnifiedLM(256, 384, 7, 8, 1024, "rope", False, "dense"),          args.rope_lr),
        ("v0.4b (No Organ B)",   lambda: UnifiedLM(256, 384, 7, 24, 1024, "oa2", False, "givens", k_res=64), args.hb_lr),
        ("v0.4b (With Organ B)", lambda: UnifiedLM(256, 384, 7, 24, 1024, "oa2", True,  "givens", k_res=64), args.hb_lr),
    ]
    seeds = [42, 123, 999][: args.seeds]
    summary = {n: {"params": 0, "state_kb": 0.0, "s1": [], "steps": [], "tps": [], "bpb": {256: [], 512: [], 1024: []}} for n, _, _ in configs}
    last_models = {}

    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        for name, builder, lr in configs:
            model, np_, skb, s1, stp, res, tps = run_timed(
                name, builder, tr_data, va_data, args.budget_sec, args.batch, args.t_train, lr, seed, device
            )
            summary[name]["params"] = np_
            summary[name]["state_kb"] = skb
            summary[name]["s1"].append(s1)
            summary[name]["steps"].append(stp)
            summary[name]["tps"].append(tps)
            for L in (256, 512, 1024):
                summary[name]["bpb"][L].append(res[L])
            if seed == seeds[-1]:
                last_models[name] = model
                slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "").replace("-", "_")
                torch.save(model.state_dict(), os.path.join(args.save_dir, f"{slug}.pt"))

    print("\n===============================================================================================================")
    print(f"FINAL {len(seeds)}-SEED SAME-TIME SUMMARY ({args.budget_sec:.0f}s/run, SAME TARGET BYTES AT T=256/512/1024)")
    print("===============================================================================================================")
    print(f"{'Model':<22} | {'Params':>9} | {'Steps':>5} | {'State(1024)':>11} | {'T=256 vBPB':>14} | {'T=512 vBPB':>14} | {'T=1024 vBPB':>14} | {'tok/s':>7}")
    print("-" * 116)
    for name, _, _ in configs:
        s = summary[name]
        def ms(vals):
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            return f"{mu:.3f} +- {sd:.3f}"
        stp_mu = int(sum(s["steps"]) / len(s["steps"]))
        tps_mu = sum(s["tps"]) / len(s["tps"])
        print(f"{name:<22} | {s['params']:>9,} | {stp_mu:>5d} | {s['state_kb']:>9.1f}KB | {ms(s['bpb'][256]):>14} | {ms(s['bpb'][512]):>14} | {ms(s['bpb'][1024]):>14} | {tps_mu:>7,.0f}")

    prompt = "The history of science shows that "
    print(f"\n=== SAMPLE GENERATION (prompt: {prompt!r}) ===")
    for name, model in last_models.items():
        print(f"\n--- {name} ---\n{generate_text(model, prompt, 200, device)}")


if __name__ == "__main__":
    main()
