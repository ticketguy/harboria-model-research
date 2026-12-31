#!/usr/bin/env python3
"""
Ruby-Inception-300M — O(1) Constant-State Inference & Q2-Sieve v1 Fast Generator
Harboria Labs (Agent Debby)

Demonstrates Ruby-v1's two flagship inference superpowers out of the box:
  1. Exact O(1) Fixed Persistent State (6.19 MB forever at 300M — zero growing KV cache!)
  2. Q2-Sieve v1 (Zero-Retrain 2-Bit Coarse-to-Fine LM-Head Shortlist -> Top-256 Exact FP32 Rerank,
     cutting V=32,768 LM-Head bandwidth by -93.0%)
"""

import argparse
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

from config import RubyInceptionConfig
from model import Q2SieveHead, RubyInceptionLM
from train import RubyTokenizer


@torch.no_grad()
def generate_o1(
    model: RubyInceptionLM,
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    use_sieve: bool,
    sieve_top_k: int,
    device: torch.device,
) -> Tuple[List[int], float]:
    model.eval()
    sieve = Q2SieveHead(model.lm_head.weight, model.lm_head.bias) if use_sieve else None

    # 1. Prefill prompt one token at a time into O(1) state (no growing KV cache)
    states = None
    last_logits, last_idx = None, None
    for tid in prompt_ids:
        t_in = torch.tensor([tid], dtype=torch.long, device=device)
        last_logits, last_idx, states = model.step(t_in, states, sieve=sieve, top_k=sieve_top_k)

    # 2. Autoregressive O(1) decode
    gen_ids: List[int] = []
    t0 = time.time()
    for _ in range(max_new_tokens):
        logits = last_logits[0].float()
        if temperature <= 1e-4:
            local_choice = int(logits.argmax().item())
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = cdf - sorted_p > top_p
            sorted_p[mask] = 0.0
            sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-8)
            pick = int(torch.multinomial(sorted_p, 1).item())
            local_choice = int(sorted_i[pick].item())

        next_tok = int(last_idx[0, local_choice].item()) if last_idx is not None else local_choice
        gen_ids.append(next_tok)
        t_in = torch.tensor([next_tok], dtype=torch.long, device=device)
        last_logits, last_idx, states = model.step(t_in, states, sieve=sieve, top_k=sieve_top_k)

    dt = max(1e-6, time.time() - t0)
    return gen_ids, len(gen_ids) / dt


def main() -> None:
    ap = argparse.ArgumentParser(description="Ruby-Inception-300M O(1) Inference with Q2-Sieve v1")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to Ruby-Inception checkpoint (.pt)")
    ap.add_argument("--prompt", type=str, default="In the beginning, intelligence was")
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--no_sieve", action="store_true", help="Disable Q2-Sieve v1 and use full dense FP32 LM-Head")
    ap.add_argument("--sieve_top_k", type=int, default=0, help="Override config sieve_top_k if > 0")
    ap.add_argument("--no_tiktoken", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = RubyInceptionConfig.from_dict(ckpt["config"])
    model = RubyInceptionLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = RubyTokenizer(cfg.vocab_size, prefer_tiktoken=(not args.no_tiktoken))
    prompt_ids = tok.encode(args.prompt) or [0]
    top_k = args.sieve_top_k if args.sieve_top_k > 0 else cfg.sieve_top_k
    use_sieve = not args.no_sieve

    gen_ids, tok_s = generate_o1(
        model, prompt_ids, args.max_new_tokens, args.temperature, args.top_p, use_sieve, top_k, device
    )
    mode_lbl = f"Q2-Sieve v1 (Top-{top_k})" if use_sieve else "Full Exact FP32 LM-Head"
    st_mb = cfg.state_bytes_fp32() / (1024.0 * 1024.0)
    print(f"=== Ruby-Inception O(1) Generation [{cfg.name} | step={ckpt.get('step', '?')} | {mode_lbl}] ===")
    print(f"Fixed State: {st_mb:.2f} MB (constant O(1)) | Decode Speed: {tok_s:.1f} tok/s on {device}")
    print("--- PROMPT ---")
    print(args.prompt)
    print("--- COMPLETION ---")
    print(tok.decode(gen_ids))


if __name__ == "__main__":
    main()
