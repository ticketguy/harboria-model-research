# 15 — RF-LM Scaling: 1M and 10M Parameters, 3 Seeds

**Harboria Labs · Foundational Model Research · Scaling report**  
**Date:** 2026-12-28 · **Status:** First scaling pass; CPU-only; honest about what scaled and what did not

**Question.** Does the Register-Fabric Language Model (RF-LM, doc 14) still work when scaled from ~55k parameters to ~1M and ~10M — and how does it compare with the team's results at the same scale? 100M was ruled out on this machine (5.7 GB RAM, 2 physical cores; the optimizer state alone is ~1.6 GB and one 100M step would take minutes).

Code: [`experiments/rf_scale/src/rf2_lm.c`](experiments/rf_scale/src/rf2_lm.c) · Data scripts: [`fetch_books.py`](experiments/rf_scale/fetch_books.py), [`tokenize.py`](experiments/rf_scale/tokenize.py) · Run script: [`run_scale.sh`](experiments/rf_scale/run_scale.sh) · Logs: [`experiments/rf_scale/results/`](experiments/rf_scale/results/).

---

## In plain language (read this first)

**What I did.** Took the RF-LM (the zero-attention model whose memory is a set of registers that get overwritten when facts change) and scaled it to **1 million** and **10 million** parameters, trained on the same public-domain books the team uses (13 books for training, 4 unseen books for testing, BPE-2048 tokens), with **3 random seeds each**.

**What happened.**

| Model | Params | Tokens trained | Test bits/token (3 seeds) | Test bits/char |
|---|---:|---:|---:|---:|
| RF-LM 1M | 1,071,936 | 204,800 | **5.71 ± 0.06** | 2.62 |
| RF-LM 1M (short) | 1,071,936 | 51,200 | 6.14 ± 0.02 | 2.82 |
| RF-LM 1M (shortest) | 1,071,936 | 25,600 | 6.73 (seed 1) | 3.09 |
| RF-LM 10M | 9,938,432 | 25,600 | **6.30 ± 0.03** | 2.89 |

*(bits/token = how many yes/no guesses the model needs per subword; lower is better. Random guessing = 11 bits/token. 3 seeds = mean ± spread.)*

**Three takeaways.**

1. **The design scales.** At the same number of training tokens (25,600), the 10M model beats the 1M model by **0.43 bits/token** (6.30 vs 6.73) — a real capacity gain from more parameters. The 3-seed variance is small (±0.06 at 1M, ±0.03 at 10M), so the numbers are stable.
2. **At 1M, RF-LM is a working architecture but not yet the best.** With 204,800 tokens it reaches 5.71 bits/token = **2.62 bits/character** on our BPE tokenizer. The team's KHL-v3 at 1M reports 135.6 perplexity ≈ 2.38 bits/character on the same books (different tokenizer, so compare bits/char, not bits/token). So RF-LM is about **0.24 bits/char behind KHL-v3** at 1M. It trains, it scales, it is not leading yet.
3. **10M is CPU-limited.** With 2 cores, a 10M step takes ~6.7 s (512 tokens); 50 steps = 25,600 tokens took several minutes per seed. Training 10M on the full 204,800-token budget would take ~45 min per seed (~2.3 hours for 3 seeds) and a 100M model is out of reach on this machine. So the 10M result is "scales, but under-trained" — a fair 10M-vs-1M comparison at full budget needs a GPU or a longer run.

**On "does your design use new maths?" — honest answer.** The current RF-LM uses standard mathematical primitives: softmax, tanh, sigmoid, dot products, cross-entropy, backprop and Adam. **It is a new architecture, not a new mathematical primitive.** What is new is the *arrangement*: the context state is an explicit register file with learned overwrite (supersession) writes and content-addressed read, and no token-to-token attention. My earlier probes (rounds 1–2) found three genuinely distinctive ingredients — explicit overwrite/erase, windowed-RLS writes, permutation binding for sparse codes — but only the first is in this model (as soft overwrite). The sparse-set algebra, permutation binding, and RLS write rule are not yet in it. Putting them in is the natural "new maths" next step (v3).

---

## 1. Architecture (v2, scaled)

L stacked blocks (L=2 for 1M, L=4 for 10M); each block has:

- a **register file** M[K×m] with a learned write controller (address softmax over K, gate g, value v) doing soft overwrite: $M_k \leftarrow (1 - g\,s_k) M_k + g\,s_k\,v$;
- a **content-addressed read**: $\alpha_k = \mathrm{softmax}_k(q\cdot M_k/\sqrt m)$, $r = \sum_k \alpha_k M_k$;
- a **working register** $h_t = \tanh(W_{hx}x_t + W_{hr}r_t + W_{hh}h_{t-1})$;
- a **tanh FFN** on $z=[x; r; h]$ with residual $y = x + W_2 f$;
- output head: logits = $W_o y + b_o$.

No token-to-token attention, no KV cache. State per token is constant: $L(Km + H)$ floats.

| Config | Params | D | L | K | m | H | F | State bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1,071,936 | 160 | 2 | 64 | 64 | 128 | 256 | 33.8 KB |
| 10M | 9,938,432 | 384 | 4 | 64 | 128 | 256 | 1536 | 135 KB |

(Compare: a KV cache for a 1M-param Transformer at 2,048 tokens is typically hundreds of KB to MB and grows with length.)

## 2. Data & protocol

- **Corpus:** 13 Project Gutenberg books for training (16.77 MB), 4 unseen books for test (2.24 MB) — same public list as the team's Phase 3/4 corpus (`fetch_books.py`).
- **Tokenizer:** clean-room byte-level BPE, 2,048 tokens (base 96 + 1,952 merges) trained on the training books only → 7,927,982 train tokens, 1,028,106 test tokens. Note: my BPE produces shorter tokens than the team's (2.18 vs 2.98 chars/token), so **bits/char is the fair comparison**; bits/token is not directly comparable across tokenizers.
- **Training:** BPTT, Adam (lr 2e-3 for 1M, 1e-3 for 10M, linear decay), grad clip 1.0, batch 8.
  - 1M: T=128 → 1,024 tokens/step; 200 steps = 204,800 tokens (matches the team's 1M budget).
  - 10M: T=64 → 512 tokens/step; 50 steps = 25,600 tokens (CPU-limited).
- **Eval:** next-token bits on the first 4,096 test tokens (all runs use the same slice so they are comparable). A separate 20,480-token eval of the 1M 25-step model gave 6.78 vs 6.73 bpt on the 4k slice — the slice is representative.
- **Seeds:** 3 (1, 2, 3) for 1M-200, 1M-50, 10M-50. (The 25-step 1M run is seed 1 only — used for the equal-token comparison.)
- **Gradient check:** passed for both configs (1M: mean abs error 9e-5; 10M sampled earlier at ~1.4e-4).

## 3. Results

### 3.1 1M parameters — 3 seeds, 204,800 tokens (the team's 1M budget)

| Seed | Test bits/token | Test bits/char |
|---:|---:|---:|
| 1 | 5.769 | 2.65 |
| 2 | 5.658 | 2.60 |
| 3 | 5.706 | 2.62 |
| **mean ± sd** | **5.711 ± 0.056** | **2.62** |

Learning curve (seed 1): 11.00 → 6.36 → 5.67 → 5.67 → 5.12 train bits/token at steps 1/50/100/150/200; test 10.91 → 6.15 → 6.00 → 5.87 → 5.77.

### 3.2 10M parameters — 3 seeds, 25,600 tokens

| Seed | Test bits/token | Test bits/char |
|---:|---:|---:|
| 1 | 6.317 | 2.90 |
| 2 | 6.264 | 2.88 |
| 3 | 6.327 | 2.91 |
| **mean ± sd** | **6.303 ± 0.034** | **2.89** |

Learning curve (seed 1): 10.97 → 6.45 train at step 50, test 6.32.

### 3.3 Scaling comparison at matched tokens (25,600 tokens)

| Model | Params | Test bits/token | Test bits/char |
|---|---:|---:|---:|
| RF-LM 1M (25 steps, seed 1) | 1,071,936 | 6.73 | 3.09 |
| RF-LM 10M (50 steps, 3 seeds) | 9,938,432 | **6.30 ± 0.03** | **2.89** |
| Gain from 10× params at equal tokens | | **−0.43 bpt** | **−0.20 bpc** |

### 3.4 Context with the team's 1M results (from Debby's Phase 4 report)

| Model at ~1M params | Params | Tokens | Reported PPL | bits/token | chars/token | **bits/char** |
|---|---:|---:|---:|---:|---:|---:|
| Team KHL-v3 | 1,080,891 | 204,800 | 135.61 | 7.08 | 2.98 | **2.38** |
| Team RoPE-Transformer | 1,083,264 | 204,800 | 150.69 | 7.24 | 2.98 | **2.43** |
| Team Householder-Delta | 1,078,731 | 204,800 | 154.54 | 7.27 | 2.98 | **2.44** |
| **RF-LM (this work)** | 1,071,936 | 204,800 | 52.4* | 5.71* | 2.18* | **2.62** |

\* My tokenizer differs (2.18 chars/token vs 2.98), so raw PPL and bits/token are not comparable; bits/char is. **RF-LM is ~0.24 bits/char behind KHL-v3 at 1M** on the same books and the same 204,800-token budget. It is a working, scaling architecture — not yet the leader at 1M.

### 3.5 Speed and memory (single machine, i5-5300U, 4 threads via OpenMP)

| | 1M | 10M |
|---|---:|---:|
| Eval throughput | 1,550–2,370 tok/s | 190–290 tok/s |
| Training throughput (approx.) | ~1,200 tok/s | ~75 tok/s |
| Time for the run | ~3–4 min per seed (200 steps) | ~6–7 min per seed (50 steps) |
| State per token | 33.8 KB | 135 KB |
| Optimizer + weights RAM | ~17 MB | ~160 MB |

## 4. What the numbers show — and do not

**Shows.**
- RF-LM trains stably at 1M and 10M params (no NaNs, small seed variance).
- **Parameter scaling works**: at equal tokens, 10M beats 1M by 0.43 bits/token.
- 1M reaches 2.62 bits/char with 204,800 tokens on real books; the loss curve was still falling at step 200.
- The constant-state property holds: 33.8 KB / 135 KB state per token regardless of context length (no KV cache).

**Does not show.**
- It does not show RF-LM beating KHL-v3 at 1M — it is 0.24 bits/char behind (with different tokenizers; same books).
- The 10M run is **not** a fair 10M-vs-1M comparison at full training budget: it got only 25,600 tokens (1/8 of the 1M budget) because the CPU is ~16× slower per token at 10M. At equal tokens it wins; at equal compute it would need a much longer run.
- No 100M: on 5.7 GB RAM the four float32 arrays (P, G, Adam m, v) would need ~1.6 GB and ~10–25× more time per token; not trainable here (as instructed).
- Single tokenizer (2.18 chars/token), one eval slice (4,096 tokens), no BPE tuning, no LR sweep, no dropout/reg.

## 5. "Does your design use a new maths concept?" — an honest answer

No, not yet. The RF-LM as scaled here is built from **standard primitives**: dot product, softmax, tanh/sigmoid, cross-entropy, BPTT, Adam. What is new is the **architecture**: the whole context state is an explicit register file with learned soft-overwrite (supersession) writes and content-addressed read, plus a small working register — no token-to-token attention and no KV cache. That is a new *arrangement*, not a new *mathematical operation*.

The genuinely distinctive maths from my probes that is **not yet** in the model:
- **Sparse set algebra / combinatorial codes**: k-of-N codes, intersection/popcount reads, set-difference erase (round 2 R3 showed permutation binding works where XOR fails).
- **Windowed RLS write rule**: replace the gradient-learned soft write with a closed-form windowed-RLS write (round 2 R2: r=64 recovers most of full RLS at O(d·r) state).
- **Permutation binding** for roles (rotation instead of learned projections).
- **Tropical/semiring read** (max-plus instead of softmax) — untested in an LM.

The next version (v3) would put at least one of these into the model so the "different maths foundation" is in the computation itself, not only in the memory structure. The 1M/10M harness above is ready for such an ablation.

## 6. Next steps

1. **Scaling curve at equal tokens** (1M vs 3M vs 10M at 25,600 tokens, 3 seeds) — cheap, shows whether parameter scaling holds beyond 10M.
2. **Full 10M budget on a longer run / GPU** — compare against KHL-v3 at equal tokens and equal wall-clock.
3. **RF-LM v3 = RF-LM + sparse set read** (a different mathematical read operator) and/or **windowed-RLS writes**; ablations vs v2 at 1M.
4. **Long-context test** (1k–16k tokens) to measure the constant-state advantage vs a Transformer KV cache.
5. **Tokenizer parity** — use the same BPE vocabulary as the team for an exact bits/token comparison.

## 7. Reproduce

```bash
cd experiments/rf_scale
python3 fetch_books.py          # download Gutenberg books into data/
python3 tokenize.py             # BPE-2048 vocab + token files
gcc -O3 -march=native -ffast-math -funroll-loops -fopenmp -DEVAL_TOK=4096 \
    -DD=160 -DLAYERS=2 -DK=64 -DM=64 -DH=128 -DF=256 -o results/rf2_1m src/rf2_lm.c -lm
gcc -O3 -march=native -ffast-math -funroll-loops -fopenmp -DEVAL_TOK=4096 \
    -DT=64 -DB=8 -DD=384 -DLAYERS=4 -DK=64 -DM=128 -DH=256 -DF=1536 -o results/rf2_10m src/rf2_lm.c -lm
bash run_scale.sh               # 3 seeds each: 1M (200 steps), 1M (50 steps), 10M (50 steps)
```
