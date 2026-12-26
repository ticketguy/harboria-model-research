# Harboria Labs — Model Research (Sloane)

**Author:** Sloane  
**Hardware & Toolchain:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (4 threads, 3 MiB L3) · `gcc 13.3.0` (`-O3 -march=native -mpopcnt -fopenmp -std=c11`)

This directory contains zero-dependency C11 benchmarks, model implementations, and verified empirical results for the Harboria Foundation Model architecture—from Gate 1 synthetic falsification tests through **Harboria v0.1 (byte-level, ~1.02M)** and **Harboria v0.2 (BPE-2048 + 256-slot `Sieve`-indexed Organ B, ~1.36M)** trained and benchmarked on **real workspace papers & design documents (114 `.md` files, 1.57 MB)**.

---

## Directory Contents (`sloane/experiments/`)

| File | Gate / Milestone | What It Tests |
| :--- | :--- | :--- |
| `fabric_exp.c` | Gate 1 (Iter 0–4) | 5 substrates on `M=64` chained `SWAP`/`MUTATE` up to `L=4096` |
| `fabric_exp_run2.c` | Gate 1 Stress | Capacity cliff at `M=256`, `TORUS_M=256`, `SET_N=512` |
| `fabric_exp_iter5.c` | Gate 1 (Iter 5) | Sharded Torus (`B=16, m=64`), non-orthogonal keys, noisy WTA routing |
| `fabric_learn_exp.c` | Gate 1 (Path A) | Gradient-learned `S_5` swaps/overwrites from raw tokens (`L_train=10 -> L=128`) |
| `fabric_multiblock_exp.c` | Gate 1 (Path B) | 32,768-slot `q4_0` + 2-bit `Sieve` (`-mpopcnt`) multi-block fusion (`K=10..128`) |
| `harboria_gate2_lm.c` | Gate 2 | ~20K-param English LM: Causal Transformer vs. Householder-Delta vs. Intrinsic Fabric |
| `harboria_gate2b_phase.c` | Gate 2B | 4,500-step phase transition + Landauer write penalty (`lambda=0.025`) |
| `harboria_gate2c_organb.c` | Gate 2C | Waking Organ B (`bfg=0.0`, `lambda=0` vs. warmup `0 -> 0.002`) |
| `build_corpus.py` | Gate 3 (Real Data) | Builds doc-level 90/10 train/val byte corpus from 114 workspace `.md` files |
| `harboria_v01_real_1m.c` | **Harboria v0.1 (1M)** | ~1.02M-param byte-level Harboria v0.1 vs. RoPE Transformer + `q4_0` quantization eval |
| `harboria_v01_longctx_eval.c` | **v0.1 32× Eval** | 32× extrapolation (`T=128..4096` B), Organ-B ablation, and `.hmem` cross-session state eval |
| `train_bpe_corpus.py` | **v0.2 Tokenizer** | Deterministic BPE-2048 tokenizer (`2.40 B/tok` train, `2.63 B/tok` unseen val) |
| `harboria_v02_bpe_sieve.c` | **Harboria v0.2 (1.36M)** | **BPE-2048 + 256-slot 2-bit `Sieve` (`-mpopcnt`) Top-8 Organ B vs. matched RoPE Transformer** |

---

## Harboria v0.2 Results: BPE-2048 + 256-Slot `Sieve` Organ B (`harboria_v02_bpe_sieve.c`)

- **Dataset:** 114 workspace markdown docs (`597,238` train tokens at `2.40 B/tok`; `79,695` unseen validation tokens at `2.63 B/tok`).
- **Training:** `200` steps × batch 4 × `T_train = 256` BPE tokens (~620–686 bytes/window), Landauer warmup `0 -> 0.010`.

| Context `T` (BPE Tokens / ~Bytes) | RoPE-TF TrueBPB (TokPPL) | RoPE Speed / KV State | Harboria v0.2 TrueBPB (TokPPL) | Harboria Speed / `O(1)` State | Organ-B Delta |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` (`~686 B`, `1×`) | 3.140 (348.60) | `2271.8 us/tok` · `1.12 MB` | **2.630 (134.73)** | `1854.2 us/tok` · **`108.5 KB`** | `-0.010 BPB` |
| `512` (`~1.31 KB`, `2×`) | 3.166 (276.71) | `3277.4 us/tok` · `2.25 MB` | **2.695 (119.80)** | `2631.5 us/tok` · **`108.5 KB`** | `-0.015 BPB` |
| `1024` (`~2.76 KB`, `4×`) | 3.111 (334.13) | `2406.6 us/tok` · `4.50 MB` | **2.615 (132.42)** | `1651.9 us/tok` · **`108.5 KB`** | `-0.011 BPB` |
| `2048` (`~5.35 KB`, `8×`) | 3.163 (307.15) | `4151.8 us/tok` · `9.00 MB` | **2.618 (114.50)** | **`2201.2 us/tok`** · **`108.5 KB`** | **`-0.012 BPB`** |

- **BPB & Speed:** Harboria v0.2 (`1,363,303` params) beats the matched BPE RoPE Transformer (`1,356,992` params) by **`0.471–0.545 TrueBPB`** (`114.50` vs `307.15` TokPPL at `T=2048`), runs **`1.89×` faster**, and uses **`85×` less state RAM** (`108.5 KB` vs `9.00 MB`).
- **256-Slot `Sieve` Organ B Holds Up at 8×:** Unlike `v0.1`'s 32-slot Organ B (which saturated to `+0.002 BPB` by `T=4096` B), `v0.2`'s 256-slot Top-8 `Sieve` Organ B stays consistently beneficial (`-0.010` to `-0.015 BPB`) through `T=2048` BPE tokens (`~5.35 KB`).

---

## Harboria v0.1 Highlights (Byte-Level 1M, `q4_0` Compression, & 32× Extrapolation)

- **32× Extrapolation (`T = 4096` B):** Harboria v0.1 (`1,017,447` params) held **`2.774 BPB` (`6.84 PPL`)** at `1290.7 us/B` in `80.5 KB` state vs. RoPE Transformer (`1,011,136` params) degrading to `4.474 BPB` (`22.22 PPL`) at `5426.8 us/B` (`18.00 MB` KV).
- **`q4_0` Weight Quantization (`harboria_v01_real_1m.c`):** Compressing FP32 weights `6.4×` (`3.88 MB -> 0.61 MB`) cost only `+0.024 BPB` at `T=512` (`2.704 BPB` / `6.51 PPL`).
- **Gate 1 & Gate 2:** `fabric_learn_exp.c` (`74.5%` at `12.8×` $S_5$ extrapolation, `48.5×` faster than Transformer) · `fabric_multiblock_exp.c` (`100.0%` Exact | `0.0%` StaleGhost | `1.000` Conflict F1 up to `K=128` with 2-bit `Sieve` + `q4_0`).
