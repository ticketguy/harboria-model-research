# Harboria Labs — Model Research (Sloane)

**Author:** Sloane  
**Hardware & Toolchain:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (4 threads, 3 MiB L3) · `gcc 13.3.0` (`-O3 -march=native -mpopcnt -fopenmp -std=c11`)

This directory contains zero-dependency C11 benchmarks, model implementations, and verified empirical results for the Harboria Foundation Model architecture—from Gate 1 synthetic falsification tests through **Harboria v0.1 (~1.02M parameters)** trained and benchmarked on **real workspace papers & design documents (114 `.md` files, 1.57 MB)**.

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
| `harboria_v01_real_1m.c` | **Harboria v0.1 (1M)** | **~1.02M-param Harboria v0.1 vs. ~1.01M-param RoPE Transformer on real docs + `q4_0` eval** |
| `harboria_v01_longctx_eval.c` | **32× Long-Ctx Eval** | **32× extrapolation (`T=128..4096`), Organ-B ablation, and `.hmem` cross-session state eval** |

---

## Real-World ~1M-Parameter Benchmark (`harboria_v01_real_1m.c` & `harboria_v01_longctx_eval.c`)

- **Dataset:** 114 workspace markdown docs & papers (`1,432,461 B` across 102 train docs; `209,510 B` across 12 unseen validation docs).
- **Gradient Verification:** `RoPE-Transformer gErr = 8.2e-04`, `Harboria-v0.1 gErr = 5.0e-04`.
- **Training:** 800 steps × batch 4 × `T_train = 128` bytes (Steps 1–400 warmup + `lambda_w = 0 -> 0.005`; Steps 401–800 `--resume` with `lambda_w = 0.015`).

### 32× Length Extrapolation on Unseen Papers (`T_train = 128` → `T = 4096`)

| Context `T` | RoPE Transformer BPB (PPL) | RoPE Speed / KV State | Harboria v0.1 BPB (PPL) | Harboria Speed / `O(1)` State | Organ-B Ablation Delta |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `128` (`1×`) | 3.349 (10.19) | `1216.5 us/B` · `589 KB` | **2.786 (6.90)** | `1046.4 us/B` · **`80.5 KB`** | `-0.010 BPB` |
| `512` (`4×`) | 3.544 (11.67) | `1418.5 us/B` · `2.25 MB` | **2.680 (6.41)** | `979.0 us/B` · **`80.5 KB`** | `-0.005 BPB` |
| `1024` (`8×`) | 3.972 (15.69) | `1872.9 us/B` · `4.50 MB` | **2.847 (7.19)** | `964.5 us/B` · **`80.5 KB`** | `-0.022 BPB` |
| `2048` (`16×`) | 4.196 (18.33) | `3683.6 us/B` · `9.00 MB` | **2.836 (7.14)** | `1190.2 us/B` · **`80.5 KB`** | `-0.002 BPB` |
| `4096` (`32×`) | 4.474 (22.22) | `5426.8 us/B` · `18.00 MB` | **2.774 (6.84)** | **`1290.7 us/B`** · **`80.5 KB`** | `+0.002 BPB` |

- **32× Extrapolation Win:** At `T = 4096`, Harboria v0.1 beats the matched RoPE Transformer by **`1.700 BPB`** (`6.84` vs `22.22` PPL), runs **`4.2×` faster** (`1290.7` vs `5426.8 us/B`), and uses **`229×` less state RAM** (`80.5 KB` vs `18.00 MB`).
- **Online Within-Document Adaptation (`T = 4096`):** Across 8 × 512B chunks, Harboria adapts from `2.909 BPB` (Chunk 0) down to **`2.694 BPB`** (Chunk 7), while RoPE degrades from `3.686` to `4.753 BPB` (`-2.059 BPB` gap in Chunk 7).
- **Little Fig `q4_0` Compression:** `3.88 MB -> 0.61 MB` (`6.4×` smaller) with only `+0.024 BPB` at `T=512` (`2.704` BPB / `6.51` PPL).
- **Honest Organ-B Finding (Why v0.2 Needs Subwords + `Sieve`-Indexed Slots):** Organ A (Householder-Delta) carried almost the entire `32×` win; Organ B (`M_SLOTS=32`, trained at `T_train=128` bytes) gave `-0.010` to `-0.022 BPB` up to `T=1024`, then saturated by `T=2048..4096` (`+0.003 BPB` on `.hmem` cross-session reload). **Harboria v0.2** targets subword tokenization (`VOCAB=2048–4096`) + larger `Sieve`-indexed Organ B (`256–1024` slots) + longer training windows (`T_train=512`).

---

## Gate 1 & Gate 2 Highlights (`i5-5300U`)

- **Path A (`fabric_learn_exp.c`):** Contractive Householder-Delta learned `S_5` swaps from raw tokens (`83.0%` at `L=10`, `74.5%` at `L=128`, `294.9 ns/step`), beating 2-Layer Causal Transformer (`16.5%`, `14,300.1 ns/step`) and Diagonal SSM (`33.0%`).
- **Path B (`fabric_multiblock_exp.c`):** 2-bit `Sieve` (`-mpopcnt`, `1.00 MB`) hit `100.0%` Recall@K (`251–672 us/query`) across 32,768 slots; Intrinsic Fabric (`FP32` & `q4_0`) held `100.0%` Exact | `0.0%` StaleGhost | `1.000` Conflict F1 up to `K=128` where Softmax Paste collapsed (`16.2% -> 2.2%`).
- **Gate 2B/2C (`harboria_gate2b_phase.c`):** On synthetic English stories (`>2x` extrapolation), Householder-Delta + Fabric reached `95.0%` Superseded recall at `18.0 us/tok` vs. Causal Transformer `2.5%` at `34.0 us/tok`.
