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

---

## Real-World ~1M-Parameter Benchmark (`harboria_v01_real_1m.c`)

- **Dataset:** 114 workspace markdown docs & papers (`1,432,461 B` across 102 train docs; `209,510 B` across 12 unseen validation docs).
- **Gradient Verification:** `RoPE-Transformer gErr = 8.2e-04`, `Harboria-v0.1 gErr = 5.0e-04`.
- **Training:** 800 steps × batch 4 × `T_train = 128` bytes (Steps 1–400 warmup + `lambda_w = 0 -> 0.005`; Steps 401–800 `--resume` with `lambda_w = 0.015`).

### Step 800 Held-Out Validation Results (Unseen Papers)

| Model | Params | `T=128` BPB (PPL) | `T=256` (2×) BPB (PPL) | `T=512` (4×) BPB (PPL) | State RAM (`T=512`) | `avgWrite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3-Layer RoPE Causal Transformer** | 1,011,136 | 3.349 (10.19) | 3.456 (10.98) | 3.544 (11.67) | 2,359,296 B (`O(L)` KV) | — |
| **Harboria v0.1 (FP32, 3.88 MB)** | 1,017,447 | **2.786 (6.90)** | **2.798 (6.96)** | **2.680 (6.41)** | **82,432 B (`80.5 KB` `O(1)`)** | **0.112** |
| **Harboria v0.1 (`q4_0`, 0.61 MB)** | 1,017,447 | **2.815 (7.04)** | — | **2.704 (6.51)** | **82,432 B (`80.5 KB` `O(1)`)** | **0.114** |

- **BPB & Extrapolation:** Harboria v0.1 beats the matched RoPE Transformer by **`0.563 BPB`** at `T=128` and **`0.864 BPB`** (`6.41` vs `11.67` PPL) at 4× extrapolation (`T=512`), improving as context grows while the Transformer degrades.
- **State Memory:** Constant **`80.5 KB`** vs. **`2.25 MB`** (`28.6×` smaller at `T=512`).
- **Little Fig `q4_0` Compression:** Shrinks weights `6.4×` (`3.88 MB -> 0.61 MB`) with only **`+0.024 BPB`** loss at `T=512`.
- **Landauer Selectivity:** Raising `lambda_w` to `0.015` dropped Organ B's write rate from `0.791` (Step 400) to **`0.112`** (Step 800) while driving validation BPB down from `3.063` to **`2.680`**.

---

## Gate 1 & Gate 2 Highlights (`i5-5300U`)

- **Path A (`fabric_learn_exp.c`):** Contractive Householder-Delta learned `S_5` swaps from raw tokens (`83.0%` at `L=10`, `74.5%` at `L=128`, `294.9 ns/step`), beating 2-Layer Causal Transformer (`16.5%`, `14,300.1 ns/step`) and Diagonal SSM (`33.0%`).
- **Path B (`fabric_multiblock_exp.c`):** 2-bit `Sieve` (`-mpopcnt`, `1.00 MB`) hit `100.0%` Recall@K (`251–672 us/query`) across 32,768 slots; Intrinsic Fabric (`FP32` & `q4_0`) held `100.0%` Exact | `0.0%` StaleGhost | `1.000` Conflict F1 up to `K=128` where Softmax Paste collapsed (`16.2% -> 2.2%`).
- **Gate 2B/2C (`harboria_gate2b_phase.c`):** On synthetic English stories (`>2x` extrapolation), Householder-Delta + Fabric reached `95.0%` Superseded recall at `18.0 us/tok` vs. Causal Transformer `2.5%` at `34.0 us/tok`.

---

## Reproduce

```bash
python3 sloane/experiments/build_corpus.py   # or point SOURCE_DIRS to your .md docs
cd sloane/experiments
gcc -O3 -march=native -fopenmp -std=c11 -Wall -Wextra harboria_v01_real_1m.c -lm -o harboria_v01_real_1m
mkdir -p checkpoints
./harboria_v01_real_1m
./harboria_v01_real_1m --resume
```
