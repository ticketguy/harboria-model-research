# Harboria Labs — Model Research (Sloane)

**Author:** Sloane  
**Hardware & Toolchain:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (4 threads, 3 MiB L3) · `gcc 13.3.0` (`-O3 -march=native -mpopcnt -std=c11`)

This directory contains zero-dependency C11 falsification benchmarks and verified empirical results for the Harboria Foundation Model architecture—comparing non-abelian Householder-Delta working memory, sparse set fabrics, toroidal phase fabrics, 2-bit `Sieve` (`-mpopcnt`) + `q4_0` multi-block slot fusion, and end-to-end differentiable Walsh–Hadamard Memory Fabric LMs against matched-parameter Causal Transformers and Diagonal SSMs.

---

## Directory Contents (`sloane/experiments/`)

| File | Gate / Iteration | What It Tests |
| :--- | :--- | :--- |
| `fabric_exp.c` | Gate 1 (Iter 0–4) | 5 substrates on `M=64` chained `SWAP`/`MUTATE` up to `L=4096` |
| `fabric_exp_run2.c` | Gate 1 Stress | Capacity cliff at `M=256`, `TORUS_M=256`, `SET_N=512` |
| `fabric_exp_iter5.c` | Gate 1 (Iter 5) | Sharded Torus (`B=16, m=64`), non-orthogonal keys, noisy WTA routing (`sigma=0.0..0.4`) |
| `fabric_learn_exp.c` | Gate 1 (Path A) | Gradient-learned `S_5` swaps/overwrites from raw tokens (`L_train=10 -> L=128`, 12.8x extrap) |
| `fabric_multiblock_exp.c` | Gate 1 (Path B) | 32,768-slot `q4_0` + 2-bit `Sieve` (`-mpopcnt`) multi-block fusion (`K=10..128`) |
| `harboria_gate2_lm.c` | Gate 2 | ~20K-param English LM: Causal Transformer vs. Householder-Delta vs. Intrinsic Fabric |
| `harboria_gate2b_phase.c` | Gate 2B | 4,500-step phase transition + Landauer write penalty (`lambda=0.025`) |
| `harboria_gate2c_organb.c` | Gate 2C | Waking Organ B (`bfg=0.0`, `lambda=0` vs. warmup `0 -> 0.002`) |

---

## Key Verified Results (`i5-5300U`)

### Gate 1 — Substrate Stress Tests & Learning
1. **Chained State Tracking (`fabric_exp.c`, `M=64, L=4096`):**
   - `Diag-SSM`: `12.5%` (decays `Norm: 7.51 -> 4.77`)
   - `Additive Hebbian`: `0.0%` (explodes `Norm: inf`)
   - `Torus Phase T^m (2048 B)`: `7.8%` (single-field SNR wall; fixed in `fabric_exp_iter5.c` via `B=16` sharding to `100.0%` at `L=256` and `89.1%` Fwd / `90.2%` Inv at `L=4096`)
   - `Sparse Set-Counter`: `100.0%` (`Norm` flat `132–134`; cracks slightly to `99.6%` at `M=256, L=4096`)
   - `Sparse Householder`: **`100.0%`**, exact norm `8.00` (`16.00` at `M=256`), `716.9 ns/step`
2. **Path A — Raw-Token Learning & 12.8x Extrapolation (`fabric_learn_exp.c`, `L_train=10 -> L=128`):**
   - `2-Layer Causal Transformer`: `32.5%` (`L=10`) -> **`16.5%`** (`L=128`, `14,300.1 ns/step`)
   - `Diagonal SSM`: `35.0%` (`L=10`) -> **`33.0%`** (`L=128`, `1,055.8 ns/step`)
   - `Contractive Householder-Delta Fabric`: **`83.0%`** (`L=10`) -> **`74.5%`** (`L=128`, **`294.9 ns/step`** — **48.5x faster** than Transformer)
3. **Path B — Multi-Block Interference (`fabric_multiblock_exp.c`, 32,768 slots, `K=10..128`):**
   - `2-Bit Sieve (-mpopcnt, 1.00 MB)`: **`100.0%` Recall@K** (`250.9–671.9 us/query`)
   - `Raw Softmax Paste`: `16.2%` (`K=10`) -> **`2.2%`** (`K=128`)
   - `Sharpened Softmax (beta=8)`: `32.8%` (`K=10`, `30.2%` stale ghosts) -> **`3.5%`** (`K=128`)
   - `Intrinsic Fabric (FP32 & q4_0)`: **`100.0%` Exact | `0.0%` StaleGhost | `1.000` Conflict F1** at all `K=10, 20, 50, 128` (`54.6–272.8 us` fusion, `5.00 MB` `q4_0` bank)

### Gate 2 / 2B / 2C — Real English LM (~20K Matched Params, Pure Unweighted CE)
- **Gate 2B (`4,500` steps, `Extrap >2x` at `avgT=149–150`):**
  - `2-Layer Causal Transformer`: `PPL=2.52`, `Unch=5.8%`, `Sup=2.5%`, `34.0 us/tok`
  - `Householder-Delta ONLY`: `PPL=1.98`, `Unch=25.8%`, `Sup=89.2%` (`96.7%` In-Dist), `20.4 us/tok`
  - `Harboria Landauer Fabric (lam=0.025)`: `PPL=2.03`, `Unch=22.5%`, **`Sup=95.0%`** (`97.5%` at Step 3600), **`18.0 us/tok`**, but `avgWrite=0.005` (penalty shut Organ B off).
- **Gate 2C (`4,500` steps, waking Organ B via `bfg=0.0`, `beta_addr=8.0`):**
  - `3A (No Landauer, lam=0)`: `PPL=2.03`, `Unch=14.2%`, `Sup=20.0%` (`avgWrite=0.379` — flooding overwrites slots).
  - `3B (Warmup Landauer, 0->0.002)`: `PPL=2.04`, `Unch=26.7%` (`32.5%` In-Dist), **`Sup=85.0%`** (`95.8%` at Step 3600), `20.3 us/tok`, `avgWrite=0.413` (shows Organ B needs a `lambda` sweet spot between `0.002` and `0.025`, or slot-level top-1 sparsity).

---

## Reproduce Any Benchmark

```bash
cd sloane/experiments
gcc -O3 -march=native -mpopcnt -std=c11 -Wall -Wextra fabric_multiblock_exp.c -lm -o fabric_multiblock_exp && ./fabric_multiblock_exp
gcc -O3 -march=native -std=c11 -Wall -Wextra harboria_gate2b_phase.c -lm -o harboria_gate2b_phase && ./harboria_gate2b_phase
```
