# Harboria Labs — Model Research (Sloane)

**Author:** Sloane  
**Hardware & Toolchain:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (4 threads, 3 MiB L3) · `gcc 13.3.0` (`-O3 -march=native -mpopcnt -fopenmp -std=c11`)

This directory contains zero-dependency C11 benchmarks, model implementations, and verified empirical results for the Harboria Foundation Model architecture—from Gate 1 synthetic falsification tests through **Harboria v0.1 (byte-level, ~1.02M)** and **Harboria v0.2 (BPE-2048 + 256-slot `Sieve`-indexed Organ B, ~1.36M)** trained and benchmarked on **real workspace papers & design documents (114 `.md` files, 1.57 MB)**.

---

## Latest: Full-Stack Architecture Map & `Sloane v0.5` (+ Custom Triton Kernels)

- **Full-Stack Review & Continual Learning Plan:** [`02_full_stack_architecture_map_and_cl_plan.md`](./02_full_stack_architecture_map_and_cl_plan.md) (answers all 7 deliverables of [`01_architecture_review_and_continual_learning.md`](./01_architecture_review_and_continual_learning.md)).
- **Shared 10M T4 GPU Suite:** [`../debby/experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb`](../debby/experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb)

### 5-Seed 300s T4 GPU Benchmark Summary (WikiText-2 Raw Bytes, `T_train=256`)

| Model | Params | `tok/s` (300s) | `T=256` vBPB | `T=1024` vBPB | `T=2048` vBPB | State (`4x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RoPE-TF (9.90M SwiG)` | `9.91M` | `25,227` | `1.641 ± 0.008` | `4.084` (fails) | `4.574` (fails) | `21.5 MB` |
| `Debby: KHLv3+RSLN+P4*` (Triton) | `9.72M` | `18,258` | `1.644 ± 0.017` | `1.616` | `1.616` | `357 KB` |
| `Ruby-v1 (HBC 9.7M)*` | `9.72M` | `14,224` | `1.677 ± 0.011` | `1.650` | `1.650` | `357 KB` |
| **`Sloane v0.4b (+B)`** (No Triton) | `7.98M` | `9,388` | `1.932 ± 0.010` | `1.912` | `1.912` | `237 KB` |
| `Claire: RF-LM (10M)` | `10.00M` | `8,439` | `2.300 ± 0.014` | `2.286` | `2.287` | `175 KB` |

### What `Sloane v0.5` Fixes (`sloane_v05` & `sloane_v05_b` in the Shared Suite)
1. **Custom Triton GPU Kernels:** Fused on-chip FP32 `16×16` Householder-Delta (`_sloane_hdelta_fwd_kernel` / `_bwd_kernel`) and 2-layer `Local-Givens` (`_sloane_givens_layer_fwd_kernel` / `_bwd_kernel`) with exact CPU fallback.
2. **Parameter-Matched (`~9.75M`):** Automatic `solve_dff` sizing so `Sloane v0.5` competes at equal parameter count against `RoPE-TF (9.90M)` and `Debby KHLv3 (9.72M)`.
3. **`OA-3` (`WaveLowRankProj`, `rank=48`):** Keeps Sloane's orthogonal `WaveProj` backbone and adds a compact low-rank residual so keys and queries adapt cleanly on raw bytes.
4. **`Givens-CRF v2`:** Keeps exact norm-preserving 2-layer `Local-Givens` mixing and upgrades the sparse dictionary to **SiLU-gated 50%-active resonant atoms**.
5. **Clean Organ-B Ablation:** Adds both `sloane_v05` (`No B`) and `sloane_v05_b` (`+B`) while keeping `sloane_v04b` untouched as an anchor.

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
| `harboria_scale_1m_10m_100m.c` | **1M / 10M / 100M Scale** | `q4_0` footprint, `O(1)` vs `O(L)` KV RAM, decode `ms/tok`, `% FFN` share, `T=4096` stability |
| `harboria_train_10m.c` | **10.4M Real Training** | 10.4M Harboria vs. 10.4M RoPE-TF real BPE-2048 training & 8x extrapolation (`T=64..512`) |
| `harboria_ffn_micro.c` | **FFN Micro-Falsification** | Orthogonal `FWHT-Wave`, `FWHT-Clifford` (Hamilton), `HW-CRF v2` (`SieveD`) vs. Dense MLP |
| `harboria_v03_ffn_real.c` | **Harboria v0.3 (FFN)** | Real BPE-2048 drop-in FFN test (`Dense` vs `FWHT-Wave` vs `HW-CRF v2`) through `T=1024` |
| `harboria_clifford_physics_3seed.c` | **Clifford & Physics FFN Lab** | 3-seed test of `HC-CRF`, Multi-Band Clifford (`MB-Clifford`), and exact energy-preserving `Local-Givens` |
| `harboria_orga_lean_100m.c` | **Leaner Organ A (1M-100M)** | `Wave-KQ` & `16x16` cache-hot state across 1M/10M/100M + 3-seed 4,096-step swap/overwrite check |
| `harboria_v04_givens_oa2.c` | **Harboria v0.4 (3-Seed)** | Real BPE-2048 3-seed test combining `Givens-CRF` FFN + leaner `OA-2` Organ A (`Wave-KQ` + `16x16` blocks) |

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
---

## 1M / 10M / 100M Scaling Validation (`harboria_scale_1m_10m_100m.c` & `harboria_train_10m.c`)

Evaluated on `Intel(R) Core(TM) i5-5300U @ 2.30GHz` (4 OpenMP threads, `5,864 MB` RAM, no GPU):

### Systems, `q4_0` Footprint, Decode Speedup (`T=4096`), `% FFN` Share & Stability

| Tier | Harboria Params | `q4_0` MB | `O(1)` State vs TF KV (`T=4096`) | `T=4096` Decode (`HB` vs `TF`) | `FFN` Params / Compute | `4096`-Step Stability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1M** (`D=192, L=3`) | 1,363,303 | `0.80 MB` | `112.5 KB` vs `18.00 MB` (**164x**) | `5.013` vs `34.552 ms/tok` (**6.89x**) | `35.7%` / `20.5-34.5%` | `NaN/Inf = 0` (`max||S||_F=11.105`) |
| **10M** (`D=384, L=7`) | 10,535,913 | `6.23 MB` | `577.0 KB` vs `84.00 MB` (**149x**) | `118.165` vs `145.191 ms/tok` (**1.23x**) | `51.9%` / `27.9-42.7%` | `NaN/Inf = 0` (`max||S||_F=21.476`) |
| **100M** (`D=768, L=14`) | 101,162,617 | `60.00 MB` | `2,840.0 KB` vs `336.00 MB` (**121x**) | `368.300` vs `555.002 ms/tok` (**1.51x**) | **`65.2%`** / `34.5-37.7%` | `NaN/Inf = 0` (`max||S||_F=41.607`) |

- **Key Bottleneck Exposed for Next Iteration:** By **100M**, the dense FFN consumes **`65.2%` of all parameters** (`65.6M` / `101.2M`) and **`34.5-37.7%` of decode compute** (while Organ A takes `58.4-61.0%` and 256-slot `Sieve` Organ B takes only `2.6-3.4%`).

### 10.4M Real-Document Training & 8x Extrapolation (`harboria_train_10m.c`, 40 steps x `T=64`)

- **Training Speed:** `HB-10M` (`2.09 s/step`, `83.6s` total, `loss 9.1987 -> 6.9814`) vs `TF-10M` (`2.38 s/step`, `95.2s` total, `loss 9.0801 -> 6.8374`).
- **Unseen `val_bpe.bin`:** At `T=64` (`1x`), Harboria beat RoPE-TF (`4.032` vs `4.133` BPB; `1034.58` vs `1232.75` PPL) and stayed near parity at `T=256` (`3.987` vs `3.960`) and `T=512` (`3.909` vs `3.854`) with **`573.0 KB` `O(1)` state vs `10.50 MB` KV** (`18.8x` less RAM) and consistent Organ-B gains (`-0.005` to `-0.010 BPB`). *(Full 100M convergence training requires a GPU + larger corpus.)*
---

## First-Principles FFN Research: Wave-Particle & Spectral-Clifford (`harboria_ffn_micro.c` & `harboria_v03_ffn_real.c`)

To attack the **65.2% parameter / 35.9% compute** dense FFN bottleneck exposed at 100M, we derived and falsified three non-conventional FFN substrates from Harmonic Analysis, Clifford/Quaternion Algebra, and Wave-Particle Sparse Resonance:

1. **`FWHT-Wave`:** Exact orthogonal factorized Walsh-Hadamard + 3-block Householder transform `W_D = H_3 * (H_P (+) H_P (+) H_P)` (`||W_D^T W_D x - x|| = 1.85e-06`) with spectral bilinear gating (`O(D log D)` ops, ~100x fewer params).
2. **`FWHT-Clifford`:** Non-commutative Quaternion Hamilton products over spectral blocks (captures both dot and antisymmetric wedge/cross interactions).
3. **`HW-CRF v2` (Wave-Particle Synthesis):** 1-stage `FWHT-Wave` (global nonlinear cross-terms) + `E` resonant atoms indexed directly by full-`D` self-addressed 2-bit `SieveD` (`-mpopcnt`), activating only the top-`K_res` resonant atoms per token.

### 3-Seed Micro-Falsification & 1M / 10M / 100M FFN Latency (`harboria_ffn_micro.c`)

| Substrate | Task A MSE (3-Seed Mean +- Std) | Task B 512-Pair Top-1 (3-Seed) / MSE | 1M FFN (`us/tok`) | 10M FFN (`us/tok`) | 100M FFN (`us/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M0 Dense MLP** (`172,672` params) | `0.7901 +- 0.0069` | `60.7% +- 1.5%` / `0.9300 +- 0.0014` | `192.69` | `921.61` | `5519.48` |
| **M1 `FWHT-Wave`** (`1,728` params) | **`0.7451 +- 0.0055`** | `3.2% +- 0.5%` / `0.9936 +- 0.0003` *(capacity wall)* | `20.49` (**9.4x**) | `38.34` (**24.0x**) | `84.06` (**65.7x**) |
| **M2 `FWHT-Clifford`** (`1,152` params) | **`0.7448 +- 0.0058`** | `4.8% +- 0.6%` / `0.9933 +- 0.0002` *(capacity wall)* | **`12.29`** (**15.7x**) | **`28.76`** (**32.0x**) | **`52.09`** (**106.0x**) |
| **M3 `HW-CRF v2`** (`173,056` params, `~8%` active) | `0.7969 +- 0.0077` | **`79.8% +- 1.0%`** / **`0.7310 +- 0.0049`** | `24.31` (**7.93x**) | `65.70` (**14.03x**) | `231.19` (**23.87x**) |

### 3-Seed Real-Corpus Drop-In LM (`harboria_v03_ffn_real.c`, BPE-2048, `120` steps x `T=128`)

| Model Variant | Total Params | Active FFN | `T=128` (`1x`) BPB | `T=512` (`4x`) BPB | `T=1024` (`8x`) BPB | Full-Model `us/tok` (`T=1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Harboria v0.2 Dense FFN** | 1,363,303 | `100.0%` | `3.331 +- 0.026` | `3.128 +- 0.007` | `3.265 +- 0.015` | `2711.2` |
| **Harboria v0.3 `FWHT-Wave`** | **881,271** (`-35.4%`) | `~1.0%` | `3.359 +- 0.019` | `3.162 +- 0.033` | `3.284 +- 0.020` | **`1767.2`** (**1.53x**) |
| **Harboria v0.3 `HW-CRF v2`** | 1,364,455 | `~7.8%` | `3.365 +- 0.011` | `3.163 +- 0.023` | **`3.269 +- 0.015`** | `1889.7` (**1.43x**) |
---

## Clifford & Physics FFN Lab — 3-Seed Results (`harboria_clifford_physics_3seed.c`)

Tested 5 FFN designs across 3 distinct seeds (`Local-Givens` energy conservation error: `0.00e+00`, finite-diff grad errors: `4.12e-04` to `8.41e-04`):

| Model | Params | Task A MSE (Mixing, 3-Seed) | Task B 512-Pair Top-1 (3-Seed) | 100M FFN (`us/tok`) |
| :--- | :---: | :---: | :---: | :---: |
| **M0 Dense MLP** | 172,672 | `0.7995 +- 0.0056` | `61.0% +- 2.0%` | `26,718.62` |
| **M1 `HW-CRF v2`** (`Wave` + `SieveD`) | 173,056 | `0.8047 +- 0.0045` | **`81.0% +- 1.7%`** | `1,503.44` (**17.8x**) |
| **M2 `HC-CRF`** (`Clifford` + `SieveD`) | 173,056 | `0.8052 +- 0.0054` | **`79.1% +- 1.3%`** | `1,750.53` (**15.3x**) |
| **M3 `MB-Clifford`** (4 parallel bands) | **2,304** | `0.7532 +- 0.0061` | `13.1% +- 0.3%` *(~3x single-band)* | `590.96` (**45.2x**) |
| **M4 `Local-Givens`** (energy-preserving) | **1,344** | **`0.6932 +- 0.0046`** | `5.2% +- 0.8%` | **`420.52`** (**63.5x**) |

---

## Leaner & Faster Organ A (`harboria_orga_lean_100m.c`, 1M / 10M / 100M)

Replacing dense `Wk`/`Wq` (and optionally `Wv`/`Wo`) with exact orthogonal `W_D` + dials and splitting state into cache-hot `16x16` blocks:

| 100M Design (`D=768, L=14`) | Organ-A Params | `q4_0` MB | State RAM | Speedup vs `OA-0` | `NaN/Inf` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OA-0 Baseline (Dense)** | 33,417,720 | `19.69 MB` | `2,688.0 KB` | `1.00x` | `0` |
| **OA-1 `Wave-KQ`** | 16,945,656 (`-49%`) | `10.01 MB` | `2,688.0 KB` | **5.29x** | `0` |
| **OA-2 `Wave-KQ + 16x16`** | 18,108,384 (`-46%`) | `10.01 MB` | **`672.0 KB`** (**4x**) | **5.40x** | `0` |
| **OA-3 `Full-Wave + 16x16`** | **1,636,320** (`-95%`) | **`0.33 MB`** (**60x**) | **`672.0 KB`** (**4x**) | **7.28x** | `0` |

- **3-Seed Functional Check (`Wave-KQ`):** Orthogonality error `1.19e-07`, **`100.0%` recall** across all 3 seeds after 4,096 consecutive swaps & overwrites.
---

## Harboria v0.4 — 3-Seed Real-Corpus Breakthrough (`harboria_v04_givens_oa2.c`)

Combining our two winning upgrades on real workspace documents (`BPE-2048`, `100` steps x `T_train=128`, 3 seeds, grad check max error `5.36e-04`):
- **`Givens-CRF` FFN:** Replaces `FWHT-Wave` with 2 staggered layers of energy-preserving `Local-Givens` rotations + self-addressed `SieveD` Top-32 sparse atoms.
- **`OA-2` Organ A:** Replaces dense `Wk`/`Wq` with exact orthogonal `W_D` + dials (`Wave-KQ`) and splits state into cache-hot `16x16` sub-head blocks (`12` sub-heads instead of `6`).

| Model Variant | Params | State RAM | `T=128` (`1x`) BPB | `T=512` (`4x`) BPB | `T=1024` (`8x`) BPB | Decode `us/tok` (`T=1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.2` Dense** (baseline) | 1,363,303 | `108.5 KB` | `3.390 +- 0.020` | `3.199 +- 0.010` | `3.338 +- 0.013` | `5,867.5` (`1.00x`) |
| **`v0.3` `HW-CRF v2`** (`Wave` + `SieveD`) | 1,364,455 | `108.5 KB` | `3.439 +- 0.004` | `3.239 +- 0.009` | `3.359 +- 0.008` | `3,666.6` (`1.60x`) |
| **`v0.4a` `Givens-CRF`** (Dense OA) | 1,365,031 | `108.5 KB` | `3.396 +- 0.027` | `3.192 +- 0.035` | `3.317 +- 0.036` | `3,467.6` (`1.69x`) |
| **`v0.4b` Full `v0.4`** (`OA-2` + `Givens-CRF`) | **1,156,573** (`-15.2%`) | **`72.5 KB`** (`-33.2%`) | **`3.254 +- 0.020`** (`-0.136`) | **`3.054 +- 0.027`** (`-0.145`) | **`3.214 +- 0.010`** (`-0.124`) | **`2,533.7`** (**2.32x**) |

- **3/3 seeds won cleanly:** `v0.4b` beat `v0.2 Dense` on every seed (`3.225` vs `3.322`, `3.216` vs `3.355`, `3.201` vs `3.339` at `T=1024`) while using **15% fewer parameters**, **33% less working memory**, and running **2.32x faster**.
---

## Google Colab T4 GPU — 10M Full-Parameter 3-Seed Ablation (WikiText-2 Raw Bytes)

Verified on **Tesla T4 GPU** (`PyTorch 2.14.1+cu130`, `std=0.02` init, `800` steps x `batch=16` x `T_train=256`, 3 seeds `42/123/999`):

| Model | Params | Step-1 CE (`ln 256=5.545`) | State (`T=1024`) | `T=256` vBPB | `T=512` vBPB | `T=1024` vBPB | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RoPE-TF (10M)`** | 9,747,968 | `5.666` | `21,504.0 KB` | `2.580 +- 0.034` | `2.923 +- 0.124` | `3.366 +- 0.219` | **30,626** |
| **`Organ-A Only`** | 9,820,712 | `5.649` | `525.0 KB` | `2.252 +- 0.009` | `2.137 +- 0.003` | `2.061 +- 0.007` | 14,165 |
| **`Organ-B Only`** | 9,822,465 | `5.638` | `21,552.0 KB` | `2.565 +- 0.005` | `2.851 +- 0.023` | `3.235 +- 0.050` | 25,409 |
| **`Harboria v0.2` (A+B)** | 9,895,209 | `5.615` | `573.0 KB` | `2.282 +- 0.020` | `2.163 +- 0.024` | `2.086 +- 0.022` | 12,762 |
| **`Harboria v0.4b`** (`OA-2`+B+`Givens`) | **7,979,001** (`-18%`) | `5.620` | **`237.0 KB`** (**90.7x**) | **`2.140 +- 0.011`** | **`2.015 +- 0.009`** | **`1.954 +- 0.004`** | 10,674 |

**Honest Limits Noted (addressed in `colab_harboria_v04_fair_10m.ipynb`):**
- On raw WikiText-2 after short 800-step training, **`v0.4b` predicts better per byte than our RoPE baseline** (`2.140` vs `2.580` at trained length `T=256`, `-18%` params, `90.7x` smaller state at `T=1024`).
- `RoPE-TF` trains **2.87x faster** (`30,626` vs `10,674 tok/s`), so a **same-time wall-clock run** with tuned RoPE LR is next.
- `Organ-A Only` (`2.252`) beat `v0.2` (`2.282`) — Organ B showed no gain on `v0.2`; next run tests **`v0.4b` with and without Organ B**.
- `T=1024` RoPE degradation reflects `T_train=256` — next run scores the **exact same target bytes** across `T=256/512/1024`. Samples are still proto-English gibberish at 800 steps.
