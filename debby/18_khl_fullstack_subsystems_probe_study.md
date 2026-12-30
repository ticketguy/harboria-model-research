# Doc 18 — Full-Stack Non-FFN Subsystem Probe Study (`Phase 8A`, `P0–P7`, `v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **COMPLETE** (`P8A_DONE`; `6/6` FP64 gradchecks PASS, `27` training probe rows across `3` seeds, `8` `P7` chunk-WY/precision audit rows).  
> **Scope:** Tests the *other* borrowed Transformer components around `KHL-v3` (normalization, output head, residual flow, optimizer, tokenization/bytes, long-context training, and GPU solver/state precision) mapped in [Doc 15](15_full_stack_khl_architecture_map_and_gap_analysis.md) (`G6, G8, G9, G11, G12, G13`).  
> **Attribution:** All `Phase 8A` probe kernels and runs are **Debby's** line; `KHL-v3` baseline uses the verified within-head-wrap fix.

---

## Executive Summary (Plain English)

Even after redesigning the FFN ([Doc 16](16_khl_native_nonlinear_computation_report.md)), `KHL-v3` still borrows its surrounding layers — normalization, output projection, residual wiring, optimizer, tokenizer, and training schedule — from standard Transformers. `Phase 8A` tests each one cleanly in isolation at `1M` scale (`3` seeds each) plus an exact `L=1,024` numerical solver audit (`P7`):

- **Upgrade now (`P4` Geo-AdamW — 3/3 free win):** Giving `KHL`'s geometric gate biases and Laplace poles **`3×` learning rate and `0` weight decay** beat standard uniform `AdamW` on **all `3/3` seeds** across `p3_test` (`-0.62 PPL`), unseen `val13` (`-0.99 PPL`), and `BPB` (`-0.0018`) at **zero extra parameters, FLOPs, or runtime**.
- **Keep for near-term 10M (evidence supports them):** **`RMSNorm`**, **untied `W_head`**, and **BPE (`V=2,048`)** for CPU training speed.
- **Strong v2 / research leads (`P5a` raw bytes & `P3` mHC):**
  - Pure **raw-byte `KHL` (`V=256`, zero tokenizer, `-7.3%` params)** essentially **matched BPE on compression** (`2.4047 ± 0.0036` vs `2.3968 ± 0.0165 BPB`, **beating BPE on Seed 1** with **`4.6×` tighter seed variance**!) — proving `KHL`'s recurrent memory works directly on raw bytes. The trade-off is a **`3.55×` CPU wall-time tax** (`2,898` vs `10,410 B/s`), which motivates **entropy-driven dynamic byte patching** (BLT/H-Net) rather than fixed stride-2 patching (`P5b`, which failed).
  - **2-stream Birkhoff manifold residual (`P3` mHC, `+30` params total)** was completely stable and neutral at `L=3` (`-0.40 PPL` `val13`, `+0.05` `p3`); worth revisiting only at deeper stacks (`L≥6`).
- **Reject cleanly (honest negatives):**
  - **`P1` Norm-free `DyT`** (`tanh(αx)`) collapsed (`+154.4 PPL`, Seed 2 spiked to `405.78`).
  - **`P2a` Weight-tied `E^T` head** degraded sharply (`+52.0 PPL`, far worse than a pure `-11.7%` param cut explains).
  - **`P2b` Low-rank `r=64` head** bottlenecked softmax (`+15.7 PPL` at `V=2,048`).
  - **`P5b` Fixed stride-2 byte patching** broke byte alignment (`+0.3462 BPB` worse than stride-1 bytes).
  - **`P7` Naive chunkwise frozen-`P` WY approximation** introduced **`21.5–35.0%` relative L2 error** — unacceptable. Use **exact fused register/shared-mem recurrence (`2.0 KB/head`) + chunk-boundary checkpointing (`4.63×` VRAM savings at `C=64`)** instead, and **FP16 state storage is SPD-safe** (`4.76e-4` error after `1,024` steps).
- **Methodological confound exposed (`P6` `L=512`):** Matching token budget (`153,600` toks) at `L=512` gave only **`75` optimizer steps instead of `300`**, pushing PPL up to `269.26` — proving long-context training needs gradient accumulation or a late-stage curriculum, not `4×` fewer weight updates. Meanwhile, `P0`'s distant-prefix shuffle control (`shuf - 4x = +3.53 ± 0.52 PPL`) confirms `KHL-v3` **genuinely reads its longer prefix**.

---

## 1. Pre-Flight FP64 Verification & Benchmark Protocol

### 1.1 Exact FP64 Central-Difference Gradcheck (`eps = 1e-6`)
Source: `experiments/phase8_fullstack_probes/results/gradcheck_p8a_fp64.log` (`100%` of parameters verified before launching CPU sweeps):

| Mode | Params | `max_rel` | `max_abs` | Worst | Status |
|---|---:|---:|---:|---:|:---:|
| `base_rmsnorm_untied` (`P0/P4`) | `6,062` | `0.000e+00` | `8.856e-10` | `0` | **PASS** |
| `p1_dyt_normfree` (`P1`) | `6,147` | `0.000e+00` | `6.929e-10` | `0` | **PASS** |
| `p2a_tied_head` (`P2a`) | `5,678` | `0.000e+00` | `1.573e-09` | `0` | **PASS** |
| `p2b_lowrank_head` (`P2b`) | `5,998` | `0.000e+00` | `9.150e-10` | `0` | **PASS** |
| `p3_mhc_2stream` (`P3`) | `6,082` | `0.000e+00` | `9.340e-10` | `0` | **PASS** |
| `p5b_byte_patch2` (`P5b`) | `1,399` | `0.000e+00` | `8.103e-10` | `0` | **PASS** |

**Result:** **`TOTAL FAILED: 0`**.

### 1.2 Experimental Setup (`src/bench_p8a_probes.cpp`)
- **Base architecture:** Within-head-wrap `KHL-v3` + `SwiGLU` (`V=2,048` byte-BPE, `D=128`, `H=8`, `d=16`, `L=3`, `D_ff=256`, `max_L=528`), `B=4`, cosine LR `3.5e-3` (10% warmup, 10% floor), `wd=1e-3`, grad clip `1.0`.
- **Budget & Seeds:** `3` seeds (`1, 2, 3`). BPE probes (`P0–P4, P6`) see **`153,600` tokens** (`300` steps @`L=128`, or `75` steps @`L=512` for `P6`). Byte probes (`P5a/P5b`, `V=256`, `L=4`, width-adjusted near `1M` params) match exact raw bytes on `test_books.txt` (`cpt = 3.0602 B/tok`, budget `470,050 B` → `459` steps = `470,016 B` seen).
- **Evaluation:** `64` windows each on `p3_test` (`1×`, `4×` = `L=512`, and `4×_shuf` replacing the distant prefix before the final `64` target tokens with a shifted passage) and unseen `val13` (`1×`, `4×`). Unified metric across BPE & bytes: **Bits Per Byte (`BPB`)** = `(NLL_per_tok / cpt) / ln(2)` for BPE, `NLL_per_byte / ln(2)` for bytes.

---

## 2. Master 3-Seed Results Table (`P0–P6`)

Source: `experiments/phase8_fullstack_probes/results/p8a_probes_summary.csv` (`27` rows, complete; `mean ± SD` over seeds `1, 2, 3`).

| Probe | Params (Δ vs `P0`) | Steps | Time (`s`) | Throughput (`units/s`) | `p3_1x` (`4x`) | `shuf − 4x` | `val13_1x` | **`BPB` (↓ better)** | Verdict |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`P4_geo_adamw_3x_wd0`** | `1,080,891` (`0.0%`) | `300` | `45.7 ± 3.8` | `3,378.3` tok/s | **`160.88 ± 5.84`** (`160.92`) | `+3.59 ± 0.65` | **`172.57 ± 4.13`** | **`2.3950 ± 0.0171`** | **#1 — Adopt Now (`3/3` wins)** |
| `P0_base_rmsnorm_untied` | `1,080,891` (`0.0%`) | `300` | `45.6 ± 6.1` | `3,401.7` tok/s | `161.50 ± 5.66` (`161.48`) | `+3.53 ± 0.52` | `173.56 ± 3.71` | `2.3968 ± 0.0165` | Baseline Anchor |
| `P3_mhc_2stream` | `1,080,921` (`+30p`) | `300` | `46.3 ± 1.6` | `3,321.1` tok/s | `161.55 ± 5.38` (`161.55`) | `+3.63 ± 0.69` | `173.16 ± 4.28` | `2.3970 ± 0.0156` | Neutral @`L=3`; test @`L≥6` |
| **`P5a_byte_stride1`** | `1,001,764` (`-7.3%`) | `459` | `162.2 ± 4.2` | `2,898.2` B/s | — *(bytes)* | — | — | `2.4047 ± 0.0036` | **Parity w/ `4.6×` lower SD; `3.55×` slower** |
| `P2b_lowrank_r64` | `1,077,819` (`-0.3%`) | `300` | `47.3 ± 0.8` | `3,245.9` tok/s | `177.18 ± 4.67` (`177.19`) | `+3.26 ± 0.74` | `187.90 ± 3.21` | `2.4406 ± 0.0125` | Reject @`V=2,048` (`+15.7` PPL) |
| `P2a_tied_head_L4` | `954,404` (`-11.7%`) | `300` | `55.5 ± 5.9` | `2,787.5` tok/s | `213.50 ± 6.77` (`213.72`) | `+7.50 ± 2.14` | `225.68 ± 5.48` | `2.5284 ± 0.0149` | Reject (`+52.0` PPL) |
| `P6_L512_stag_split` | `1,080,891` (`0.0%`) | **`75`** | `46.0 ± 1.8` | `3,339.3` tok/s | `269.26 ± 4.11` (`269.26`) | `+0.96 ± 0.69` | `273.79 ± 3.82` | `2.6380 ± 0.0072` | **Confounded (`4×` fewer steps)** |
| `P1_dyt_normfree` | `1,081,794` (`+0.1%`) | `300` | `50.1 ± 3.8` | `3,079.0` tok/s | `315.92 ± 79.20` (`315.95`) | `+6.79 ± 5.70` | `323.09 ± 77.52` | `2.7040 ± 0.1132` | Reject (unstable collapse) |
| `P5b_byte_patch2` | `1,063,588` (`-1.6%`) | `459` | `89.5 ± 4.5` | `5,259.7` B/s | — *(bytes)* | — | — | `2.7509 ± 0.0215` | Reject (`+0.3462 BPB` vs `P5a`) |

**Per-seed `BPB`:**
- `P4_geo_adamw_3x_wd0`: `s1=2.4128, s2=2.3935, s3=2.3787` (**strictly `< P0` on all 3 seeds!**)
- `P0_base_rmsnorm_untied`: `s1=2.4140, s2=2.3953, s3=2.3811`
- `P5a_byte_stride1`: `s1=2.4022, s2=2.4088, s3=2.4031` (beats `P0` on `s1`, near-identical mean `+0.0079 BPB`)
- `P5b_byte_patch2`: `s1=2.7331, s2=2.7448, s3=2.7747`

---

## 3. Deep-Dive Analysis by Subsystem (`P1–P6`)

### 3.1 Normalization — `P1` Norm-Free `DyT` vs `RMSNorm` (Gap `G12`)
Replacing `RMSNorm` with `DyT` (`γ · tanh(α · x) + β`) degraded `p3_1x` by **`+154.42 PPL`** (`315.92` vs `161.50`), with extreme seed instability (`±79.20`, Seed 2 spiked to `405.78`). **Why:** Unlike softmax attention whose outputs live on a convex probability simplex, `KHL`'s linear state readout `S_t q_t` has load-dependent magnitude that shifts across sequence length and gate initialization. Elementwise `tanh(α x)` saturates outliers instead of rescaling the vector norm cleanly, starving gradients early in training. **Decision:** Keep `RMSNorm` (and evaluate per-head output `RMSNorm + SiLU gate` in Phase 8B `B2/B3`).

### 3.2 Output Head — `P2a` Tied `E^T` & `P2b` Low-Rank `r=64` (Gap `G13`)
- **`P2a` (weight-tied `E^T`, reinvested into `L=4, D_ff=224`):** Fell **`+52.00 PPL`** behind `P0` (`213.50` vs `161.50`, `val13: 225.68` vs `173.56`). **Honest confound note:** `P2a` also carried `-11.7%` fewer total parameters (`954,404` vs `1,080,891`) because removing `W_head` wasn't fully offset by the 4th narrower layer — however, Stage 1B ([Doc 16](16_khl_native_nonlinear_computation_report.md)) showed a `-13.6%` FFN param cut (`swiglu@50`) costs only `~+10 PPL`, so `+52 PPL` is overwhelmingly an **input/output subspace conflict** (embedding space vs unembedding logit space, amplified by `KHL` feeding embeddings directly into Kalman keys/values).
- **`P2b` (low-rank `r=64` bottleneck, `D_ff=360` to match params):** Cost **`+15.68 PPL`** (`177.18` vs `161.50`, `val13: 187.90`) at `V=2,048`, confirming a hard `r=64` softmax rank bottleneck even at small vocab. **Decision:** Keep untied `W_head` for `10M` (`V=8,192`); reserve sparse/sieved heads (`SIEVE_LM_HEAD` in Lila, [Doc 21](21_lila_asi_storage_native_codesign.md)) for `V≥32K` scaling.

### 3.3 Residual Pathways — `P3` 2-Stream Birkhoff Manifold Residual (`mHC`, Gap `G12`)
Adding a `2×2` doubly-stochastic mixing matrix per sublayer (`5` scalars each → `+30` total params, `1.5%` wall-time overhead) stayed virtually identical to `P0` (`p3: 161.55` vs `161.50`, `val13: 173.16` vs `173.56`, `BPB: 2.3970` vs `2.3968`). **Interpretation:** Completely stable, no regression, but a 3-layer stack doesn't suffer the inter-layer residual interference where multi-stream routing pays off. **Decision:** Keep standard Pre-Norm residual at `L=3–6`; revisit `mHC` at `L≥6–12` or in combination with `B3` cross-layer surprise routing.

### 3.4 Geometry-Aware Optimization — `P4` Geo-AdamW `3×` LR / `0` WD (Gap `G9`)
In `p8a_adamw_step` (`src/p8a_probes_engine.c:718-738`), `gate_mask` tags `b_g1..b_g4` and Laplace pole `scalars` so they receive `wd = 0.0` and `lr * 3.0` while dense weight matrices keep standard `AdamW` (`wd = 1e-3`, `1×` LR).
- **Result:** Beat `P0` on **`3/3` seeds** across every headline metric: `p3_1x` **`-0.62 PPL`**, `val13_1x` **`-0.99 PPL`**, `BPB` **`-0.0018`** (`s1: 2.4128<2.4140`, `s2: 2.3935<2.3953`, `s3: 2.3787<2.3811`), identical runtime (`45.7s` vs `45.6s`) and `0` extra params.
- **Why it matters:** Confirms Doc 15's Gap `G9` diagnosis (`Phase 7C Exp 7C-2` showed uniform `wd` traps `b_g3/b_g4` near `0`). Even on a short `300`-step run, freeing KHL's geometry parameters from weight decay gives consistent gains. **Decision:** **Adopt `P4` Geo-AdamW as standard** for post-10M recipes and test `B2/B3` with `wd=0` gates in Phase 8B.

### 3.5 Input Encoding — `P5a` Raw Bytes vs `P5b` Fixed Patch-2 vs BPE (Gap `G11`)
At exact matched raw text budget (`470,016 B` seen):
- **`P5a_byte_stride1` (`V=256`, `L=4`, `D_ff=384`, `1,001,764`p, `-7.3%` params vs `P0`):** Achieved **`BPB = 2.4047 ± 0.0036`** — statistically indistinguishable from BPE `P0` (`2.3968 ± 0.0165`), **beating BPE on Seed 1 (`2.4022` vs `2.4140`)** and showing **`4.61×` lower seed-to-seed variance**! Zero tokenizer files, zero OOV tokens, native spelling/code/multilingual support. **Honest cost:** CPU wall-time was **`3.55×` slower** (`162.2s` / `2,898 B/s` vs `45.6s` / `10,410 B/s` effective for BPE) because `KHL` steps `3.06×` more often.
- **`P5b_byte_patch2` (fixed causal stride-2 conv patcher, `1,063,588`p):** Halved step cost (`89.5s`, `5,260 B/s`) **but severely hurt compression (`2.7509 ± 0.0215 BPB`, `+0.3462` worse than `P5a`)**. Fixed even-odd boundaries chop characters/subwords arbitrarily across phases (`"th|e "` vs `"t|he"`).
- **Decision:** Keep BPE (`V=8,192`) for the immediate `10M` milestone for CPU/GPU training efficiency, and put **entropy-driven dynamic byte patching (BLT / H-Net style)** on the Ruby v2 / Lila roadmap so we capture `P5a`'s tokenizer-free parity without its `3.55×` step-count tax.

### 3.6 Long-Context Training & Distant-Prefix Control — `P6` (Gap `G6`)
- **Positive validation (distant-prefix control works):** Across `P0`, `P3`, and `P4`, replacing the distant prefix (`tokens 0..447`) with a shifted passage (`p3_4x_shuf`) worsened PPL by **`+3.53 ± 0.52`**, **`+3.63 ± 0.69`**, and **`+3.59 ± 0.65` PPL**, respectively — confirming `KHL-v3` **actually uses context beyond `L_train = 128`** during `L=512` evaluation.
- **Honest confound in `P6_L512_stag_split`:** Matching token count (`153,600` toks) by changing `(steps=300, L=128)` → `(steps=75, L=512)` slashed optimizer updates `4×`. Only `75` AdamW steps left the model severely under-trained (`p3=269.26`, `val13=273.79`, `shuf - 4x = +0.96`). **Decision:** Never run long-context `10M` training by cutting optimizer steps; keep step count fixed via gradient accumulation or add a short `L=512` late-stage curriculum phase (after `L=128` convergence) so `StagDec + split_tau` can be tested fairly.

---

## 4. Probe `P7` — GPU Chunkwise Frozen-`P` WY & SPD Precision Audit

Source: `experiments/phase8_fullstack_probes/results/p8a_chunk_wy_audit.csv` (`src/bench_p8a_chunk_wy.cpp`, `L=1,024`, `d=16`, realistic low-`τ` regime: `λ ∈ [0.90, 0.98]`, `w_g ∈ [0.25, 0.90]`, `γ ∈ [0.95, 0.995]`, `τ ∈ [0.05, 0.25]`).

| Mode | Chunk `C` | `P_t` Precision | Rel. L2 Error (`O_t`) | Max Abs Error | `min_eig(P_t)` | `max_asym(P_t)` | Bwd Cache Ratio |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `exact_fp64` | `0` | `fp64` | `0.0000e+00` | `0.0000e+00` | `0.22881` | `4.1633e-17` | `1.000` |
| `exact_fp32` | `0` | `fp32` | `5.9349e-08` | `3.6659e-08` | `0.22881` | `0.0000e+00` | `1.000` |
| **`exact_fp16`** | `0` | `fp16` | **`4.7556e-04`** | `2.5915e-04` | **`0.22879`** | `0.0000e+00` | `1.000` |
| `exact_bf16` | `0` | `bf16` | `3.8630e-03` | `2.1703e-03` | `0.22817` | `0.0000e+00` | `1.000` |
| `chunk_wy_8` | `8` | `fp32` | `2.1526e-01` (`21.5%`) | `1.2413e-01` | `0.22881` | `0.0000e+00` | `0.325` |
| `chunk_wy_16` | `16` | `fp32` | `2.7069e-01` (`27.1%`) | `1.3050e-01` | `0.22881` | `0.0000e+00` | `0.263` |
| `chunk_wy_32` | `32` | `fp32` | `3.2316e-01` (`32.3%`) | `1.7450e-01` | `0.22881` | `0.0000e+00` | `0.231` |
| `chunk_wy_64` | `64` | `fp32` | `3.4955e-01` (`35.0%`) | `1.8250e-01` | `0.22881` | `0.0000e+00` | **`0.216`** (`4.63×` less) |

### Concrete Hardware & Lila Co-Design Conclusions (Gap `G8` + [Doc 21](21_lila_asi_storage_native_codesign.md))
1. **Reject frozen-`P` WY approximation:** Holding `P_t` constant for even `8` steps destroys exact Kalman whitening (`21.5%` error at `C=8`, rising to `35.0%` at `C=64`).
2. **Use exact fused SRAM/register recurrence + chunk-boundary checkpointing:** At `d=16`, a head's entire `(S_t, P_t)` state in FP32 is only **`2.0 KB`** (`2 × 16 × 16 × 4 B`), fitting easily in GPU registers/shared memory (or CPU L1 cache). Storing only `(S, P)` checkpoints at chunk boundaries (`C=64`) and recomputing exact steps during backward achieves **`4.63×` VRAM reduction (`bwd_cache_ratio = 0.216`) with `0.0%` numerical approximation error**.
3. **FP16 state storage is SPD-safe:** Even after `1,024` coupled Kalman-RLS + Householder steps, `exact_fp16` keeps **`min_eig(P_t) = 0.22879`** (virtually identical to FP64's `0.22881`) and `0.0` asymmetry at **`4.76e-4` error** (`8.1×` cleaner than `BF16`'s `3.86e-3`), halving hot pinned state RAM in Lila's proposed `ASI_V2_OP_KHL_STEP` opcode.

---

## 5. Full-Stack Decision Matrix (Bridging to 10M, Ruby v2 & Lila)

| Probe | Doc 15 Gap | Decision for Next-Gen `KHL` / `10M` | Post-10M / Ruby v2 / Lila Path |
|---| :---: | :--- | :--- |
| **`P4` Geo-AdamW** | `G9` | **ADOPT NOW** (`3×` LR, `0` WD on gates/poles; `3/3` wins, free) | Standard optimizer rule in all future runs |
| `P1` `DyT` | `G12` | **REJECT** (`+154.4` PPL, keep `RMSNorm`) | Test per-head output `RMSNorm + gate` (Phase 8B) |
| `P2a` Tied `E^T` | `G13` | **REJECT** (`+52.0` PPL, keep untied `W_head`) | Sparse `SIEVE_LM_HEAD` in Lila for `V≥32K` |
| `P2b` Low-Rank `r=64` | `G13` | **REJECT** (`+15.7` PPL @`V=2,048`) | Only consider higher rank if `V≥32K` dominates |
| `P3` `mHC` 2-Stream | `G12` | **DEFER** (neutral @`L=3`, `+30`p) | Re-test at `L≥6–12` |
| `P5a` Raw Bytes | `G11` | Keep BPE (`V=8,192`) for `10M` speed | **Build entropy-driven dynamic byte patcher (BLT/H-Net)** |
| `P5b` Fixed Patch-2 | `G11` | **REJECT** (`+0.3462 BPB`) | Do not use fixed-stride byte chunking |
| `P6` `L=512` (75 steps) | `G6` | **Keep step count constant** (grad accum / curriculum) | Test `L=512` curriculum post-`10M` w/ `shuf-4x` control |
| `P7` Frozen-`P` WY | `G8` | **REJECT** frozen-`P` (`21.5–35.0%` err); **use exact fused + `C=64` ckpt** | Store hot `ASI_V2_OP_KHL_STEP` `(S, P)` in **FP16** (SPD-safe) |

*Note: All Phase 8B complete block comparisons (`B1_lean`, `B4_surp`, `B2_native`, `B2_native_50`, `B3`) report in **Doc 17**; continual learning (`CL-1`, `CL-2`) reports in **Doc 19**; frozen 10M recipe & roadmap compile into **Doc 20**.*
