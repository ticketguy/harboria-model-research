# Phase 8 Integrated 10M Candidate Gate — Pre-Registered Protocol & Binary Pass Mark

**Status:** PRE-REGISTERED BEFORE COMPILING OR RUNNING ANY GATE BENCHMARK  
**Date:** 2026-12-30  
**Target Directory:** `debby/experiments/phase8_10m_gate/`

---

## 1. Evidence Basis (Individually Verified Wins Only — Zero Unverified Additions)

This gate combines ONLY individually verified wins from prior completed Phase 7D / Phase 8 experiments and tests them head-to-head against untouched **Frozen `KHL-v3`** on **3 fresh, untouched seeds (`7, 8, 9`; `701, 802, 903` for `S5`)**. No unverified surprise routing and no FFN shrinkage (`50%`) claims are included.

1. **Within-Head Wrap Fix (`phase7c_wrap_bug_check`):** Fixes the legacy `(i + 1) % D` cross-head cyclic shift in `bind_norm` to strictly within-head cyclic shift `base + ((j + 1) % d)`.
2. **`P4` Geo-AdamW (`phase8_fullstack_probes`):** Applies `3×` learning rate and `0` weight decay on gate biases (`b_g1..b_g4`), KHL/Laplace scalars (`rho_c`, `s0[H]`, `lap_a/w/mix`), and scalar normalization parameters.
3. **Rational Soft-L1 Norm (`RSLN`, formerly `N2_rational_soft`, verified in `phase8_norm_research/results/p8n_norms_summary.csv`):**
   - `y_i = g * x_i / (softplus(c) + 1e-7 + (1/D) * sum_j |x_j|)` (zero square, zero sqrt, zero tanh; `2` scalar parameters per norm = `14` norm params total at 3 layers vs `896` for RMSNorm).
   - Verified in Phase 8N (`300` steps, seeds `1, 2, 3`, `NORM_DONE`):
     - `N0_rmsnorm`: `p3_1x` mean **`158.927`** (`165.684 / 158.081 / 153.015`), `val13_1x` mean **`171.237`** (`176.490 / 168.008 / 169.212`).
     - `N2_rational_soft` (`RSLN`): `p3_1x` mean **`155.283`** (`163.124 / 154.270 / 148.454`, **`-3.644 PPL`**), `val13_1x` mean **`165.899`** (`173.655 / 163.891 / 160.150`, **`-5.338 PPL`**), beating `RMSNorm` on **`3/3` seeds** on both splits.
4. **Full State-Gated Bilinear (`SGB@100`, formerly `f2_state_gated_bilinear@100`, verified in `phase7d_ffn_research` Stage 1B):**
   - Reused bit-exact from `../phase7d_ffn_research/src/p7d_ffn_kernels.c` with exact `3 * H` live KHL state summary features `(tr(P)/d, ||S||_F/sqrt(d), ||o_khl||_2/sqrt(d))` and exact end-to-end BPTT gradient coupling into `(S, P, o_khl)`.
   - Evaluated strictly at full `100%` parameter-matched FFN capacity (no `50%` FFN claim).

---

## 2. Exact Variants Under Test (3 Variants)

| Variant Key | Label | Sequence Mixer | Normalization | Optimizer | FFN (`100%` Matched) |
|---|---|---|---|---|---|
| `frozen_khl_v3` | **Control (Frozen `KHL-v3`)** | Untouched KHL-v3 (`legacy cross-head wrap`) | Standard `RMSNorm` (`D` params/norm) | Uniform `AdamW` (`geo_mode=0`) | `SwiGLU@100` |
| `khl_v3_rsln_p4_swiglu` | **Candidate A** | KHL-v3 (`within-head wrap`) | **Rational Soft-L1 Norm (`RSLN`)** (`2` scalars/norm) | **`P4` Geo-AdamW** (`3×` LR, `0` WD on gates/poles/norm scalars) | `SwiGLU@100` |
| `khl_v3_rsln_p4_sgb100` | **Candidate B** | KHL-v3 (`within-head wrap`) + `3H` state summary | **Rational Soft-L1 Norm (`RSLN`)** (`2` scalars/norm) | **`P4` Geo-AdamW** (`3×` LR, `0` WD on gates/poles/norm scalars) | **Full `SGB@100`** (`f2_state_gated_bilinear@100`) |

---

## 3. Pre-Registered Suites & Fresh Untouched Seeds

All seeds are strictly disjoint from Stage 0, 1A, 1B, 8A, 8B, CL, and 8N (`seeds 1..6`, `101..303`).

### Suite 1 — `1M` Books Language Modeling & Long-Context Extrapolation
- **Model Scale:** `V=2048, D=128, H=8 (d=16), n_layers=3, L_train=128, L_long=512, K_tgt=64, B=4`.
- **Fresh Seeds:** **`7, 8, 9`**.
- **Hyperparameters:** Cosine LR with 10% linear warmup (`lr_max=3.5e-3`, `min_lr=0.1*lr_max`), `wd=1e-3`, `clip=1.0`.
- **Regimes:**
  1. **Same-Data (`samedata`):** `400` steps (`204,800` tokens), run in 4-way parallel `OMP_NUM_THREADS=1` pool inside `flock /tmp/debby_cpu_bench.lock`.
  2. **Same-Time (`sametime`):** `45.0s` wall-clock budget, run **sequentially** with `OMP_NUM_THREADS=4` inside `flock /tmp/debby_cpu_bench.lock` (matching prior 4-thread Same-Time wall-clock baselines).
- **Evaluations:** `80` matched-target windows (`5,120` identical target tokens across `1×`, `4×`, and `4×_shuf`) on BOTH `p3_test` (`../phase3_scale/data/test_tokens.bin`) AND unseen `val13` (`../phase8_10m/data/val_tokens.bin`).

### Suite 2 — `126K` Passcode Linear-Readout & `C3b` Shared-Value Overlap
- **Model Scale:** `V=260, D=64, H=4 (d=16), n_layers=2, max_L=544`.
- **Fresh Seeds:** **`7, 8, 9`**.
- **Training:** `3,000` steps using exact Stage 1B 5-stage curriculum (`lr_max=1.5e-3`, 6% warmup + cosine to `0.15*lr_max`, `wd=1e-4`, `clip=1.0`).
- **Held-Out Evaluation (`24` episodes each on disjoint held-out `(key, value)` pairs):**
  - `N=32` disjoint recall (`gap=64`)
  - `N=64` crowded disjoint recall (`gap=64`)
  - `C3b` shared-value overlap (`16 groups × 4 unique keys sharing 1 value`, `N=64, gap=64`).

### Suite 3 — `S5 H=4` Shell Game (Non-Abelian Permutation Tracking)
- **Model Scale:** `V=12, D=64, H=4 (d=16), n_layers=2, max_L=160` (`SwiGLU` `D_ff=96` for Control & Candidate A; matched `SGB@100` for Candidate B).
- **Fresh Seeds:** **`701, 802, 903`**.
- **Training:** `1,000` steps, `B=8` episodes of length `L=12` (`lr_max=4.0e-3`, 10% warmup + cosine to `0.05*lr_max`, `wd=1e-4`, `clip=1.0`).
- **Evaluation:** `200` episodes at `L=12` (in-distribution), `L=32`, and `L=64` (length extrapolation).

---

## 4. Exact Binary Pre-Registered Pass Mark (Locked Before Running)

A candidate (`Candidate A` or `Candidate B`) **PASSES** to replace Frozen `KHL-v3` as the proposed `10M` model **if and only if** it satisfies **ALL FIVE (5/5)** gates on fresh seeds `7, 8, 9` (`701, 802, 903` for `S5`):

1. **Gate 1 — Unseen `val13` Same-Data PPL:**
   - Mean `val13_1x` Same-Data PPL improves over Frozen `KHL-v3` by **`≥ 1.0 PPL`** (`mean(cand) - mean(frozen) <= -1.000 PPL`), **AND**
   - Wins **`≥ 2/3` fresh seeds** against Frozen `KHL-v3` (`3/3` preferred).
2. **Gate 2 — `p3_test` Same-Data & `45s` Same-Time PPL:**
   - Mean `p3_1x` Same-Data PPL beats Frozen `KHL-v3` by **`≥ 0.5 PPL`** (`mean(cand) - mean(frozen) <= -0.500 PPL`), **AND**
   - Mean `p3_1x` `45s` Same-Time PPL does **NOT** regress (`mean(cand) - mean(frozen) <= +1.000 PPL`).
3. **Gate 3 — `4×` Context Extrapolation Stability:**
   - Mean `|Δ(4× - 1×)| <= 0.250 PPL` on Same-Data `p3_test` AND Same-Data `val13`.
4. **Gate 4 — `126K` Passcode & `C3b` Non-Regression:**
   - Mean accuracy does NOT regress by more than `1.5 pp` vs Frozen `KHL-v3` on **each** of `N=32`, `N=64`, and `C3b` (`Δ_N32 >= -1.50 pp`, `Δ_N64 >= -1.50 pp`, `Δ_C3b >= -1.50 pp`).
5. **Gate 5 — `S5 H=4` Shell Game:**
   - Maintains **`3/3` seeds `≥ 90.0%`** accuracy at `L=12`.

---

## 5. Binding Decision Rule

1. **First:** `gradcheck_p8g_fp64` MUST pass with **`TOTAL FAILED: 0`** across 100% of parameters for all 3 variants (`frozen_khl_v3`, `khl_v3_rsln_p4_swiglu`, `khl_v3_rsln_p4_sgb100`) before any training begins.
2. **Selection:**
   - If **Candidate B (`khl_v3_rsln_p4_sgb100`)** passes all 5 gates **AND** beats Candidate A (lower mean unseen `val13_1x` Same-Data PPL) → **Candidate B is the proposed `10M` model**.
   - Else if **Candidate A (`khl_v3_rsln_p4_swiglu`)** passes all 5 gates → **Candidate A is the proposed `10M` model**.
   - Else if **Candidate B** passes all 5 gates (and Candidate A missed) → **Candidate B is the proposed `10M` model**.
   - Else (**NEITHER** passes all 5 gates) → **Run Frozen `KHL-v3`** as the `10M` model.
