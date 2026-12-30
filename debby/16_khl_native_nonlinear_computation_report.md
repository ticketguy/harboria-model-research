# Doc 16 — KHL-Native Nonlinear Computation, Burden Budget & FFN Replacement Report (`v0.9 Draft`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** Stages 0 & 1A **COMPLETE**; Stage 1B (`confirm_budget`, fresh seeds `4–6` + unused `val13` books) **running Seed 6** (Section 6 holds live Seed 4–5 preview and `[PENDING STAGE 1B SEED 6 COMPLETION]` marker).  
> **Attribution:** `Anchor B` (`sloane_givens_crf`) is strictly credited to **Sloane** as an external comparison anchor; all `F1–F11` kernels and `KHL-v3` experiments are **Debby's** line.

---

## Executive Summary (Plain English)
1. **KHL does NOT depend on a giant FFN like RoPE does (Stage 0):** Removing `100%` of SwiGLU from `RoPE` collapses prose by **`+97.7 PPL`** (`150.61 → 248.32`, `4×: 330.62`). Removing `100%` of SwiGLU from `KHL-v3` costs only **`+16.6 PPL`** on Same-Data (`135.69 → 152.33`) and **beats full `KHL-v3 + SwiGLU` on 45s Same-Time CPU (`150.12` vs `156.42`, `-6.30 PPL`!)** while *improving* crowded `N=64` recall (`28.15% → 33.05%`).
2. **Correction to "FFNs are 60%+ of compute":** Exact accounting (`scripts/calc_burden_budget.py`) shows FFN share depends strongly on scale and context length — **`27.3%` total params / `34.7%` FLOPs** in `1M KHL-v3`, **`32.6%` / `39.9%`** at `10M`, and **`55.8%` / `57.7%`** at `1B` (while `RoPE` FFN FLOPs collapse to `7.1%` at `1M L=4096` and `16.4%` at `10M L=4096` because quadratic attention takes over).
3. **Stage 1A (13-way shootout) reveals a crisp math-family split:**
   - **Balanced Winner (`f2_state_gated_bilinear`):** Reading KHL's live state summary beats `SwiGLU` on **both** Books Same-Data (`134.27` vs `136.06 PPL`, `-1.79`) and every recall test (`68.2% / 32.5% / 31.3%` vs `66.8% / 31.3% / 29.8%`).
   - **Efficiency + Memory Winner (`f1_sparse_hopfield`):** Sparse `Top-k` dictionary beats `SwiGLU` by **`+11.7 / +7.0 / +6.5 pp`** on recall (`78.5% / 38.3% / 36.3%`), runs **`+9.4%` faster** (`3,927 tok/s`), cuts active decode weight bandwidth **`-12.4%`**, and beats Sloane's `Givens-CRF` on **every single metric**.
   - **Pure-prose & pure-recall specialists (honest negatives for balanced replacement):** `f11_clifford_cl3` hit **`#1` Books SD (`133.12 PPL`)** but dropped `-10.8 pp` on `N=32`; `f8_potts_attractor` (`83.3% / 40.6% / 42.4%`) and `f10_tropical_poly` (`82.7% / 43.6% / 40.2%`) dominated crowded recall but lagged badly on prose (`157.3` / `171.9 PPL`, with `f10` 8× slower).
4. **Live Stage 1B sub-budget surprise (`f1_sparse_hopfield@50`):** At **50% FFN burden (`-19.4%` params on Passcode, `-13.6%` on Books)**, `f1@50` already hit **`81.77% N=32 / 38.15% N=64 / 39.00% C3b`** (Seed 5) and **`146.67` / `val13: 144.23`** Same-Time (`4,624 tok/s`, FFN only **`13.4%`** of CPU time!). Full 3-seed confirmation awaits Seed 6.

---

## 1. Pre-Flight Verification & Timing Probe
- **Exhaustive FP64 Central-Difference Gradcheck (`eps=1e-6`, `results/gradcheck_p7d_scaled_fp64.log`):**
  - `13/13` standalone FFNs: **`0` failures** (max rel error `<= 5.81e-06`), plus exact zero-mul `f10_tropical_poly (tau=0.0)` (`1.77e-07`), `SwiGLU@0%` (`0.00e+00`), `f7 wblk=8` (`1.21e-06`).
  - `4/4` scaled sub-budget checks (`SwiGLU@50%`, `F1@50%`, `F2@50%`, `F2@25%`): **`0` failures**.
  - `16/16` integrated full-block checks (`KHL-v3` × 13 + `KHL-v3@0%` + `RoPE@100%` + `RoPE@0%`): **`0` failures**.
- **Single-run passcode timing probe (`3,000` steps @4T):** `100.4s`, `train_loss=0.5362`, `acc_n32=66.80%`, `acc_n64=31.25%`, `acc_c3b=29.82%`, `ffn_ms_per_step=9.50`. Thread check (`200` steps): `1T=13.4s` vs `4T=7.0s`.

---

## 2. Stage 0 — FFN Necessity Ablation (`KHL-v3` vs `RoPE`, 3 Seeds)
Source: `results/stage0_books_ablation.csv` (`32` rows) and `results/stage0_passcode_ablation.csv` (`24` rows).

### 2.1 1M Real Books (`p3_test`, `1x` & `4x` matched targets)
| Arch | FFN Width | SD PPL `1x` (3-seed mean ± SD) | SD PPL `4x` | ST `45s` PPL `1x` (Seed 1) | `tok/s` (SD) | FFN % Time |
|---|---:|---:|---:|---:|---:|---:|
| `khl_v3` | `100%` | **`135.69 ± 2.16`** | `135.70` | `156.42` | `3,121` | `28.1%` |
| `khl_v3` | `50%` | `141.39 ± 0.83` | `141.39` | `154.60` | `3,861` | `16.9%` |
| `khl_v3` | `25%` | `155.09 ± 3.26` | `155.08` | `165.38` | `4,227` | `9.6%` |
| `khl_v3` | **`0%`** | `152.33 ± 0.85` (`+16.64`) | `152.33` | **`150.12`** (`-6.30`!) | **`4,636`** | **`0.0%`** |
| `rope` | `100%` | `150.61 ± 2.09` | `183.20` | `163.38` | `3,938` | `41.9%` |
| `rope` | `50%` | `167.92 ± 4.56` | `203.48` | `155.02` | `5,071` | `26.6%` |
| `rope` | `25%` | `180.37 ± 1.56` | `217.53` | `156.10` | `5,753` | `16.5%` |
| `rope` | **`0%`** | `248.32 ± 7.05` (`+97.71`) | `330.62` | `194.46` (`4x: 268.97`) | `7,062` | `0.0%` |

### 2.2 126K Passcode & `C3b` Overlap (3-Seed Mean)
| Arch | FFN Width | `N=32` (± SD) | `N=64` | `C3b` | Interpretation |
|---|---:|---:|---:|---:|---|
| `khl_v3` | `100%` | `64.97 ± 7.08%` | `28.15%` | `28.71%` | Full SwiGLU slightly crowds memory |
| `khl_v3` | `50%` | `71.70 ± 1.24%` | `33.03%` | `31.82%` | Cutting FFN **helps** recall! |
| `khl_v3` | `25%` | **`72.31 ± 3.11%`** | **`33.86%`** | **`32.86%`** | Best Stage 0 recall |
| `khl_v3` | `0%` | `66.23 ± 2.25%` | `33.05%` | `30.55%` | **Falsifies `Q-FFN-1` denoising hypothesis** |
| `rope` | `100%` | `64.19 ± 51.42%` | `56.75%` | `57.25%` | Unstable (`2/3` converged) |
| `rope` | `50%` | `34.81 ± 50.71%` | `27.56%` | `28.32%` | Unstable (`1/3` converged) |
| `rope` | `25%` | `5.77 ± 0.46%` | `3.30%` | `4.95%` | `0/3` converged |
| `rope` | `0%` | **`99.91 ± 0.15%`** | **`95.03%`** | **`94.25%`** | `3/3` converged (pure attention copy!) |

**Takeaway:** `KHL-v3` **already embeds useful nonlinear computation** in its `(S_t, P_t)` recurrent + Laplace + gated-binding operator, so shrinking the FFN hurts prose far less than in RoPE — yet adding the right lightweight nonlinearity **does** improve prose significantly (`-16.6 PPL` SD, or more with `F2`/`F11`).

---

## 3. Explicit Burden Budget Audit (Scale-Dependent FFN Share)
Generated by `scripts/calc_burden_budget.py` → `results/burden_budget_summary.md` & `results/burden_budget_report.json`.  
> **Energy Telemetry Notice:** `/sys/class/powercap` (RAPL) is **absent** in this VM. Energy columns use an explicit **analytical proxy** (`0.5 pJ/FLOP + 5.0 pJ/B` L2 / `20.0 pJ/B` DRAM on BF16 active weights) — NOT direct silicon measurements.

| Scale | Arch | Total Params | Block Params | FFN % Total Params | FFN % Block Params | FFN % Total FLOPs (`L=128` / `512` / `4096`) | State @512 (KB) |
|---|---|---:|---:|---:|---:|---|---:|
| `1M` | `khl_v3` | `1,080,891` | `554,427` | `27.3%` | `53.2%` | `34.7%` / `34.7%` / `34.7%` | `49.5` |
| `1M` | `rope` | `1,018,752` | `492,288` | `28.9%` | `59.9%` | `34.4%` / `25.1%` / **`7.1%`** | `1,536.0` |
| `10M` | `khl_v3` | `16,262,102` | `9,962,070` | `32.6%` | `53.3%` | `39.9%` / `39.9%` / `39.9%` | `297.0` |
| `10M` | `rope` | `15,152,000` | `8,851,968` | `35.0%` | `60.0%` | `42.1%` / `36.6%` / **`16.4%`** | `9,216.0` |
| `1B` | `khl_v3` | `1,455,634,200` | `1,321,381,656` | `55.8%` | `61.4%` | `57.7%` / `57.7%` / `57.7%` | `24,768.0` |
| `1B` | `rope` | `1,348,601,856` | `1,214,349,312` | `60.2%` | `66.8%` | `62.7%` / `60.9%` / `48.0%` | `196,608.0` |

---

## 4. Stage 1A — 13-Way FFN Replacement Shootout (Seed 1 Screen, `±0.53%` Param-Matched)
Sources: `results/stage1_books_shootout.csv` (`26` rows), `results/stage1_passcode_c3b.csv` (`13` rows), and `results/burden_budget_summary.md`.

| FFN Operator | Group | MFLOPs/tok (`L=128`) | Active BW (KB, BF16) | Proxy E L2/DRAM (nJ/tok) | Books SD PPL | Books ST PPL | `tok/s` (FFN%) | `N=32` / `N=64` / `C3b` (%) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`f2_state_gated_bilinear`** | Wave-1A | `1.717` | `2,118.3` | `11,704 / 44,241` | **`134.27`** | `149.00` | `3,633` (`30.0%`) | `68.23 / 32.49 / 31.25` | **Stage 1B Finalist 1** |
| **`f1_sparse_hopfield`** | Wave-1A | `1.436` | `1,848.6` | `10,183 / 38,577` | `138.21` | `148.99` | **`3,927`** (`24.2%`) | **`78.52 / 38.28 / 36.33`** | **Stage 1B Finalist 2** |
| `swiglu` | Anchor-A | `1.709` | `2,111.1` | `11,664 / 44,090` | `136.06` | **`145.34`** | `3,590` (`28.0%`) | `66.80 / 31.25 / 29.82` | **Anchor A** |
| `sloane_givens_crf` | Anchor-B (Sloane) | `1.463` | `1,873.3` | `10,323 / 39,097` | `147.67` | `180.38` | `3,004` (`42.1%`) | `73.70 / 33.46 / 31.97` | **Anchor B (External)** |
| `f11_clifford_cl3` | Wave-1B | `1.720` | `2,112.6` | `11,677 / 44,126` | **`133.12`** | `152.79` | `3,306` (`31.9%`) | `55.99 / 23.57 / 26.56` | Prose-only (recall `-10.8 pp`) |
| `f4_product_key_hybrid` | Wave-1A | **`1.348`** | **`1,759.7`** | **`9,684 / 36,713`** | `147.36` | `152.97` | **`4,124`** (`20.6%`) | `70.83 / 32.75 / 33.59` | Fastest; best storage-slab template |
| `f7_pade_spectral` | Wave-1B | `1.738` | `2,122.4` | `11,736 / 44,335` | `140.30` | `186.76` | `2,700` (`48.6%`) | `70.44 / 29.56 / 33.33` | Slow CPU WHT+rational |
| `f5_polar_householder` | Wave-1A | `1.717` | `2,114.9` | `11,687 / 44,171` | `144.80` | `150.76` | `3,812` (`28.1%`) | `60.55 / 27.15 / 27.99` | Dominated by F1/F2 |
| `f8_potts_attractor` | Wave-1B | `1.758` | `2,108.7` | `11,676 / 44,066` | `157.28` | `212.90` | `2,967` (`44.1%`) | **`83.33`** / `40.56` / **`42.38`** | Recall-only (weak prose) |
| `f10_tropical_poly` | Wave-1B | `2.296` | `2,111.1` | `11,957 / 44,384` | `171.91` | `573.46` | `435` (`89.8%`) | `82.68` / **`43.55`** / `40.23` | Recall-only (8× slower LSE) |
| `f3_lista_cleanup` | Wave-1A | `2.301` | `2,111.7` | `11,963 / 44,399` | `154.39` | `275.83` | `1,739` (`66.1%`) | `55.73 / 25.98 / 24.80` | Killed (slow & weak) |
| `f6_wavelet_shrink` | Wave-1B | `1.722` | `2,115.7` | `11,694 / 44,191` | `163.86` | `227.61` | `2,542` (`51.2%`) | `52.86 / 23.18 / 23.96` | Killed |
| `f9_ginzburg_landau` | Wave-1B | `1.726` | `2,110.1` | `11,667 / 44,078` | `167.83` | `192.14` | `3,628` (`32.3%`) | `58.33 / 25.00 / 28.52` | Killed |

### Honest Analysis of the Bifurcation
- **Why sparse set-operators (`F1`, `F4`, `F8`, `F10`) dominate discrete recall:** Selecting a tiny subset (`Top-k`, Potts group argmax, or tropical `max`) prevents cross-fact interference across `32–64` overlapping bindings.
- **Why smooth multiplicative / polynomial operators (`F2`, `F11`, `SwiGLU`) dominate continuous prose:** Smooth degree-2 / Clifford products mix continuous features globally without hard routing cutoffs.
- **Note on `F10`:** Smooth LogSumExp (`tau=0.25`) spent `89.8%` of wall-time inside `expf()`. Zero-mul `tau=0.0` passed FP64 gradcheck (`1.77e-07`) and would be vastly faster if discrete recall were the sole target.

---

## 5. Expanded Mathematical Foundations Beyond `F1–F11` (`F12–F15`, Non-FFN Theory)
1. **`F12` — Bounded Orthogonal Polynomials (Chebyshev `T_n(x)`):** Replaces `x³`/`x⁴` instability with `T_n` strictly bounded on `[-1, 1]` using only `3–5` scalar coefficients/channel after per-head RMSNorm (near-zero parameter count inside consolidated blocks!).
2. **`F13` — Lightweight Phase-Modulated Trig (Not Dense Givens FFN):** Keep `sin`/`cos` out of heavy dense FFNs (where `Givens-CRF` spent `42.1%` CPU time) and apply lightweight phase shifts directly inside KHL's Laplace poles / key addressing for interference separation.
3. **`F14` — Set-Theoretic / Lattice Sparse Addressing:** Formalizes `kᵀ P_t k` as a continuous Bloom-style novelty/set-membership query, paired with Cartesian `A × B` product keys (`F4`) and `Top-k` sparse value sets (`F1`) for sub-linear active weight bandwidth.
4. **`F15` — Wafer-Aligned Block Sparsity (Lila Storage-Native):** Groups `F1`/`F4` slots into contiguous `256 KiB` NVMe tiles (`ASI_WAFER_ALIGN`) so 100B–1T models stream `<0.5%` active weights per token via `O_DIRECT` (see [Doc 21](21_lila_asi_storage_native_codesign.md)).

---

## 6. Stage 1B — Anti-Luck & Sub-Budget Confirmation (Fresh Seeds `4, 5, 6` + Unused `val13`)

> **[PENDING STAGE 1B SEED 6 COMPLETION]** — Live daemon `pid:323191` (`confirm_budget`) is finishing Seed 6 (`66` Books rows + `14` Passcode rows already recorded). Final 3-seed `mean ± SD` tables will be populated automatically right after `STAGE1B_DONE`.

**Partial Live Preview (Seeds 4 & 5 Passcode/`C3b`, Complete):**
- `f1_sparse_hopfield@50` (`101,740` params, **`-19.4%`**): s4 `76.17% / 38.54% / 33.92%` (`66.9s`), s5 **`81.77% / 38.15% / 39.00%`** (`89.2s`, `ffn_ms=3.95`!) — and on Seed 5 Books Same-Time: **`146.67` / `val13: 144.23`** (`4,624 tok/s`, FFN only `13.4%` of CPU time!).
- `f1_sparse_hopfield@100` (`126,250` params): s4 `72.53% / 32.03% / 33.07%`, s5 `80.08% / 39.91% / 38.35%`.
- `f2_state_gated_bilinear@100` (`127,486` params): s4 `72.66% / 39.06% / 37.24%`, s5 `76.69% / 33.72% / 33.72%`.
- `f2_state_gated_bilinear@50` (`102,910` params, **`-18.5%`**): s4 `79.17% / 39.52% / 37.24%`, s5 `65.89% / 27.80% / 29.17%`.
- `sloane_givens_crf@100` (`126,118` params): s4 `69.66% / 31.51% / 32.88%`, s5 `73.18% / 37.70% / 35.29%`.
- `swiglu@100` (`126,254` params): s4 `70.44% / 32.23% / 30.21%`, s5 `67.45% / 29.49% / 28.71%`.
- `swiglu@50` (`101,678` params, **`-19.5%`**): s4 `74.48% / 37.89% / 35.29%`, s5 `60.29% / 26.37% / 25.39%`.
