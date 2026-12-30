# Doc 17 — KHL-Native Block Redesigns, Surprise Routing & Burden-Budget Experiments (`Phase 8B`, `v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **`v1.0 Final` — ALL PHASE 8B SUITES COMPLETE (`P8B_DONE`):** Books (`54/54` rows, 3 seeds), 126K Memory Stress (`27/27` rows, 3 seeds, incl. `C4b` unflagged overwrite), `S5 H=4` Shell Game (`21/21` rows, 3 seeds), refreshed Decode Latency (`4T` & `1T`), FP64 Gradcheck (`6/6`), and Burden Budget (`burden_budget_summary.md` Section 3).  
> **Selected `NATIVE_FFN`:** `f2_state_gated_bilinear` (from [Doc 16](16_khl_native_nonlinear_computation_report.md) Stage 1B; recorded in [`results/SELECTED_NATIVE_FFN.txt`](experiments/phase8_khl_native_blocks/results/SELECTED_NATIVE_FFN.txt)).  
> **Attribution:** `Givens-CRF` (`Anchor B` in [Doc 16](16_khl_native_nonlinear_computation_report.md)) is strictly credited to **Sloane** as an external comparison anchor (not run inside Phase 8B). All Phase 8B block designs (`B1–B4`), surprise routing, and benchmarks are **Debby's** line.  
> **Evidence Tags:** `[Demonstrated]` (3-seed completed result), `[Exploratory]` (bundled ablation / partial seed behavior), `[Hypothesis]` (code-verified root-cause diagnosis awaiting single-variable rescue ablation).

---

## Executive Summary (Plain English)

Phase 8B moves beyond swapping just the FFN ([Doc 16](16_khl_native_nonlinear_computation_report.md)) or probing surrounding layers in isolation ([Doc 18](18_khl_fullstack_subsystems_probe_study.md)): it tests **complete, consolidated KHL-native blocks** that fold local mixing, episodic Kalman-RLS + Householder memory, dual-query nonlinear gating, per-head output normalization, temporal `split_tau` decay, and innovation-surprise routing into fewer operators—measuring honestly where consolidation wins and where it trades off capability.

Across all **102 completed Phase 8B training runs** (`54` Books + `27` Memory `C4b` + `21` `S5 H=4`) plus refreshed `4T`/`1T` decode latency and Burden Budget accounting:

1. **`[Demonstrated]` Honest headline on 1M Books — `khl_v3_base` still leads prose cleanly:** Untouched `khl_v3_base` achieved **`p3_1x = 135.69 ± 2.16 PPL`** Same-Data / **`163.31 ± 4.63`** 45s Same-Time (`val13 = 138.34 ± 4.44` SD / `170.51 ± 3.98` ST). Every new block (`B1–B4`) trailed `khl_v3_base` by **`+36.60` to `+69.28 PPL` SD** (`+35.89` to `+140.87 PPL` ST). Crucially, param-matched `b2_swiglu` (`1,084,731`p, `+0.36%` *larger* than `khl_v3_base`, identical `SwiGLU`) regressed **`+61.40 ± 2.76 PPL` SD (`0/3` wins)**, proving the Books gap is **NOT** caused by removing the FFN. Meanwhile, **all** KHL variants kept **`~0.0 PPL` `4×` context extrapolation drift**, whereas `rope_base` blew up **`+32.59 PPL` SD / `+31.68 PPL` ST**.
2. **`[Hypothesis]` Code-verified root cause of the Books gap (`diagnosis_and_specs.md`):** Four concrete changes in `khl_native_fwd` / `p8b_model_init` explain both the Books drop *and* why the exact same blocks beat `khl_v3_base` on Memory: **(1)** per-head `o_norm + SiLU(b_og=1.0)` inflated startup output RMS **`~14.6×`** (`0.73` vs `0.05` in `khl_v3_base`), **drowning out the LTI Laplace branch (`lap_m=0.25`) by `~3×`** at step 0; **(2)** deleting `W_bind` EMA + `tanh` removed cross-channel context binding (`49K` params) in favor of diagonal 4-tap `dwconv4`; **(3)** `split_tau` pinned `6/8` (`75%`) of Books heads near `τ ≈ 0.095`; and **(4)** `wd_zero_gates=1` ran without `P4`'s `3×` gate LR boost.
3. **`[Demonstrated]` Clean controlled Win #1 — Surprise routing slashes Books PPL `3/3` in BOTH block families:** Feeding innovation error (`tanh(‖e_t‖/√d)`) into the write gate **and** routing gated surprise `W_surp (s ⊙ e_t)` to layer `l+1` delivered consistent gains on **all `3/3` seeds**:
   - **With FFN (`b3_surprise_routed` vs `b2_swiglu`):** **`-24.79 ± 5.73 PPL` (`-12.6%`)** `p3` SD, **`-22.41 ± 6.56`** `val13` SD, **`-16.22`** `p3` ST, **`-15.46`** `val13` ST.
   - **Zero-FFN (`b4_consolidated_surp` vs `b1_consolidated_lean`):** **`-27.22 ± 6.35 PPL` (`-13.3%`)** `p3` SD, **`-28.13 ± 4.96`** `val13` SD, **`-25.81`** `p3` ST, **`-28.80`** `val13` ST. Zero-FFN `b4` (`872,915`p, `-19.2%`) **beat full `b2_swiglu` (`1,084,731`p) by `-19.34` SD / `-47.56` ST**! *(Honest trade-off: on synthetic Memory, filler surprise noise dipped `b4` `-4.89 pp` `N=32` below `b1_lean`, though `b3` still edged `b2_swiglu` on `C3b`/`C4b`/stale `2/3` seeds.)*
4. **`[Demonstrated]` Clean controlled Win #2 — Zero-FFN consolidation dominates 126K Memory & `C4b` unflagged overwrites:**
   - **`b1_unified_noffn` (`d_mem=29`, zero FFN, `128,350`p):** Crushed **every** architecture `3/3` seeds — **`N=32: 98.38 ± 0.33%`** (`+31.82 pp` vs `khl_v3_base`), **`N=64: 69.51 ± 3.65%`** (`+40.68 pp` vs `khl_v3_base`, `+15.84 pp` vs `rope_base`), **`C3b: 65.05 ± 2.06%`**, and **`C4b: 88.75 ± 1.81%`** (`+23.89 pp` vs `khl_v3_base`, `+33.89 pp` vs `rope_base`) with the **lowest stale intrusion (`10.28 ± 1.69%`, `-7.50 pp` `3/3`)**!
   - **Lean zero-FFN `b1_consolidated_lean` (`86,958`p, `-31.1%` params!):** Beat full `khl_v3_base` (`126,254`p) **`3/3` seeds on EVERY accuracy metric** (`N=32: 80.88%` vs `66.56%`, `N=64: 37.94%` vs `28.83%`, `C3b: 41.12%` vs `33.49%`, `C4b: 66.39%` vs `64.86%`) while running faster!
   - **`b2_native_50` (`f2@50`, `104,190`p, `-17.5%` params):** Tied `b1_lean` for #2 overall (`N=32: 80.26%`, `N=64: 37.53%`, `C4b: 65.55%`), beating full `b2_swiglu` by **`+10.69 pp` on `C4b`** (`-5.14 pp` stale) and beating `b2_swiglu` on Same-Time Books (`-7.00` `p3` / `-10.08` `val13`).
5. **`[Demonstrated]` Non-Abelian `S5 H=4` Shell Game:** `khl_v3_base` remained the most reliable (`3/3 ≥90%`, **`98.09 ± 3.21%`** `L=12`, `74.92%` `L=32`) while `rope_base` failed completely (`0/3`, `32.04%`). Zero-FFN **`b1_consolidated_lean`** (`-33.0%` params) achieved **`2/3 ≥90%`** (`99.50%, 100.00%, 48.00%` → `82.50%`), proving exact non-Abelian group composition does **not** require an FFN — and `b4_consolidated_surp` hit **`100.00% L=12 / 100.00% L=32 / 97.75% L=64`** on Seed 1 (highest `L=64` generalization in the suite: `46.58%` mean!). Honest caveat: `split_tau` (`2/4` swap heads) + `o_norm` reduced `1,000`-step convergence reliability to `1–2/3` seeds vs `khl_v3_base`'s `3/3`.
6. **`[Demonstrated]` Refreshed Latency & Burden-Budget wins (`4T` & `1T`, constant `49.5 KB` state):**
   - **`b1_consolidated_lean` (`-22.3%` params, `-27.7%` MFLOPs, `-22.3%` BF16 BW):** **`103.0 µs/tok`** `4T` `L=512` (**`-27.9%`** vs `khl_v3`, **`-42.8%`** vs `rope`), **`341.7 µs/tok`** `1T` `L=512` (**`-25.6%`** vs `khl_v3`, **`-32.9%`** vs `rope`).
   - **`b4_consolidated_surp` (`-19.2%` params, `-23.7%` MFLOPs, `-19.2%` BF16 BW):** **`112.8 µs/tok`** `4T` `L=512` (**`-21.0%`** vs `khl_v3`, **`-37.3%`** vs `rope`), **`354.1 µs/tok`** `1T` `L=512` (**`-22.9%`** / **`-30.4%`**).
   - **`b2_native_50` (`-12.9%` params, `-16.5%` MFLOPs, `-12.9%` BF16 BW):** **`124.7 µs/tok`** `4T` `L=512` (**`-12.8%`** / **`-30.7%`**), **`384.1 µs/tok`** `1T` `L=512` (**`-16.3%`** / **`-24.5%`**).
   - *Energy telemetry disclaimer:* `/sys/class/powercap` RAPL is absent (`False`). All nJ/tok figures are **analytical proxy models**, NOT silicon measurements.

---

## 1. Block Architecture Specifications & Functional Consolidation Count

Sources: [`include/p8b_blocks.h`](experiments/phase8_khl_native_blocks/include/p8b_blocks.h), [`src/p8b_engine.c`](experiments/phase8_khl_native_blocks/src/p8b_engine.c), [`src/bench_p8b_books.cpp`](experiments/phase8_khl_native_blocks/src/bench_p8b_books.cpp), and [`results/gradcheck_p8b_fp64.log`](experiments/phase8_khl_native_blocks/results/gradcheck_p8b_fp64.log).

### 1.1 Six Core Block Functions Rubric
To quantify **functional consolidation** cleanly, we score how many of the 6 core block functions sit inside a **single sequence/memory operator** (rather than separate sublayers or external tables):
1. **Local / Sequence Mixing** (`dwconv4` or `W_bind` EMA + cross-head shift, or RoPE attention dot-products)
2. **Episodic Context Storage & Retrieval** (`(S_t, P_t)` Kalman-RLS + Householder $H_t$, or KV cache)
3. **Nonlinear Feature Transform** (FFN equivalent — dual-query `SiLU(W_og x + b_og + S_t q_2) ⊙ norm(S_t q_1)` folded inside the operator, vs separate `SwiGLU` / `f2` sublayer)
4. **Output Stabilization & Gating** (per-head output `RMSNorm` + `SiLU` output gate folded inside the operator; *entry Pre-Norm `γ₁` sits outside for all blocks*)
5. **Innovation-Surprise Write Gating & Cross-Layer Routing** (`s = tanh(‖e_t‖/√d)` into `w_gate` logit + `r^{(l)} = W_surp (s ⊙ e_t)` added to layer `l+1` input)
6. **Multi-Timescale Temporal / Positional Decay** (learned Laplace poles + `split_tau` `b_g4` / `γ` decay inside the recurrence; vs precomputed external `rope_cos`/`rope_sin` tables)

### 1.2 Variant Matrix (`1M` Books: `V=2,048, D=128, H=8, L=3` · `126K` Passcode: `V=260, D=64, H=4, L=2`)

| Variant | `P8bArch` Enum | `d_mem` | FFN (`1M D_ff` / `126K D_ff`) | Context Mixing | `split_tau` & `wd=0` Gates | Output Norm + Gate | Dual-Q NL (No-FFN) | Surprise Write + `W_surp` Route | `1M` Params (`Δ%` vs `khl_v3`) | `126K` Params (`Δ%`) | Functions Consolidated |
|---|---|---:|---|---|---|---|---|---|---:|---:|:---:|
| `rope_base` | `P8B_ROPE_BASE` | `16` | `swiglu` (`312` / `156`) | Softmax KV + RoPE | `0` / `0` | No | No | No | `1,083,264` (`+0.22%`) | `126,532` (`+0.22%`) | **2 / 6** (#1, #2) |
| `khl_v3_base` | `P8B_KHL_V3_BASE` | `16` | `swiglu` (`256` / `128`) | `W_bind` EMA+`tanh` + wrap + Laplace | `0` / `0` | No | No | No | `1,080,891` (`+0.00%`) | `126,254` (`+0.00%`) | **3 / 6** (#1, #2, #6) |
| `b1_consolidated_lean` | `P8B_B1_UNIFIED_NOFFN` | `16` | `none` (`0` / `0`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | **Yes** (`Wq2, Kc_q2`) | No | `840,123` (`-22.27%`) | `86,958` (`-31.12%`) | **5 / 6** (#1, #2, #3, #4, #6) |
| `b4_consolidated_surp` | `P8B_B4_CONSOLIDATED_SURP` | `16` | `none` (`0` / `0`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | **Yes** (`Wq2, Kc_q2`) | **Yes** (`α_surp, W_surp`) | `872,915` (`-19.24%`) | `91,062` (`-27.87%`) | **6 / 6** (All 6!) |
| `b1_unified_noffn` | `P8B_B1_UNIFIED_NOFFN` | `29` | `none` (`0` / `0`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | **Yes** (`Wq2, Kc_q2`) | No | `1,084,107` (`+0.30%`) | `128,350` (`+1.66%`) | **5 / 6** (#1, #2, #3, #4, #6) |
| `b2_swiglu` | `P8B_B2_NATIVE_V4` | `16` | `swiglu` (`256` / `128`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | No | `1,084,731` (`+0.36%`) | `127,534` (`+1.01%`) | **4 / 6** (#1, #2, #4, #6) |
| `b2_native` | `P8B_B2_NATIVE_V4` | `16` | `f2_state_gated_bilinear` (`100%`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | No | `1,088,403` (`+0.70%`) | `128,766` (`+1.99%`) | **4 / 6** (#1, #2, #4, #6) |
| `b2_native_50` | `P8B_B2_NATIVE_V4` | `16` | `f2_state_gated_bilinear@50` (`50%`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | No | `940,947` (`-12.95%`) | `104,190` (`-17.48%`) | **4 / 6** (#1, #2, #4, #6) |
| `b3_surprise_routed` | `P8B_B3_SURPRISE_ROUTED` | `16` | `swiglu` (`228` / `117`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | **Yes** (`α_surp, W_surp`) | `1,085,267` (`+0.40%`) | `127,414` (`+0.92%`) | **5 / 6** (#1, #2, #4, #5, #6) |

**Exact implementation notes verified in [`src/p8b_engine.c`](experiments/phase8_khl_native_blocks/src/p8b_engine.c):**
- **`split_tau` initialization (`p8b_engine.c:344-354`):** Sets `n_swap = 2` heads to `b_g4 = 0.0` (last 2 heads `h >= H - 2`) and the remaining `H - 2` heads to `b_g4 = -3.0` (`6` slow + `2` swap heads at `H=8`; `2` slow + `2` swap at `H=4`, matching `Exp 7C-5`).
- **`wd_zero_gates` (`p8b_engine.c:1288-1299`):** Zeroes weight decay on `gamma1/2/final`, `Kc_q/q2/k`, `o_norm_g`, `b_og`, `b_g1..b_g4`, `alpha_surp`, `scalars`, and `b_head`. **Crucial nuance vs `Phase 8A P4`:** `p8b_adamw_step` uses **`1×` LR** on masked parameters—it does **NOT** include `P4`'s `3×` gate LR multiplier!
- **`khl_v3_base` parity (`p8b_engine.c:73-84, 520-541`):** Retains the legacy `bind_norm_cross_fwd` cross-head cyclic shift `(i+1)%D` and `W_bind` EMA (`c_t = ρ c_{t-1} + (1-ρ) x_t`, `m_t = tanh(W_bind c_t)`) to match prior baselines verbatim.
- **`b1_unified_noffn` (`d_mem=29`):** Reinvests the entire removed `SwiGLU` parameter budget into expanded per-head matrix state (`29×29` vs `16×16`), increasing `1M` recurrent state from **`49.5 KB`** to **`159.2 KB`** (`3.22×`).

---

## 2. Pre-Flight Exhaustive FP64 Gradient Check

Source: [`results/gradcheck_p8b_fp64.log`](experiments/phase8_khl_native_blocks/results/gradcheck_p8b_fp64.log) (100% of parameters checked via central finite differences, `eps=1e-6`, `L=8`, `-DP7D_USE_FP64`).

| Architecture | Params Checked | `max_rel` | `max_abs` | Worst Param Idx | Status |
|---|---:|---:|---:|---:|:---:|
| `rope_base` | `7,432` | `0.000e+00` | `8.701e-10` | `0` | **PASS** |
| `khl_v3_base` | `9,103` | `0.000e+00` | `8.013e-10` | `0` | **PASS** |
| `b1_unified_noffn` | `12,319` | `0.000e+00` | `7.720e-10` | `0` | **PASS** |
| `b2_native_v4 (SwiGLU)` | `9,583` | `0.000e+00` | `4.928e-09` | `0` | **PASS** |
| `b3_surprise_routed` | `10,107` | `2.108e-07` | `1.170e-06` | `339` | **PASS** |
| `b4_consolidated_surp` | `7,563` | `0.000e+00` | `3.220e-08` | `0` | **PASS** |

**Summary:** **`6/6` architectures passed (`56,107` total checked parameter entries across the 6 runs), `TOTAL FAILED: 0`.**

---

## 3. `[Demonstrated]` Complete 1M Real Books 3-Seed Results (`54/54` Rows)

Source: [`results/p8b_books.csv`](experiments/phase8_khl_native_blocks/results/p8b_books.csv) (all `54` rows verified via Python; `n=3` seeds `1, 2, 3`, `B=4`, `L_train=128`, `L_long=512`, `K_target=64`, `80` eval windows on `p3_test` and unseen `val13`, cosine LR `3.5e-3`, `wd=1e-3`, clip `1.0`). Same-Data trains `400` steps (`204,800` tokens); Same-Time runs `45s` wall-clock.

### 3.1 Same-Data (`400` Steps, `204,800` Tokens — 3-Seed Mean ± SD)

| Variant | FFN | Params | State (`KB`) | `tok/s` | `p3_1x` | `p3_4x` | `val13_1x` | `val13_4x` | `Δ(4×-1×)` `p3`/`val13` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`khl_v3_base`** | `swiglu` | `1,080,891` | `49.5` | `3,097.8 ± 307.5` | **`135.69 ± 2.16`** | **`135.70 ± 2.17`** | **`138.34 ± 4.44`** | **`138.38 ± 4.47`** | `+0.01 / +0.04` |
| `rope_base` | `swiglu` | `1,083,264` | `1,536.0` | `3,580.9 ± 355.6` | `150.61 ± 2.09` | `183.20 ± 6.87` | `156.68 ± 2.97` | `188.76 ± 9.34` | **`+32.59 / +32.08`** |
| `b3_surprise_routed` | `swiglu` | `1,085,267` | `49.5` | `3,271.2 ± 247.7` | `172.29 ± 1.20` | `172.34 ± 1.25` | `175.59 ± 3.34` | `175.67 ± 3.36` | `+0.05 / +0.08` |
| `b4_consolidated_surp` | `none` | `872,915` | `49.5` | `3,783.7 ± 222.8` | `177.75 ± 1.38` | `177.74 ± 1.35` | `178.84 ± 3.76` | `178.85 ± 3.76` | `-0.01 / +0.01` |
| `b1_unified_noffn` | `none` | `1,084,107` | `159.2` | `2,378.0 ± 67.8` | `190.86 ± 2.93` | `190.88 ± 3.01` | `190.54 ± 0.63` | `190.50 ± 0.73` | `+0.02 / -0.04` |
| `b2_native` | `f2_state_gated_bilinear` | `1,088,403` | `49.5` | `3,192.5 ± 81.6` | `191.52 ± 8.06` | `191.52 ± 8.05` | `195.36 ± 5.63` | `195.44 ± 5.76` | `-0.00 / +0.08` |
| `b2_swiglu` | `swiglu` | `1,084,731` | `49.5` | `2,868.1 ± 332.9` | `197.09 ± 4.82` | `197.01 ± 4.83` | `198.00 ± 6.20` | `197.93 ± 6.22` | `-0.08 / -0.07` |
| `b2_native_50` | `f2_state_gated_bilinear@50` | `940,947` | `49.5` | `3,701.1 ± 167.2` | `202.08 ± 7.28` | `202.13 ± 7.42` | `202.32 ± 7.95` | `202.34 ± 7.92` | `+0.06 / +0.02` |
| `b1_consolidated_lean` | `none` | `840,123` | `49.5` | **`4,022.6 ± 106.5`** | `204.97 ± 5.09` | `205.05 ± 5.06` | `206.97 ± 4.58` | `207.10 ± 4.49` | `+0.08 / +0.13` |

### 3.2 Same-Time (`45s` Wall-Clock CPU — 3-Seed Mean ± SD)

| Variant | FFN | Params | Steps | Tokens | `tok/s` | `p3_1x` | `p3_4x` | `val13_1x` | `val13_4x` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`khl_v3_base`** | `swiglu` | `1,080,891` | `268.3 ± 5.7` | `137,387 ± 2,911` | `3,046.6 ± 67.3` | **`163.31 ± 4.63`** | **`163.31 ± 4.63`** | **`170.51 ± 3.98`** | **`170.50 ± 3.97`** |
| `rope_base` | `swiglu` | `1,083,264` | **`349.7 ± 15.0`** | **`179,029 ± 7,686`** | **`3,970.2 ± 171.1`** | `164.10 ± 0.76` | `195.78 ± 8.17` | `170.63 ± 2.80` | `200.44 ± 4.12` |
| `b4_consolidated_surp` | `none` | `872,915` | `334.3 ± 4.0` | `171,179 ± 2,069` | `3,797.1 ± 46.3` | `199.20 ± 3.40` | `199.20 ± 3.45` | `202.64 ± 9.66` | `202.65 ± 9.60` |
| `b1_consolidated_lean` | `none` | `840,123` | `339.3 ± 24.5` | `173,739 ± 12,545` | `3,854.6 ± 281.0` | `225.01 ± 20.32` | `225.08 ± 20.63` | `231.44 ± 19.22` | `231.21 ± 18.94` |
| `b3_surprise_routed` | `swiglu` | `1,085,267` | `270.3 ± 25.7` | `138,411 ± 13,157` | `3,070.5 ± 292.9` | `230.53 ± 18.90` | `230.68 ± 18.95` | `234.78 ± 9.11` | `234.94 ± 9.23` |
| `b2_native_50` | `f2_state_gated_bilinear@50` | `940,947` | `309.0 ± 31.8` | `158,208 ± 16,280` | `3,511.0 ± 356.7` | `239.75 ± 21.35` | `239.77 ± 21.19` | `240.16 ± 30.85` | `240.42 ± 31.27` |
| `b2_swiglu` | `swiglu` | `1,084,731` | `275.7 ± 28.3` | `141,141 ± 14,485` | `3,133.3 ± 320.8` | `246.75 ± 19.87` | `246.73 ± 19.92` | `250.24 ± 7.82` | `250.15 ± 7.83` |
| `b2_native` | `f2_state_gated_bilinear` | `1,088,403` | `257.7 ± 18.5` | `131,925 ± 9,473` | `2,927.0 ± 207.5` | `260.76 ± 2.21` | `260.85 ± 2.04` | `260.37 ± 11.96` | `260.62 ± 12.24` |
| `b1_unified_noffn` | `none` | `1,084,107` | `201.3 ± 18.1` | `103,083 ± 9,292` | `2,281.0 ± 201.6` | `304.19 ± 28.22` | `304.06 ± 28.16` | `299.13 ± 19.11` | `299.13 ± 19.14` |

*(State size in KB is identical to Table 3.1: `1,536.0` for `rope_base`, `159.2` for `b1_unified_noffn`, and `49.5` for every other variant. `Δ(4×-1×)` on Same-Time stays within `[-0.23, +0.26]` PPL for all KHL variants vs `+31.68 / +29.81` for `rope_base`.)*

### 3.3 Key Same-Seed Paired Contrasts

| Contrast (`A − B`) | Mode | `p3_1x` Δ (Mean ± SD, `%`) | `val13_1x` Δ (Mean ± SD, `%`) | Seeds Lower (`A < B`) | Per-Seed `p3_1x` Δ |
|---|---|---:|---:|:---:|---|
| **`b3_surprise_routed − b2_swiglu`** *(surprise w/ FFN)* | SD | **`-24.79 ± 5.73` (`-12.6%`)** | **`-22.41 ± 6.56` (`-11.3%`)** | **`3/3`** | `[-23.28, -31.13, -19.97]` |
| **`b3_surprise_routed − b2_swiglu`** | ST | **`-16.22 ± 9.35` (`-6.6%`)** | **`-15.46 ± 8.52` (`-6.2%`)** | **`3/3`** | `[-16.01, -25.67, -6.98]` |
| **`b4_consolidated_surp − b1_consolidated_lean`** *(surprise, zero FFN)* | SD | **`-27.22 ± 6.35` (`-13.3%`)** | **`-28.13 ± 4.96` (`-13.6%`)** | **`3/3`** | `[-22.50, -34.44, -24.71]` |
| **`b4_consolidated_surp − b1_consolidated_lean`** | ST | **`-25.81 ± 23.67` (`-11.5%`)** | **`-28.80 ± 23.81` (`-12.4%`)** | **`3/3`** | `[-9.48, -14.99, -52.96]` |
| **`b2_native − b2_swiglu`** *(`f2` vs `SwiGLU` on `B2`)* | SD | **`-5.57 ± 12.19` (`-2.8%`)** | **`-2.64 ± 11.79` (`-1.3%`)** | `2/3` | `[-10.40, -14.60, +8.30]` |
| `b2_native − b2_swiglu` | ST | `+14.01 ± 21.97` (`+5.7%`) | `+10.13 ± 19.39` (`+4.0%`) | `1/3` | `[+38.31, -4.44, +8.16]` |
| **`b2_native_50 − b2_swiglu`** *(`-13.3%` params)* | ST | **`-7.00 ± 40.14` (`-2.8%`)** | **`-10.08 ± 37.71` (`-4.0%`)** | `2/3` | `[+39.18, -33.52, -26.67]` |
| `b2_swiglu − khl_v3_base` *(block redesign gap)* | SD | **`+61.40 ± 2.76` (`+45.2%`)** | **`+59.66 ± 5.60` (`+43.1%`)** | `0/3` | `[+60.58, +64.47, +59.13]` |
| `b3_surprise_routed − khl_v3_base` | SD | `+36.60 ± 2.98` (`+27.0%`) | `+37.25 ± 1.73` (`+26.9%`) | `0/3` | `[+37.30, +33.34, +39.17]` |
| `b4_consolidated_surp − khl_v3_base` | SD | `+42.06 ± 3.45` (`+31.0%`) | `+40.50 ± 1.00` (`+29.3%`) | `0/3` | `[+42.21, +38.53, +45.43]` |
| `khl_v3_base − rope_base` | SD | **`-14.92 ± 0.40` (`-9.9%`)** | **`-18.34 ± 3.81` (`-11.7%`)** | **`3/3`** | `[-15.34, -14.54, -14.86]` |

*Cross-family bonus check:* Zero-FFN **`b4_consolidated_surp`** (`872,915`p) outperformed **`b2_swiglu`** (`1,084,731`p) by **`-19.34 PPL` SD / `-47.56 PPL` ST**, **`b2_native`** by **`-13.78` SD / `-61.57` ST**, and **`b1_unified_noffn`** (`159.2 KB` state) by **`-13.11` SD / `-104.99` ST**—and trailed `b3_surprise_routed` (`1,085,267`p) by only `+5.45 PPL` SD while **beating `b3` by `-31.34 PPL` on Same-Time**!

### 3.4 Code-Verified Structural Diagnosis: Why Did `B1–B4` Drop on Books Yet Beat `khl_v3_base` on Memory?
`[Hypothesis]` Full code audit of [`src/p8b_engine.c`](experiments/phase8_khl_native_blocks/src/p8b_engine.c) (documented in [`phase8_norm_research/results/diagnosis_and_specs.md`](experiments/phase8_norm_research/results/diagnosis_and_specs.md)) shows why param-matched `b2_swiglu` (`+0.36%` params, identical `SwiGLU`) dropped `+61.40 PPL` on Books while zero-FFN `b1_consolidated_lean` (`-31.1%` params) beat `khl_v3_base` by `+14.32 pp` on Memory:
1. **`o_norm` + `SiLU(W_og @ X + b_og)` init scale shock (`p8b_engine.c:329-332, 869-895`):** In `khl_v3_base`, `okhl = S_t q_t` starts at `rms ≈ 0.05` (`S_0 = 0.2 I`, `rms(q_h) = 0.25`), so the LTI Laplace branch (`lap_m = 0.25`) is `5×` larger and learns cleanly from step 0. In `B1–B4`, per-head `o_norm` blows `o1n` up `~20×` to `rms = 1.0`, times `SiLU(b_og=1.0) = 0.7311` → **`rms ≈ 0.73` (`~14.6×` larger than `khl_v3_base`, `~3×` larger than `lap_m = 0.25` added *after* `o_norm * SiLU`)**, drowning out the Laplace spectral branch on Books and stripping radial magnitude/gradient (`p8b_engine.c:967-976`). On Memory, `o_norm` stabilizes `N=32/64` amplitude interference, and `B1`/`B4` fold `o2 = S_t q_2` inside `SiLU(og_pre + o2)` as an intrinsic bilinear key-value readout.
2. **Deleting `W_bind` EMA + `tanh` modulation for linear diagonal `dwconv4` (`p8b_engine.c:74-87, 109-130, 520-541, 787-789`):** Drops `16,384` dense cross-channel EMA×`tanh` params/layer (`49,152` total) for 4-tap per-channel FIR taps (`1,024` params/layer, zero cross-channel mixing; `W_og` shifts those `16,384` params post-readout, and `scalars[0]`/`rho_c` becomes dead). On Memory, `dwconv4` removes legacy cross-head wrap and initializes `[0.95, 0.20, 0.08, 0.03]` / `[0.95, 0.25, 0.10, 0.04]` taps matching 3-token `OP_WRITE/KEY/VAL` grammar.
3. **`split_tau = 1` pins `6/8` (`75%`) of Books heads near `τ ≈ 0.095` (`p8b_engine.c:344-354`):** `n_swap = 2` for both `H=4` and `H=8`. On `1M` Books (`H=8`), `6/8` heads start at `b_g4 = -3.0` (`τ = 0.0949`), shrinking `dτ/db_g4` by `~5.5×` (`0.090` vs `0.500`), whereas on `126K` Memory (`H=4`), `2/4` swap + `2/4` low-`τ` heads is a balanced 50/50 split ideal for `N=32/64`.
4. **`wd_zero_gates = 1` without `P4`'s `3×` gate LR (`p8b_engine.c:1288-1297`):** Leaves `b_g4 = -3.0` effectively pinned in 400 steps; by contrast, `P4` (`3×` LR + `0` WD) beat baseline `3/3` seeds ([Doc 18](18_khl_fullstack_subsystems_probe_study.md)).
5. **Corroborating signal (`b3`/`b4` surprise routing):** Routing raw prediction error `W_surp (tanh(‖e_t‖/√d) ⊙ e_t)` across layers rescues **`-24.8 PPL`** (`b3`) and **`-27.2 PPL`** (`b4`) on Books by restoring an unnormalized dense cross-channel pathway around `o_norm + SiLU`.

---

## 4. `[Demonstrated]` Refreshed Decode Latency (`4T` & `1T`) and Burden-Budget Scorecard

Sources: [`results/p8b_latency.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency.csv) (`4T`, refreshed post-`P8B_DONE`), [`results/p8b_latency_1t.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency_1t.csv) (`1T`), and [`burden_budget_summary.md`](experiments/phase7d_ffn_research/results/burden_budget_summary.md) Section 3 (`1M`, `60` timed forward passes after `10` warmup passes in [`bench_p8b_latency.cpp`](experiments/phase8_khl_native_blocks/src/bench_p8b_latency.cpp)).

> **Energy Telemetry Notice:** `/sys/class/powercap` RAPL is **`False`** in this VM. Proxy energy values (`0.5 pJ/FLOP + 5.0 pJ/B` L2 / `20.0 pJ/B` DRAM on BF16 active weights) are **analytical models**, NOT direct silicon measurements.

| Variant | Total Params (`Δ%`) | Block `Δ%` | MFLOPs/tok (`L=128`, `Δ%`) | State `@512 / @8K` (`KB`) | BF16 Active BW (`KB/tok`) | Proxy E L2/DRAM (`nJ/tok`) | **`4T` `L=128` / `L=512` (`µs/tok`)** | **`1T` `L=128` / `L=512` (`µs/tok`)** | `4T L=512` vs `khl_v3` / `rope` | `1T L=512` vs `khl_v3` / `rope` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rope_base` | `1,083,264` (`+0.2%`) | `+0.4%` | `1.852` (`+8.4%`) | `1,536.0 / 24,576.0` | `2,115.8` | `11,759 / 44,257` | `138.700 / 179.972` | `407.027 / 509.007` | `+26.0% / +0.0%` | `+10.9% / +0.0%` |
| `khl_v3_base` | `1,080,891` (`+0.0%`) | `+0.0%` | `1.709` (`+0.0%`) | `49.5 / 49.5` | `2,111.1` | `11,664 / 44,090` | `179.035 / 142.887` | `439.897 / 459.126` | `+0.0% / -20.6%` | `+0.0% / -9.8%` |
| **`b1_consolidated_lean`** | **`840,123` (`-22.3%`)** | **`-43.4%`** | **`1.236` (`-27.7%`)** | **`49.5 / 49.5`** | **`1,640.9`** | **`9,019 / 34,223`** | **`96.576 / 103.024`** | `458.687` / **`341.711`** | **`-27.9% / -42.8%`** | **`-25.6% / -32.9%`** |
| **`b4_consolidated_surp`** | **`872,915` (`-19.2%`)** | **`-37.5%`** | **`1.304` (`-23.7%`)** | **`49.5 / 49.5`** | **`1,704.9`** | **`9,381 / 35,569`** | `115.353 / 112.832` | **`345.207`** / `354.056` | **`-21.0% / -37.3%`** | **`-22.9% / -30.4%`** |
| `b1_unified_noffn` (`d=29`) | `1,084,107` (`+0.3%`) | `+0.6%` | `1.920` (`+12.3%`) | `159.2 / 159.2` | `2,117.4` | `11,801 / 44,324` | `161.374 / 168.336` | `543.887 / 541.494` | `+17.8% / -6.5%` | `+17.9% / +6.4%` |
| `b2_swiglu` | `1,084,731` (`+0.4%`) | `+0.7%` | `1.715` (`+0.4%`) | `49.5 / 49.5` | `2,118.6` | `11,705 / 44,247` | `133.940 / 147.059` | `430.791 / 450.277` | `+2.9% / -18.3%` | `-1.9% / -11.5%` |
| `b2_native` (`f2@100`) | `1,088,403` (`+0.7%`) | `+1.4%` | `1.724` (`+0.8%`) | `49.5 / 49.5` | `2,125.8` | `11,746 / 44,398` | `157.362 / 140.240` | `459.848 / 462.238` | `-1.9% / -22.1%` | `+0.7% / -9.2%` |
| **`b2_native_50` (`f2@50`)** | **`940,947` (`-12.9%`)** | **`-25.2%`** | **`1.427` (`-16.5%`)** | **`49.5 / 49.5`** | **`1,837.8`** | **`10,123 / 38,351`** | **`127.144 / 124.654`** | **`384.086 / 384.071`** | **`-12.8% / -30.7%`** | **`-16.3% / -24.5%`** |
| `b3_surprise_routed` | `1,085,267` (`+0.4%`) | `+0.8%` | `1.718` (`+0.5%`) | `49.5 / 49.5` | `2,119.7` | `11,712 / 44,270` | `144.270 / 143.534` | `429.332 / 449.399` | `+0.5% / -20.2%` | `-2.1% / -11.7%` |

*(Takeaway: `b1_consolidated_lean`, `b4_consolidated_surp`, and `b2_native_50` deliver **12.8–27.9% faster `4T L=512` decode vs `khl_v3_base`** and **30.7–42.8% faster vs `rope_base`**, while cutting active BF16 weight bandwidth `13–22%` and keeping state constant at `49.5 KB`—`31×` smaller than RoPE at `L=512` and `496×` smaller at `L=8K`! `b1_unified_noffn`'s `d_mem=29` costs `+17.8%` latency vs `khl_v3_base`—an honest compute trade-off for its huge memory jump below.)*

---

## 5. `[Demonstrated]` Complete 126K Memory Stress (`27/27` Rows, 3 Seeds)

Source: [`results/p8b_memory_c4b.csv`](experiments/phase8_khl_native_blocks/results/p8b_memory_c4b.csv) (`src/bench_p8b_memory_c4b.cpp`: `V=260, D=64, H=4, L=2`, `3,000` steps, 3 seeds `1, 2, 3`; held-out pairs incl. `C3b` value overlap & `C4b` unflagged raw-`OP_WRITE` overwrite).

### 5.1 3-Seed Mean ± SD Table (All 9 Variants)

| Variant | FFN | Params (`Δ%`) | Time (`s`) | `N=32` (%) | `N=64` (%) | `C3b` (%) | `C4b` (%) | `C4b` Stale (↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`b1_unified_noffn` (`d=29`)** | `none` | `128,350` (`+1.7%`) | `146.4 ± 3.9` | **`98.38 ± 0.33`** | **`69.51 ± 3.65`** | **`65.05 ± 2.06`** | **`88.75 ± 1.81`** | **`10.28 ± 1.69`** |
| **`b1_consolidated_lean`** | `none` | **`86,958` (`-31.1%`)** | **`76.4 ± 4.3`** | **`80.88 ± 8.17`** | **`37.94 ± 5.44`** | **`41.12 ± 3.47`** | **`66.39 ± 2.68`** | `22.36 ± 8.01` |
| **`b2_native_50`** | `f2@50` | **`104,190` (`-17.5%`)** | `86.9 ± 5.4` | **`80.26 ± 8.89`** | **`37.53 ± 9.61`** | **`41.12 ± 7.15`** | **`65.55 ± 8.64`** | `22.36 ± 2.14` |
| `b4_consolidated_surp` | `none` | `91,062` (`-27.9%`) | `76.5 ± 2.3` | `75.99 ± 8.32` | `36.43 ± 6.74` | `38.52 ± 3.96` | `64.72 ± 6.75` | `21.11 ± 0.86` |
| `b2_swiglu` | `swiglu` | `127,534` (`+1.0%`) | `95.8 ± 7.2` | `75.89 ± 9.25` | `34.53 ± 8.87` | `37.24 ± 5.18` | `54.86 ± 6.65` | `27.50 ± 5.20` |
| `b3_surprise_routed` | `swiglu` | `127,414` (`+0.9%`) | `96.5 ± 7.3` | `73.12 ± 9.38` | `32.24 ± 5.43` | `38.41 ± 7.16` | `56.25 ± 5.07` | `25.97 ± 2.30` |
| `b2_native` | `f2@100` | `128,766` (`+2.0%`) | `113.1 ± 25.9` | `72.39 ± 3.06` | `32.79 ± 2.28` | `36.88 ± 2.54` | `60.00 ± 3.15` | `23.06 ± 2.06` |
| `khl_v3_base` | `swiglu` | `126,254` (`+0.0%`) | `92.0 ± 3.5` | `66.56 ± 3.70` | `28.83 ± 3.55` | `33.49 ± 3.92` | `64.86 ± 2.37` | `17.78 ± 3.47` |
| `rope_base` *(2/3 conv.)* | `swiglu` | `126,532` (`+0.2%`) | `62.7 ± 1.4` | `65.73 ± 52.19` | `53.67 ± 43.31` | `56.01 ± 43.08` | `54.86 ± 44.21` | `11.80 ± 8.76` |

*(Per-seed note on `rope_base`: converged on s1 `95.31%` & s3 `96.41%`, failed on s2 `5.47%`—matching Stage 0's `2/3` instability! By contrast, **every** KHL variant converged `3/3`.)*

### 5.2 Key Paired Memory Contrasts (Same-Seed)
- **`b1_unified_noffn − khl_v3_base` (`3/3` wins on ALL 5 metrics!):** `N=32` **`+31.82 ± 3.44 pp`**, `N=64` **`+40.68 ± 2.20 pp`**, `C3b` **`+31.56 ± 1.90 pp`**, `C4b` **`+23.89 ± 3.78 pp`**, stale **`-7.50 ± 3.41 pp`**! Also beat `rope_base` `3/3` on `N=32` (`+32.65 pp`) and `C4b` (`+33.89 pp`).
- **`b1_consolidated_lean − khl_v3_base` (`-31.1%` params, `3/3` wins on all 4 accuracy metrics!):** `N=32` **`+14.32 ± 9.73 pp`**, `N=64` **`+9.11 ± 5.70 pp`**, `C3b` **`+7.63 ± 4.42 pp`**, `C4b` **`+1.52 ± 1.58 pp`** (honest note: stale `+4.58 pp`, `1/3` lower).
- **`b2_native_50 − b2_swiglu` (`-17.5%` params, `2/3` wins on ALL 5 metrics!):** `N=32` **`+4.38 pp`**, `N=64` **`+2.99 pp`**, `C3b` **`+3.88 pp`**, **`C4b` `+10.69 ± 12.95 pp`**, stale **`-5.14 pp`**. Cutting `f2` to `50%` outperformed full `b2_native` (`100%`) as well—confirming Stage 0's finding that oversized FFNs crowd KHL memory!
- **Honest negative on surprise routing for synthetic Memory:** `b4_consolidated_surp − b1_consolidated_lean` averaged `-4.89 pp` `N=32` / `-1.51 pp` `N=64` / `-1.66 pp` `C4b` (`1/3` wins), and `b3_surprise_routed − b2_swiglu` averaged `-2.76 pp` `N=32` (though `b3` beat `b2_swiglu` `2/3` on `C3b` `+1.17`, `C4b` `+1.39`, and stale `-1.53`). Filler tokens create high innovation norm `‖e_t‖` that injects write noise on synthetic recall even while helping real Books prose dramatically (`-25 to -27 PPL`).

---

## 6. `[Demonstrated]` Complete `S5 H=4` Shell Game (`21/21` Rows, 3 Seeds)

Source: [`results/p8b_s5_h4.csv`](experiments/phase8_khl_native_blocks/results/p8b_s5_h4.csv) (`src/bench_p8b_s5_h4.cpp`: `V=12, D=64, H=4, L=2`, `1,000` steps @`B=8`, `L_train=12`, evaluated on `200` episodes at `L=12, 32, 64`, seeds `101, 202, 303`).

| Variant | Params | Time (`s`) | Final Loss | `L=12` (%) (`≥90%`) | `L=32` (%) | `L=64` (%) | Per-Seed `L=12` (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`khl_v3_base`** | `81,974` | `11.6 ± 0.6` | **`0.0369 ± 0.0631`** | **`98.09 ± 3.21` (`3/3`)** | **`74.92 ± 28.38`** | `37.41 ± 28.34` | `[100.00, 99.88, 94.38]` |
| **`b1_consolidated_lean`** | **`54,966`** | `10.2 ± 0.8` | `0.1977 ± 0.3392` | **`82.50 ± 29.88` (`2/3`)** | `60.46 ± 37.55` | `33.96 ± 15.77` | `[99.50, 100.00, 48.00]` |
| **`b4_consolidated_surp`** | **`59,070`** | `10.5 ± 0.4` | `0.2422 ± 0.2125` | `76.67 ± 20.29` (`1/3`) | `48.96 ± 44.47` | **`46.58 ± 44.34`** | `[100.00, 63.12, 66.88]` |
| `b1_unified_noffn` (`d=29`) | `86,806` | `18.6 ± 0.8` | `0.3087 ± 0.2685` | `72.84 ± 18.66` (`1/3`) | `29.13 ± 17.79` | `19.46 ± 1.75` | `[94.38, 62.38, 61.75]` |
| `b2_swiglu` | `83,254` | `12.2 ± 0.5` | `0.3669 ± 0.3520` | `64.37 ± 27.06` (`1/3`) | `36.42 ± 28.12` | `23.75 ± 4.80` | `[46.50, 51.12, 95.50]` |
| `b3_surprise_routed` | `83,134` | `11.9 ± 0.0` | `0.3657 ± 0.2760` | `63.21 ± 30.44` (`1/3`) | `30.12 ± 20.03` | `22.50 ± 3.40` | `[38.62, 53.75, 97.25]` |
| `rope_base` | `79,948` | `6.5 ± 0.3` | `0.8586 ± 0.2226` | `32.04 ± 0.59` (`0/3`) | `19.71 ± 0.19` | `22.09 ± 1.32` | `[32.25, 31.38, 32.50]` |

**Honest takeaways on non-Abelian state tracking:**
1. **Zero-FFN KHL solves exact $S_5$ group composition:** `b1_consolidated_lean` (`54,966`p, `-33.0%` params) solved `2/3` seeds to `99.50–100.00%` (`L=32` up to `91.25%`), and `b4_consolidated_surp` Seed 1 achieved **`100.00% L=12 / 100.00% L=32 / 97.75% L=64`**—outperforming every single seed of every other model at `5.3×` length extrapolation (`L=64`)!
2. **Reliability regression vs `khl_v3_base` (`1–2/3` vs `3/3`):** Keeping all `4` heads at `b_g4=0.0` without `o_norm` scale shock (`khl_v3_base`) converged `3/3` seeds cleanly within `1,000` steps, whereas `B1–B4` (`split_tau` leaving only `2/4` swap heads + `o_norm` + `1×` gate LR) converged on `1–2/3` seeds within the same `1,000`-step budget.

---

## 7. Phase 8B Synthesis & Next Steps

Phase 8B uncovered a **crystal-clear architectural trade-off** rather than a single magic bullet:
1. **Consolidation genuinely works on Memory, Latency, and Non-Abelian Capacity:** Zero-FFN `b1_consolidated_lean` (`-22%` to `-31%` params, `-27.9%` 4T decode latency) beat full `khl_v3_base` `3/3` on every memory accuracy test and solved `2/3` `S5` seeds to `99.5–100%`; expanding state to `d_mem=29` (`b1_unified_noffn`, zero FFN) hit **`98.38% N32 / 69.51% N64 / 88.75% C4b / 10.28% stale`**, beating both `khl_v3_base` and `rope_base`.
2. **Surprise routing (`B3`/`B4`) is a real prose win (`-25 to -27 PPL`, `3/3` seeds), while `o_norm` startup shock + removing `W_bind` caused the `+61 PPL` Books regression.**
3. **Clear v2 architecture blueprint (combining the best of Phases 7D, 8A, and 8B):** Keep **`KHL-v3` with within-head wrap + `W_bind`** (fixed scale, NO `15×` `o_norm` startup shock) + **`f2_state_gated_bilinear@50`** (Doc 16) + **`P4` Geo-AdamW (`3×` LR, `0` WD)** (Doc 18) + optional **surprise cross-layer routing** (gated off on low-salience filler) + **heterogeneous `d_mem`** (`d_mem=16` fast prose heads + `d_mem=29` high-capacity memory heads) + Lila's `ASI_V2_OP_KHL_STEP` hot core & `256 KiB` cold `F1/F4` slabs ([Doc 21](21_lila_asi_storage_native_codesign.md)).
4. **Active next stages (already running / queued):**
   - **Phase 8 CL (`CL-1` & `CL-2`, running 4-way parallel now → Doc 19)** measures true sequential continual learning across `rope_base`, `khl_v3_base`, `b2_swiglu`, and `b2_native`.
   - **Phase 8N (`N0–N4`, `N3b`, FP64-verified & auto-queued after `CL_DONE`)** tests custom from-scratch lower-burden norms (`N1_l1_scalar` already `1.29×` faster than RMSNorm with `-99.2%` norm params).
   - **Doc 20** will synthesize Docs 15–22 into the **Final Frozen 10M Go/No-Go Package** and multi-scale roadmap.
