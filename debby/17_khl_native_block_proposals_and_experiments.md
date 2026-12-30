# Doc 17 — KHL-Native Block Redesigns, Surprise Routing & Burden-Budget Experiments (`Phase 8B`, `v0.9 Draft`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **`v0.9 Draft`** — **Books (`54/54` rows, 3 seeds), Decode Latency (`4T` & `1T`), FP64 Gradcheck, and Burden Budget COMPLETE.** 126K Memory Stress (`N32/N64/C3b/C4b`) and `S5 H=4` Shell Game are **`[PENDING P8B_DONE]`** (partial live Seed 1 preview included in Section 5, clearly marked incomplete).  
> **Selected `NATIVE_FFN`:** `f2_state_gated_bilinear` (from [Doc 16](16_khl_native_nonlinear_computation_report.md) Stage 1B; recorded in [`results/SELECTED_NATIVE_FFN.txt`](experiments/phase8_khl_native_blocks/results/SELECTED_NATIVE_FFN.txt)).  
> **Attribution:** `Givens-CRF` (`Anchor B` in [Doc 16](16_khl_native_nonlinear_computation_report.md)) is strictly credited to **Sloane** as an external comparison anchor (not run inside Phase 8B). All Phase 8B block designs (`B1–B4`), surprise routing, and benchmarks are **Debby's** line.  
> **Evidence Tags:** `[Demonstrated]` (3-seed completed result), `[Exploratory]` (partial/live preview or bundled ablation), `[Hypothesis]` (diagnosis awaiting isolated test), `[Pending]` (queued / running).

---

## Executive Summary (Plain English)

Phase 8B moves beyond swapping just the FFN ([Doc 16](16_khl_native_nonlinear_computation_report.md)) or probing surrounding layers in isolation ([Doc 18](18_khl_fullstack_subsystems_probe_study.md)): it tests **complete, consolidated KHL-native Transformer blocks** that fold local mixing, episodic Kalman-RLS + Householder memory, dual-query nonlinear gating, per-head output normalization, temporal `split_tau` decay, and innovation-surprise routing into a single operator—targeting lower parameter count, fewer FLOPs, lower active weight bandwidth, and faster decode latency.

Across all **54 completed 1M Real Books runs** (`9` variants × `2` modes × `3` seeds, [`p8b_books.csv`](experiments/phase8_khl_native_blocks/results/p8b_books.csv)) plus **4T and 1T decode benchmarks** ([`p8b_latency.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency.csv), [`p8b_latency_1t.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency_1t.csv)) and **Burden Budget accounting** ([`burden_budget_summary.md`](experiments/phase7d_ffn_research/results/burden_budget_summary.md) Section 3):

1. **`[Demonstrated]` Honest headline — `khl_v3_base` still leads 1M Books by a large margin:** Untouched `khl_v3_base` achieved **`p3_1x = 135.69 ± 2.16 PPL`** Same-Data / **`163.31 ± 4.63`** 45s Same-Time (`val13 = 138.34 ± 4.44` SD / `170.51 ± 3.98` ST). Every new block (`B1–B4`) trailed `khl_v3_base` by **`+36.60` to `+69.28 PPL` SD** (`+35.89` to `+140.87 PPL` ST). Crucially, param-matched `b2_swiglu` (`1,084,731`p, `+0.36%` *larger* than `khl_v3_base`) regressed **`+61.40 ± 2.76 PPL` SD (`0/3` wins)**, proving the regression is **architectural**—not a parameter shortage. Meanwhile, **all** KHL variants (`khl_v3_base` and `B1–B4`) maintained **`~0.0 PPL` `4×` context extrapolation drift** (`Δ(4×-1×) ∈ [-0.13, +0.15]`), whereas `rope_base` blew up **`+32.59 PPL` SD / `+31.68 PPL` ST**!
2. **`[Hypothesis]` Prime structural suspect — replacing `W_bind` EMA + `tanh` binding with `dwconv4`:** Unlike `khl_v3_base`, which builds a global `D×D` EMA context vector (`m_t = tanh(W_bind c_t)`) that multiplicatively binds all channels before `q/k` normalization, `B1–B4` substituted a local per-channel 4-tap linear conv (`dwconv4`), *plus* per-head output `RMSNorm + SiLU` gating, `split_tau`, and `wd=0` (without `P4`'s `3×` LR multiplier). Because earlier isolated tests showed `split_tau` / uniform `-3.0` (`Phase 7C`) and `wd=0, 3× LR` (`Phase 8A P4`) *helped* books, **`W_bind → dwconv4` (and secondarily per-head `o_norm + SiLU` interaction) is the prime suspect** awaiting isolated ablation.
3. **`[Demonstrated]` Clean controlled Win #1 — Surprise routing slashes PPL `3/3` in BOTH block families:** Feeding KHL's innovation error (`tanh(‖e_t‖/√d)`) back into the write gate **and** routing gated surprise `r^{(l)} = W_surp (s ⊙ e_t)` to layer `l+1` delivered consistent, large gains on **all `3/3` seeds** in both architectures:
   - **With FFN (`b3_surprise_routed` vs `b2_swiglu`):** **`-24.79 ± 5.73 PPL` (`-12.6%`, `3/3`)** `p3_1x` SD, **`-22.41 ± 6.56` (`-11.3%`, `3/3`)** `val13_1x` SD, **`-16.22 ± 9.35` (`-6.6%`, `3/3`)** `p3_1x` ST, **`-15.46 ± 8.52` (`-6.2%`, `3/3`)** `val13_1x` ST.
   - **Zero-FFN (`b4_consolidated_surp` vs `b1_consolidated_lean`):** **`-27.22 ± 6.35 PPL` (`-13.3%`, `3/3`)** `p3_1x` SD, **`-28.13 ± 4.96` (`-13.6%`, `3/3`)** `val13_1x` SD, **`-25.81 ± 23.67` (`-11.5%`, `3/3`)** `p3_1x` ST, **`-28.80 ± 23.81` (`-12.4%`, `3/3`)** `val13_1x` ST. Remarkable efficiency: zero-FFN `b4_consolidated_surp` (`872,915`p, `-19.2%` vs `khl_v3_base`) even **beat full `b2_swiglu` (`1,084,731`p) by `-19.34` SD / `-47.56` ST** and `b2_native` by **`-13.78` SD / `-61.57` ST**!
4. **`[Demonstrated]` Clean controlled Win #2 — `f2_state_gated_bilinear` (`b2_native`) beats `SwiGLU` (`b2_swiglu`) on Same-Data inside the identical `B2` block:** Reading KHL's live state summary improved `p3_1x` SD by **`-5.57 ± 12.19 PPL` (`-2.8%`, `2/3` seeds lower: `[-10.40, -14.60, +8.30]`)** and `val13_1x` SD by **`-2.64 ± 11.79` (`-1.3%`, `2/3` lower)**. *(Honest trade-off: on 45s Same-Time CPU, `b2_native` ran slower — `2,927.0` vs `3,133.3 tok/s` — so `b2_swiglu` led ST by `14.01 PPL`; cutting `f2` to `50%` width in `b2_native_50` sped training up to `3,511.0 tok/s` ST and beat `b2_swiglu` by **`-7.00` `p3` / `-10.08` `val13` ST**, `2/3` lower.)*
5. **`[Demonstrated]` Latency & Burden-Budget wins (exact `4T` & `1T`, constant `49.5 KB` state):**
   - **`b1_consolidated_lean` (`840,123`p, `-22.3%` total / `-43.4%` block params, `-27.7%` MFLOPs/tok, `-22.3%` BF16 active BW):** **`101.655 µs/tok` (`L=128`, `-36.6%` vs `khl_v3_base`, `-19.1%` vs `rope_base`)** and **`110.258 µs/tok` (`L=512`, `-26.5%` vs `khl_v3_base`, `-26.7%` vs `rope_base`)** at `4T`; **`308.080` / `336.542 µs/tok`** at `1T` (**`-29.6%` / `-25.5%`** vs `khl_v3_base`, **`-23.7%` / `-34.7%`** vs `rope_base`).
   - **`b4_consolidated_surp` (`872,915`p, `-19.2%` total / `-37.5%` block params, `-23.7%` MFLOPs/tok, `-19.2%` BF16 active BW):** **`104.151 µs/tok` (`L=128`, `-35.1%` vs `khl_v3_base`)** and **`108.822 µs/tok` (`L=512`, `-27.4%` vs `khl_v3_base`, `-27.6%` vs `rope_base`)** at `4T` — *fastest `L=512` 4T decode overall!* — and **`344.942` / `347.791 µs/tok`** at `1T` (**`-21.2%` / `-23.1%`** vs `khl_v3_base`, **`-14.6%` / `-32.5%`** vs `rope_base`).
   - **`b2_native_50` (`940,947`p, `-12.9%` total / `-25.2%` block params, `-16.5%` MFLOPs/tok, `-12.9%` BF16 active BW):** **`116.728` / `122.257 µs/tok`** at `4T` (**`-27.2%` / `-18.5%`** vs `khl_v3_base`) and **`377.006` / `392.498 µs/tok`** at `1T` (**`-13.9%` / `-13.2%`** vs `khl_v3_base`, **`-23.8%`** vs `rope_base` @`L=512`).
   - *Energy telemetry disclaimer:* `/sys/class/powercap` RAPL is absent (`False`). All nJ/tok figures in Section 4 are **analytical proxy models**, NOT silicon measurements.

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
| `b2_native` | `P8B_B2_NATIVE_V4` | `16` | `f2_state_gated_bilinear` (`100%`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | No | `1,088,403` (`+0.70%`) | — *(Books/Lat only)* | **4 / 6** (#1, #2, #4, #6) |
| `b2_native_50` | `P8B_B2_NATIVE_V4` | `16` | `f2_state_gated_bilinear@50` (`50%`) | `dwconv4` (no wrap) + Laplace | `1` / `1` | Yes | No | No | `940,947` (`-12.95%`) | — *(Books/Lat only)* | **4 / 6** (#1, #2, #4, #6) |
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

### 3.4 Initial Structural Diagnosis: Why Did `B1–B4` Drop vs `khl_v3_base`?
`[Hypothesis]` Four changes landed simultaneously between `khl_v3_base` and `b2_swiglu` (`+61.40 ± 2.76 PPL` SD):
1. **Context binding (`W_bind` EMA + `tanh` → per-channel linear `dwconv4`):** **Prime suspect.** `W_bind` (`D×D` = `16,384` params/layer) forms a learned global cross-channel EMA vector `m_t = tanh(W_bind c_t)` that *multiplicatively modulates* `q₀, k₀` over an adaptive timescale `ρ_c`. Linear per-channel `dwconv4` (`4D` = `512` taps) cannot mix across channels or look back past `3` tokens—stripping out multiplicative feature interaction and short-range bigram/trigram contextualization before L2-normalization.
2. **Per-head output `RMSNorm` + `SiLU(W_og x + b_og)` gate:** Secondary suspect. Rescaling every head to unit RMS removes load- and salience-dependent magnitude differences before `Wo`; note also `b_og` initializes to `+1.0`, and adding another gating path changes early gradient dynamics (something **Phase 8N** custom norm reconstructions will examine directly).
3. **`split_tau` (`6` heads @ `-3.0`, `2` @ `0.0`):** *Unlikely culprit.* In Phase 7C, lowering `b_g4` to `-3.0` *improved* books (`-2.22 PPL`).
4. **`wd_zero_gates = 1` (at `1×` LR):** *Unlikely culprit.* In [Doc 18](18_khl_fullstack_subsystems_probe_study.md) (`P4`), `wd=0` + `3×` LR *improved* books (`-0.62 PPL` `3/3`). *(Though omitting `P4`'s `3×` LR multiplier leaves convergence slightly slower on `b_g1..b_g4`, not `+61 PPL` worse.)*

*(Clean next test: single-variable ablation adding `W_bind` — with the verified within-head wrap fix! — back into `b3_surprise_routed` and `b4_consolidated_surp`, plus a low-rank `W_bind` vs `dwconv4` sweep.)*

---

## 4. `[Demonstrated]` Decode Latency (`4T` & `1T`) and Burden-Budget Scorecard

Sources: [`results/p8b_latency.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency.csv) (`4T`), [`results/p8b_latency_1t.csv`](experiments/phase8_khl_native_blocks/results/p8b_latency_1t.csv) (`1T`), and [`burden_budget_summary.md`](experiments/phase7d_ffn_research/results/burden_budget_summary.md) Section 3 (`1M`, `60` timed forward passes after `10` warmup passes in [`bench_p8b_latency.cpp`](experiments/phase8_khl_native_blocks/src/bench_p8b_latency.cpp)).

> **Energy Telemetry Notice:** `/sys/class/powercap` RAPL is **`False`** in this VM. Proxy energy values (`0.5 pJ/FLOP + 5.0 pJ/B` L2 / `20.0 pJ/B` DRAM on BF16 active weights) are **analytical models**, NOT direct silicon measurements.

| Variant | Total Params (`Δ%`) | Block `Δ%` | MFLOPs/tok (`L=128`, `Δ%`) | State `@512 / @8K` (`KB`) | BF16 Active BW (`KB/tok`) | Proxy E L2/DRAM (`nJ/tok`) | **`4T` `L=128` / `L=512` (`µs/tok`)** | **`1T` `L=128` / `L=512` (`µs/tok`)** | `4T L=512` vs `khl_v3` / `rope` | `1T L=512` vs `khl_v3` / `rope` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rope_base` | `1,083,264` (`+0.2%`) | `+0.4%` | `1.852` (`+8.4%`) | `1,536.0 / 24,576.0` | `2,115.8` | `11,759 / 44,257` | `125.713 / 150.379` | `403.951 / 515.133` | `+0.3% / +0.0%` | `+14.0% / +0.0%` |
| `khl_v3_base` | `1,080,891` (`+0.0%`) | `+0.0%` | `1.709` (`+0.0%`) | `49.5 / 49.5` | `2,111.1` | `11,664 / 44,090` | `160.395 / 149.948` | `437.672 / 452.011` | `+0.0% / -0.3%` | `+0.0% / -12.3%` |
| **`b1_consolidated_lean`** | **`840,123` (`-22.3%`)** | **`-43.4%`** | **`1.236` (`-27.7%`)** | **`49.5 / 49.5`** | **`1,640.9`** | **`9,019 / 34,223`** | **`101.655`** / `110.258` | **`308.080 / 336.542`** | `-26.5% / -26.7%` | **`-25.5% / -34.7%`** |
| **`b4_consolidated_surp`** | **`872,915` (`-19.2%`)** | **`-37.5%`** | **`1.304` (`-23.7%`)** | **`49.5 / 49.5`** | **`1,704.9`** | **`9,381 / 35,569`** | `104.151` / **`108.822`** | `344.942 / 347.791` | **`-27.4% / -27.6%`** | `-23.1% / -32.5%` |
| `b1_unified_noffn` (`d=29`) | `1,084,107` (`+0.3%`) | `+0.6%` | `1.920` (`+12.3%`) | `159.2 / 159.2` | `2,117.4` | `11,801 / 44,324` | `157.799 / 162.887` | `520.189 / 549.192` | `+8.6% / +8.3%` | `+21.5% / +6.6%` |
| `b2_swiglu` | `1,084,731` (`+0.4%`) | `+0.7%` | `1.715` (`+0.4%`) | `49.5 / 49.5` | `2,118.6` | `11,705 / 44,247` | `141.049 / 148.346` | `439.769 / 449.767` | `-1.1% / -1.4%` | `-0.5% / -12.7%` |
| `b2_native` (`f2@100`) | `1,088,403` (`+0.7%`) | `+1.4%` | `1.724` (`+0.8%`) | `49.5 / 49.5` | `2,125.8` | `11,746 / 44,398` | `151.292 / 151.132` | `446.155 / 448.382` | `+0.8% / +0.5%` | `-0.8% / -13.0%` |
| **`b2_native_50` (`f2@50`)** | **`940,947` (`-12.9%`)** | **`-25.2%`** | **`1.427` (`-16.5%`)** | **`49.5 / 49.5`** | **`1,837.8`** | **`10,123 / 38,351`** | **`116.728 / 122.257`** | **`377.006 / 392.498`** | **`-18.5% / -18.7%`** | **`-13.2% / -23.8%`** |
| `b3_surprise_routed` | `1,085,267` (`+0.4%`) | `+0.8%` | `1.718` (`+0.5%`) | `49.5 / 49.5` | `2,119.7` | `11,712 / 44,270` | `139.088 / 142.293` | `446.086 / 470.099` | `-5.1% / -5.4%` | `+4.0% / -8.7%` |

*(Takeaway: `b1_consolidated_lean`, `b4_consolidated_surp`, and `b2_native_50` prove that consolidating/shrinking FFN work delivers real **18–37% wall-clock latency wins** AND **13–22% active BW reductions** at both 4T and 1T, while keeping state constant at `49.5 KB`—`31×` smaller than RoPE at `L=512` and `496×` smaller at `L=8K`! Note `b1_unified_noffn`'s `d_mem=29` pushes per-head mat-vecs past cache sweet spots, making it `+8.6%` slower @4T and `+21.5%` slower @1T than `khl_v3_base`.)*

---

## 5. `[PENDING P8B_DONE]` 126K Memory Stress (`N=32`, `N=64`, `C3b`, `C4b` Unflagged Overwrite)

Suite: [`src/bench_p8b_memory_c4b.cpp`](experiments/phase8_khl_native_blocks/src/bench_p8b_memory_c4b.cpp) (`V=260, D=64, H=4, L=2`, `3,000` steps, 3 seeds; evaluates strictly held-out `(key, val)` pairs including `C4b` unflagged overwrite using raw `OP_WRITE`).

> **`[Exploratory]` Partial Live Seed 1 Preview ONLY (`5` of `21` rows completed as of snapshot; NOT 3-seed verified!):**  
> Source: [`results/p8b_memory_c4b.csv`](experiments/phase8_khl_native_blocks/results/p8b_memory_c4b.csv) (`b2_swiglu` Seed 1 was running when inspected; `b3_surprise_routed` and Seeds `2–3` have **not** yet executed).

| Variant | Seed | Params | Secs | `N=32` (%) | `N=64` (%) | `C3b` (%) | `C4b` (%) | `C4b` Stale (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rope_base` | `1` | `126,532` | `63.28` | `95.31` | `83.44` | `85.39` | `75.00` | `20.83` |
| `khl_v3_base` | `1` | `126,254` | `88.82` | `70.47` | `32.89` | `37.89` | `64.17` | `21.67` |
| `b1_consolidated_lean` | `1` | `86,958` | `72.94` | `82.50` | `40.31` | `43.12` | `67.50` | `23.75` |
| `b4_consolidated_surp` | `1` | `91,062` | `79.08` | `68.12` | `31.02` | `34.77` | `60.42` | `22.08` |
| **`b1_unified_noffn` (`d_mem=29`)** | `1` | `128,350` | `150.73` | **`98.75`** | **`72.58`** | **`67.27`** | **`87.50`** | **`11.25`** |

**Early observations (Seed 1 only — do NOT generalize until `P8B_DONE`):**
- Reinvesting the full `SwiGLU` budget into **`d_mem=29`** (`b1_unified_noffn`) exploded episodic recall capacity—beating even `rope_base` on `N=32` (`98.75%` vs `95.31%`) and **`C4b` unflagged overwrite (`87.50%` vs `75.00%`, cutting stale intrusions nearly in half: `11.25%` vs `20.83%`!)**, and lifting `N=64` by **`+39.69 pp`** over `khl_v3_base` (`72.58%` vs `32.89%`).
- Even lean zero-FFN **`b1_consolidated_lean`** (`86,958`p, **`-31.1%` params!**) beat full `khl_v3_base` on every single Seed 1 recall test (`82.50%` vs `70.47%` `N=32`, `40.31%` vs `32.89%` `N=64`, `43.12%` vs `37.89%` `C3b`, `67.50%` vs `64.17%` `C4b`), whereas `b4_consolidated_surp` dipped below `b1_consolidated_lean` on Seed 1 (`-14.38 pp` `N=32`, `-7.08 pp` `C4b`)—a sharp contrast with `b4`'s **`-27.22 PPL`** win on Books prose! *We must wait for `b2_swiglu`, `b3_surprise_routed`, and all 3 seeds before drawing conclusions.*

---

## 6. `[PENDING P8B_DONE]` `S5 H=4` Shell Game (`p8b_s5_h4.csv`)

Suite: [`src/bench_p8b_s5_h4.cpp`](experiments/phase8_khl_native_blocks/src/bench_p8b_s5_h4.cpp) (`V=12, D=64, H=4, L=2`, `1,000` steps @`B=8`, `L_train=12`, evaluated on `200` episodes at `L=12, 32, 64`).  
**Status:** **`[PENDING P8B_DONE]`** — [`results/p8b_s5_h4.csv`](experiments/phase8_khl_native_blocks/results/p8b_s5_h4.csv) currently contains header only.

---

## 7. Honest Next Steps (Post-`P8B_DONE` Synthesis)

1. **Wait for `P8B_DONE` to close Sections 5 & 6 (`v1.0`):** Populate 3-seed `N32/N64/C3b/C4b` and `S5 H=4` tables, verifying whether **`b1_unified_noffn` (`d_mem=29`)** keeps its huge `C4b` / `N=64` jump and whether **`b3_surprise_routed`** matches `b4`'s surprise prose gain without losing discrete recall.
2. **`[Hypothesis]` High-priority single-variable ablation — Restore `W_bind` (with within-head wrap fix!) inside `B3`/`B4`:** Phase 8B's Books regression (`+61.40 PPL` `b2_swiglu` vs `khl_v3_base`) alongside surprise routing's **`-24.8` / `-27.2 PPL` (`3/3`)** win suggests a compelling synthesis: **`KHL-v3` (`W_bind` + within-head wrap fix) + `B3/B4` surprise write/routing + `P4` Geo-AdamW (`3×` LR, `wd=0`) + `f2_state_gated_bilinear`!** First isolate `W_bind` vs `dwconv4` (and low-rank `W_bind` `r=16/32`) vs per-head `o_norm + SiLU` gate so we know *exactly* where the `+61 PPL` came from.
3. **Phase 8N — Custom Norm Reconstructions (`N1–N4`, queued):** Tests KHL-native signal stabilization beyond standard `RMSNorm` (after `Phase 8A P1` rejected `DyT`), directly addressing whether output rescaling helps or harms prose vs memory.
4. **Phase 8 CL (`CL-1` & `CL-2`, queued after `P8B_DONE` → Doc 19):** Measures true sequential continual learning (`Stage A → B → C`) across `KHL`, `f2`, and consolidated blocks.
5. **Hybrid `d_mem` routing / storage-native co-design:** `b1_unified_noffn` (`d_mem=29`) previews massive episodic capacity (`+39.7 pp` `N=64`, `-10.4 pp` stale `C4b`) while `b4_consolidated_surp` hits `108.8 µs/tok` decode in `873K` params — motivating heterogeneous-width heads (`d_mem=16` prose + `d_mem=29` memory heads) and Lila's `ASI_V2_OP_KHL_STEP` hot core + `256 KiB` cold `F1/F4` slabs ([Doc 21](21_lila_asi_storage_native_codesign.md)).
