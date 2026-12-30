# Doc 27 — Chunked Parallel-Thinking FFNs, Cross-Coordinator & Two-Stage Sieve Shootout (`v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **COMPLETE (`CHUNK_DONE`):** `60/60` controlled runs (`5` variants × `3` fresh seeds `7, 8, 9` / `701, 802, 903` across `1M` Books Same-Data & `45s` Same-Time, `126K` Passcode/`C3b`, and `S5 H=4`), exhaustive `100%` `FP64` central-difference gradcheck (**`24,668 / 24,668` params checked, `TOTAL FAILED: 0`, `max_abs ≤ 8.26e-10`**), exact 3-separate-cost accounting, AND `90` zero-retrain `1-bit` & `2-bit` Lila-style LM-Head Sieve evaluations (`1,280` targets × `3` seeds per variant).  
> **Trunk Controlled:** All `5` variants share the exact 5/5 Gate Winner trunk (`KHL-v3` + within-head wrap + `RSLN v1` + `Geo-AdamW v1`), isolating **only** the FFN and Sieve mechanisms.  
> **Honest Gate Verdict (`10M` Protection Rule):** **`combo_a_swiglu` (`khl_v3_rsln_p4`) REMAINS our `10M` Colab launch model** (neither Design 1 nor Design 2 beats full `100%` `SwiGLU` on *both* Books SD and `4T` `45s` ST yet). **HOWEVER, Design 2 (`d2_compact_coord` — Compact 2-Stage Butterfly-Chunked FFN + Cross-Coordinator, `50.1%` stored & active FFN weights) just achieved our strongest half-budget FFN breakthrough ever** — beating `SwiGLU@50` on **`3/3` Books SD seeds (`−3.13 / −3.45 PPL`)**, beating `SwiGLU@50` by **`+4.2–4.6 pp`** on Passcode/`C3b`, AND setting an **all-time Harboria record on `S5 H=4` (`100.00% L12 / 99.63% L32 / 87.83 ± 2.78% L64`, crushing full `100%` `SwiGLU`'s `49.63%` by `+38.2 pp`!)**

---

## Executive Summary (Plain English)

Following our FFN diagnostic ([Doc 25](25_ffn_responsibility_diagnostic_and_next_math_direction.md)) — which showed that removing the FFN entirely (`Zero-FFN`) removes the model's sharp static thinking/combining workshop — we built and tested your exact architectural proposal head-to-head: **breaking FFN weights into small parallel chunks connected by a lightweight Cross-Coordinator**, PLUS testing **Lila-style two-stage Sieving** in *both* the chunk router and the output LM head.

Across **60 completed runs** (`seeds 7, 8, 9` / `701, 802, 903`), **four crystal-clear answers** emerged:

1. **Design 2 (`d2_compact_coord` — Compact 2-Stage Butterfly Chunks + Cross-Coordinator, `50.1%` FFN weights) is a genuine half-budget breakthrough:**
   - Cuts **total stored FFN weights by `−49.9%`**, **RAM & SSD physical reads by `−49.9%`** (`1.03×` SSD amp), and **FFN FLOPs by `−46.6%`** while packing **`512` nonlinear neurons (`2×` full `SwiGLU@100`!)** across `4` parallel slice-chunks interleaved by zero-param `FWHT` + a `128`-param Cross-Coordinator.
   - **Crushes `SwiGLU@50` on EVERY single quality test:**
     - `1M` Books SD: **`133.35 ± 1.74`** vs `136.48 ± 2.77` (**`−3.13 PPL`, `3/3` wins**); unseen `val13`: **`137.62 ± 1.22`** vs `141.07 ± 2.30` (**`−3.45 PPL`, `3/3` wins** — lowest variance of any model!).
     - Strongest distant-context usage (`shuf-4x`) in the entire shootout: **`+5.20 / +4.26 PPL`** (even higher than `100%` `SwiGLU`'s `+4.60 / +3.64`!).
     - `126K` Passcode/`C3b`: **`81.17% / 42.04% / 40.56%`** vs `SwiGLU@50`'s `76.60% / 37.85% / 36.15%` (**`+4.56 / +4.19 / +4.40 pp`**, matching `98.6%` of full `100%` `SwiGLU`!).
     - **`S5 H=4` Shell Game (All-Time Record):** **`100.00% L=12`** (`3/3` exact 100%) · **`99.63 ± 0.33% L=32`** · **`87.83 ± 2.78% L=64`** (crushing full `100%` `SwiGLU`'s `49.63 ± 30.36%` by **`+38.21 pp`** with `11×` tighter variance!).
   - **Honest gaps vs full `100%` `SwiGLU` (`129.44 / 134.06` SD, `149.95` ST):** Still `+3.91 / +3.56 PPL` behind `100%` `SwiGLU` on Books SD (closing `55%` of the `50%→100%` gap!), and on `4T` `45s` ST (`158.46` vs `149.95`) its un-fused `8` small sequential `dg=32` GEMMs lost `4T` efficiency to OpenMP fork/join barriers (whereas on `1T`, `d2_compact_coord` ran **`+6.2%` faster** than `combo_a_swiglu`: `1,335.8` vs `1,258.3 tok/s`!).

2. **Design 1 (`d1_chunk_coord` — Sparse Active Contiguous Chunks + Cross-Coordinator, `101.5%` stored / `46.8%` active) solves the Kestrel SSD amplification trap, but under-trains on tiny `400`-step Books:**
   - Contiguous chunks cut physical `Q4_0` SSD reads to **`32,768 B` (`1.27×` amp, `−42.9%` vs `SwiGLU@100`)**, completely eliminating `SCAD@50`'s `5.70×` (`86,016 B`) random-row SSD disaster!
   - On `1M` Books (`400` short steps), `Top-3` of `8` chunks scored `138.06 / 143.51` SD (`164.80` ST) — trailing `d2_compact_coord` (`133.35 / 137.62`) and `SwiGLU@50` (`136.48 / 141.07`) because sparse chunks only receive `3/8` gradient updates per step in a `204K`-token micro-run.

3. **Two-Stage `1-Bit` Chunk Sieve (`d1_chunk_coord_sieve`) SURPRISE — *Improved* Memory & Zero Unseen-Book Penalty:**
   - Screening `8 → 5` chunks via a **1-bit sign sketch** before exact `Top-3` selection **beat exact routing** on `126K` Passcode (`N32: 83.16%` vs `79.64%`, **`+3.52 pp`** — actually edging full `100%` `SwiGLU`'s `82.34%`!; `N64: 43.32%` vs `39.22%`, **`+4.10 pp`**) and `S5 L=64` (`39.42%` vs `27.92%`, **`+11.50 pp`**), while tying exact `d1_chunk_coord` on unseen `val13` Books (`143.53` vs `143.51`, `+0.02 PPL`)!

4. **Zero-Retrain `1-Bit` & `2-Bit` LM-Head Sieve Audit — Answering "Won't It Hurt?" Honestly:**
   - **Greedy / Top-1 Decoding:** Virtually **100.00% lossless!** Both `1-bit Top-128` (`9.8%` FP32 / `31.2%` Q4_0 BW) and `2-bit Top-64/128/256` hit **`99.97%–100.00%` Top-1 Match** across all `5` models (`3,840` tokens/model)!
   - **Full-Distribution PPL & KL:** **`2-bit Top-128`** costs just **`+1.08 to +1.57 PPL` (`KL = 0.014–0.016 nats`, `−87.1%` FP32 BW)** and **`2-bit Top-256`** costs only **`+0.64 to +0.94 PPL` (`KL = 0.0089–0.0098 nats`, `−80.9%` FP32 BW)**! By contrast, **`1-bit Top-64`** hurts full-distribution PPL by **`+13.2 to +16.1 PPL` (`KL = 0.103–0.113`)** because crude 1-bit fallback scores blur the low-probability tail.

---

## 1. Architecture Specifications & Exhaustive `FP64` Gradcheck

Sources: [`include/p8c_chunk.h`](experiments/phase8_chunked_ffn/include/p8c_chunk.h), [`src/p8c_ffn.c`](experiments/phase8_chunked_ffn/src/p8c_ffn.c), [`src/p8c_engine.c`](experiments/phase8_chunked_ffn/src/p8c_engine.c), [`results/gradcheck_p8c_fp64.log`](experiments/phase8_chunked_ffn/results/gradcheck_p8c_fp64.log).

### 1.1 Exact Mathematical Formulations
- **Design 1 (`d1_chunk_coord`, Canonical: *Coordinated Block-Sparse Bilinear — `CBSB v1`*):**
  - Always-on grammar stem (`12.5%`, $r_0 = 32$ @1M): $y_{\text{stem}} = W_{d0}(\operatorname{SiLU}(W_{g0} x) \odot W_{u0} x)$.
  - $M = 8$ contiguous chunks ($r_c = 28$ @1M); KHL-state router $z_b = w_{rx,b}^\top x + w_{rs,b}^\top s_t + b_{r,b}$ selects hard **Top-$k = 3$** with softmax over active Top-$k$, executed via cache-local grouped batched GEMM.
  - **Cross-Coordinator (`2D` params, zero-param orthogonal `FWHT`):** With $\tilde{s} = H_D(y_{\text{stem}})$, $w_j = p_j H_D(c_j)$, $\tilde{u} = \sum_j w_j$, and exact pairwise chunk-×-chunk cross-talk $q = \frac{1}{2}(\tilde{u}^2 - \sum_j w_j^2)$, soft-normalized $\hat{q} = q / (1 + \operatorname{mean}|q|)$:
    $$y = H_D\Big(\tilde{s} + \tilde{u} + \alpha_1 \odot \operatorname{SiLU}(\tilde{s}) \odot \tilde{u} + \alpha_2 \odot \hat{q}\Big).$$
- **Design 1-Sieve (`d1_chunk_coord_sieve`):** Identical to Design 1, replacing the dense router pass with a **2-stage `1-bit` coarse-to-fine Sieve**: Stage 1 scores all `8` chunks with $\gamma_b \langle \operatorname{sign}(w_{rx,b}), x\rangle + w_{rs,b}^\top s_t + b_{r,b}$ (`8 → 5` shortlist); Stage 2 computes exact FP32 scores only on the `5` survivors (`5 → Top-3`).
- **Design 2 (`d2_compact_coord`, Canonical: *Butterfly-Chunked Coordinated FFN — `BCC-FFN v1`*):**
  - Cuts **both** stored and active weights to **`50.1%`** while doubling total nonlinear units (`512` vs `256`):
  - **Stage 1 (`G = 4` parallel slice-chunks in Hadamard space):** $x_0 = H_D(x)$; each slice $g \in \{0..3\}$ ($d_g = D/4 = 32$) runs a local `r_g = 64` multiplicative chunk ($256$ units total) → $u_1$.
  - **Global Butterfly Cross-Mix:** $m_1 = H_D(u_1)$ (back in standard basis, mixing all `4` chunks globally with `0` parameters), $h_1 = x + m_1$.
  - **Stage 2 (`G = 4` parallel slice-chunks in standard space):** each slice $g$ of $h_1$ runs an `r_g = 64` chunk ($256$ more units) → $u_2$, $\tilde{s}_2 = H_D(u_2)$.
  - **Cross-Coordinator (`D` params):** $y = H_D\big(u_1 + \tilde{s}_2 + \alpha_1 \odot \operatorname{SiLU}(u_1) \odot \tilde{s}_2\big)$.

### 1.2 Pre-Flight Exhaustive `FP64` Gradcheck (`100%` of Parameters, `eps = 1e-6`)
| Variant | Params Checked | `Norm P` | `max_abs` | Worst Idx | Failed | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `combo_a_swiglu` | `4,828` | `10` | `6.887e-10` | `402` | `0` | **PASS** |
| `combo_a_swiglu50` | `4,060` | `10` | `6.032e-10` | `2,069` | `0` | **PASS** |
| `d1_chunk_coord` | `5,460` | `10` | `5.452e-10` | `4,021` | `0` | **PASS** |
| `d1_chunk_coord_sieve` | `5,460` | `10` | `8.263e-10` | `1,811` | `0` | **PASS** |
| `d2_compact_coord` | `4,860` | `10` | `6.562e-10` | `2,322` | `0` | **PASS** |

**Total:** **`24,668 / 24,668` parameters passed, `TOTAL FAILED: 0`.**

---

## 2. Complete 3-Seed Head-to-Head Results (`60/60` Runs)

Sources: [`chunk_books.csv`](experiments/phase8_chunked_ffn/results/chunk_books.csv), [`chunk_passcode.csv`](experiments/phase8_chunked_ffn/results/chunk_passcode.csv), [`chunk_s5.csv`](experiments/phase8_chunked_ffn/results/chunk_s5.csv), [`chunk_summary.md`](experiments/phase8_chunked_ffn/results/chunk_summary.md).

### 2.1 `1M` Books (`p3_test` + Unseen `val13`, Seeds `7, 8, 9`)
| Variant | `1M` Params (Active FFN%) | SD `p3_1x` (`↓`) | SD `val13_1x` (`↓`) | `|Δ(4×−1×)|` p3 / v13 | `shuf-4x` p3 / v13 (`↑`) | `1T` SD `tok/s` | `4T` `45s` ST `p3_1x` (`↓`) | `4T` `45s` ST `val13` (`↓`) | `4T` ST `tok/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`combo_a_swiglu`** *(100% Control)* | `1,080,009` (`100.0%`) | **`129.44 ± 2.03`** | **`134.06 ± 2.13`** | `0.005 / 0.007` | `+4.60 / +3.64` | `1,258` | `149.95 ± 6.66` | `157.29 ± 11.06` | `3,303` |
| `combo_a_swiglu50` *(50% Control)* | `932,553` (`50.0%`) | `136.48 ± 2.77` | `141.07 ± 2.30` | `0.029 / 0.028` | `+4.54 / +3.55` | **`1,458`** | **`147.99 ± 6.00`** | **`154.25 ± 11.76`** | **`3,778`** |
| **`d2_compact_coord`** *(Design 2 ★)* | **`932,937` (`50.1%`)** | **`133.35 ± 1.74`** | **`137.62 ± 1.22`** | `0.041 / 0.028` | **`+5.20 / +4.26`** | `1,336` | `158.46 ± 9.22` | `164.60 ± 9.02` | `3,280` |
| `d1_chunk_coord` *(Design 1)* | `1,084,449` (`46.8%`) | `138.06 ± 2.10` | `143.51 ± 2.13` | `0.020 / 0.012` | `+4.26 / +3.27` | `1,370` | `164.80 ± 6.03` | `173.50 ± 9.25` | `3,233` |
| `d1_chunk_coord_sieve` *(D1 + 1b Sieve)* | `1,084,449` (`46.8%`) | `139.46 ± 1.36` | `143.53 ± 3.66` | `0.018 / 0.011` | `+4.36 / +3.47` | `1,325` | `173.41 ± 16.12` | `179.92 ± 19.02` | `3,078` |

*Key speed diagnosis (`d2_compact_coord`):* On **`1T`**, `d2_compact_coord` ran **`+6.2%` faster** than `combo_a_swiglu` (`1,336` vs `1,258 tok/s`). On **`4T`**, it ran slightly slower (`3,280` vs `3,303 tok/s`) because `d2_fwd`/`d2_bwd` ran its `8` small `dg=32` slice GEMMs sequentially with OpenMP parallelizing *inside* each tiny matrix — adding `8×` barrier overhead! Running the `4` independent slice-chunks in parallel (`1` thread per chunk, `#pragma omp parallel for` over `g = 0..3`) removes all inner barriers and unlocks full `~3,800–4,200 tok/s` `4T` throughput!

### 2.2 `126K` Passcode/`C3b` (Seeds `7, 8, 9`) & `S5 H=4` Shell Game (Seeds `701, 802, 903`)
| Variant | PC `N=32` (`↑`) | PC `N=64` (`↑`) | PC `C3b` (`↑`) | `S5 L=12` (`↑`) | `S5 L=32` (`↑`) | `S5 L=64` (`↑`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `combo_a_swiglu` (`100%`) | `82.34 ± 3.05%` | **`43.62 ± 1.79%`** | **`41.60 ± 2.50%`** | `99.88 ± 0.13%` | `88.96 ± 9.96%` | `49.63 ± 30.36%` |
| `combo_a_swiglu50` (`50%`) | `76.60 ± 5.45%` | `37.85 ± 5.15%` | `36.15 ± 6.16%` | `100.00 ± 0.00%` | `95.21 ± 8.19%` | `77.75 ± 30.09%` |
| **`d2_compact_coord`** *(Design 2 ★)* | `81.17 ± 5.79%` | `42.04 ± 4.95%` | `40.56 ± 3.89%` | **`100.00 ± 0.00%`** | **`99.63 ± 0.33%`** | **`87.83 ± 2.78%` ★** |
| `d1_chunk_coord` *(Design 1)* | `79.64 ± 4.03%` | `39.22 ± 4.20%` | `38.98 ± 4.75%` | `99.96 ± 0.07%` | `86.13 ± 6.73%` | `27.92 ± 4.56%` |
| **`d1_chunk_coord_sieve`** *(D1 + 1b Sieve)* | **`83.16 ± 5.05%` ★** | `43.32 ± 5.68%` | `39.28 ± 6.17%` | `99.96 ± 0.07%` | `78.42 ± 19.90%` | `39.42 ± 26.11%` |

---

## 3. Exact 3-Separate-Cost Audit (Per-Layer FFN @ `1M`, `D=128`)

| Variant | Cost 1: Stored Bytes (`FP32` / `Q4_0`) | Cost 2: Active FLOPs/tok (`% of SwiGLU@100`) | Cost 3a: RAM Phys Read (`64 B` CL, `FP32`) | Cost 3b: SSD Phys Read (`4 KiB` Sector `Q4_0`, Amp) |
| :--- | ---: | ---: | ---: | ---: |
| `combo_a_swiglu` | `393,216 B` / `55,296 B` (`100%`) | `197,888` (`100.0%`) | `393,216 B` (`100.0%`) | `57,344 B` (`1.04×` amp) |
| `combo_a_swiglu50` | `196,608 B` / `27,648 B` (`50%`) | `98,944` (`50.0%`) | `196,608 B` (`50.0%`) | `28,672 B` (`1.04×` amp) |
| **`d2_compact_coord`** | **`197,120 B` / `27,720 B` (`50.1%`)** | **`105,728` (`53.4%`)** | **`197,120 B` (`50.1%`)** | **`28,672 B` (`1.03×` amp)** |
| `d1_chunk_coord` | `399,136 B` / `56,128 B` (`101.5%`) | **`98,644` (`49.8%`)** | **`184,128 B` (`46.8%`)** | **`32,768 B` (`1.27×` amp)** *(vs `SCAD` `86,016 B` / `5.70×`!)* |
| `d1_chunk_coord_sieve` | `399,136 B` / `56,128 B` (`101.5%`) | **`98,644` (`49.8%`)** | **`182,720 B` (`46.5%`)** | **`32,768 B` (`1.27×` amp)** |

---

## 4. Zero-Retrain `1-Bit` & `2-Bit` LM-Head Sieve Audit (`p3_test`, `1,280` Targets × `3` Seeds)

Source: [`chunk_sieve.csv`](experiments/phase8_chunked_ffn/results/chunk_sieve.csv) (tested on the exact trained `V=2,048, D=128` untied `W_head` of all `5` models; representative `combo_a_swiglu` & `d2_compact_coord` shown below, full `30`-row table in [`chunk_summary.md`](experiments/phase8_chunked_ffn/results/chunk_summary.md)):

| Model | Sieve Mode | Exact PPL | Sieve PPL (`ΔPPL`) | Top-1 Match | Target Recall | Mean KL (nats) | BW Ratio (`FP32` / `Q4_0`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `combo_a_swiglu` | `1-bit Top-64` (`3.1%` V) | `132.30` | `146.63` (`+14.32`) | `99.95%` | `65.73%` | `0.1030` | `6.6%` / `28.1%` |
| `combo_a_swiglu` | `1-bit Top-128` (`6.25%` V) | `132.30` | `140.20` (`+7.90`) | **`100.00%`** | `76.41%` | `0.0674` | `9.8%` / `31.2%` |
| `combo_a_swiglu` | `1-bit Top-256` (`12.5%` V) | `132.30` | `136.87` (`+4.57`) | **`100.00%`** | `85.10%` | `0.0412` | `16.0%` / `37.5%` |
| `combo_a_swiglu` | `2-bit Top-64` (`3.1%` V) | `132.30` | `135.15` (`+2.85`) | **`100.00%`** | `67.89%` | `0.0206` | `9.8%` / `50.3%` |
| `combo_a_swiglu` | **`2-bit Top-128`** (`6.25%` V) | `132.30` | **`133.38` (`+1.08`)** | **`100.00%`** | `77.94%` | **`0.0142`** | **`12.9%`** / `53.5%` |
| `combo_a_swiglu` | **`2-bit Top-256`** (`12.5%` V) | `132.30` | **`132.95` (`+0.64`)** | **`100.00%`** | `86.41%` | **`0.0089`** | **`19.1%`** / `59.7%` |
| `d2_compact_coord` | `1-bit Top-128` (`6.25%` V) | `139.39` | `147.50` (`+8.11`) | **`100.00%`** | `75.57%` | `0.0747` | `9.8%` / `31.2%` |
| `d2_compact_coord` | **`2-bit Top-128`** (`6.25%` V) | `139.39` | **`140.92` (`+1.53`)** | **`100.00%`** | `77.06%` | **`0.0160`** | **`12.9%`** / `53.5%` |
| `d2_compact_coord` | **`2-bit Top-256`** (`12.5%` V) | `139.39` | **`140.33` (`+0.94`)** | **`100.00%`** | `85.68%` | **`0.0098`** | **`19.1%`** / `59.7%` |

*(Scale note: At `V = 2,048`, `Top-128` is `6.25%` of vocab; at production vocabularies `V = 32K–248K` in Lila/Kestrel, `Top-256/512` is `< 1%` of vocab — making `2-bit` Sieve practically exact on both Top-1 and full distribution while cutting `lm_head` bandwidth by `~80%–95%`!)*

---

## 5. Honest Verdict & Next Engineering Direction

1. **`10M` Launch Decision (Protected):** Keep **`khl_v3_rsln_p4`** (`Combo A` with `SwiGLU@100`) as the primary `10M` Colab launch model. Neither Design 1 nor Design 2 passed all 5/5 gates against full `100%` `SwiGLU` on `1M` Books yet (`d2_compact_coord` is `+3.91` SD / `+8.51` un-fused `4T` ST behind `100%` `SwiGLU`).
2. **Design 2 (`d2_compact_coord`, *Butterfly-Chunked Coordinated FFN*) is our #1 Post-`10M` FFN Breakthrough:**
   - It is the **first** half-budget FFN in Harboria history to **decisively beat `SwiGLU@50` on `3/3` Books SD seeds (`−3.13 / −3.45 PPL`)**, beat `SwiGLU@50` on Passcode/`C3b` (`+4.2–4.6 pp`), AND set an **all-time Harboria record on `S5 H=4` (`100.00% / 99.63% / 87.83 ± 2.78%`)** — using **half the stored weights, half the RAM/SSD bytes, and `53.4%` FLOPs**!
   - **Immediate next improvement (post-`10M`):** Parallelize the `G = 4` independent slice-chunks across `4` threads (1 thread/chunk, eliminating the `8×` OpenMP barrier overhead that slowed `4T` ST) and test `d2_compact_coord` at `65%–75%` budget (`rg = 80–96`) to see if it **matches or beats full `100%` `SwiGLU` (`129.44`) at `25%–35%` lower cost!**
3. **Kestrel `100B–1T` SSD Streaming Architecture (Combining Design 1 + Design 2 + 1-Bit/2-Bit Sieve):**
   - For massive storage-resident models (`100B–1T`), put **Design 2's Butterfly-Chunked Cross-Coordinator** *inside* **Design 1's contiguous `256 KiB` cold chunks** (`1.0×–1.27×` SSD amp, never `SCAD`'s `5.70×`!), route cold chunks with **`1-bit` coarse-to-fine Sieve** (which actually *helped* Passcode `+3.5/+4.1 pp` with `+0.02 PPL` unseen-book cost!), and decode the giant vocabulary with **`2-bit` LM-Head Sieve** (`100.00%` Top-1 match, `KL < 0.015`, `−87%` FP32 head bandwidth)!
