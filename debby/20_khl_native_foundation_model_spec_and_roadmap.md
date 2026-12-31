# Doc 20 — KHL-Native Foundation Model Spec, Frozen `10M` Go/No-Go Package & Ruby Roadmap (`v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **READY FOR USER `10M` GO/NO-GO APPROVAL** — All pre-`10M` studies (`Phases 1–8N`, `CL`, `FFN Diagnostics`, `AVX-512 & O_DIRECT SSD`, and the **Pre-Registered Integrated `10M` Candidate Gate**) are complete and verified.  
> **Binding Pre-Registered Gate Verdict ([`gate_verdict.md`](experiments/phase8_10m_gate/results/gate_verdict.md)):**  
> **`khl_v3_rsln_p4_swiglu`** (*`KHL-v3` + within-head wrap + `RSLN v1` + `Geo-AdamW v1` + `SwiGLU@100`*) **PASSED ALL 5/5 PRE-REGISTERED GATES** on fresh untouched seeds `7, 8, 9` (`701, 802, 903` for `S5`) and is selected as the **Proposed `10M` Model**, while **Frozen `KHL-v3`** remains **protected and untouched** as the permanent reference anchor!  
> **Naming Note:** Uses [Doc 24](24_research_naming_convention_and_taxonomy.md) canonical names with legacy IDs noted for traceability.

---

## Executive Summary (Plain English)

We asked one clean, disciplined question before scaling to `10M`: *if we combine only individually verified wins (`within-head wrap` + `RSLN` norm + `Geo-AdamW` optimizer, with zero unverified surprise routing and zero unproven `50%` FFN shrinkage), does the combined model genuinely beat untouched Frozen `KHL-v3` on brand-new seeds?*

**Answer: YES — decisively.** On fresh untouched seeds `7, 8, 9` (`701, 802, 903` for `S5`):
- **Books Same-Data:** `p3_1x` **`129.44`** vs `131.98` (**`−2.54 PPL`, `3/3` wins**), unseen `val13_1x` **`134.24`** vs `135.79` (**`−1.55 PPL`, `2/3` wins**).
- **Books `45s` Same-Time (`4T` CPU):** **`152.44`** vs `161.43` (**`−8.99 PPL` faster learning!**).
- **`126K` Passcode & `C3b` Overlap:** `N=32` **`83.29%`** vs `66.67%` (**`+16.62 pp`**), `N=64` **`44.27%`** vs `29.06%` (**`+15.21 pp`**), `C3b` **`42.51%`** vs `32.36%` (**`+10.15 pp`**).
- **`S5 H=4` Shell Game:** `L=12` **`99.96%`** (`3/3` ≥`99.88%`) vs `97.92%`; `L=32` **`94.46%`** vs `71.54%` (**`+22.92 pp`**); `L=64` **`59.13%`** vs `40.13%` (**`+19.00 pp`**).
- **Normalization Parameters Cut:** **`896 → 14` (`−98.4%`)** @1M · **`5,440 → 34` (`−99.38%`)** @10M C11 · **`5,760 → 30` (`−99.48%`)** @10M GPU!
- **Why our pre-registered rule worked:** **`khl_v3_rsln_p4_sgb100`** (`Candidate B`, with full `SGB@100`) beat Same-Data (`−3.09 / −3.08 PPL`, `3/3`) and `S5 L=64` (`72.04%`), **but missed Gate 2 `45s` Same-Time (`+4.22 PPL`)** — so it is honestly **NOT** promoted for `10M`.

### Three Protected Scientific Distinctions (Mandatory Framing)
1. **Fixed `O(1)` memory ≠ unlimited memory:** `KHL`'s recurrent state stays flat regardless of sequence length (`17 KB` @126K, `51 KB` @1M, `2.39 MB` @100M), **but its effective information capacity is finite**. Footprint, retrieval capacity, interference, and context scaling are reported separately in Section 3.
2. **`100B–1T` `Lila` storage-native execution remains a design hypothesis:** Grounded in [Doc 21](21_lila_asi_storage_native_codesign.md) and measured `O_DIRECT` physics in [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md), hitting `100+ tok/s` from NVMe requires `≤ 0.02%–0.1%` active `Q4_0` slabs at `≥ 64 KiB` (`read_amp = 1.0×`). It is **NOT** a trained or validated `1T` language model.
3. **Zero uninvestigated functions ≠ zero unresolved interactions:** All 12 stack functions are investigated ([Doc 15](15_full_stack_khl_architecture_map_and_gap_analysis.md)), **yet cross-component interactions remain critical** — proven directly by `Candidate B` winning Same-Data while losing Same-Time, and `KHL-v4`/`DQ-KHL`'s `o_norm` `14.6×` startup shock ([Doc 23](23_custom_normalization_reconstruction_report.md)).

---

## 1. Exact Architecture & Parameter Count — Frozen Baseline vs Proposed `10M` Candidate *(Checklist #1 & #8)*

Both models stay side-by-side in the `10M` benchmark; **Frozen `KHL-v3` is protected and NOT overwritten.** Unverified surprise routing (`SR-KHL`/`B3`/`B4`) and half-width FFNs (`SGB@50`, `SCAD@50`) are **explicitly excluded**.

| Component | **Frozen `KHL-v3` Control** *(Protected Anchor)* | **Proposed `10M` Model: `khl_v3_rsln_p4_swiglu`** | Difference |
| :--- | :--- | :--- | :--- |
| **Sequence Mixer** | `KHL-v3` ($H P H^\top$ + 1D complex Laplace + `W_bind` EMA/`tanh`) | `KHL-v3` ($H P H^\top$ + 1D complex Laplace + `W_bind` EMA/`tanh`) | Identical core math |
| **Key/Query Cyclic Shift** | Legacy cross-head wrap `(i + 1) % D` | **Within-head wrap** `base + ((j + 1) % d)` | Fixes cross-head leak |
| **Normalization** | `RMSNorm` (`D` params/site, `sqrt`) | **`RSLN v1`** (`g·x / (softplus(c) + 1e-7 + mean|x|)`, **`2` scalars/site, `0 sqrt`, `0 tanh`**) | **`−99.38%` to `−99.48%` norm params** |
| **FFN Layer** | Untied `SwiGLU` (`100%` width) | Untied `SwiGLU` (`100%` width) | Identical (no unproven `50%` claim) |
| **Output Head** | Untied dense `W_head ∈ ℝ^{V×D} + b_head` | Untied dense `W_head ∈ ℝ^{V×D} + b_head` | Kept after `P2a/P2b/N3b` rejection |
| **Optimizer** | Uniform `AdamW` | **`Geo-AdamW v1` (`P4`)**: `3×` LR, `0` WD on `b_g1..4`, `scalars`, & `RSLN (g, c)` | Zero extra params / runtime cost |
| **`1M` Gate Params** (`V=2048, D=128, H=8, L=3, D_ff=256`) | `1,080,891` (`896` norm) | **`1,080,009` (`14` norm)** | **`−882` params (`−98.4%` norm)** |
| **C11 `10M` Gutenberg Params** (`V=2048, D=320, H=20, d=16, L=8, D_ff=570`) | `10,001,256` (`5,440` norm) | **`9,995,850` (`34` norm)** | **`−5,406` params (`−99.38%` norm)** |
| **Colab `10M` GPU Norm Params** (`V=256, D=384, H=24, d=16, L=7`) | `5,760` norm (`15` sites × `384`) | **`30` norm (`15` sites × `2`)** | **`−5,730` params (`−99.48%` norm)** |

---

## 2. Reproducible Multi-Seed Quality Results *(Checklist #2)*

### 2.1 Pre-Registered Integrated `10M` Candidate Gate (`36/36` Runs, `FP64` Gradcheck `TOTAL FAILED: 0`)

Fresh untouched seeds **`7, 8, 9`** (`701, 802, 903` for `S5`), strictly disjoint from all prior tuning/selection runs (`seeds 1–6`, `101–303`). Protocol locked prior to coding in [`PREREGISTERED_GATE_PROTOCOL.md`](experiments/phase8_10m_gate/PREREGISTERED_GATE_PROTOCOL.md). Gradcheck passed **`TOTAL FAILED: 0`** ([`gradcheck_p8g_fp64.log`](experiments/phase8_10m_gate/results/gradcheck_p8g_fp64.log): `max_abs ≤ 6.573e-10`).

| Variant | `p3_1x` SD (`↓`) | `val13_1x` SD (`↓`) | `p3_1x` `45s` ST (`↓`) | `|Δ(4×−1×)|` p3 / val13 | `shuf-4x` SD (`↑`) | PC `N32 / N64 / C3b` (`↑`) | `S5` `L=12 / L=32 / L=64` | Gate Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`frozen_khl_v3`** *(Control)* | `131.98 ± 1.11` | `135.79 ± 3.76` | `161.43 ± 7.79` | `0.013 / 0.048` | `+4.72` | `66.67 / 29.06 / 32.36%` | `97.92 / 71.54 / 40.13%` (`3/3`) | Control |
| **`khl_v3_rsln_p4_swiglu`** *(Cand A)* | **`129.44 ± 2.39`** (`−2.54`, `3/3`) | **`134.24 ± 3.03`** (`−1.55`, `2/3`) | **`152.44 ± 3.63`** (**`−8.99`!**) | **`0.008 / 0.005`** | `+4.69` | **`83.29 / 44.27 / 42.51%`** (`+16.6/+15.2/+10.2`) | **`99.96 / 94.46 / 59.13%` (`3/3`)** | **`PASS (5/5)` ★** |
| `khl_v3_rsln_p4_sgb100` *(Cand B)* | `128.89 ± 1.31` (`−3.09`, `3/3`) | `132.71 ± 2.22` (`−3.08`, `3/3`) | `165.65 ± 9.60` (`+4.22`, **FAIL**) | `0.011 / 0.019` | `+5.23` | `79.08 / 39.95 / 38.74%` (`+12.4/+10.9/+6.4`) | `99.96 / 97.75 / 72.04%` (`3/3`) | **`MISS (4/5)`** |

*Per-seed SD & ST throughput:* `Cand A` achieved `p3_bpb = 2.2926` (vs `2.3019` control), `val13_bpb = 2.3098` (vs `2.3151`), and `4T` ST **`3,218.7 tok/s`** (vs `3,017.3` control, `2,854.6` `Cand B` — explaining why `Cand A` crushed `45s` Same-Time by `−8.99 PPL`!).

### 2.2 Supporting Evidence Summary & Honest Caveats
- **Phase 4 (`1M` vs `RoPE`):** `KHL-v3` beat equally optimized `RoPE` `3/3` SD (`135.61` vs `150.69`) and `3/3` ST (`158.85` vs `161.40`), flat `4×` vs `RoPE +31.4 PPL`.
- **Phase 8N ([Doc 23](23_custom_normalization_reconstruction_report.md), seeds `1–3`):** Isolated `RSLN v1` beat `RMSNorm` `3/3` on `p3_1x` (`−3.64 ± 1.01`), `val13_1x` (`−5.34 ± 3.29`), and `BPB` (`−0.0111`).
- **Stage 1B ([Doc 16](16_khl_native_nonlinear_computation_report.md), seeds `4–6` + `val13`):** `SGB@100` (`133.01 / 137.11`) edged `SwiGLU@100` (`133.56 / 137.16`), while `SGB@50` (`142.89`) and `SCAD@50` (`146.60`) did **not** match `SwiGLU@100` ([Doc 25](25_ffn_responsibility_diagnostic_and_next_math_direction.md)).
- **`[Exploratory / n=1]` Caveat:** Stage 0's `KHL@0%` Same-Time Books win (`150.12` vs `156.42`) is **strictly single-seed (`n=1`) exploratory evidence** and is **NOT** treated as a proven zero-FFN win.

---

## 3. Memory Footprint, Retrieval Capacity, Interference & Context Scaling *(Checklist #3 — Strictly Separated)*

| Dimension | Metric & Verified Evidence (`KHL-v3` / Gate Winner) | `RoPE-Transformer` Reference |
| :--- | :--- | :--- |
| **1. Persistent State Footprint (`O(1)`)** | `17 KB` (`126K`, `L=2, H=4, d=16`), `49.5–51 KB` (`1M`), **`~160–200 KB` (`10M`)**, **`2.390 MB` (`100M`, flat @4K & @16K)** | `O(L)`: `512 KB` @512, `8,192 KB` @8K (`126K`), **`1,152 MB` @16K (`100M`, `482×` larger!)** |
| **2. Finite Retrieval Capacity ([Doc 11](11_khlv3_capacity_saturation_report.md))** | `17 KB` `KHL-v3`: **`N=32` reliable (`98.1%` @1K, `99.65%` @24)**; `N=48` onset (`88.2%`); `N=64` plateau (`74.5%`, $N_{\text{eff}} \approx 47.4$); `N=96` smooth boundary (`48.6%`) | `99.6%` @`N=64` inside `512` window; **`0.3%–1.6%`** @`4K–8K` (`no YaRN/NTK`) |
| **3. Interference (`C3b`, `C4b`, `Gate`)** | `Gate` (`3,000` steps): **`Cand A` `N32=83.29% / N64=44.27% / C3b=42.51%`** (`−1.76` overlap drop); `DQ-KHL` (`b1_unified_noffn`, [Doc 17](17_khl_native_block_proposals_and_experiments.md)): `98.38% N32 / 69.51% N64 / 65.05% C3b / 88.75% C4b` | Strong inside `L_train`, collapses outside window |
| **4. Context-Length Scaling (`1× → 8K`)** | Flat `1×→4×` prose drift (`|Δ| = 0.005–0.013 PPL`); positive `shuf-4x` (`+3.35..+5.23 PPL`); `95.6%` @`16p, 8K` (`100%` overwrites); **`99.96%` `S5 L=12` / `94.46%` `L=32`** | `+31.4 to +32.6 PPL` @`4×` Books drift; fails `S5 H=4` (`0/3`) |

---

## 4. Actual CPU Latency, Throughput & `10M` Training-Time Estimates *(Checklist #4)*

### 4.1 Measured CPU Inference (`L=512`, `4` Cores Xeon @`2.00 GHz`, [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md))

| Model (`Total P`) | Head | Scalar `FP32` | `AVX-512 FP32` | **`AVX-512 Q8`** | `AVX-512 Q4_0` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1M KHL-v3` (`1.08M`) | Dense / Sieve (`4T`) | `959.6 / 932.4` | `5,138.0 / 8,001.8` | `6,970.0 / 9,249.4` | `5,948.1 /` **`9,337.1 tok/s`** (`10.01×`) |
| `10M KHL-v3` (`16.26M`) | Dense / Sieve (`4T`) | `139.4 / 190.6` | `574.8 / 951.2` | **`1,652.9 / 2,211.4 tok/s`** (`11.86×`) | `974.5 / 1,560.8` |
| `10M` `RSLN` (`D=384`) | Norm micro (`1T`) | `680.4 ns` (`RMSNorm`) | `120.7 ns` (`RMSNorm`) | **`109.1 ns` (`RSLN`, `1.11×` faster)** | `—` |

### 4.2 `10M` Training-Time Estimates (Measured vs Projected)

| Target Platform & Model | Run Scope | Measured / Projected Speed | Estimated Wall-Clock Time | Label |
| :--- | :--- | :--- | :--- | :---: |
| **Normal 4-Core PC CPU** (`phase8_0_time_10m_khl3.log`, legacy scalar GEMM) | `10M` (`41.15M` tok C11 Gutenberg, `1` epoch, `B=4, L=128`) | **`362 tok/s`** (`1.42 s/step`, `peakRSS=777 MB`, `ckpt=114 MB`) | **`~31.6 hours`** (`1` seed, legacy) | **Measured** |
| **Same 4-Core PC CPU** *(w/ `AVX-512 8×32` GEMM + fused `(S,P)`)* | `10M` (`1` epoch, `41.15M` tok; `RoPE` legacy `417 tok/s`) | **`~1,500–2,100 tok/s`** (`~4×–6×` from `8.25×–8.91×` GEMM + `4.64×` step) | **`~5.4–7.6 hours`** (`1` seed) | *Projected* |
| **Colab T4 / L4 GPU** (`colab_harboria_debby_fair_10m.py`, PyTorch AMP) | Pre-flight `--lr_sweep` (`7` probes × `200` steps, `seed=99`) | `~15–30K tok/s` (`B=16, T=256`, chunk `32`) | **`~10–20 min` total** | *Projected* |
| **Colab T4 / L4 GPU** (Final `3`-Model Head-to-Head: `RoPE`, `Frozen KHL-v3`, `Cand A`, `3`–`5` seeds) | `180s`–`600s` Same-Time/seed **OR** `800`–`2,000` steps Same-Data/seed | `~15–30K tok/s` (`T4`) / `~40–70K` (`L4`/`A100` w/ CUDA kernel) | **`~30–90 min` (`ST` `180s`, `3` seeds)** / **`~1.5–3.5 hr` (`5` seeds)** | *Projected* |

---

## 5. Continual Learning — Acquisition, Retention & Interference *(Checklist #5 — [Doc 19](19_khl_continual_learning_study.md))*

- **`[Demonstrated]` `CL-1` (3-Domain Real Books, `24/24` runs, `3` seeds):**
  - Episodic `(S_t, P_t)` **does NOT stop parametric forgetting** under `0%` replay (`naive` `forget_A`: `KHL-v3` **`+35.63 ± 3.56 PPL`** vs `RoPE` `+29.07 ± 5.80`).
  - Yet **`KHL-v3` still finished #1 `3/3` seeds overall**: `naive` `MeanEnd = 103.91 ± 0.94` vs `RoPE 108.18 ± 1.41` (**`−4.27 PPL`**); **`replay10` `MeanEnd = 93.63 ± 0.82` vs `RoPE 98.88 ± 0.30` (`−5.25 PPL`, cutting forgetting `76%` to `+8.57 PPL`)**.
  - **Masking > Erasure:** `15` recovery steps (`A_rec15`) restored **`78.9%`** of Domain A loss (`102.07 → 73.83` naive; `75.01 → 68.37` replay10).
- **`[Exploratory]` `CL-2` (Multi-Capability Transfer, `12/12` runs):** Stage A under-budgeted (`1,200` steps); strong LM→KV forward transfer after Stage B (`SGB/B2`: `36.77%`, `KHL-v3`: `28.44%` vs `RoPE` `11.87%`, **noting `CL-2` used `2e-3` LR which likely handicapped RoPE**); `0%`-replay disjoint shift blew up `W_head` across all models.

---

## 6. Complete Burden Budget — 3 Separate Costs + Runtime *(Checklist #6)*

Per-layer FFN / full-block costs at `1M` (`D=128, H=8, L=3`), separating **Stored Size**, **Compute**, **Physical Read Traffic**, and **Measured Runtime** ([`diag_axis6_three_costs.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis6_three_costs.csv), [Doc 25](25_ffn_responsibility_diagnostic_and_next_math_direction.md), [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md)):

| Model (`1M` Tier) | Total Stored Params (`FP32` / `Q4_0` Model Bytes) | FFN `FLOPs` / Layer | FFN `physRead` (`64B` CL `FP32` / `4K` SSD `Q4_0`) | Norm Params (`FLOPs/site`) | Measured `1M` Train / `4T` Decode (`L=512`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Frozen KHL-v3` | `1,080,891` (`4.32 MB` / `0.61 MB`) | `197,120` (`100%`) | `393,216 B` / `57,344 B` (`1.04×` amp) | `896` (`515`, `1 sqrt`) | `3,017 tok/s` ST / `142.9 µs/t` (legacy) |
| **`khl_v3_rsln_p4_swiglu`** ★ | **`1,080,009`** (`4.32 MB` / `0.61 MB`) | `197,120` (`100%`) | `393,216 B` / `57,344 B` (`1.04×` amp) | **`14` (`−98.4%`)** (**`387`, `0 sqrt`**) | **`3,219 tok/s` ST** / `AVX-512`: **`6,970–9,337 tok/s`*** |
| `khl_v3_rsln_p4_sgb100` | `1,083,681` (`4.33 MB` / `0.61 MB`) | `199,840` (`+1.4%`) | `398,144 B` / `57,344 B` (`1.02×` amp) | `14` (`−98.4%`) (`387`, `0 sqrt`) | `2,855 tok/s` ST (`FAIL` Gate 2) |
| `KHL-v3 + SCAD@50` | `933,624` (`3.73 MB` / `0.53 MB`) | **`53,375` (`27.1%`)** | **`107,264 B`** / **`86,016 B` (`5.70×` amp!)** | `896` (`515`) | `1,589 tok/s` `1T` (`+13.0 PPL` reg.) |
| `DQ-KHL (lean)` (`B1`, zero-FFN) | `~745K` (`−31.1%` vs `KHL-v3`) | `0` (`0%`) | `0 B` / `0 B` | `—` | **`103.0 µs/t`** `4T` (`+50–70 PPL` Books) |
| `RoPE-Transformer` | `~1.08M` (`4.32 MB` / `0.61 MB`) | `197,120` | `393,216 B` / `57,344 B` + **`O(L)` KV** | `896` (`515`) | `180.0 µs/t` `4T` (legacy @`L=512`) |

*\*`AVX-512` `1M` decode measured on `KHL-v3` with `RSLN` micro-bench `1.31×` faster than AVX-512 `RMSNorm` (`20.1 ns` vs `26.5 ns`).*  
**Energy Disclaimer (`RAPL = False`):** `/sys/class/powercap` is absent on this VM and no GPU is attached. **No physical Joule measurements exist** — energy claims remain strictly analytical/proportional to FLOPs + physical DRAM/NVMe byte movement until measured on bare-metal RAPL / `nvidia-smi` hardware.

---

## 7. Pre-Registered `10M` Launch Protocol, RoPE LR Fairness & Roadmap *(Checklist #7)*

### 7.1 Mandatory RoPE LR Fairness Rule (Implemented in [`colab_harboria_debby_fair_10m.py`](experiments/phase8_10m/colab_harboria_debby_fair_10m.py) / [`.ipynb`](experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb))
- Default `--rope_lr` has been **updated from `2e-3` → `5e-4`** (preventing the `10M` RoPE handicap).
- **Mandatory pre-flight `--lr_sweep`** on independent tuning **`seed=99`** (disjoint from evaluation seeds `42, 123, 999, 2025, 7777`):
  - `RoPE` grid: **`{2.5e-4, 5.0e-4, 1.0e-3, 2.0e-3}`**
  - `KHL` / Harboria grid: **`{5.0e-4, 1.0e-3, 1.5e-3}`**
- **Wired & Verified in Colab `10M` Suite (26 Models, `--verify` 26/26 PASS):** Protected `khl_v3_s` (`Frozen KHL-v3`), `khl_v3_rsln_p4` (`Combo A` 5/5 Gate Winner), **`ruby_v1_hbc`** (`Ruby-v1` Dense Main: `HBC v1` 50% FFN, `7.62M`), **`ruby_v1_hbc_slab`** (`Ruby-v1` Storage-Native MoE: `HBC-Slab v1` w/ `2-Bit` Router Sieve + Switch Balance, `9.73M`), and `rope_99m` are all wired & verified in [`colab_harboria_debby_fair_10m.py`](experiments/phase8_10m/colab_harboria_debby_fair_10m.py) / [`.ipynb`](experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb) under `--models ruby10m --lr_sweep` (or `--models gate10m --lr_sweep` for the strict 3-model Phase 8 Gate).
- **Real `100M` Colab Head-to-Head Suite (`--verify` 4/4 PASS):** [`experiments/phase9_100m_and_ruby300m/colab_ruby_100m_h2h.py`](experiments/phase9_100m_and_ruby300m/colab_ruby_100m_h2h.py) / [`.ipynb`](experiments/phase9_100m_and_ruby300m/colab_ruby_100m_h2h.ipynb) pits `rope_100m` (`103.06M`, `1,152 MB` KV @16K) vs `combo_a_100m` (`103.94M`) vs **`ruby_v1_hbc`** (`82.49M`, `49.5%` FFN) vs **`ruby_v1_hbc_slab`** (`107.80M` stored / `~81.9M` active), all KHL/Ruby models locked at **`2.32 MB` fixed `O(1)` state** (`496×` smaller than RoPE @16K).
- **Standalone From-Scratch `Ruby-Inception-300M` Package (`--verify` + End-to-End Smoke PASS):** [`experiments/ruby_inception_300m/`](experiments/ruby_inception_300m/) (`config.py`, `model.py`, `train.py`, `infer_sieve.py`, `colab_ruby_inception_300m.ipynb`, `README.md`) — **`299,993,210` exact dense params** (`300m_dense`: `D=1024` native `FWHT`, `H=32, d=32, L=24, V=32,768`, **`98` `RSLN v1` norm params**, **`6.19 MB` fixed `O(1)` state forever**, `Q2-Sieve v1` `−93.0%` head BW) or **`300m_slab`** (`428.77M` stored / `294.29M` active).

### 7.2 `10M` Acceptance Criteria & Go/No-Go Checklist
- **Go Criteria to Claim `10M` Milestone:** `khl_v3_rsln_p4` (`Combo A`) and/or `ruby_v1_hbc` (`Ruby-v1`) matches or beats **both** LR-tuned `RoPE-Transformer` and protected `Frozen KHL-v3` across `≥3` (target `5`) seeds on `1×–8×` non-overlapping BPB + `4×` real-vs-shuffled control + Sealed Vault OOD Gutenberg books + in-context associative copy gain + fixed `O(1)` live state bytes.
- **Known Limitations (Honest Record):** (1) At `1M` fixed `400` steps, `HBC v1 (50%)` has a `+2.27` unseen `val13` gap vs `SwiGLU@100` (while **beating** `SwiGLU@100` by `−4.85 PPL` on `45s 4T` Same-Time); `10M`/`100M` GPU runs must verify whether `HBC v1 (50%)` closes or beats `Combo A` at scale. (2) Effective state capacity is finite (`N≈32` reliable in `17 KB` at `1M`). (3) Episodic state does not stop parametric forgetting without replay (`replay10`). (4) `dist_shuf` at `1M` shows recall concentrated in recent `64–128` tokens. (5) Physical energy (`J/tok`), real Gen4/Gen5 NVMe `io_uring` throughput, and fused GPU CUDA/Triton timings remain to be measured on dedicated GPU/NVMe hardware.

### 7.3 Post-`10M` Ruby Research Roadmap
1. **Execute `10M` (`--models ruby10m`), `100M` (`colab_ruby_100m_h2h.ipynb`), and `Ruby-Inception-300M` (`colab_ruby_inception_300m.ipynb`) on Colab A100/L4 GPUs:** Gather multi-seed GPU evidence on FineWeb-Edu / WT2 / Sealed Vault across `RoPE`, `Combo A`, `Ruby-v1 (HBC 50%)`, and `Ruby-v1 (HBC-Slab)`.
2. **GPU Kernel Track ([Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md) §5):** Fuse `_khl_v3_chunk_step` (`d=16/32` `(S_t, P_t)` scan), `RSLN v1`, and `FWHT` butterfly slices into a single Triton/CUDA kernel for `3–5×` higher A100/H100 training throughput.
3. **`Lila` `Kestrel` Storage-Native Runtime ([Doc 21](21_lila_asi_storage_native_codesign.md) + [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md) §4):** Wire `HBC-Slab v1` checkpoints into Lila's `Kestrel` `io_uring` `QD ≥ 16` + `256 KiB` wafer streamer + `Q2-Sieve v1` on real Gen4/Gen5 NVMe before any `100B–1T` throughput claim.
4. **Deeper Stack (`L ≥ 24`) Consolidation:** Monitor `HBC-Slab` router load balance, `RSLN` scalar drift, and `S5`/long-context recall at `100M–300M` depth.
