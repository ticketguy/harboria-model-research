# Phase B Retrieval Upgrade, Readout Autopsy & `G2` Compression-Cliff Ablation

- **Date:** 2026-12-08
- **Executable:** [`eval_phase_b_g2_ablation.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/eval_phase_b_g2_ablation.cpp)
- **Log:** [`phase_b_g2_ablation.log`](file:///home/ticket/workspaces/memory-fabric/paper/phase_b_g2_ablation.log)
- **Bridges:** `staging/build/bridges/bridge_L1_r{32,64,128,256,512}.asibrg` (fitted via `calibrate_phase_b_bridge` + `fit_phase_b_bridges.py` on `8,138` tokens, `0%` overlap with `seed=20261205`)
- **Dataset:** `100` fresh blind facts (`8` categories) + `1,000` distractors (`0` UTF-8 text stored in Fabric, strict word-boundary `contains_word` scoring).

---

## 1. Task 2A — Retrieval Upgrade (`R0`..`R3`)

| Method | Top-1 | Top-5 | `identifiers_codes` | `numeric_metrics` | `dates` | `durations` | `locations` | `operational_instructions` | `two_hop_csr` | `temporal_supersession` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_baseline_L22` (mean-pooled Layer 22) | `65/100` | `87/100` | `7/13` | `10/13` | `13/13` | `13/13` | `3/12` | `6/12` | `10/12` | `3/12` |
| `R1_entity_pool` (stopword-filtered Layer 22) | `64/100` | `80/100` | `8/13` | `10/13` | `13/13` | `13/13` | `1/12` | `8/12` | `11/12` | `0/12` |
| **`R2_hybrid_key`** (`0.55*k_entity + 0.45*k_trigram`, `256`-D hash, `0` prose) | **`100/100`** | **`100/100`** | **`13/13`** | **`13/13`** | **`13/13`** | **`13/13`** | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12`** |
| `R3_top5_rerank` (L22 entity top-5 + trigram rerank) | `80/100` | `80/100` | `12/13` | `11/13` | `13/13` | `13/13` | `4/12` | `12/12` | `12/12` | `3/12` |

---

## 2. Task 2B — Readout Loss Autopsy (Identical `R0_baseline_L22` Top-1 Slot)

| Arm | Exact (`/100`) | 95% Wilson CI | `dates` | `identifiers_codes` | `numeric_metrics` | `locations` | Loss vs Previous Arm |
|---|---:|---|---:|---:|---:|---:|---|
| `Arm0_TextRAG_Full` | **`50/100`** | `40.4%–59.6%` | **`13/13`** | `7/13` | `10/13` | `3/12` | Ceiling (same `R0` top-1 slot) |
| `Arm1_TextRAG_M20` (first `20` tokens only) | **`38/100`** | `29.1%–47.8%` | **`1/13`** | `7/13` | `10/13` | `3/12` | **`-12/100` (`M=20` truncation cuts off dates)** |
| `Arm2_Neural_fp64_r512_M20` (`ASIBRG01` no quant) | **`36/100`** | `27.3%–45.8%` | `1/13` | `5/13` | `9/13` | `3/12` | `-2/100` (bridge approximation error) |
| `Arm3_Neural_q4_0_r512_M20` (`ASIBRG01` + `q4_0`) | **`36/100`** | `27.3%–45.8%` | `1/13` | `5/13` | `10/13` | `3/12` | `0/100` (`q4_0` quantization loss = 0) |

**Diagnosis:** Almost the entire same-search readout gap (`50% -> 36%`) is **`M=20` token truncation (`-12` points, `13/13 -> 1/13` on `dates`)**, NOT `q4_0` (`0` loss) or the `ASIBRG01` bridge (`-2` points).

---

## 3. Task 3 — `G2` Compression-Cliff Pareto Table (`M`, `r`, `quant`)

Fixed metadata+index overhead = **`320 B/slot`** (`256 B` 2-bit sketch + `64 B` slot metadata).

| Arm | `M` | `r` | Quant | Exact (`/100`) | 95% Wilson CI | Payload B/slot | Meta+Idx B/slot | Total B/slot | `dates` | `ids` | `num` | `loc` |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `SweepQ_q8_0_r512_M20` | 20 | 512 | `q8_0` | **`38/100`** | `[29.1%, 47.8%]` | 11,968 | 320 | 12,288 | 1/13 | 5/13 | 10/13 | 3/12 |
| `Arm2_Neural_fp64_r512_M20` | 20 | 512 | `fp64` | **`36/100`** | `[27.3%, 45.8%]` | 90,112 | 320 | 90,432 | 1/13 | 5/13 | 9/13 | 3/12 |
| `Arm3_Neural_q4_0_r512_M20` | 20 | 512 | `q4_0` | **`36/100`** | `[27.3%, 45.8%]` | 6,336 | 320 | 6,656 | 1/13 | 5/13 | 10/13 | 3/12 |
| `SweepR_q4_M20_r256` | 20 | 256 | `q4_0` | **`35/100`** | `[26.4%, 44.7%]` | 3,456 | 320 | 3,776 | 1/13 | 4/13 | 10/13 | 2/12 |
| `SweepQ_q2_0_r512_M20` | 20 | 512 | `q2_0` | **`34/100`** | `[25.5%, 43.7%]` | 4,224 | 320 | 4,544 | 1/13 | 5/13 | 9/13 | 2/12 |
| `SweepR_q4_M20_r128` | 20 | 128 | `q4_0` | `27/100` | `[19.3%, 36.4%]` | 2,016 | 320 | 2,336 | 0/13 | 3/13 | 8/13 | 0/12 |
| `SweepR_q4_M20_r64` | 20 | 64 | `q4_0` | `23/100` | `[15.8%, 32.2%]` | 1,296 | 320 | 1,616 | 0/13 | 0/13 | 7/13 | 0/12 |
| `SweepR_q4_M20_r32` | 20 | 32 | `q4_0` | `6/100` | `[2.8%, 12.5%]` | 936 | 320 | 1,256 | 0/13 | 0/13 | 1/13 | 0/12 |
| `SweepM_q4_r512_M12` | 12 | 512 | `q4_0` | `1/100` | `[0.2%, 5.4%]` | 4,032 | 320 | 4,352 | 0/13 | 0/13 | 0/13 | 0/12 |
| `SweepM_q4_r512_M8` | 8 | 512 | `q4_0` | `0/100` | `[0.0%, 3.7%]` | 2,880 | 320 | 3,200 | 0/13 | 0/13 | 0/13 | 0/12 |
| `SweepM_q4_r512_M4` | 4 | 512 | `q4_0` | `0/100` | `[0.0%, 3.7%]` | 1,728 | 320 | 2,048 | 0/13 | 0/13 | 0/13 | 0/12 |
| `SweepM_q4_r512_M2` | 2 | 512 | `q4_0` | `0/100` | `[0.0%, 3.7%]` | 1,152 | 320 | 1,472 | 0/13 | 0/13 | 0/13 | 0/12 |
| `SweepM_q4_r512_M1` | 1 | 512 | `q4_0` | `0/100` | `[0.0%, 3.7%]` | 864 | 320 | 1,184 | 0/13 | 0/13 | 0/13 | 0/12 |
