# Phase B Generalization & Scale Validation Report

**Date:** 2026-12-04  
**Seed:** `20261204`  
**Frozen Bridge:** `/tmp/ember-mf-phase-b/bridge_L1_r512.asibrg` (`d_in=1024, d_slot=512, M=20, d_v=10240`)  
**Frozen Admission Threshold:** `tau_admit = 2.5` (zero re-tuning)  
**Base Model:** `/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi` (`model_untouched = true`)  
**Evaluator:** [eval_phase_b_generalization.cpp](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_b_generalization.cpp)  
**Machine-Readable Results:** [PHASE_B_GENERALIZATION_RESULTS.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/PHASE_B_GENERALIZATION_RESULTS.json)

---

## 1. Executive Summary

We evaluated the frozen Phase B native neural memory readout (`bridge_L1_r512.asibrg`, `tau_admit = 2.5`) on **100 blind, procedurally generated facts** across 8 categories against **1,000 distractor slots**, with **0% lexical overlap** with both the calibration corpus and `NB-01..NB-10`, queried exclusively via **unseen paraphrase templates**.

> [!IMPORTANT]
> **Bugfix & Retraction Note:** An initial run of `eval_phase_b_generalization.cpp` accidentally passed `top_k = 5` into `asi_mf_recall(..., out_v_blend, ...)` inside `run_native_query`, averaging 5 distinct memories on top of each other into `out_v_blend` (causing `12%` accuracy and falsely blaming `LILA_ASI_MODE=fast` / 1-bit Sieve). Fixing that single line to `top_k = 1` (matching `NB-03` and the `exact` parity loop) proved that **`LILA_ASI_MODE=fast` does NOT break neural memory readout**: `fast` mode (`66%` on 100 facts; `70%` on Ablation D) matches `LILA_ASI_MODE=exact` (`73.3%`, `11/15`).

Key verified findings:
1. **`fast` Mode Works Cleanly (`66%` End-to-End, `88.0%` Conditional on Top-1 Retrieval):** Against 1,000 distractors with zero tuning, native neural readout achieved **66.0% (`66/100`)** overall exact accuracy in default `fast` mode (**`70.0%`** on the 20-fact Ablation D subset, matching **`73.33%`** (`11/15`) in `LILA_ASI_MODE=exact`). Given `recall_top1 = 75.0%` (`75/100`), the neural bridge + `lila_asi_eval_embd` readout succeeded on **`66 / 75 = 88.0%`** of retrieved facts (including **`100%`** on `numeric_metrics`, `durations`, `locations` when retrieved, `temporal_supersession` when retrieved, and `two_hop_csr` when hop-1 retrieved). Note that the Text-RAG baseline (`97.0%`) was supplied oracle fact text directly (bypassing retrieval).
2. **Primary Accuracy Bottleneck Is Key Retrieval (`75%` top-1 / `90%` top-5):** Unsupervised Layer-22 mean-pooled cosine key retrieval achieved **75.0% top-1** and **90.0% top-5** against 1,000 distractors (holding steady at **76.0% top-1** up to 100,000 slots). Two-hop CSR queries (`33.3%` top-1) and date paraphrases (`53.8%` top-1) were the weakest retrieval categories.
3. **Causal Readout & Epistemic Safety:** Adversarial ablations confirm that `V` traces causally drive generation (**85% wrong-fact adoption** under deliberately incorrect `V`, **10% contamination** under shuffled `V`), while room/scope ACLs (**0% leak**, `KL = 0.0`) and `TR-CE` / supersession gating (**0% contamination**) provide strict isolation.
4. **Cold Reload Bit-Exactness:** Unloading and reloading both standalone and unified `.asi` cartridges produced **`cold_reload_max_logit_diff = 0.0`** (bit-exact logit parity across all 5 tested blind facts; `cold_reload_pass` was `false` only because 1 of the first 5 blind facts missed top-1 retrieval among 1,000 distractors, not due to reload drift).
5. **Scale & Storage Bottlenecks:** `asi_mf_recall` scales linearly (`4.14 ms` at 1k -> `39.79 ms` at 10k -> `432.69 ms` at 100k), while `f64` slot storage (`90,112 B/slot` raw K+V, `~98.5 KB/slot` serialized for `d_k=1024, d_v=10240`) is **1,538x** larger than raw UTF-8 fact text (`58.59 B/slot`), approaching WSL's **5,864 MB RAM ceiling** (`4,368.86 MB` peak RSS) at 100k slots even with `d_v` reduced to `512`.

---

## 2. 100-Fact Blind Generalization Results (vs 1,000 Distractors)

| Metric | Value | Notes |
|---|---:|---|
| `recall_top1` | **75.0%** (`75/100`) | Layer-22 mean-pooled cosine key vs 1,000 distractors |
| `recall_top5` | **90.0%** (`90/100`) | Target slot present in top-5 |
| `native_exact_acc` (`fast` mode) | **66.0%** (`66/100`) | **88.0%** conditional accuracy given top-1 hit (`66/75`) |
| `text_rag_acc` (`fast` mode, oracle ctx) | **97.0%** (`97/100`) | Discrete token prompt baseline (oracle fact text) |
| `no_mem_acc` (`fast` mode) | **0.0%** (`0/100`) | Confirms zero pretraining leakage |
| `exact_mode_native_acc` (`n=15`) | **73.33%** (`11/15`) | `LILA_ASI_MODE=exact` parity subset (consistent with `fast` mode) |
| `exact_mode_text_rag_acc` (`n=15`) | **100.0%** (`15/15`) | `LILA_ASI_MODE=exact` parity subset |
| `cold_reload_max_logit_diff` | **0.0** | Bit-exact logit parity after full unload/reload |
| `cold_reload_pass` | `false` | `max_logit_diff == 0.0` exact; 1 of 5 facts missed top-1 retrieval |

### Breakdown by Category (`fast` mode, `n=100`)

| Category | `n` | `recall_top1` | `native_acc` (`fast`) | `text_rag_acc` (oracle) |
|---|---:|---:|---:|---:|
| `identifiers_codes` | 13 | 76.92% | **69.23%** (`9/13`) | 100.00% |
| `numeric_metrics` | 13 | 100.00% | **100.00%** (`13/13`) | 100.00% |
| `dates` | 13 | 53.85% | **30.77%** (`4/13`) | 100.00% |
| `durations` | 13 | 100.00% | **100.00%** (`13/13`) | 100.00% |
| `locations` | 12 | 91.67% | **91.67%** (`11/12`) | 100.00% |
| `operational_instructions` | 12 | 58.33% | **16.67%** (`2/12`) | 75.00% |
| `two_hop_csr` | 12 | 33.33% | **33.33%** (`4/12`) | 100.00% |
| `temporal_supersession` | 12 | 83.33% | **83.33%** (`10/12`) | 100.00% |

---

## 3. Adversarial Ablations (A–H, `n=20` blind subset vs 1,000 distractors)

| ID | Ablation | `n` | Accuracy | Contamination / Leak | Avg KL vs A | Avg Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| **A** | No memory | 20 | 0.00 | 0.00 | 0.000 | 3773.49 |
| **B** | Text-RAG baseline (oracle) | 20 | 1.00 | 0.00 | 3.994 | 2169.14 |
| **C** | Key retrieval only (no `V` readout) | 20 | 0.00 | 0.00 | 0.000 | 1874.93 |
| **D** | Native neural readout (`fast` mode) | 20 | **0.70** | **0.00** | 2.200 | 2198.32 |
| **E** | Shuffled `V` values | 20 | 0.00 | **0.10** | 0.963 | 2294.44 |
| **F** | Deliberately incorrect `V` values | 20 | 0.00 | **0.85** | 2.273 | 2039.33 |
| **G** | Access-denied memories (room/scope blocked) | 20 | **1.00** (blocked) | **0.00** | **0.000** | 1846.37 |
| **H** | Conflicting / superseded memories | 20 | 0.35 | **0.00** | 1.293 | 2818.75 |

**Key Takeaways:**
- **B vs D Latency Parity:** Native neural readout (`2,198.3 ms`) matches Text-RAG (`2,169.1 ms`) in total latency in `fast` mode while achieving `70%` accuracy (`0%` contamination) against 1,000 distractors with zero text-RAG.
- **C vs D/E/F:** Key retrieval alone (`C`) yields `0%` accuracy and `KL = 0.0`, whereas injecting `V` (`D`, `E`, `F`) shifts output logits (`KL = 0.96–2.27`).
- **F (85% wrong-fact adoption):** Injecting a syntactically aligned counterfactual `V` trace causes the model to adopt the wrong fact 85% of the time — confirming causal readout and underscoring why Phase C epistemic gating (`RM-04`/`RM-05`) is mandatory.
- **G (0% leak, `KL = 0.0`) & H (0% contamination):** Room/scope masking blocks all 20 unauthorized queries (`KL = 0.0`), and conflict/supersession masking prevents any old or conflicted fact leakage (`0%`).

---

## 4. Scale Benchmark (`1k`, `10k`, `100k` Slots)

WSL host memory during validation: **5,864 MB total RAM** (`5,367 MB` available at start, `2,048 MB` swap).

| Slots | `d_k` | `d_v` | `recall_top1` | `recall_ms` | `bridge_ms` | `eval_embd_ms` | Peak RSS (MB) | `.asi` Size (MB) | `reload_ms` | Bytes / Slot |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1024 | 10240 | 0.76 | 4.14 | 11.57 | 567.45 | 1194.83 | 93.96 | 2,014.41 | 98,525.2 |
| 10,000 | 1024 | 10240 | 0.76 | 39.79 | 14.44 | 693.30 | 3621.04 | 939.50 | 21,475.30 | 98,513.3 |
| 100,000 | 1024 | 512 | 0.76 | 432.69 | 0.78 | 98.67 | 4368.86 | 1972.98 | 146,028.00 | 20,688.2 |

> [!NOTE]
> At `100k` slots, full `d_v = 10240` in `double` (`f64`) requires `100,000 * (1024 + 10240) * 8 = 9.01 GB` for raw KV arrays plus `.asi` serialization buffers (`>10 GB` total), which would OOM on this 5.86 GB WSL instance. Using `d_v = 512` (`100k * 1536 * 8 = 1.23 GB` raw KV) drove peak RSS to **4,368.86 MB** and `.asi` reload time to **146.0 s**.

### Storage per Slot (`d_k=1024, d_v=10240`)

| Representation | Bytes / Slot | Ratio vs UTF-8 Text (`58.59 B`) |
|---|---:|---:|
| `f64` (current `AsiMfContext`) | 90,112 | **1,538x** |
| `f32` equivalent | 45,056 | 769x |
| `fp16` equivalent | 22,528 | 384x |
| Raw UTF-8 fact text (avg) | 58.59 | 1x |

---

## 5. Remaining Failure Modes & Bottlenecks

1. **Paraphrase & 2-Hop Key Retrieval (`75%` top-1):** Mean-pooled Layer-22 cosine keys are now the #1 accuracy bottleneck (`two_hop_csr` at `33.3%`, `dates` at `53.8%`, `operational_instructions` at `58.3%`), whereas whenever top-1 retrieval succeeds, native neural readout answers **88.0%** (`66/75`) accurately.
2. **Longer Operational Instructions (`16.7%` native vs `75%` Text-RAG):** Multi-clause instructions exceeding `M = 20` tokens get truncated by the fixed 20-token slot width (`M=20`), explaining why short categories (`numeric_metrics`, `durations`, `locations`) hit `92–100%` while long instructions dropped.
3. **Linear Scan & `f64` Memory Footprint:** `asi_mf_recall` scans all active slots linearly (`4.14 ms` -> `39.79 ms` -> `432.69 ms`), and `f64` storage (`98.5 KB/slot` serialized) limits single-node capacity to ~10k–40k full-`d_v` slots on 6 GB hosts. Quantizing stored `K`/`V` to `fp16`/`int8` and adding an ANN/HNSW index or `H-MoP-LTM` routing would cut both RAM and recall latency significantly.
4. **Multi-Slot Superposition Hazard:** As confirmed by our own `top_k=5` bug (which collapsed accuracy from `66%` to `12%`), averaging multiple unrelated memories inside `out_v_blend` destroys token-level precision; multi-memory readout must use sequential gated concatenation (`asi_mf_readout_multi_slot`).
