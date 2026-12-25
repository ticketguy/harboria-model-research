# Phase B Fair Comparison & Multi-Fact Scaling Report

**Date:** 2026-12-04  
**Dataset Seed:** `20261205` (100 brand-new facts + 1,000 distractors, verified 0% word/name overlap with all prior sets)  
**Frozen Engine:** `/tmp/ember-mf-phase-b-fair/frozen_sdk/`  
**Frozen Bridge:** `/tmp/ember-mf-phase-b/bridge_L1_r512.asibrg`  
**Frozen Admission Gate:** `tau_admit = 2.5` (no tuning)  
**Evaluator:** [eval_phase_b_fair_comparison.cpp](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_b_fair_comparison.cpp)  
**Raw JSON Results:** [PHASE_B_FAIR_COMPARISON_RESULTS.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/PHASE_B_FAIR_COMPARISON_RESULTS.json)

---

## 1. Why We Ran This Test (In Plain English)

In our earlier Phase B test (`seed = 20261204`), the **Native Neural Readout** (which injects stored brain-state vectors directly into the model) was tested using its own search results, while **Text-RAG** (which pastes plain text into the prompt) was handed the exact right answer directly from the test script. That was not a fair comparison.

To make a **strictly fair, apples-to-apples comparison**, we built a brand-new set of **100 unseen facts** and **1,000 distractor sentences** (`seed = 20261205`) using completely new company names, mineral codes, cities, and action words (checked at startup to have 0% overlap with calibration data, `NB-01..NB-10`, and `seed = 20261204`).

Then we ran **one** memory search per question and handed the **exact same search results** to all four methods:
- **A. Text-RAG (Top-1):** Pastes the plain text of the #1 search result into the prompt.
- **B. Native Neural Readout (Top-1):** Feeds the stored neural trace of that same #1 search result directly into the model.
- **C. Text-RAG (Top-3):** Pastes the plain text of the top 3 search results into the prompt.
- **D. Native Neural Readout (Top-3 Side-by-Side):** Feeds the top 3 neural traces one after another into the model (without blending them together, so they don't blur into each other).

We also ran a **Multi-Fact Scaling Test** (`K = 1, 5, 10, 20` facts given at once) on 10 questions to see whether Native Neural Readout is faster or more accurate than Text-RAG when many facts are loaded together.

---

## 2. Main Takeaways

1. **Both Methods Use the Same Search, and Search Misses Hurt Both:**  
   The Layer-22 search found the right memory at rank #1 **65% of the time (`65/100`)** and inside the top 3 **82% of the time (`82/100`)**. Because neither method cheated with oracle text, both were limited by what search returned.
2. **Text-RAG Still Beats Native Neural Readout on Accuracy (by 16–19 Points):**  
   - At Top-1: **Text-RAG got 52% (`52/100`)** vs **Native Neural Readout at 36% (`36/100`)**.  
   - At Top-3: **Text-RAG got 63% (`63/100`)** vs **Native Neural Readout at 44% (`44/100`)**.  
   - Almost all of this gap comes from one category — **dates** (e.g., *"April 12, 2031"*), where Text-RAG got **100% (`13/13`)** while Native Neural Readout got **7.7% (`1/13`)** at Top-1 and **15.4% (`2/13`)** at Top-3. On **durations** (`100%`), **numeric metrics** (`76.9%` Top-1 / `84.6%` Top-3), and **temporal updates** (`25%` Top-1 / `33.3%` Top-3), Native Neural Readout matched Text-RAG point for point.
3. **Top-3 Side-by-Side Helps Native Neural Readout (+8 Points):**  
   Feeding the top 3 memories side-by-side (`asi_mf_readout_multi_slot`) raised Native accuracy from **36% to 44%** without causing blur, showing that multi-slot readout works as intended.
4. **Speed Is a Tie, Both in 4-Way Eval and Multi-Fact Scaling (`K = 1..20`):**  
   - In the 4-way test, Top-1 took **4.23 s** (Text-RAG) vs **4.27 s** (Native). Top-3 took **5.97 s** (Text-RAG) vs **5.91 s** (Native).  
   - In the Multi-Fact Scaling test (`K = 1, 5, 10, 20`), Native Neural Readout **ties** Text-RAG on speed (within ~1–10% at every `K`, e.g., **17.83 s vs 17.71 s** at `K = 20`) and **loses** on accuracy (**60–80%** vs **90–100%**). Why? Because Native Neural Readout currently sends **~18 embedding positions per fact** (`357.5` positions at `K = 20`, nearly identical to `367.0` text tokens) through the full model.

---

## 3. Fair 4-Way Comparison Results (`n = 100`, `seed = 20261205`)

Search performance across all 100 questions (average search time: **10.6 ms**, all 100 queries passed `tau_admit = 2.5`):
- **Search Top-1 Hit Rate:** **65.0%** (`65/100`, 95% Wilson CI: `55.3% – 73.6%`)
- **Search Top-3 Hit Rate:** **82.0%** (`82/100`, 95% Wilson CI: `73.3% – 88.3%`)

| Method | Correct | Accuracy | 95% Wilson CI | Avg Total Time | Avg Context Size |
|---|---:|---:|---:|---:|---:|
| **A. Text-RAG (Top-1 Same Search)** | 52 / 100 | **52.0%** | `42.3% – 61.5%` | 4,228.1 ms (4.23 s) | 21.98 text tokens |
| **B. Native Neural Readout (Top-1 Same Search)** | 36 / 100 | **36.0%** | `27.3% – 45.8%` | 4,266.9 ms (4.27 s) | 18.65 neural positions |
| **C. Text-RAG (Top-3 Same Search)** | 63 / 100 | **63.0%** | `53.2% – 71.8%` | 5,973.0 ms (5.97 s) | 59.63 text tokens |
| **D. Native Neural Readout (Top-3 Side-by-Side)** | 44 / 100 | **44.0%** | `34.7% – 53.8%` | 5,914.1 ms (5.91 s) | 55.73 neural positions |

> [!NOTE]
> **About timing breakdown:** In Native Neural Readout, converting the stored trace via the bridge took **55.4 ms** (Top-1) and **44.9 ms** (Top-3), and feeding the positions into the model (`lila_asi_eval_embd`) took **929.2 ms** (Top-1) and **2,667.3 ms** (Top-3). Total end-to-end time is virtually identical to Text-RAG because both methods push ~19–22 positions per fact through the model.

### Breakdown by Question Category (`n = 100`)

| Category | Count | Search Top-1 | Search Top-3 | A: Text-RAG (Top-1) | B: Native (Top-1) | C: Text-RAG (Top-3) | D: Native (Top-3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `identifiers_codes` | 13 | 53.8% | 76.9% | 53.8% | 38.5% | 69.2% | 53.8% |
| `numeric_metrics` | 13 | 76.9% | 84.6% | 76.9% | **76.9%** | 84.6% | **84.6%** |
| `dates` | 13 | 100.0% | 100.0% | 100.0% | **7.7%** | 100.0% | **15.4%** |
| `durations` | 13 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | **100.0%** |
| `locations` | 12 | 25.0% | 66.7% | 25.0% | 16.7% | 66.7% | 33.3% |
| `operational_instructions` | 12 | 50.0% | 100.0% | 25.0% | 16.7% | 41.7% | 25.0% |
| `two_hop_csr` | 12 | 83.3% | 91.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| `temporal_supersession` | 12 | 25.0% | 33.3% | 25.0% | **25.0%** | 33.3% | **33.3%** |

**What this table tells us:**
- **Why `two_hop_csr` is 0% for all four methods:** In this test, we passed only the direct search results (`top_k = 1` or `top_k = 3`) without running the 2-hop graph follower. Search found the first hop (`83.3%` at Top-1), but the final answer lives in the second hop, so neither Text-RAG nor Native Readout saw the second hop.
- **Where Native Readout shines:** On `durations` (`100%`), `numeric_metrics` (`76.9%` / `84.6%`), and `temporal_supersession` (`25%` / `33.3%`), Native Neural Readout matches Text-RAG 100%.
- **Where Native Readout struggles:** On `dates` (`7.7%` / `15.4%` vs `100%` for Text-RAG), `locations` (`16.7%` / `33.3%` vs `25%` / `66.7%`), and multi-token `identifiers_codes`.

---

## 4. Multi-Fact Prefill Scaling Test (`K = 1, 5, 10, 20` Facts at Once)

We tested 10 single-hop questions where each query asked about **one target fact** placed among **`K` total facts** (`1, 5, 10, or 20` facts loaded into context together). To avoid position bias, the target fact was placed at a rotating position inside the `K` facts.

| `K` (Facts Loaded) | Text-RAG Accuracy | Native Accuracy | Text-RAG Prefill | Native Prefill | Text-RAG Total | Native Total | Text Tokens vs Native Positions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **100%** (`10/10`) | 70% (`7/10`) | 3,687.9 ms | 4,053.4 ms | **4,357.3 ms** | 4,813.0 ms | `21.5` toks vs `18.1` pos |
| **5** | **100%** (`10/10`) | 80% (`8/10`) | 6,246.9 ms | **5,969.0 ms** | 6,732.0 ms | **6,473.2 ms** | `94.5` toks vs `90.1` pos |
| **10** | **100%** (`10/10`) | 60% (`6/10`) | 10,805.8 ms | **10,495.4 ms** | 11,241.5 ms | **10,934.1 ms** | `184.6` toks vs `178.4` pos |
| **20** | **90%** (`9/10`) | 70% (`7/10`) | **17,194.7 ms** | 17,326.9 ms | **17,711.5 ms** | 17,826.6 ms | `367.0` toks vs `357.5` pos |

### Honest Verdict on Speed & Accuracy as `K` Grows
- **Speed: TIE.** Native Neural Readout does **not** win on prefill speed as `K` grows. At `K = 5` and `K = 10` it is ~3–4% faster; at `K = 1` it is ~10% slower; at `K = 20` it is ~0.6% slower (`17.83 s` vs `17.71 s`). Because each neural memory slot feeds ~18 positions into `lila_asi_eval_embd`, the number of positions scales linearly with `K` (`18.1 -> 90.1 -> 178.4 -> 357.5`), almost matching the text token count (`21.5 -> 94.5 -> 184.6 -> 367.0`). For Native Readout to become faster than Text-RAG at large `K`, each memory slot would need to be compressed into **fewer positions** (for example, 1–4 summary positions instead of ~18 token-aligned positions).
- **Accuracy: Text-RAG WINS.** Across `K = 1..20`, Text-RAG stayed at **90–100%** while Native Neural Readout stayed at **60–80%**.
