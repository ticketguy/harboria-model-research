# Section 12 Design Note — `G2` Discrete Codebook & Variable-Length `M_i` Pilot

- **Date:** 2026-12-08
- **Follow-Up 1 Executable:** [`eval_followup1_varlen_paraphrase.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/eval_followup1_varlen_paraphrase.cpp) · Log: [`followup1_varlen_paraphrase.log`](file:///home/ticket/workspaces/memory-fabric/paper/followup1_varlen_paraphrase.log)
- **Follow-Up 2 Calibrator & Pilot:** [`calibrate_g2_codebooks.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/calibrate_g2_codebooks.cpp) · [`eval_followup2_g2_codebook_pilot.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/eval_followup2_g2_codebook_pilot.cpp) · Logs: [`g2_codebooks_calib.log`](file:///home/ticket/workspaces/memory-fabric/paper/g2_codebooks_calib.log), [`followup2_g2_codebook_pilot.log`](file:///home/ticket/workspaces/memory-fabric/paper/followup2_g2_codebook_pilot.log)
- **Bridge:** `staging/build/bridges/bridge_L1_r256.asibrg`
- **Calibration Corpus:** `/tmp/ember-mf-phase-b/calib_dump.bin` (`8,138` disjoint Layer-1 tokens, `0%` overlap with `seed=20261205`)
- **Dataset:** `100` blind facts (`8` categories, `seed=20261205`) + `1,000` distractors + `25`-item zero-lexical-overlap paraphrase subset (`0` UTF-8 text stored, `0` source token IDs stored, strict word-boundary `contains_word` scoring).

---

## 1. Why Continuous Vectors Hit a `~1,256–3,776 B/slot` Floor

Task 3 (`G2-COMPRESSION-CLIFF-20261208`) proved that continuous dense projections (`q4_0` / `q2_0` / `q8_0` over `r × M` Layer-1 vectors) cannot break below `~1,256–3,776 B/slot` without collapsing readout accuracy:
- Reducing `M` below `20` (`M <= 12`) drops exact-match from `36/100` to `1/100` (`M=12`) and `0/100` (`M <= 8`).
- Reducing `r` below `256` drops exact-match from `35/100` (`r=256`, `3,776 B/slot`) to `27/100` (`r=128`, `2,336 B`), `23/100` (`r=64`, `1,616 B`), and `6/100` (`r=32`, `1,256 B`).
- Even `q2_0` at `r=512, M=20` still requires `4,544 B/slot`.

Breaking the `~1,256 B/slot` continuous floor toward the `G2` north-star (`~40–160 B/slot` payload) requires **discrete codebook indexing** (`2–4 B/pos` instead of `0.5 B/elem × 256 elems = 144 B/pos` in `q4_0`), paired with **variable-length `M_i`** (encoding each slot's exact token length rather than truncating at `M=20`).

---

## 2. Follow-Up 1 — Variable-Length `M_i` + Zero-Overlap Paraphrase Control

Removing fixed `M=20` truncation (`M_i` min=`13`, mean=`18.58`, max=`24`) and pairing `q4_0 / r256` with `R2_hybrid_key` (`100/100` retrieval) nearly **doubled** neural readout accuracy (`35/100` -> **`67/100`**):

| Arm | Dataset | Retrieval Top-1 | Exact Match | 95% Wilson CI | `ids` | `num` | `dates` | `dur` | `loc` | `ops` | `two_hop` | `temp` | Payload B/slot | Total B/slot | Cold Diff |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Blind100_R2_TextRAG_Full` | 100 blind + 1k dist | `100/100` | **`81/100`** | `[72.2%, 87.5%]` | `13/13` | `13/13` | `13/13` | `13/13` | `12/12` | `5/12` | `0/12` | `12/12` | (text) | (text) | — |
| `Blind100_R2_Neural_q4_r256_Mi` | 100 blind + 1k dist | `100/100` | **`67/100`** | `[57.3%, 75.4%]` | `7/13` | `13/13` | **`7/13`** | `13/13` | `9/12` | **`6/12`** | `0/12` | `12/12` | `3,251.5` | `3,571.5` | **`0.000000`** |
| `Para25_R2_TextRAG_Full` | 25 zero-overlap para | `20/25` | `10/25` | `[23.4%, 59.3%]` | — | — | — | — | — | — | — | — | (text) | (text) | — |
| `Para25_R2_Neural_q4_r256_Mi` | 25 zero-overlap para | `20/25` | **`14/25`** | `[37.1%, 73.3%]` | — | — | — | — | — | — | — | — | `2,211.8` | `2,531.8` | **`0.000000`** |

- **Paraphrase Retrieval Control (`25` items, `0` shared content trigrams):** `Trigram_Only` collapsed to **`1/25`**, whereas `R2_hybrid_key` (`0.55` neural + `0.45` trigram) achieved **`20/25`** (`top5=23/25`), and `R0_baseline_L22` / `R1_entity_pool` achieved **`24/25`** (`top5=25/25`). On `R2_hybrid_key` readout, `Neural_q4_r256_Mi` (**`14/25`**) outperformed `TextRAG_Full` (`10/25`).
- **Remaining `Blind100` Readout Gap (`67/100` vs `81/100`):** Concentrated entirely in `identifiers_codes` (`7/13` vs `13/13`), `dates` (`7/13` vs `13/13`), and `locations` (`9/12` vs `12/12`), while `numeric_metrics` (`13/13`), `durations` (`13/13`), and `temporal_supersession` (`12/12`) reached `100%` parity and `operational_instructions` (`6/12` vs `5/12`) beat Text-RAG.

---

## 3. Follow-Up 2 — `G2` Discrete Codebook Pilot (`M_i` Un-Truncated, `100` Blind Facts)

All 5 discrete codebook candidates were calibrated strictly on `/tmp/ember-mf-phase-b/calib_dump.bin`'s disjoint `8,138` Layer-1 tokens projected via `bridge_L1_r256.asibrg` (`r=256`), with `0` UTF-8 text and `0` source token IDs stored, using `R2_hybrid_key` (`100/100`).

### 3.1 Accuracy & Category Breakdown

| Candidate | Bits/pos | Exact (`/100`) | 95% Wilson CI | `ids` | `num` | `dates` | `dur` | `loc` | `ops` | `two_hop` | `temp` | Cold Diff |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_0 / r256` (`M_i` continuous baseline) | `1,152` | **`67/100`** | `[57.3%, 75.4%]` | `7/13` | `13/13` | `7/13` | `13/13` | `9/12` | `6/12` | `0/12` | `12/12` | `0.000000` |
| **`RVQ_3x10`** (`3 × 10-bit`, `K=1024×3`) | `30` (`3.75 B`) | **`31/100`** | `[22.8%, 40.6%]` | `0/13` | `10/13` | `0/13` | `13/13` | `0/12` | `0/12` | `0/12` | `8/12` | `0.000000` |
| **`PQ_4x8`** (`4 × 8-bit`, `4×64D`, `K=256`) | `32` (`4.00 B`) | **`31/100`** | `[22.8%, 40.6%]` | `0/13` | `7/13` | `0/13` | `13/13` | `0/12` | `0/12` | `0/12` | `11/12` | `0.000000` |
| **`PQ_2x12`** (`2 × 12-bit`, `2×128D`, `K=4096`) | `24` (`3.00 B`) | **`30/100`** | `[21.9%, 39.6%]` | `0/13` | `12/13` | `0/13` | `13/13` | `1/12` | `1/12` | `0/12` | `3/12` | `0.000000` |
| **`RVQ_2x12`** (`2 × 12-bit`, `K=4096×2`) | `24` (`3.00 B`) | `29/100` | `[21.0%, 38.5%]` | `0/13` | `10/13` | `0/13` | `13/13` | `2/12` | `0/12` | `0/12` | `4/12` | `0.000000` |
| **`PROTO_1x16`** (`1 × 16-bit`, `K=4096`, control) | `16` (`2.00 B`) | `29/100` | `[21.0%, 38.5%]` | `0/13` | `13/13` | `0/13` | `13/13` | `0/12` | `0/12` | `0/12` | `3/12` | `0.000000` |

### 3.2 Full Byte Accounting & Amortized Codebook Size

`M_i_mean = 18.58` tokens/slot. Fixed metadata+index overhead = **`320 B/slot`** (`256 B` 2-bit sketch + `64 B` slot metadata). Note: `q4_0 / r256` payload (`3,251.5 B`) includes `576 B` `q4_0` key + `2,675.5 B` `q4_0` value; discrete codebook rows report value-code payload (`ceil(M_i * bits_per_pos / 8)`).

| Candidate | Value Payload (B/slot) | Meta+Idx (B/slot) | Total (B/slot) | Codebook (`f32`) | Amortized @ `1k` | Amortized @ `10k` | Amortized @ `100k` | Amortized @ `1M` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_0 / r256` (`M_i`) | `2,675.5` (+`576` K) | `320.0` | `3,571.5` | `2,097 KiB` (bridge) | `2,148 B` | `215 B` | `21.5 B` | `2.1 B` |
| `RVQ_2x12` | **`55.7`** | `320.0` | **`375.7`** | `8,192 KiB` | `8,389 B` | `839 B` | `83.9 B` | `8.4 B` |
| `RVQ_3x10` | **`70.1`** | `320.0` | **`390.1`** | `3,072 KiB` | `3,146 B` | `315 B` | `31.5 B` | `3.1 B` |
| `PQ_4x8` | **`74.3`** | `320.0` | **`394.3`** | **`256 KiB`** | **`262 B`** | **`26.2 B`** | **`2.6 B`** | **`0.26 B`** |
| `PQ_2x12` | **`55.7`** | `320.0` | **`375.7`** | `4,096 KiB` | `4,194 B` | `419 B` | `41.9 B` | `4.2 B` |
| `PROTO_1x16` | **`37.2`** | `320.0` | **`357.2`** | `4,096 KiB` | `4,194 B` | `419 B` | `41.9 B` | `4.2 B` |

---

## 4. Architectural Conclusion & Next Decision Gate

1. **Payload Target Achieved (`37.2–74.3 B/slot`):** Discrete codebook indexing shrinks value payload by **`36×–72×`** vs `q4_0 / r256` (`2,675.5 B`), easily meeting the `G2` `~40–160 B/slot` payload target with **`0.000` cold-reload drift** and **`256 KiB` codebook** for `PQ_4x8` (`0.26 B/slot` at `1M` slots).
2. **Why Pure `RVQ`/`PQ`/`PROTO` Drops `67 -> 31/100`:** Every pure discrete codebook collapsed to `0/13` on `identifiers_codes`, `0/13` on `dates`, and `0–2/12` on `locations`, while preserving `13/13` on `durations` and `7–13/13` on `numeric_metrics`. Unseen alphanumeric badges (`AGATE-4192`), dates (`March 14, 2031`), and proper nouns require high-precision residual directions that `2–4 B/pos` centroids fit on `8,138` generic tokens cannot resolve.
3. **Recommended `G2` Path Forward:** Hybridize **`PQ_4x8` (`74.3 B/slot`, `256 KiB` codebook)** (for semantic context, durations, and numeric/supersession cues) with a **Typed Exact-Value Pack (`16–32 B/slot`)** (Candidate C2 in `G2_FABRIC_NATIVE_CODEBOOK_DESIGN.md`) or **hybrid `PQ_4x8` + sparse `q4_0` salient-token residual** (storing `q4_0` only for the `2–4` non-stopword entity/value tokens per slot, `~288–576 B/slot` total), then re-test on the same `100`-fact blind suite.

---

## 5. Follow-Up 3: Base Discrete Codebook + Sparse Outlier Residual Pilot (`G2-SPARSE-RESIDUAL-20261208`)

We tested whether adding a **sparse outlier residual** (`top-K` token positions per slot ranked by base-codebook reconstruction L2 error, storing `q2_0` or `q4_0` residual over `r=256` plus `1 B` position index per outlier) on top of **`PROTO_1x16`** or **`PQ_4x8`** can keep total per-slot storage under `~500 B/slot` without dropping `identifiers_codes`/`dates`/`locations` to `0/13`.

> **Protocol Note:** Evaluated on the same `100` blind facts (`eval_g2_codebook_sparse_residual`, `bridge_L1_r256.asibrg` calibrated on `8,138` disjoint tokens, `0` text/token-IDs stored). `1,000` distractors were skipped for this value-compression pilot since `R2_hybrid_key=100/100` was already verified with `1,000` distractors in `FOLLOWUP2-G2-CODEBOOK-PILOT-20261208`.

### 5.1 Sparse Residual Results (`100` Blind Facts)

| Candidate | Exact (`/100`) | 95% Wilson CI | Value Payload (B/slot) | Total w/ Meta (B/slot) | `ids` | `num` | `dates` | `dur` | `loc` | `ops` | `two_hop` | `temp` | Cold Diff |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PROTO1x16_ResTop1_q2` | `28/100` | `[20.1%, 37.5%]` | `134.2` | **`454.2`** | `0/13` | `6/13` | `0/13` | `13/13` | `0/12` | `0/12` | `0/12` | `9/12` | `0.000000` |
| `PQ4x8_ResTop1_q2` | `20/100` | `[13.3%, 28.9%]` | `171.3` | **`491.3`** | `0/13` | `3/13` | `0/13` | `12/13` | `0/12` | `0/12` | `0/12` | `5/12` | `0.000000` |
| `PQ4x8_ResTop2_q2` | `18/100` | `[11.7%, 26.7%]` | `268.3` | `588.3` | `0/13` | `3/13` | `2/13` | `12/13` | `0/12` | `0/12` | `0/12` | `1/12` | `0.000000` |
| **`PQ4x8_ResTop4_q2`** | **`40/100`** | `[30.9%, 49.8%]` | `462.3` | `782.3` | `0/13` | `7/13` | **`10/13`** | `12/13` | `2/12` | `1/12` | `0/12` | `8/12` | `0.000000` |
| `PQ4x8_ResTop4_q4` | `38/100` | `[29.1%, 47.8%]` | `654.3` | `974.3` | `0/13` | `6/13` | **`11/13`** | `12/13` | `2/12` | `0/12` | `0/12` | `7/12` | `0.000000` |

### 5.2 Key Takeaways

1. **Sub-`500 B/slot` Sparse Residual Fails to Rescue `ids`/`dates`/`loc`:** Both `< 500 B/slot` arms (`PROTO1x16_ResTop1_q2` at `454.2 B/slot` and `PQ4x8_ResTop1_q2` at `491.3 B/slot`) scored `0/13` on `identifiers_codes`, `0/13` on `dates`, and `0/12` on `locations`, while hurting `numeric_metrics` (`7 -> 3/13`) and `temp` (`11 -> 5/12`) relative to pure `PQ_4x8` (`31/100`).
2. **`K=4` Outlier Residual Rescues `dates` (`0 -> 10–11/13`) but Exceeds `500 B/slot` and Still Misses `ids` (`0/13`):** `PQ4x8_ResTop4_q2` lifts accuracy to `40/100` (`782.3 B/slot`), showing that multi-token dates can be recovered by `4` `q2_0` residuals, whereas multi-subword alphanumeric IDs (`0/13` across all 5 arms) require either **Typed Exact-Value Pack** (Candidate C2) or **Option 2 (End-to-End Differentiable VQ / Product-Key Neural Readout trained jointly with frozen LLM loss)**.

---

## 6. Track 2 — Solving Exact IDs / Dates / Locations Under `< 500 B/slot` (`G2-A` vs `G2-B`)

- **Candidate G2-A Executable:** [`eval_g2_hybrid_typed.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/eval_g2_hybrid_typed.cpp) · Log: [`g2_hybrid_typed.log`](file:///home/ticket/workspaces/memory-fabric/paper/g2_hybrid_typed.log)
- **Candidate G2-B Executable:** [`train_eval_g2_e2e_compressor.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/train_eval_g2_e2e_compressor.cpp) · Log: [`g2_e2e_compressor.log`](file:///home/ticket/workspaces/memory-fabric/paper/g2_e2e_compressor.log)
- **Protocol:** Both candidates were evaluated on the exact same `100` blind facts + `1,000` distractors (`1,124`-slot bank, `R2_hybrid_key` top-1 = `100/100`, strict word-boundary `contains_word` scoring) using `lila_qwen35_08b_v26_r4.asi`, `bridge_L1_r256.asibrg`, and `staging/build/g2_codebooks.bin`. Zero English prose and zero source LLM token IDs stored.

### 6.1 Candidate Descriptions

1. **Candidate G2-A (`PQ_4x8+Typed48`, `PROTO_1x16+Typed48`):** Combines discrete neural codebook (`PQ_4x8` at `74.3 B` or `PROTO_1x16` at `37.2 B`) with a fixed-width **`48 B` `AsiMfTypedSlot`** (`type_tag`, `unit_enum`, packed binary `YYYY/MM/DD`, IEEE-754 `float`, and `36 B` of 6-bit rad64 packed canonical symbol/ID codes). On recall, `AsiMfTypedSlot` unpacks to canonical symbols, tokenizes via the reader model's tokenizer (`lila_asi_tok_encode`), looks up `token_embd.weight`, and appends those soft embeddings to the codebook-decoded `M_i` embeddings in a single `lila_asi_eval_embd` call (zero natural-language prompt tokens added, `D-003` compliant). Verified `100/100` canonical round-trip across both Qwen3.5 BPE and an independent SentencePiece Unigram tokenizer.
2. **Candidate G2-B (`PQ4x8_MeZO_BN16`):** Keeps `Qwen3.5-0.8B` `0x02` weights 100% frozen and trains a `74,752`-parameter Fabric-owned compressor (`PQ_4x8` centroid shifts `dC` `[65,536]` + `256 -> 16 -> 256` tanh bottleneck residual adapter `[8,192]` + output bias shift `db_out` `[1,024]`, `292 KiB` adapter + `256 KiB` codebook = `548 KiB` shared) using MeZO / SPSA (`40` steps, `batch=4`, `eps=1e-3`, `lr0=2e-3`) directly through frozen `Qwen3.5-0.8B` cross-entropy loss (`LILA_ASI_LMHEAD_MODE=off`) on a strictly disjoint `64`-fact synthetic training split (`0` overlap with `100` blind facts).

### 6.2 `G2-A` vs `G2-B` Comparison (`100` Blind Facts + `1,000` Distractors, `R2_hybrid_key=100/100`)

| Candidate | Exact (`/100`) | 95% Wilson CI | Payload (B/slot) | Total w/ Meta (B/slot) | Shared (KiB) | `ids` | `num` | `dates` | `dur` | `loc` | `ops` | `two_hop` | `temp` | Cold Diff |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_0 / r256` (`M_i` continuous ref) | `67/100` | `[57.3%, 75.4%]` | `3,251.5` | `3,571.5` | `2,097` | `7/13` | `13/13` | `7/13` | `13/13` | `9/12` | `6/12` | `0/12` | `12/12` | `0.000000` |
| `PQ_4x8` (pure codebook ref) | `31/100` | `[22.8%, 40.6%]` | `74.3` | `394.3` | `256.0` | `0/13` | `7/13` | `0/13` | `13/13` | `0/12` | `0/12` | `0/12` | `11/12` | `0.000000` |
| **G2-A: `PQ_4x8+Typed48`** | **`57/100`** | `[47.2%, 66.3%]` | `122.3` | **`442.3`** | `256.0` | **`7/13`** | `10/13` | `4/13` | `13/13` | **`12/12`** | `1/12` | `0/12` | `10/12` | **`0.000000`** |
| **G2-A: `PROTO_1x16+Typed48`** | **`71/100`** | **`[61.5%, 79.0%]`** | **`85.2`** | **`405.2`** | `4,096.0` | **`9/13`** | **`13/13`** | **`11/13`** | **`13/13`** | **`11/12`** | `4/12` | `0/12` | `10/12` | **`0.000000`** |
| G2-B: `PQ4x8_MeZO_BN16` | `0/100` | `[0.0%, 3.7%]` | `74.3` | `394.3` | `548.0` | `0/13` | `0/13` | `0/13` | `0/13` | `0/12` | `0/12` | `0/12` | `0/12` | `0.000000` |

### 6.3 Analysis & Decision

1. **G2-A (`PROTO_1x16+Typed48`) Solves the `< 500 B/slot` Exactness Bottleneck:** At **`405.2 B/slot`** total (`85.2 B` payload = `37.2 B` `PROTO_1x16` + `48.0 B` `AsiMfTypedSlot`), `PROTO_1x16+Typed48` achieves **`71/100`** (`[61.5%, 79.0%]`), **surpassing** the `3,571.5 B/slot` continuous `q4_0 / r256` baseline (`67/100`) at **`8.8×` lower total memory** (`31.4×` lower value payload). Exact IDs jump `0/13 -> 9/13`, dates `0/13 -> 11/13`, and locations `0/12 -> 11/12` (with `PQ_4x8+Typed48` reaching `12/12` on locations at `442.3 B/slot`), with `0.000000` cold-reload diff, `0` typed byte diffs, and `100/100` cross-tokenizer canonical round-trip.
2. **Why G2-B (`PQ4x8_MeZO_BN16`) Failed (`0/100`):** On the `64`-fact disjoint training split, full-64 CE loss rose from `2.411509` (step 0) to `3.941759` (step 40; batch CE `2.663518` at step 10, `2.339915` at step 20, `5.886902` at step 30, `2.787406` at step 40) with clipped `g_hat=5.000000`. Zeroth-order SPSA gradient variance over `74,752` parameters with `batch=4` pushed the `M_i` Layer-0 soft embeddings off the frozen `Qwen3.5-0.8B` RMSNorm manifold, collapsing blind readout (`31/100 -> 0/100`).
3. **Recommended Architecture:** Promote **G2-A (`PROTO_1x16+Typed48` at `405.2 B/slot`, or `PQ_4x8+Typed48` at `442.3 B/slot` when a `256 KiB` codebook budget is required)** as the `G2` sub-`500 B/slot` memory slot format.

---

## 7. Step A: `G3` Zero-Text-Token Audit & Core `ASIMF002` Integration (`STEP-A-G2-G3-AUDIT-20261210`)

### 7.1 `G3` Audit of `Typed48` Recall Path
- **Previous (`eval_g2_hybrid_typed.cpp`):** `append_canonical_soft_embds` reconstructed a canonical string (`decode_typed_slot_canonical`) and called `lila_asi_tok_encode` at recall time — violating `G3` strict zero-tokenizer-call recall even though `0` text was stored on disk.
- **Step A Fix (`eval_g2_step_a_full.cpp`):** Replaced recall-time `lila_asi_tok_encode` with `AsiMfTypedAdapter` initialized once at model load time (`E_rad64[64][H]` with `0=' '`, `E_month[12]`, `E_unit[5]`, `E_comma`, `E_space`, `E_sep`). At recall time, `decode_typed_to_embds` maps the `48 B` `AsiMfTypedSlot` binary struct directly to Layer-0 embeddings (`recall_tok_encode_calls == 0`, `memory_text_tokens_injected == 0`).
- **Write-Time Population Note:** `Typed48` fields are populated at write time either via the structured C11 API (`asi_mf_slot_set_typed`) or the deterministic pattern extractor (`extract_typed_slot`).

### 7.2 Full `ASIMF002` Cold-Reload Results (`100` Blind Facts + `1,000` Distractors + `25` Paraphrases, `paper/g2_step_a_audit_eval.log`)

`PROTO_1x16 + Typed48` is now natively integrated into `staging/memory_fabric_core.{h,c}` (`ASI_MF_SUB_TYPED48 = 16`, `ASI_MF_SUB_PROTO1X16_CB = 17`, covered by `bank_sha256` and CRC-64, cold-reloaded with `0` external files).

| Evaluation Arm | Exact | 95% Wilson CI | Payload (`B/slot`) | Total w/ Meta (`B/slot`) | `ids` | `num` | `dates` | `dur` | `loc` | `ops` | `two_hop` | `temp` | `tok_encode` Calls | Room Leaks | Cold Diff |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `top_k=1` (100 blind + 1k dist) | **`52/100`** | `[42.3%, 61.5%]` | `85.2` | **`405.2`** | `1/13` | **`13/13`** | **`11/13`** | **`13/13`** | `2/12` | `2/12` | `0/12` | `10/12` | **`0`** | **`0`** | **`0.000000`** |
| `top_k=2` (concatenated, no avg) | `40/100` | `[30.9%, 49.8%]` | `85.2` | `405.2` | `0/13` | `10/13` | `6/13` | `13/13` | `1/12` | `1/12` | `0/12` | `9/12` | **`0`** | **`0`** | **`0.000000`** |
| `25`-item zero-overlap paraphrase | `2/25` | `[2.2%, 25.0%]` | `85.2` | `405.2` | — | — | — | — | — | — | — | — | **`0`** | **`0`** | **`0.000000`** |

### 7.3 Honest Gap Analysis (`71/100 -> 52/100`)
- Eliminating `lila_asi_tok_encode` at recall time caused a **`19`-point drop (`71/100 -> 52/100`)** concentrated in `identifiers_codes` (`9/13 -> 1/13`) and `locations` (`11/12 -> 2/12`), while `numeric_metrics` (`13/13`), `dates` (`11/13`), `durations` (`13/13`), and `temporal_supersession` (`10/12`) remained intact.
- `MISS_DIAG` confirms why: feeding single-character `E_rad64[64][H]` embeddings spells out words one letter at a time (e.g., `F-L-I-N-T-4-7-1-5`), whereas `Qwen3.5` expects multi-character BPE subword embeddings (`got="FLI-4715"`, `"HEMA-4840"`, `"MIC-5097"`).
- `two_hop_csr` remained `0/12` under `top_k=2` because `R2_hybrid_key` retrieval operates on single-hop similarity without CSR graph traversal (`asi_mf_csr_pairing_select`), and concatenating a second unrelated slot diluted `top_k=1` (`52/100 -> 40/100`).
- **Audit Verdict:** `G2` remains Level `2` and `G3` remains Level `3` until `AsiMfTypedAdapter` bridges binary symbol codes to subword-aligned soft embeddings without a tokenizer, and `CSR` 2-hop pairing is wired into the `100`-fact eval.

---

## 8. Step A.2 Audit Remediation & 100k / 1M Scale Verification (`2026-12-10`)

- **Run IDs:** `STEP-A2-AUDIT-REMEDIATION-20261210`, `G2-SCALE-100K-1M-20261210`
- **Harnesses:** `staging/eval_g2_step_a2_remediation.cpp` (`paper/g2_step_a2_remediation.log`, `paper/g2_step_a2_remediation.json`) and `staging/test_g2_scale_100k_1m.cpp` (`paper/g2_scale_100k_1m.log`, `paper/g2_scale_100k_1m.json`)
- **Core Improvements (`-Wall -Wextra -Werror`):**
  1. **`AsiMfSubwordAdapter` (Zero Recall-Time Tokenizer Calls):** At mount time only, indexes `105,955` pure-`rad64` subword pieces from the model vocabulary into a `208,408`-node `rad64` Trie (`51.9 MiB` RAM, `0` bytes on disk). At recall time, unpacks `Typed48` via greedy longest-match directly into `E_vocab` embeddings (`recall_tok_encode_calls = 0`, `memory_text_tokens_injected = 0`).
  2. **Real CSR 2-Hop Traversal:** Wires `asi_mf_set_csr_graph` + `asi_mf_csr_pairing_select` instead of naive `top_k=2` concatenation, recovering `two_hop_csr` from `0/12` to **`57/63` (`90.5%`, `63/63` CSR hop links)**.
  3. **Lazy ELLA & Deferred Batch Helpers (`memory_fabric_core.{h,c}`):** Lazily allocates `ella_roots`/`ella_assessors`/`ella_cov` (~`2.56 GiB` saved at `1M` slots) and adds `asi_mf_slot_set_typed_deferred` / `asi_mf_slot_set_proto_codes_deferred` to eliminate $O(N^2)$ SHA-256 hashing during `100k`/`1M` batch commits.

### 8.1 Multi-Seed Blind Evaluation (`n = 510` across 3 Seeds + 4 Negative Controls)

| Metric / Arm | Result | Notes |
|---|---:|---|
| **Aggregate Blind QA (`n = 510`, 3 seeds × 170 + 1k distractors/seed)** | **`346/510` (`67.8%`)** | Wilson 95% CI `[63.7%, 71.8%]` (beats `67/100` continuous `q4_0/r256` baseline) |
| Seed `20261205` / `20261206` / `20261207` | `123/170` / `114/170` / `109/170` | `ret_top1 = 509/510` (`99.8%`), `room_leaks = 0`, `cold_diff = 0.000000` |
| Category Breakdown (`n = 510`) | `dur=63/63`, `num=59/66`, `dates=54/63`, `two_hop=57/63`, `loc=41/63`, `temp=26/63`, `ids=23/66`, `ops=23/63` | `recall_tok_encode_calls = 0`, `memory_text_tokens_injected = 0` |
| **Negative Control 1 (`no_mem`)** | **`0/170`** | Zero blind guessing without memory |
| **Negative Control 2 (`random_slot`)** | **`0/170`** | Zero false hits from wrong-slot injection |
| **Negative Control 3 (`wrong_room`)** | **`0/10`** | Zero cross-room leaks (`ROOM_PERSONAL` isolated from `ROOM_PROJECT`) |
| **Negative Control 4 (`low_confidence`)** | **`0/10`** | Zero admissions below `min_confidence = 0.50` (`conf = 0.10` rejected) |
| `25`-item zero-overlap paraphrase (Seed 0) | `ret=20/25`, `exact=2/25` | Still weak on zero-overlap paraphrase readout |

### 8.2 Full Byte Accounting (Slot + Amortized `4 MiB` `PROTO_1x16` Codebook)

- **Per-slot:** `88.3 B` payload + `320 B` meta/index = **`408.3 B/slot`**
- **Amortized total (including `4,194,304 B` codebook):** `4,602.6 B/slot` @ `1k` · `827.8 B/slot` @ `10k` · **`450.3 B/slot`** @ `100k` · **`412.5 B/slot`** @ `1M`

### 8.3 Live `100,000`-Slot & `1,000,000`-Slot Cold-Bank Scale (`ASICOLD1`, `ASI_MF_Q4_0`)

| Tier | Slots | Commit Time | Peak RSS | Cold Bank Disk | Total `B/slot` | Cold Diff | Room Leaks | `asi_mf_recall` Top-1 | CSR Hops | Retrieval `p50 / p95` | Live QA (`tok_encode=0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `100k` | `100,000` | `76.9 s` | `2,568.7 MiB` | `87.6 MiB` | `458.8 B` | `0.000000` | `0` | `56/100` | `9/12` | `706.5 / 1,357.0 ms` | `46/100` |
| `1M` | `1,000,000` | `84.8 s` | `2,568.7 MiB` | `875.5 MiB` | `420.5 B` | `0.000000` | `0` | `30/50` | `4/6` | `7,074.4 / 11,877.7 ms` | `21/50` |

- **Honest Scale Takeaway:** Storage, cold-reload integrity, memory footprint (`2.57 GiB` RSS constant from `100k` to `1M`), and room isolation scale cleanly to `1,000,000` slots (`420.5 B/slot`). However, `asi_mf_recall`'s single-threaded linear 2-bit sketch scan over `k_entity` alone (without `k_trigram` or an ANN/HNSW index) drops top-1 retrieval from `99.8%` (`1.4k` slots) to `56%` (`100k`) / `60%` (`1M`) and increases `p50` latency to `7.07 s` at `1M`. Adding hybrid key + ANN shortlist indexing is the next `G2-VER-01` / `G9` requirement.

---

## 9. Step A.3 Full Audit Closure (`2026-12-11`)

- **Run IDs:** `STEP-A3-AUDIT-20261210`, `G2-SCALE-100K-1M-V2-20261210`, `G2-CROSS-TOKENIZER-20261210`
- **Core Addition:** `staging/memory_fabric_ann.h` (`AsiMfHybridAnnIndex`: `L=4` × `10`-bit multi-probe LSH + `256`-bucket IDF-ordered trigram index, up to `24` trigrams/slot, strict pre-score room/deprecation/confidence filtering with `scored_disallowed_slots == 0`).

### 9.1 `510` Blind Memories + `25,000` Clean Distractors/Seed + Equal-Search Text-RAG (`paper/g2_step_a3_audit.{log,json}`)

- **Retrieval (`25,212–25,232` slots/seed, `4.28 MiB` ANN RAM):** `ret_top1 = 487/510` (**`95.5%`**), `csr_hops = 63/63` (**`100%`**), `filtered_before_score = 13,965`, **`scored_disallowed_slots = 0`**.
- **Equal-Search QA (`n = 510`, exact same retrieved slot(s)):**
  - **Memory Fabric (`PROTO_1x16 + Typed48 + AsiMfSubwordAdapter`):** **`336/510` (`65.9%`, 95% CI `[61.7%, 69.9%]`)**, `0` recall `tok_encode` calls, `0` text tokens injected, `408.4 B/slot`.
  - **Equal-Search Text-RAG:** **`438/510` (`85.9%`, 95% CI `[82.6%, 88.6%]`)**, mean `22.5` memory text tokens/query.
- **Disjoint Negative Controls (Seed 0):** `no_mem = 0/170`, `random_slot = 0/170`, **room-exclusive** (`ROOM_PERSONAL` only) `leak = 0/10` & `qa = 0/10`, **low-confidence-exclusive** (`conf = 0.10` only) `adm = 0/10` & `qa = 0/10`.

### 9.2 `100k` & `1M` Interleaved Warm/Cold-Page Benchmark (`N = 20`, `POSIX_FADV_DONTNEED`, `paper/g2_scale_100k_1m_v2.{log,json}`)

- **Hardware / Telemetry:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (`2294.687 MHz`), `loadavg` `0.56 -> 4.17` (`100k`), `4.17 -> 3.89` (`1M`).

| Tier | Slots | Cold / Packed File Bytes | `total_B/slot` | ANN Top-1 | `scored_disallowed` | Warm `p50` (ANN vs Linear) | Cold-Page `p50` (ANN vs Linear) | MF QA (`0` toks) | Equal-Search Text-RAG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`100k`** | `100,000` | `91,823,104` / `886,107,382 B` | `455.2 B` | **`98/100`** | `0` (`0` leaks) | **`14.72` vs `738.48 ms`** (`50.2×`) | **`43.03` vs `748.16 ms`** (`17.4×`) | `67/100` | `92/100` (`25.0` toks) |
| **`1M`** | `1,000,000` | `918,023,104` / `918,023,104 B` | `417.0 B` | **`49/50`** | `0` (`0` leaks) | **`117.17` vs `6,956.84 ms`** (`59.4×`) | **`182.53` vs `10,028.69 ms`** (`54.9×`) | `30/50` | `43/50` (`24.5` toks) |

### 9.3 Cross-Tokenizer Subword Adapter (`paper/g2_subword_cross_tokenizer.{log,json}`)

- Same `50` `48 B` binary `AsiMfTypedSlot` payloads (`0` recall `tok_encode` calls, `0` text tokens injected):
  - **`Qwen3.5-0.8B` (`BPE-248k`, `105,955` pieces):** **`47/50` (`94%`)** live QA.
  - **`SentencePiece-Unigram` (`74` pieces):** **`30/30` (`100%`)** lossless subword mount.
  - **`Qwen3-0.6B` (`BPE-151k`, `70,714` pieces):** Mounted `70,714` subwords with `0` recall `tok_encode` calls, while `liblila_asi.so`'s `Qwen3` dense handler has `forward_embd == NULL` (`eval_embd` returned `-1`, `0/50`).

### 9.4 Step A.3b Provenance, Per-Case JSONL, McNemar CI & `mincore`/I/O Cold-Page Proof (`2026-12-13`)

- **Provenance & Source Restoration (`paper/step_a3_provenance_manifest.txt`):** Restored `memory_fabric_ann.h`, `test_subword_cross_tokenizer.cpp`, `eval_g2_step_a3_audit.cpp`, and `test_g2_scale_100k_1m_v2.cpp`, recompiled all three binaries (`-O3 -std=c++20 -Wall -Wextra -Werror`), recorded SHA-256 hashes of all sources, binaries, `liblila_asi.so`, and `lila_qwen35_08b_v26_r4.asi`, and verified identical pre/post `0x02` SHA-256 (`5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac`).
- **Per-Case Audit & Paired McNemar CI (`paper/g2_step_a3_cases.jsonl`, `870` lines):**
  - All `510` blind facts (`ret_top1=487/510`, `csr_hops=63/63`) plus negative controls (`no_mem=0/170`, `random_slot=0/170`, `room_excl=(0/10, 0/10)`, `lowconf_excl=(0/10, 0/10)`) exported per-case.
  - Anti-leakage overlap audit: `anchor_overlap = 0`, `distractor_overlap = 306`.
  - Paired Equal-Search McNemar breakdown: `both = 322`, `mf_only = 14`, `rag_only = 116`, `neither = 58`; `paired_delta_pct = -20.0%` (95% CI `[-24.0%, -16.0%]`).
- **`mincore` / `/proc/self/io` Cold-Page Proof (`paper/g2_scale_100k_1m_v2.{log,json}`):**
  - **`100k` (`full_asimf002_packed_file_stat`, `886,107,382 B`):** `mincore` resident pages `102.4 -> 2007.0 / 22,418`, `majflt_delta = 0`, `minflt_delta = 197`, `io_rchar_delta = 2.30 GB`, `io_read_bytes_delta = 1.51 GB`, `VmSwap = 0 KiB`; warm `p50` `16.86 vs 724.00 ms` (`42.9×`), cold `p50` `50.33 vs 963.36 ms` (`19.1×`), `MF=67/100` vs `Text-RAG=92/100`.
  - **`1M` (`asicold1_cold_file_only_1m_skip_inmem_pack`, `918,023,104 B`):** `mincore` resident pages `0.0 -> 66.8 / 224,127`, `majflt_delta = 0`, `minflt_delta = 1954`, `io_rchar_delta = 23.04 GB`, `io_read_bytes_delta = 12.08 GB`, `VmSwap = 0 KiB`; warm `p50` `201.88 vs 13,264.71 ms` (`65.7×`), cold `p50` `444.44 vs 18,272.11 ms` (`41.1×`), `MF=30/50` vs `Text-RAG=43/50`.

### 9.5 Step A.4 Readout Fix, Full 25k Overlap Audit, `64`-Fact Real Held-Out Split & Randomized Scale Timing (`2026-12-13`)

- **Readout Fix (`AsiMfSubwordAdapter` + `max_gen = 32`):** Cached role-prefix/suffix embeddings once at `init()` (`0` recall `tok_encode` calls) and raised `max_gen` to `32` for both Memory Fabric and Equal-Search Text-RAG.
- **`510`-Fact Blind Audit (`paper/g2_step_a3_audit.{log,json}`, `998` lines in `paper/g2_step_a3_cases.jsonl`):**
  - `mf_exact` improved from `336/510` (`65.9%`) to **`436/510` (`85.5%`, CI `[82.2%, 88.3%]`)** vs Equal-Search Text-RAG `467/510` (`91.6%`, CI `[88.8%, 93.7%]`); paired McNemar delta narrowed from `-20.0%` to **`-6.1%` (`CI [-8.5%, -3.6%]`, `both=430, mf_only=6, rag_only=37, neither=37`)**.
  - **Full `25,000`/seed overlap audit & zero-PRNG distractors:** `distractors_audited_per_seed = 25000`, `anchor_overlap = 0`, `distractor_exact_overlap_all25k = 0`, `distractor_token_overlap_all25k = 0`; negative controls `no_mem=0/170`, `random_slot=0/170`, `room_excl=(0/10, 0/10)`, `lowconf_excl=(0/10, 0/10)`.
- **`64`-Fact Non-Template `real_heldout` Split:** `ret_top1 = 64/64`, `csr_hops = 8/8`, **`mf_exact = 57/64` (`89.1%`) vs `text_rag = 58/64` (`90.6%`)**, `no_mem = 0/64`, `anchor_ov = 0`, `dist_ov_all25k = 0`.
- **Randomized 40-Trial Scale Timing (`paper/g2_scale_100k_1m_v2.{log,json}`):**
  - **`100k`:** `mincore` `0.0 -> 1290.2 / 22,418`, `io_read_bytes_delta = 1.90 GB`, warm `p50` `13.83 ms` (`iqr=2.52`, `CI [13.43, 15.09]`) vs `756.91 ms` (`54.7×`), cold `p50` `29.59 ms` (`iqr=5.29`, `CI [27.31, 31.87]`) vs `765.22 ms` (`25.9×`), **`mf_qa = 90/100` vs `equal_rag_qa = 95/100`**.
  - **`1M`:** `mincore` `0.0 -> 66.8 / 224,127`, `io_read_bytes_delta = 16.31 GB`, warm `p50` `211.62 ms` (`iqr=160.35`, `CI [161.13, 298.73]`) vs `16,003.98 ms` (`75.6×`), cold `p50` `293.61 ms` (`iqr=531.81`, `CI [175.24, 670.60]`) vs `12,766.63 ms` (`43.5×`), **`mf_qa = 37/50` vs `equal_rag_qa = 46/50`**.


