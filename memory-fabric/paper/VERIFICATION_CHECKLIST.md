# Memory Fabric Verification Checklist (What We Want vs. What Is Built Today vs. Exact Gap)

> **Purpose:** A plain-English living scorecard tracking every major capability we need for **Memory Fabric**—comparing our target end state against what is actually verified today, using official `.asi` feature codenames (`Sieve`, `Rail`, `Anchor`, `Torrent`, `ChunkWY-16`, `Quartz Runner`, `Wafer-Stream`, `Die-Bing`, `ASIG0002`, `ASIP0001`, `ASISIG1`), and naming the exact gap left to close.

---

## Master Checklist

### 1. Auto-Memory Created During `.asi` Conversion for Any Model Architecture
- **What We Want:** Whenever *any* model (`Llama`, `Gemma`, `Qwen2`, `Qwen3`, `Qwen3.5`, etc.) is converted into a `.asi` file via `asi-convert`, it automatically gets native Memory Fabric support—no manual per-model calibration scripts or `Qwen3.5`-only hacks.
- **What Is Built Today:**
  - `.asi` v2 already supports 5 model architectures (`dense_llama`, `hybrid_qwen35`, `dense_gemma`, `dense_qwen2`, `dense_qwen3`) under one C11 interface (`AsiArchHandler`), `asi-convert` (`tools/asi_convert.cpp`) packs GGUF/Safetensors/Raw in `43.0 MiB` peak RSS, and `ASIG0002` (`asi_graph_vm.c` in `experiments/`) runs arbitrary LLM graphs without model-brand branching.
  - However, Memory Fabric's real-model pipeline was only tested on `Qwen3.5-0.8B` in isolated `staging/` binaries, using a manual 8,138-token calibration script (`calibrate_phase_b_bridge.cpp`).
- **Exact Gap:**
  - `asi-convert` / `gguf_to_asi_v2.py` do not automatically attach `0x03` (`ASIMF002`) or auto-calibrate memory hooks during conversion.
  - `asi_dense.c` does not yet wire `calib_hook` and `forward_embd` into the same unified Memory Fabric path tested on `Qwen3.5-0.8B`.

---

### 2. Zero Text Tokens AND Zero Prefill Compute When Using Memory
- **What We Want:** Recalling a memory should **not** inject English text into the prompt (0 text tokens) and should **not** spend prefill compute re-reading memory embeddings from Layer 0 (0 prefill compute). Memory should act directly on the model's internal state without corrupting attention or recurrent math.
- **What Is Built Today:**
  - **Zero text tokens achieved (Phase B):** `NB-01`–`NB-10` and the 100-fact blind test (`66%` overall, `88%` conditional on top-1 hit) store **0 text strings** in `AsiMfContext` and pass **0 memory text tokens** into the prompt.
  - **Zero prefill compute PROVEN ON SPEED, PARTIAL ON PURE-ATTENTION ACCURACY (Phase K & K2):**
    - On `Qwen3.5-0.8B` (6 attn + 18 DeltaNet layers), `direct_kv` ran `13.94×` faster at `K=50` (`3,043 ms` vs `42,434 ms`) but scored `0/8` at `K>=5` because 18 DeltaNet layers were bypassed.
    - On pure full-attention `Qwen3-0.6B` (28/28 attn layers, copied engine), `K2-B` shared-prefix Pre-RoPE capture matched FP16 cache bit-for-bit (`max_logit_diff = 0`), ran **`3.23×–6.44×` faster** than `text_rag`, and reached **`2/8`** at `K=10, 20` (vs `7/8` for `text_rag`, `0/8` at `K=50`).
    - **Controlled `rank == 1` Diagnostic Gate (`--bench-oracle` / `--bench-oracle-last`):** At `K=1`, `direct_kv` matched `text_rag` **bit-for-bit (`8/8` vs `8/8` word-exact, `max_first_logit_diff = 0`)**; at `K=2` (slot `0` or `1`), both hit **`8/8` (`100%`)** (`1.55×` faster); interference begins at `K=3` (`6/8` vs `7/8–8/8`, `max_logit_diff = 9.08–10.59`) and `K=5, 10` (`5/8` vs `7/8`, `1.74×–2.38×` faster).
- **Exact Gap:**
  - Query-key pooling on the last instruction token degrades retrieval rank when `sys_prefix` is prepended (`14–22`), and concatenating `K >= 3` independently captured KV blocks causes cross-fact attention interference (`5–6/8` vs `7–8/8` `text_rag`)—needs entity-focused key pooling + selective `K=1..2` KV injection or partial upper-layer recomputation.

---

### 3. Compact Byte/Codebook Memory in the Model's Own Vocabulary/Neural Space
- **What We Want:** Memory slots should be tiny (bytes or compact quantized codes in the model's own vocabulary/neural space) with **no** `4 MB` external bridge file and **no** `98.5 KB/slot` storage bloat.
- **What Is Built Today:**
  - **14.94× Shrink + 100/100 Blind Eval Verified (Phase S):** `q4_0` (`6,592 B/slot`, `6.592 GB` for `1M` slots) passed `NB-01..10` (`3:00.94` vs `8:37.66` `fp64`), matched `fp64` search on 100/100 fresh blind questions (`62/100` top-1, `82/100` vs `81/100` top-5, `6.7×` faster at `0.820 ms`), and scored **`48/100`** vs `52/100` (`fp64`) and `47/100` (`q8_0`).
- **Exact Gap:**
  - **Long-term (`~40–160 B/slot`, `~500×–1,000×` shrink):** Replace continuous `V` traces + `4.01 MB` `ASIBRG01` bridge with a model-native byte/vocabulary codebook directly in Layer-0 / KV space.

---

### 4. Fair Comparison vs. Text-RAG (Same Search, Multi-Fact Scaling)
- **What We Want:** Benchmark native neural memory against Text-RAG **fairly**—using the exact same search/retrieval step for both, and testing how both scale when 5, 10, 50, or 100+ facts must be recalled together.
- **What Is Built Today:**
  - **Fair 100-Fact Apples-to-Apples (`seed = 20261205`, same Layer-22 search, no oracle):**
    - Top-1 Same Search: Text-RAG **`52.0%`** (`4,228 ms`) vs Native Neural **`36.0%`** (`4,267 ms`).
    - Top-3 Side-by-Side (no blending, `asi_mf_readout_multi_slot`): Text-RAG **`63.0%`** (`5,973 ms`) vs Native Neural **`44.0%`** (`5,914 ms`, `+8` points over Top-1).
  - **Multi-Fact Prefill Scaling (`K = 1, 5, 10, 20`):** Native Neural ties Text-RAG on speed (`17.83 s` vs `17.71 s` at `K=20`) and trails on accuracy (`60–80%` vs `90–100%`), because feeding `~18` Layer-0 positions per fact scales linearly just like text tokens.
- **Exact Gap:**
  - Close the accuracy gap on `dates` (`15.4%` vs `100%`) and `two_hop_csr`, and replace Layer-0 prefill (`lila_asi_eval_embd`) with Pre-RoPE KV / direct internal injection so speed beats Text-RAG as `K` grows.

---

### 5. Rumor Filter (`RM-04`: 12 Copies of 1 Rumor vs. 3 Real Sources)
- **What We Want:** If one rumor is repeated 12 times in different phrasing, the system must recognize it is still **1 source** and refuse to promote it; if **3 independent sources** confirm a fact, it should promote.
- **What Is Built Today:**
  - **FIXED in Phase C (`asi_mf_ella_observe_evidence` in `memory_fabric_core.c`):** Two-layer independence bound `M_eff = min(M_provenance, M_spectral)` + Dual-Assessor Law (`MF-5`), persisted in `ASIMF002` (`0x0A`).
  - Verified on real `Qwen3.5-0.8B` embeddings (`tau_corr = 1.5`):
    - `12×` linked paraphrases -> `M_eff = 1.0` -> **`UNVERIFIED`**
    - `12×` unlinked paraphrases -> `M_spec = 1.199`, `M_eff = 1.199` -> **`UNVERIFIED`**
    - `3×` independent observations (`>=2` assessors) -> `M_eff = 1.652` -> **`CORROBORATED`**
    - `3×` independent observations (`1` sole assessor) -> **`UNVERIFIED`** (`MF-5` enforced)
- **Exact Gap:**
  - Legacy `asi_mf_ella_spectral_step` keeps `*out_r_eff = p_m` for old unit-test compatibility; live callers should use `asi_mf_ella_observe_evidence`.

---

### 6. Contradiction Detector (`RM-05`: Value, Polarity, Implicit Contradictions)
- **What We Want:** Automatically catch when a new memory contradicts an existing one—whether it's a **value swap** (`PostgreSQL 16` vs `MongoDB 7`), a **polarity flip** (`enabled` vs `disabled`), or an **implicit** contradiction (`deployed to prod` vs `staging-only`).
- **What Is Built Today:**
  - **FIXED in Phase C (`asi_mf_set_slot_proposition` + `asi_mf_trce_conflict_v2`):** Factored `(slot_hash, value_hash, polarity, bitemporal)` detector in C11 achieved **`P=1.000, R=1.000, F1=1.000`** (`30/30`) on a disjoint 5-category English set.
  - Also benchmarked a zero-gen single-pass frozen-`Qwen3.5-0.8B` NLI logit probe: **`P=0.607, R=0.944, F1=0.739`** (`6.63 s/pair` — strong on conflicts `17/18`, false-fired on unit equivalences `0/6` and different-slot/historical pairs `1/6`).
- **Exact Gap:**
  - Factored `TR-CE v2` relies on structured proposition spans `(slot, value, polarity)` supplied at write time; an automatic lightweight span extractor (without `6.6 s/pair` LLM overhead) is still needed for unstructured text writes.

---

### 7. One-Brain Multi-Model `.asi` (2+ Different Model Families Sharing One Neural Memory)
- **What We Want:** Pack 2 or more **different** model families (e.g., `Qwen3.5` + `Gemma` or `Llama`) inside a single `.asi` brain, sharing **one unified neural memory** and handing off tasks cleanly between models.
- **What Is Built Today:**
  - **Leak-Free Canonical `0x03` `q4_0` Cross-Architecture Proof (`D3`, `Qwen3.5-0.8B ↔ Qwen3-0.6B`, `n=60`):** Using `30,000` clean shared tokens (all test fact/answer tokens excluded), tuned Ridge `lambda=1.0`, strict word-boundary scoring, and a `1,138,688 B` canonical `ASIMF002` `q4_0` bank (`sha_match=1`), `A_writes_B_reads` achieved **`28/60` (`46.7%`, `95% CI [34.6%, 59.1%]`)** and `B_writes_A_reads` achieved **`25/60` (`41.7%`, `95% CI [30.1%, 54.3%]`)** vs **`0/60` random-bridge**, **`0/60` no-mem**, and **`0` room leaks** (same-model neural ceiling = `57/60` = `95.0%`).
  - **Distant Families (`Qwen3.5 ↔ TinyLlama-1.1B`, `H=1024 ↔ H=2048`):** `D3` Pair 2 calibrated on `23,342` clean shared tokens (`val_cos=0.3811 / 0.5323`, `A_writes_A_reads=57/60`), then was cancelled in `A_writes_B_reads` at 3h09m due to 240 full-parameter TinyLlama CPU generations.
- **Exact Gap:**
  - Upgrade linear Ridge cross-family bridges to a 2-layer MLP (`ASIP0001` MLP) or `G2` codebook, fix `D3_EPISTEMIC_CHALLENGE` (`is_conf=0` and `8890` decode), finish `TinyLlama` full eval, and host 2+ `0x02` weight sections in one `.asi` cartridge.

---

### 8. Scale (`100k–1M` Slots in Bounded RAM and Milliseconds on 6 GB RAM)
- **What We Want:** Store and search **100,000 to 1,000,000** neural memory slots in **milliseconds** while staying comfortably inside a **6 GB RAM** budget with zero page-cache thrashing.
- **What Is Built Today:**
  - **1,000,000-Slot Scale & `95.8%` Exact Top-1 Proven in Bounded RAM (Phase S + S2):**
    - `1bit` (`128 MB` RAM) + `O_DIRECT`: **`60.7–73.4 ms` p50** at **`128.2 MiB` Peak RSS** (`16/24` exact top-1 at `K=64`).
    - **`2bit_popcnt` (`256 MB` RAM) + `O_DIRECT` (S2):** **`21/24` (`20/21` planted = `95.2%`) at `K=32` (`114.4 ms`)** and **`23/24` (`95.8%`, `92` top-5 intersection) at `K=128` (`171.4 ms`)**, `0` swaps, `0` major faults.
  - **Live Core/Daemon `O_DIRECT` + `2bit_popcnt` (`Step 3` + `G9`):** Promoted into `memory_fabric_core.{h,c}` and `memory_fabric_daemon.cpp`, then optimized with `override CFLAGS += $(QUANT_FLAGS)` (`-mpopcnt`), 4-popcount `asi_mf_2bit_score_pre`, and 4-thread `pthread` sharding. **`100,000` slots** hit `66.83 ms` (`K=32`, `95.0%`, `0` faults) / `73.53–156.87 ms` baseline (`34.0 MiB` RSS); **`1,000,000` slots** (`6.139 GiB` `O_DIRECT`) hit **`47.13 ms` (`K=32`, `p95=53.35 ms`) and `113.78 ms` (`K=128`) p50** (`14.8×` / `5.5×` faster), **`277.6 MiB` RSS**, `0` swaps, `0` room leaks, `18/19` (`94.7%`) planted top-1 (`ru_majflt=1` on `K=32`, `0` on `K=128`).
  - **Live Tail-Append Caching (`asi_mf_pack_tail_into_unified_asi_ex`):** Caching verified `0x02 WEIGHTS` metadata `(dev, ino, offset, size, crc64)` cut live in-place `0x03` tail rewrites from `~14.5 s` down to **`0.53–0.80 ms` median** (`d_k=16`) and **`6.11–29.07 ms`** (`~788 KB` Phase-B tail), while preserving `verify_full_weights=1` for cold-open/audit and `-4` wrong-model rejection.
- **Exact Gap:**
  - Close the remaining `1` planted miss (`18/19 = 94.7%` vs `>= 95.0%`) and `K=32` `ru_majflt=1` on `1M` live daemon `--bench-cold`, plus wire live evaluator streaming to Outerflow.

---

### 9. Outerflow Studio Neural Observatory (Live + Recorded Visualization)
- **What We Want:** A visual observatory in **Outerflow Studio** showing both **live** and **recorded** neural memory activity—which slots fired, room/scope/conflict gates, Ebbinghaus decay, `S-ELLA` corroboration, `TR-CE` conflicts, and multi-model handoffs.
- **What Is Built Today:**
  - **WIRED in Outerflow Studio (`'neural'` mode, `NeuralMemoryWorkspace.tsx`):** Includes 5 interactive panels (8-stage Pipeline & Source Trace, 3D Three.js Memory Manifold up to 100k slots, Bridge Sweep & Epistemic $\alpha$-Dial + Adversarial Ablations, Scale/Storage/Text-RAG charts, and Live Ember Observatory HTTP+SSE connector for `memory_fabric_daemon`), with real JSON bundles in `public/neural-data/` (`52/52` tests passing).
- **Exact Gap:**
  - Wire `eval_phase_b_*` and Phase C `test_phase_c_epistemic` to stream live per-query events directly to `memory_fabric_daemon` / Outerflow bridge (`outerflow-connect.mjs`) in real time rather than loading recorded JSON snapshots.
- **Step A `ASIMF002` `PROTO_1x16 + Typed48` Integration & `G3` Zero-Text-Token Audit (`2026-12-10`):**
  - Integrated `ASI_MF_SUB_TYPED48` (`0x0010`) and `ASI_MF_SUB_PROTO1X16_CB` (`0x0011`) into `staging/memory_fabric_core.{h,c}` (`-Wall -Wextra -Werror` clean).
  - All 8 Phase 1 regression gates passed (`test_g0_crash_safety`, `test_d005_portable_state`, `test_g1_conflict_triage`, `test_g4_clean_room`, `test_phase_a_persistence`, `test_phase_c_epistemic`, `test_stage4_native_c.py`, `test_cpp_daemon.py`).
  - Strict zero-tokenizer-call audit (`eval_g2_step_a_full`, `recall_tok_encode_calls=0`, `memory_text_tokens_injected=0`, `room_leaks=0`, `cold_diff=0.000000`, `405.2 B/slot`): `52/100` (`top_k=1`), `40/100` (`top_k=2`), `2/25` (zero-overlap paraphrase). See `paper/g2_step_a_audit_eval.log`.
  - **Step A.2 Audit Remediation & 100k/1M Scale (`STEP-A2-AUDIT-REMEDIATION-20261210`, `G2-SCALE-100K-1M-20261210`):**
    - All 8 Phase 1 gates archived w/ exit codes & binary/base-model SHA-256s in `paper/step_a2_gates_verified.log` (`ALL_8_GATES_PASS`).
    - Subword-aligned `AsiMfSubwordAdapter` + CSR 2-hop traversal across `510` blind facts (`3` seeds × `170` + `1k` distractors): **`346/510` (`67.8%`, CI `[63.7%, 71.8%]`)**, `ret_top1=509/510`, `two_hop_csr=57/63` (`90.5%`), `recall_tok_encode_calls=0`, `memory_text_tokens_injected=0`, `408.3 B/slot` (`412.5 B` amortized @ `1M`). All 4 negative controls passed (`no_mem=0/170`, `random_slot=0/170`, `wrong_room=0/10`, `low_conf=0/10`). See `paper/g2_step_a2_remediation.{log,json}`.
    - Live `100k` & `1M` cold-bank scale (`test_g2_scale_100k_1m`, `ASICOLD1`, `ASI_MF_Q4_0`): `100k` (`87.6 MiB`, `458.8 B/slot`, `0.000000` diff, `0` room leaks, `ret=56/100`, `qa=46/100`) and `1M` (`875.5 MiB`, `420.5 B/slot`, `peak_rss=2,568.7 MiB`, `0.000000` diff, `0` room leaks, `ret=30/50`, `qa=21/50`). See `paper/g2_scale_100k_1m.{log,json}`.
  - **Step A.3 Full Audit Closure (`STEP-A3-AUDIT-20261210`, `G2-SCALE-100K-1M-V2-20261210`, `G2-CROSS-TOKENIZER-20261210`):**
    - `510` blind facts + `25,000` distractors/seed w/ `AsiMfHybridAnnIndex` (pre-score room/conf filtering, `scored_disallowed_slots=0`): `ret_top1=487/510` (`95.5%`), `csr_hops=63/63`, MF `336/510` (`65.9%`, `0` toks) vs Equal-Search Text-RAG `438/510` (`85.9%`, `22.5` toks); disjoint negative controls `0/170`, `0/170`, `0/10`, `0/10`. See `paper/g2_step_a3_audit.{log,json}`.
    - `100k` & `1M` interleaved `N=20` warm/cold (`POSIX_FADV_DONTNEED`): `100k` (`98/100` ANN vs `56/100` linear, `14.72`/`43.03 ms` p50 = `50.2×`/`17.4×`, MF `67/100` vs RAG `92/100`); `1M` (`49/50` = `98%` ANN vs `60%` linear, `117.17`/`182.53 ms` p50 = `59.4×`/`54.9×`, MF `30/50` vs RAG `43/50`). See `paper/g2_scale_100k_1m_v2.{log,json}`.
    - Cross-tokenizer adapter: `Qwen3.5-0.8B` (`47/50`), `SentencePiece-Unigram` (`30/30`), `Qwen3-0.6B` (`70,714` subwords mounted, `forward_embd==NULL` in `liblila_asi.so`). See `paper/g2_subword_cross_tokenizer.{log,json}`.
  - **Step A.3b Provenance, Per-Case JSONL & `mincore`/I/O Cold-Page Proof (`STEP-A3B-PROVENANCE-20261213`):**
    - Restored all 4 source files, compiled 3 binaries (`-Wall -Wextra -Werror`), archived SHA-256 provenance in `paper/step_a3_provenance_manifest.txt`, and exported `870` per-case records to `paper/g2_step_a3_cases.jsonl` (`anchor_overlap=0`, `distractor_overlap=306`, McNemar `both=322, mf_only=14, rag_only=116, neither=58`, `paired_delta=-20.0%` CI `[-24.0%,-16.0%]`, pre/post `0x02` SHA-256 `5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac`).
    - Cold-page `mincore` + `/proc/self/io` proof (`100k`: `mincore 102.4->2007.0/22418`, `io_read_bytes=1.51 GB`, warm `16.86 vs 724.00 ms`, cold `50.33 vs 963.36 ms`; `1M`: `mincore 0.0->66.8/224127`, `io_read_bytes=12.08 GB`, warm `201.88 vs 13264.71 ms`, cold `444.44 vs 18272.11 ms`). See `paper/g2_scale_100k_1m_v2.{log,json}`.
  - **Step A.4 Readout Fix, Full 25k Overlap Audit, `64`-Fact Real Held-Out & Randomized Scale (`STEP-A4-READOUT-AND-AUDIT-20261213`):**
    - `510` blind facts + `25,000` zero-PRNG distractors/seed: `mf_exact = 436/510` (`85.5%`, `0` toks) vs Equal-Search Text-RAG `467/510` (`91.6%`, `23.5` toks), paired delta `-6.1%` (`CI [-8.5%,-3.6%]`), `distractor_exact_overlap_all25k=0`, `distractor_token_overlap_all25k=0`, `anchor_overlap=0`, all negative controls `0`.
    - `64`-fact non-template `real_heldout`: `ret_top1=64/64`, `csr_hops=8/8`, `mf_exact=57/64` (`89.1%`) vs `text_rag=58/64` (`90.6%`), `no_mem=0/64`.
    - Randomized 40-trial `100k`/`1M` scale: `100k` (`mf_qa=90/100` vs `95/100`, warm `13.83 ms` `iqr=2.52`, cold `29.59 ms` `iqr=5.29`, `mincore 0.0->1290.2`); `1M` (`mf_qa=37/50` vs `46/50`, warm `211.62 ms` `iqr=160.35`, cold `293.61 ms` `iqr=531.81`, `mincore 0.0->66.8`). See `paper/g2_step_a3_audit.{log,json}`, `paper/g2_step_a3_cases.jsonl` (`998` lines), `paper/g2_scale_100k_1m_v2.{log,json}`.
