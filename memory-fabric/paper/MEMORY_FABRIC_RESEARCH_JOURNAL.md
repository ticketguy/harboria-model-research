# Memory Fabric Research Journal (Plain-English Evidence Log)

> **Scope & Isolation Note:** This journal tracks all **Memory Fabric** engineering and verification milestones inside `/home/ticket/workspaces/memory-fabric/paper/`. Per workspace isolation rules, `/home/ticket/workspaces/lila/source/paper/ASI_RESEARCH_JOURNAL.md` and the base `.asi` engine (`liblila_asi.so`, `lila_qwen35_08b_v26_r4.asi` SHA-256 `8ffd8b75418b4fcd23b33d30c02e69ba772626fa7acd692c16df96e60a3432e6`) are kept **100% read-only**.

---

## Entry 1 — Phase A: Complete `ASIMF002` Persistence & Independent Audit
- **Plain-English Summary:** We wanted `.asi` files to save and reload 100% of a brain's live memory state (not just keys and values, but also room permissions, forgetting curves, multi-hop graph edges, and evidence scores) without ever touching or rewriting the frozen model weights (`0x02`).
- **What Happened & What Was Fixed:**
  - An independent audit caught 3 real bugs in `staging/memory_fabric_core.h/.c`: missing `ella_k_dim` validation, missing CSR/room/scope bounds validation, and missing rejection of >64 MiB outer `0x03` CRC-64 / `0x05` legacy bytecode tail-appends. All 3 were fixed and 4 read-only getters were added.
  - Tail-write timing (`staging/probe_phase_a_tail_timing.cpp`): writing an isolated `0x03` memory section takes **`0.35 ms`** (`d_k=16`) to **`77.9 ms`** (`d_k=1024, d_v=10240`) with **0 bytes** of `0x02` weights rewritten. However, `asi_mf_pack_tail_into_unified_asi` currently re-hashes the full `475 MB` `0x02` weight section (`~14.5 s`), which we flagged for caching.
- **Evidence:** [`PHASE_A_INDEPENDENT_AUDIT.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_A_INDEPENDENT_AUDIT.md)
- **Verdict:** **PASS (Audited & Frozen).**

---

## Entry 2 — Phase B: Native Neural Memory Readout (`ASIBRG01` + `NB-01`..`NB-10`)
- **Plain-English Summary:** Instead of pasting recalled English sentences into the prompt, we tested whether `Qwen3.5-0.8B` can read stored neural vectors directly through a frozen linear bridge (`ASIBRG01`) into Layer 0 (`lila_asi_eval_embd`) with **0 text tokens** in the prompt.
- **Honest Bug Caught & Fixed During Calibration:**
  - Our first synthetic calibration corpus (`10,565` tokens) only contained `426` unique token IDs (`eff_rank_99 = 183`), which caused `ZIRCON-7429 -> ZR-7429` and `Osaka -> Tokyo` distortion.
  - **Fix:** Rebuilt `calibrate_phase_b_bridge.cpp` with `8,138` disjoint tokens (`6,917` train / `1,221` val, `5,799` unique token IDs, `0` overlap with test targets) -> `bridge_L1_r512.asibrg` (`4.01 MB`, held-out `cos = 0.8471`, `nn_top1 = 1.000`).
- **Measured Results (`eval_phase_b_neural_readout.cpp`, `LILA_ASI_MODE=exact`):**
  - `PHASE_B_NEURAL_READOUT_ALL_PASS`: `R0 = 0/5`, `R1/R2 = 0/1`, `R3 = 5/5` + paraphrase `1/1`, room isolation (`blocked_KL = 0.000`), `alpha` sweep (`logP(Z): -6.905 -> -0.336`), failure neural readout PASS, CSR 2-hop `"6432"` vs `out_v_blend` superposition `"9"`, and cold reload `max_logit_diff = 0.000`.
- **Evidence:** [`PHASE_B_NATIVE_NEURAL_READOUT.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_B_NATIVE_NEURAL_READOUT.md)
- **Verdict:** **PASS on small benchmark (`NB-01..NB-10`), prompting blind 100-fact & Text-RAG testing.**

---

## Entry 3 — Phase B Blind 100-Fact Generalization, 8 Ablations, Scale & Honest Bug Retraction
- **Plain-English Summary:** To prove the mechanism wasn't cherry-picked on 5 facts, we ran 100 unseen facts hidden among 1,000 distractors (`seed=20261204`), plus 8 adversarial ablations (A–H) and 1k/10k/100k slot scaling.
- **Honest Bug Retraction (`top_k=5` Superposition Bug):**
  - The first run got `12%` accuracy and blamed `LILA_ASI_MODE=fast`.
  - **Root cause:** A harness bug passed `top_k=5` into `asi_mf_recall(..., vb.data(), ...)`, averaging 5 unrelated memories into `out_v_blend`. Fixing it to `top_k=1` immediately lifted accuracy to **`66%`** (`88.0%` given a top-1 retrieval hit), and Ablation D (`70%`) matched `exact` mode (`73.3%`, `11/15`). We formally retracted the false "`fast` mode broke it" claim.
- **Measured Results (`eval_phase_b_generalization.cpp`):**
  - Retrieval: `recall_top1 = 75%`, `recall_top5 = 90%`.
  - Causal proof: Key-only gets `0%`, deliberately wrong `V` gets `85%` wrong-fact adoption, access-denied gets `0%` leak (`KL = 0.0`), cold reload `max_logit_diff = 0.0`.
  - Storage & Scale: **`98.5 KB/slot`** (`1,538×` vs `58.6 B` UTF-8 text); linear scan `1k = 4.14 ms`, `10k = 39.79 ms`, `100k (d_v=512) = 432.69 ms` (`4,368.86 MB` Peak RSS).
- **Evidence:** [`PHASE_B_GENERALIZATION_REPORT.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_B_GENERALIZATION_REPORT.md)
- **Verdict:** **Mechanism causally verified, but exposed 3 real weak spots: search misses (`25/100`), `98.5 KB/slot` storage bloat, and tied speed vs Text-RAG.**

---

## Entry 4 — Fair Apples-to-Apples vs. Text-RAG & Multi-Fact Scaling
- **Plain-English Summary:** Earlier comparisons pitted native memory (with real search misses) against an oracle Text-RAG (handed the right fact). Here we gave both systems the **exact same Layer-22 search** on a **fresh** blind set (`seed=20261205`, 100 facts + 1,000 distractors) and tested `K = 1, 5, 10, 20` facts recalled at once.
- **Measured Results (`eval_phase_b_fair_comparison.cpp`):**
  - **Top-1 Same Search:** Text-RAG **`52.0%`** (`4,228 ms`) vs Native Neural **`36.0%`** (`4,267 ms`).
  - **Top-3 Side-by-Side (no blending, `asi_mf_readout_multi_slot`):** Text-RAG **`63.0%`** (`5,973 ms`) vs Native Neural **`44.0%`** (`5,914 ms`, `+8` points over Top-1).
  - **Multi-Fact Scaling (`K=1..20`, `n=10`):** Tied on speed (`K=20`: `17.71 s` Text-RAG vs `17.83 s` Native), Text-RAG `90–100%` vs Native `60–80%`.
- **Why Speed Tied:** Passing `~18–20` Layer-0 embeddings per fact through `lila_asi_eval_embd` still pays full 24-layer prefill math, scaling linearly just like text tokens.
- **Evidence:** [`PHASE_B_FAIR_COMPARISON.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_B_FAIR_COMPARISON.md)
- **Verdict:** **Honest baseline established: zero text tokens achieved, but Tier-2 direct internal injection (Pre-RoPE KV) is needed to beat Text-RAG on speed.**

---

## Entry 5 — Phase C: Rumor Filter (`RM-04`) & Contradiction Detector (`RM-05`)
- **Plain-English Summary:** Fixed the two epistemic failures from earlier tests: (1) 12 paraphrases of one rumor looking like 12 independent sources, and (2) contradictions scoring lower than elaborations in mean-pooled vectors.
- **Measured Results (`test_phase_c_epistemic.cpp`, persisted in `ASIMF002` `0x0A`):**
  - **Rumor Filter (`asi_mf_ella_observe_evidence`):** Uses `M_eff = min(M_provenance, M_spectral)` + Dual-Assessor Law (`MF-5`). On real `Qwen3.5-0.8B` embeddings (`tau_corr = 1.5`):
    - `12×` linked paraphrases -> `M_eff = 1.0` -> **`UNVERIFIED`**.
    - `12×` unlinked paraphrases -> `M_spec = 1.199`, `M_eff = 1.199` -> **`UNVERIFIED`**.
    - `3×` independent observations (`>=2` assessors) -> `M_eff = 1.652` -> **`CORROBORATED`**.
    - `3×` independent observations (`1` sole assessor) -> **`UNVERIFIED`** (`MF-5`).
  - **Contradiction Detector (`asi_mf_trce_conflict_v2`):** Factored `(slot_hash, value_hash, polarity, bitemporal)` detector scored **`P=1.000, R=1.000, F1=1.000`** (`30/30` across value swaps, polarity flips, implicit conflicts, paraphrases/unit equivalences, and historical updates). A zero-gen frozen-`Qwen3.5` NLI logit probe scored `P=0.607, R=0.944, F1=0.739` (`6.63 s/pair`).
  - **Regression Suite:** All 5 suites (`test_phase_a_persistence`, `test_native_core_unit.py`, `test_cpp_daemon.py`, `--bench 100000`, `test_phase_c_epistemic`) PASSED.
- **Evidence:** [`PHASE_C_RUMOR_AND_CONTRADICTION.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_C_RUMOR_AND_CONTRADICTION.md)
- **Verdict:** **PASS (`RM-04` and `RM-05` fixed and persisted in `0x0A`).**

---

## Entry 6 — Outerflow Studio Neural Memory Observatory (`'neural'` Mode)
- **Plain-English Summary:** Wired a dedicated Neural Memory Observatory into Outerflow Studio so every step of retrieval, gating, 3D manifold clustering, ablations, scaling, and live `memory_fabric_daemon` events can be inspected visually.
- **Measured Verification:** `npm run typecheck`, `npm test` (`16` files / `52` tests), and `npm run build` all PASSED with 0 errors; real JSON snapshots bundled into `/home/ticket/workspaces/outerflow/source/public/neural-data/`.
- **Verdict:** **PASS (Live UI wired & tested; next step is live streaming from eval binaries).**

---

## Entry 7 — Independent Audit of `.asi` Promoted Inventory & `v2.7` Experiments (Before Adoption)
- **Plain-English Summary:** Before building Memory Fabric's next scale/compression upgrades on top of newer `.asi` ideas (`Quartz Runner`, `Wafer-Stream O_DIRECT`, `Q4_REPACK`/`q4_0`, Pre-RoPE KV vs DeltaNet SSM, `ASIP0001`, and `v2.7` dense `ffn_down`), we audited Lila's actual source headers and experiment reports on disk without modifying anything.
- **Verified Findings:**
  1. **`Wafer-Stream` (`O_DIRECT`) + `Quartz Runner` vs `LILA_ASI_STREAM_EVICT` (`mmap`):** **CONFIRMED** on weights (`Exp S2`: `0.00%` `mincore()` page cache vs `90.62–100.00%` for `mmap + MADV_DONTNEED`, `1.22×` faster skewed MoE; `Step 1`: `1.66×–1.77×` faster than `llama.cpp --mmap` on 27B in a `5.0 GiB` cgroup with `-32.2%` SSD reads and `0.00%` page cache). *Caveat:* Not yet benchmarked on small random Memory Fabric slots.
  2. **`98.5 KB` `float64` -> `Q4_REPACK`/`q4_0` (`~6.5 KB/slot`):** **MATH CONFIRMED WITH GUARDRAIL** — `K+V` (`90,112 B`) shrinks ~15× to `5,984 B` (`Q4_REPACK`) or `6,336 B` (`q4_0`), *provided* the `8,400 B` of `float64` metadata per slot is also compacted to `~256–512 B`. Accuracy on `NB-01..NB-10` + 100 blind facts is not tested yet.
  3. **Pre-RoPE KV vs DeltaNet SSM Guardrail:** **CONFIRMED IN `asi_dense.c:1938, 2478`** — current KV cache applies `dense_apply_rope` *before* storing `K`, so Tier-2 direct KV injection must store Pre-RoPE `K` and rotate at recall time, while `Anchor` (`ASITREE1`) DeltaNet SSM grafting stays strictly for shared-prefix branching.
  4. **`ASIP0001` Multi-Model Boundary:** **CONFIRMED** — `ASIP0001` Vision->LLM is live; direct cross-LLM KV/latent transfer via MLP is still unproven. Shared `Sieve` retrieval space + model-portable payloads is the safe near-term path.
  5. **`v2.7` Fixes & `ASIG0002` (`asi_graph_vm.c`):** **CONFIRMED IN `lila/source/engine/experiments/`** (`v27_candidate_ab`: `+34.04%` `B=1` decode, `+40.17%` `Die-Bing` spec decode, `-7.31%` PPL, `-19.30%` KL; `V27_27B_STACK_REPORT.md`: `Die-Bing` `B=4` `3.88×`, `27B` coherent at `1,859 MiB` RSS), **NOT yet promoted** into `liblila_asi.so`.
- **Evidence:** [`PROMOTED_ASI_INVENTORY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PROMOTED_ASI_INVENTORY.md), [`VERIFICATION_CHECKLIST.md`](file:///home/ticket/workspaces/memory-fabric/paper/VERIFICATION_CHECKLIST.md)
- **Verdict:** **Audit complete; awaiting user confirmation before implementing.**

---

## Entry 8 — Track A (`Phase S`): Slot Compression (`98.5 KB → 6.59 KB`) & 1M-Slot Scale (`Sieve` + `O_DIRECT`)
- **Plain-English Summary:** Shrunk each Memory Fabric slot by **14.94×** (`98,512 B` → `6,592 B`) using `q4_0` block quantization + compact metadata, pinned a `128 B/slot` 1-bit `Sieve` key sketch in RAM, and fetched only the top `K = 16–64` cold slots from disk (`O_DIRECT` vs buffered).
- **Measured Results:**
  - `NB-01..NB-10` passed **100%** across all three formats (`fp64`: `8:37.66`, `q8_0`: `3:35.77`, `q4_0`: `3:00.94`, `0.000` room leak, `0.000` cold reload diff).
  - **`1,000,000` slots (`6.592 GB` bank):** Peak RSS **`128.2 MiB` (`131,308 KiB`)**, `0` major faults, `0` swaps, `32.0 ms` 1-bit scan, **`60.7 ms` (`O_DIRECT K=32`) / `73.4 ms` p50 (`98.8 ms` p95, `O_DIRECT K=64`)** vs `108.5 ms` p50 / `388.6 ms` p95 buffered. Caveat: `16/24` exact top-1 (`15/21` planted) at `1M` shows wider `K` (`256`) or a 2-bit sketch is needed for >90% recall at 1M scale.
  - Pure-C/daemon regressions passed (`test_phase_a_persistence`, `test_native_core_unit.py`, `test_cpp_daemon.py`, `--bench 100000`: `22,221 slots/s`, `71.14 ms` recall). Fresh 100-fact blind eval encoding is at `365/1,224` traces in `/tmp/`.
- **Evidence:** [`PHASE_S_COMPRESSION_AND_SCALE.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_S_COMPRESSION_AND_SCALE.md)

---

## Entry 9 — Track B (`Phase K`): Pre-RoPE Direct Attention-Cache Injection (`direct_kv` vs `layer0` vs `text_rag`)
- **Plain-English Summary:** In a copied engine under `/tmp/ember-mf-kv/` (live `lila/` untouched), captured attention keys **before RoPE**, rotated them to recall position, and injected FP16 `K`/`V` directly into the 6 attention layers of `Qwen3.5-0.8B`—bypassing Layer-0 prefill completely.
- **Measured Results (`K = 1, 5, 10, 20, 50`, `n = 8`, `seed = 202612051710`):**
  - Cache parity: byte-for-byte FP16 match at original position; `max_scaled_rope_error = 0.000938735` after `+10` position shift.
  - Speed: At `K=50`, `direct_kv` took **`3,043.2 ms`** (`6.3 ms` placement) vs **`42,434.3 ms`** (`text_rag`, **`13.94×` speedup**) and **`64,697.8 ms`** (`layer0`, **`21.26×` speedup**).
  - **Honest Accuracy Collapse (`0/8` at `K >= 5`):** `direct_kv` tied at `2/8` on `K=1`, then dropped to **`0/8`** on `K=5, 10, 20, 50` (while `text_rag` and `layer0` reached `6/8`). Because `18` of `Qwen3.5`'s `24` layers are DeltaNet SSM layers, writing only to the `6` attention layers' KV cache leaves the recurrent backbone blind to multi-fact context.
- **Evidence:** [`PHASE_K_DIRECT_KV_INJECTION.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_K_DIRECT_KV_INJECTION.md)

---

## Entry 10 — Track C (`Phase D`): Cross-Family Shared Memory (`Qwen3.5-0.8B` ↔ `TinyLlama-1.1B`)
- **Plain-English Summary:** Converted `TinyLlama-1.1B-Chat-v1.0` (`dense_llama`) in `/tmp/` and fit `ASIP0001`-style 80-D ridge retrieval bridges so `Qwen3.5` and `TinyLlama` write and search one shared `ASIMF002` bank (`335,872 B`, `32` slots) in both directions.
- **Measured Results (`seed = 202612050301`, `elapsed = 1,354.30 s`):**
  - **Retrieval worked both ways:** `Qwen3.5 → TinyLlama` hit `recall@1 = 4/8`, `recall@3 = 5/8`; `TinyLlama → Qwen3.5` hit `recall@1 = 3/8`, `recall@3 = 7/8` — vs **`0/8`** on the unpaired shifted control. Zero memory text tokens at recall (`0` vs `121`/`108`).
  - **Answer accuracy (`0/8`):** `TinyLlama` answered `"the"` on `7/8` prompts even when handed `oracle_text` (`0/8`), and `Qwen3.5` hit `4/8` on `oracle_text` but missed when top-1 search ranked `2–5`.
  - *(Note: Outerflow Studio Track D also passed `72/72` `npm test` + `build` and is paused per user request while research continues.)*
- **Evidence:** [`PHASE_D_CROSS_FAMILY_MEMORY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_D_CROSS_FAMILY_MEMORY.md)

---

## Entry 11 — Experiment S2: 100/100 Blind Eval (`fp64`/`q8_0`/`q4_0`) & `2bit_popcnt` 1M-Slot Recall (`95.8%`)
- **Plain-English Summary:** Completed all 100/100 fresh blind questions across `fp64`, `q8_0`, and `q4_0`, then enabled hardware `-mpopcnt` and added a 2-bit `Sieve` key sketch (`256 B/slot`) to fix `1M`-slot recall.
- **Measured Results:**
  - **100/100 Blind Eval (`seed = 98963974`):** `q4_0` (`6,592 B/slot`, `14.94×` smaller) matched `fp64` (`98,512 B/slot`) on search (`62/100` top-1, `82/100` vs `81/100` top-5) while searching **`6.7×` faster (`0.820 ms` vs `5.487 ms`)**, and scored `48/100` vs `52/100` (`fp64`) and `47/100` (`q8_0`).
  - **1,000,000-Slot S2 (`--scale2`, `O_DIRECT`):** `2bit_popcnt` (`256 MB` sketch) jumped from `16/24` (`1bit`) → **`21/24` (`20/21` planted = `95.2%`) at `K=32` (`114.4 ms`)** and **`23/24` (`95.8%`, `92` top-5 intersection) at `K=128` (`171.4 ms`)**, `0` major faults, `0` swaps.
- **Evidence:** [`PHASE_S_COMPRESSION_AND_SCALE.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_S_COMPRESSION_AND_SCALE.md)

---

## Entry 12 — Experiment K2 (`K2-A` & `K2-B`): Pre-RoPE Direct KV on Pure Full-Attention (`Qwen3-0.6B`, 28/28 Layers)
- **Plain-English Summary:** Added `dense_begin_kv_capture` / `dense_append_kv` to a copied engine (`/tmp/ember-mf-neural-engine/`) and tested `direct_kv` vs `text_rag` on `Qwen3-0.6B` (28/28 full-attention layers).
- **Measured Results (`K = 1..50`, `n = 8`, `seed = 202612051710`):**
  - Parity gate passed bit-exactly (`max_logit_diff_same_pos = 0`).
  - `K2-A` (isolated pos-0 capture) ran `4.85×` faster at `K=50` (`4.46 s` vs `21.63 s`) but hit `0/8` due to competing pos-0 attention sinks.
  - `K2-B` (shared-prefix capture after `<|im_start|>system...`) fixed the `</think>` misalignment and reached **`1/8` (`K=5`) and `2/8` (`K=10, 20`)** at **`6.44×` speedup** at `K=50` (`4.66 s` vs `29.99 s`), but still trailed `text_rag` (`7/8` at `K=10, 20`; `6/8` at `K=50`) due to multi-block attention interference when `K` isolated blocks are concatenated.
- **Evidence:** [`PHASE_K2_DENSE_KV_INJECTION.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_K2_DENSE_KV_INJECTION.md)

---

## Entry 13 — Experiment D2: Pure Neural-Math Cross-Family Memory (`0` Plain Text Stored)
- **Plain-English Summary:** Added `dense_forward_embd` and `dense_set_calib_hook` to the copied engine and tested pure neural-vector translation (`0` UTF-8 text stored, `0` memory text tokens injected) via `ASIP0001`-style Ridge bridges on `3,400` disjoint shared tokens.
- **Measured Results:**
  - **`Qwen3.5-0.8B` ↔ `Qwen3-0.6B` (`val_cos = 0.632 / 0.673`):** `A → B` hit `3/8` exact (`1/8` no-mem, `1/8` wrong-slot); `B → A` hit **`3/8` exact (`ZIRCON-7429`, `14`, `6432`) plus `4/8` near-exact** (`Osak`, `AMBER-7193`, `Postgres`, `Elen Vance`) with **`0/8` no-mem and `0/8` wrong-slot** (`7/8` neural concept transfer!).
  - **`Qwen3.5-0.8B` (`H=1024`) ↔ `TinyLlama-1.1B` (`H=2048`) (`val_cos = 0.350 / 0.491`):** `TinyLlama` `same_neural` jumped to `4/8` (`6/8` concepts) via `dense_forward_embd`, while linear `cross_neural` scored `0/8` exact (`Elan Vace` near-miss on `B → A`), showing distant families need a 2-layer MLP (`ASIP0001` MLP) or shared codebook rather than one linear matrix.
- **Evidence:** [`PHASE_D2_NEURAL_CROSS_FAMILY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_D2_NEURAL_CROSS_FAMILY.md)

---

## Entry 14 — `D-005` Portable `.asi` State (`0x0C`), Step 3 Live Cold Daemon (`100k`/`1M`), & `D3` Shared Canonical Fabric
- **Plain-English Summary:** Implemented `ASI_MF_SUB_PORTABLE_STATE` (`0x0C`) for portable `.asi` lifecycle/reflection/conflict/lobby persistence (`D-005`), verified live `q4_0` + `2bit_popcnt` + `O_DIRECT` cold-storage daemon scale at `100k` and `1M` slots, and ran the leak-free `D3` canonical `0x03` shared-fabric evaluation.
- **Measured Results:**
  - **`D-005` & Regression Suite:** `D005_PORTABLE_STATE_ALL_PASS`, `PHASE_A_PERSISTENCE_ALL_PASS` (`5/5`), `STAGE4_NATIVE_C_UNIT_PASS`, and `ALL_CPP_DAEMON_TESTS_PASS` (`7/7`) all passed with `-Wall -Wextra -Werror`.
  - **Step 3 Live Cold Daemon (`--bench-cold`):**
    - `100,000` slots **PASSED**: `73.53 ms` p50 (`K=32`), `156.87 ms` p50 (`K=128`), `19/20` (`95.0%`) planted top-1, `33.9 MiB` RSS, `0` leaks/swaps/faults.
    - `1,000,000` slots (`6.139 GiB` `O_DIRECT`, `244.14 MiB` sketch): `696.79 ms` (`K=32`) / `624.78 ms` (`K=128`) p50 single-threaded, `18/19` (`94.7%`) planted top-1, `277.8 MiB` RSS, `0` leaks/swaps/faults (pthread-sharding needed for `< 200 ms` at `1M`).
  - **`D3` Pair 1 (`Qwen3.5-0.8B ↔ Qwen3-0.6B`, `30,000` clean shared tokens, `n=60`):** Single `1,138,688 B` `q4_0` `0x03` bank (`sha_match=1`, `0` room leaks, `0/60` no-mem): `A→A = 57/60 (95.0%)`, `B→B = 57/60 (95.0%)`, `A→B = 28/60 (46.7%, 95% CI [34.6%, 59.1%])`, `B→A = 25/60 (41.7%, 95% CI [30.1%, 54.3%])`, vs `0/60` random-bridge control. Epistemic challenge updated `slot 1` and superseded `slot 0` for both models on cold reload, though `is_conf=0` and `8890` did not decode cleanly.
  - **`D3` Pair 2 (`Qwen3.5-0.8B ↔ TinyLlama-1.1B-Chat`):** Calibrated `23,342` clean shared tokens (`val_cos=0.3811/0.5323`, `A→A=57/60`), then cancelled in `A_writes_B_reads` at 3h09m to free CPU; flushed 5-fact progress logging added to `eval_phase_d3_shared_fabric.cpp`.
- **Evidence:** [`PHASE_D3_SHARED_FABRIC.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_D3_SHARED_FABRIC.md)

---

## Entry 15 — `G9` `1,000,000`-Slot Cold Recall Latency Optimization (`47.13 ms` / `113.78 ms` p50)
- **Plain-English Summary:** Fixed `Makefile` (`override CFLAGS += $(QUANT_FLAGS)`) so hardware `-mpopcnt` actually emitted into `memory_fabric_core.o` (`POPCNT_INSNS=5`), simplified `asi_mf_2bit_score_pre` from 6 to 4 popcounts/word, and added 4-thread `pthread` sharding to `asi_mf_recall` when `is_cold && n >= 32768`.
- **Measured Results:**
  - **Regression Suite:** `PHASE_A_PERSISTENCE_ALL_PASS`, `D005_PORTABLE_STATE_ALL_PASS`, `STAGE4_NATIVE_C_UNIT_PASS`, `ALL_CPP_DAEMON_TESTS_PASS`.
  - **`1,000,000` Cold Slots (`6.139 GiB` `O_DIRECT`, `244.14 MiB` sketch):** `K=32` dropped from `696.79 ms` → **`47.13 ms` p50** (`p95=53.35 ms`, `14.8×` faster); `K=128` dropped from `624.78 ms` → **`113.78 ms` p50** (`p95=218.65 ms`, `5.5×` faster). `277.6 MiB` Peak RSS, `0` swaps, `0` room leaks. Remaining gaps: `18/19` (`94.7%`) planted top-1 and `ru_majflt=1` on `K=32` (`0` on `K=128`).
- **Evidence:** [`MEMORY_FABRIC_PROGRESS_TRACKER.md`](file:///home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_PROGRESS_TRACKER.md)
