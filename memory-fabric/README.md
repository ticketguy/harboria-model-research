# Memory Fabric (`ASIMF002`) — Research, Benchmarks & Staging Source

**Memory Fabric** is a research and staging implementation of **model-native, non-text persistent memory** stored directly inside a single portable `.asi` model cartridge alongside frozen LLM weights.

---

## 1. Architecture & Core Design Contract

An `.asi` cartridge separates foundation weights from persistent memory:

- **Section `0x02` (Frozen Foundation Weights):** Read-only LLM weights (e.g., `Qwen3.5-0.8B`). Never mutated by memory writes; verified by SHA-256 before and after every operation.
- **Section `0x03` (`ASIMF002` Memory Fabric):** An append-safe, SHA-256-verified binary memory bank containing:
  - **Compact neural slots (`~408.4 B/slot`):** `PROTO_1x16` discrete neural codebook (`~37 B`) + `Typed48` model-independent binary value fields (`48 B`) + fixed metadata/index (`~320 B`).
  - **ANN + CSR Graph Index:** Fast sub-linear retrieval (`100k`–`1M` slots) plus explicit typed graph edges for multi-hop recall.
  - **Epistemic & Governance State:** Rooms (privacy boundaries), lifecycle (`ACTIVE`, `SUPERSEDED`, `DEPRECATED`), confidence, and conflict triage (`0x0C`).

**What distinguishes Memory Fabric from Text-RAG:**
1. **Zero external database or text corpus (`G4`):** Copy the single `.asi` file to a clean machine and memory works identically.
2. **Zero English plaintext stored (`G2`):** No raw sentences or JSON notes are written to disk.
3. **Zero memory text tokens injected at recall (`G3`):** Retrieved binary slots are decoded via a model-specific embedding adapter directly into Layer-0 neural embeddings (`lila_asi_eval_embd`), never reconstructed into English prose and re-tokenized.
4. **Model-agnostic core:** `ASIMF002` binary storage is independent of any single LLM tokenizer or architecture (Pure-Attention, Hybrid DeltaNet, or future SSMs).

---

## 2. Folder Guide

- [`paper/`](paper/) — Governing specs, progress tracker, verification checklist, audits, raw benchmark logs, and JSON/JSONL outputs (`53` files).
  - Start with [`paper/MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md`](paper/MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md), [`paper/MEMORY_FABRIC_PROGRESS_TRACKER.md`](paper/MEMORY_FABRIC_PROGRESS_TRACKER.md), and [`paper/VERIFICATION_CHECKLIST.md`](paper/VERIFICATION_CHECKLIST.md).
- [`staging/`](staging/) — Active C11/C++20 core (`memory_fabric_core.{h,c}`, `memory_fabric_quant.{h,c}`, `memory_fabric_ann.h`, `memory_fabric_ember_pipeline.h`), evaluation harnesses, interactive chat CLI (`lila_fabric_chat.cpp`), and `g5_universal/` diagnostics.
  - *(Note: Compiled binaries, `.asi`/`.so`/`.gguf` weights, and external engine copies are excluded from this repository.)*
- [`experiments/`](experiments/) — Python experiment runners and Ember parity audit scripts (`6` files).
- [`src/`](src/) — Earlier Python reference prototypes (`memory_fabric*.py`, `5` files).
- [`observatory/`](observatory/) — Static 3D/web observatory UI (`asi_memory_observatory.html`, `serve_observatory.py`).

---

## 3. Audited Goal Scorecard (`G0–G9`)

Maturity scale: `0` Unknown · `1` Specified · `2` Prototype · `3` Integrated · `4` Independently verified · `5` Generalized.

| Goal | Weight | Audited Level | Status | Summary |
|---|---:|---:|---|---|
| **G0** Frozen weights, persistence, integrity | 15 | **4** | `VERIFIED` (staging) | `SIGKILL` mid-tail crash recovery, atomic tail rewrite (`~0.5–6 ms`), `0x02` SHA-256 invariance |
| **G1** Ember cognitive fidelity | 15 | **3** | `INTEGRATED` | `EmberLobbyBoard -> Proposal -> PromotionEngine -> ConflictManager` (`8/8` unit tests); missing full `/v1/*`+`/mcp` & autonomous admission |
| **G2** Compact Fabric-native representation | 20 | **3** | `INTEGRATED` | `408.4 B/slot` (`ASIMF002`), `85.5%` on `510` blind facts, `89.1%` on `64` held-out, `1M` cold reload (`0.000` diff) |
| **G3** Zero memory text-token consumption | 10 | **3** | `INTEGRATED` | Direct Layer-0 embedding injection (`lila_asi_eval_embd`), `0` recall `tok_encode` calls in audit harness |
| **G4** No external RAG dependency | 5 | **4** | `VERIFIED` (staging) | Clean-room test passes with single `.asi` file, zero external DB/corpus paths |
| **G5** Zero/low memory prefill compute | 10 | **2** | `PROTOTYPE` | Ephemeral `AsiStateStamp` (`Q8_0`, `1.58 MiB`) works at `K=1..2` (`15–16/16`, `9.65x` speedup on `Qwen3.5`); degrades at `K>=3` |
| **G6** Auto-Fabric in `asi-convert` | 10 | **1** | `SPECIFIED` | Design spec & inventory complete; not yet wired into `asi-convert` / `asi_dense.c` |
| **G7** Multi-model shared `.asi` | 10 | **2** | `PROTOTYPE` | Early `Qwen3.5<->Qwen3` linear bridge (`46.7%/41.7%` vs `0/60` random); multi-`0x02` `.asi` layout not built |
| **G8** Collaborative reasoning | 3 | **0** | `NOT_STARTED` | No `MF-MC1` multi-model benchmark yet |
| **G9** Scale & observability | 2 | **3** | `PAUSED` | `1M` cold ANN `293.6 ms` (`43.5x` vs linear); `47.1 ms` cold scan |

**Weighted Readiness:** **`54.2 / 100`**.  
**Gate Policy:** Overall system cannot be declared production-ready while any of `G0–G7` is below Level `4`.

---

## 4. Verified Results Summary

- **8 Core Infrastructure Gates (`paper/step_a2_gates_verified.log`):** `test_g0_crash_safety`, `test_d005_portable_state`, `test_g1_conflict_triage`, `test_g4_clean_room`, `test_phase_a_persistence`, `test_phase_c_epistemic`, `test_stage4_native_c.py`, `test_cpp_daemon.py` — **all `8/8` exit code `0`**, `0x02` SHA-256 invariant before/after.
- **Step A.4 Blind Readout & Anti-Leakage Audit (`paper/g2_step_a3_audit.json`, `paper/g2_step_a3_cases.jsonl`):**
  - **510 Blind Facts (`3` seeds x `170` facts + `25,000` distractors/seed, all `25k` audited with `0` exact & `0` token overlap):**
    - Top-1 ANN retrieval: **`487/510` (`95.5%`)** · CSR multi-hop: **`63/63` (`100%`)**
    - Memory Fabric QA (`408.4 B/slot`, `0` text tokens): **`436/510` (`85.5%`, 95% CI `[82.2%, 88.3%]`)**
    - Equal-Search Text-RAG (`23.5` mean text tokens): **`467/510` (`91.6%`, 95% CI `[88.8%, 93.7%]`)**
    - Paired McNemar delta: **`-6.1%` (CI `[-8.5%, -3.6%]`)**
  - **64 Non-Template Hand-Authored Held-Out Facts:** Retrieval **`64/64`**, CSR **`8/8`**, Fabric **`57/64` (`89.1%`)** vs Text-RAG **`58/64` (`90.6%`)**, delta **`-1.6%`** (`CI [-8.4%, +5.3%]`).
  - **Negative Controls (all zero-leak):** `no_mem = 0/170`, `random_slot = 0/170`, `room_excl_leak = 0/10`, `lowconf_excl_adm = 0/10`, `scored_disallowed_slots = 0`, `filtered_before_score = 14,291`.
- **100k & 1M Cold-Page ANN Scale (`paper/g2_scale_100k_1m_v2.json`):**
  - **100k (`455.2 B/slot`):** `ret = 98/100`, `csr = 11/12`, warm ANN `p50 = 13.83 ms` (`54.7x` vs linear), cold ANN `p50 = 29.59 ms` (`25.9x`), QA `90/100` vs `95/100`.
  - **1M (`417.0 B/slot`):** `ret = 49/50`, `csr = 5/6`, warm ANN `p50 = 211.62 ms` (`75.6x` vs linear), cold ANN `p50 = 293.61 ms` (`43.5x`), QA `37/50` vs `46/50`.
- **Ember Pipeline Unit Suite (`paper/test_ember_pipeline.log`):** `8/8` pass (`Lobby` ephemerality, `HUMAN`/`CONSENSUS`/`AUTOMATIC`/`HYBRID` gates, self-corroboration block, duplicate skip, conflict open -> resolve supersession, cold reload).
- **Interactive Terminal Chat Prototype (`paper/lila_ember_chat_validation.log`):** End-to-end write/pack/cold-reload/room-isolation/conflict-resolution smoke test with `BYTE_AUDIT_PASS_ZERO_PLAINTEXT`.

---

## 5. Honest Open Blockers (`B-001`..`B-007`) & Next Direction

1. **`B-001` (G2/G3 Readout & External Data):** Narrowed readout gap to `-6.1%` vs Text-RAG on `510` synthetic blind facts; still needs `>=500` genuinely external, independently sourced real-world memories.
2. **`B-002` (G5 Multi-Fact Cache Composition):** `AsiStateStamp` works cleanly at `K=1..2`, degrades at `K>=3` due to state drift.
3. **`B-003`..`B-006` (G6 / G7 / G8):** Auto-building `0x03` in `asi-convert`, multi-`0x02` `.asi` container layout, MLP/codebook cross-model bridge, and `MF-MC1` collaborative reasoning remain open.
4. **Autonomous Brain-Led Memory Admission (Next Chat Milestone):**
   - `lila_fabric_chat.cpp` currently requires manual `/propose` for durable writes (hardcoded word/punctuation heuristics are banned).
   - Two principled paths studied for autonomous admission:
     - **Path A:** Native LLM choice with `<think>` enabled (emits silent `<memory>` candidate only when warranted; slow `~5–12 s` on CPU per casual turn).
     - **Path B:** Fast Neural Hippocampus inside `0x03` (`1024 -> 64 -> 3` head on Layer-22 hidden states, `< 0.1 ms` overhead, calibrated probabilities).
     - **Hybrid (Path B Gate + Path A Extractor):** Fast `< 0.1 ms` neural gate on every turn; LLM extraction runs only when `FACT/UPDATE` fires.

---

## 6. Quick Reproduction Commands

Once `staging/` is built against `liblila_asi.so` and a base `.asi` model:
```bash
cd staging
./build/test_ember_pipeline
./build/test_g0_crash_safety
./build/test_g4_clean_room
./build/test_g1_conflict_triage
./build/test_phase_a_persistence
./lila-chat.sh --fresh --bank /tmp/audit_chat.mf
```
