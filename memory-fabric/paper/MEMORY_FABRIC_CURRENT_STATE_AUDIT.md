# Memory Fabric — Current State Audit (`Track 0` Deliverable)

**Audit Date:** 2026-12-06  
**Audited Against:** [MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md) · [MEMORY_FABRIC_PROGRESS_TRACKER.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_PROGRESS_TRACKER.md)

---

## 1. Repository, Branch, Commit & Protected Boundaries

| Path | Git Status / Branch / Commit | Protection / Role |
|---|---|---|
| `/home/ticket/workspaces/memory-fabric/` | Non-git workspace (`staging/`, `paper/`, `models/`) | **Active Memory Fabric development & verification workspace** |
| `/home/ticket/workspaces/memory-fabric/embers-diaries/` | Branch `codex/ember-split-feedback-candidate04`, commit `0a00371`, **0 dirty lines** | **Untouched** cognitive specification & reference Rust/Python implementation |
| `/home/ticket/workspaces/lila/` | Read-only production Lila engine & base models | **Strictly read-only** (`lila_qwen35_08b_v26_r4.asi` SHA-256 `8ffd8b75...`; `liblila_asi.so` SHA-256 `cef22668...`) |
| `/tmp/ember-mf-neural-engine/` | Copied engine (`asi_dense.c` + `lila_asi.c` experimental hooks) | **Isolated experiment sandbox** (note: `/tmp` was cleared on WSL reboot) |

---

## 2. Current Source-Based Architecture

```text
                      CURRENT STAGING & EXPERIMENT STATE
┌────────────────────────────────────────────────────────────────────────────┐
│  Lila Engine (READ-ONLY in lila/)        Copied Engine (experimental)      │
│  - Qwen3.5-0.8B (hybrid DeltaNet+Attn)   - asi_dense.c: dense_forward_embd │
│  - lila_asi_eval_embd (Layer-0 entry)      + dense_begin/end/append_kv     │
│  - lila_asi_get_section(0x03)            - Tested on Qwen3-0.6B & TinyLlama│
└───────────────────┬───────────────────────────────────────┬────────────────┘
                    │ (manual bridge ASIBRG01, 4.01 MB)     │ (not yet promoted)
                    ▼                                       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  staging/memory_fabric_core.{h,c} + memory_fabric_quant.{h,c}              │
│  - ASIMF002 (Section 0x03): fp64 / q8_0 / q4_0 + SUB_KEY_SKETCH (0x0B)     │
│  - 2-bit Sieve key sketch (256 B/slot @ d_k=1024) + portable popcount      │
│  - O_DIRECT cold-bank mode (24 B/slot gates + 6,592 B/slot q4_0 records)   │
│  - Ember mechanics: append-only, CAS supersession, rooms/scopes, decay,    │
│    Failure bank, FUR, LADC, CSR, H-MoP-LTM, S-ELLA RM-04, TR-CE v2 RM-05   │
│  - Cached 0x02 WEIGHTS hash on in-place tail rewrites (0.5–6.1 ms)         │
└───────────────────┬────────────────────────────────────────────────────────┘
                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  staging/memory_fabric_daemon.cpp (HTTP/SSE + --bench-cold 100k/1M)        │
│  - 15/15 receipt domains, --keep-store reload, --encoding, --cold-bank     │
│  - Outerflow Studio 'neural' UI (paused; recorded JSON + SSE connector)    │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Source-to-Component Map

| Area | Implemented Files (Source-Verified) | Classification |
|---|---|---|
| **Fabric Core & Persistence (`ASIMF002`)** | `staging/memory_fabric_core.{h,c}`, `staging/sha256_hash.{h,c}` | **Integrated Staging** |
| **Quantization & 2-Bit `Sieve` Index** | `staging/memory_fabric_quant.{h,c}` (`q4_0`, `q8_0`, `asi_mf_2bit_sketch`, `asi_mf_2bit_score_inline`, `mf_popcount64` SWAR) | **Integrated Staging** |
| **Neural Readout & Ridge Bridge** | `staging/memory_fabric_neural_readout.{h,c}`, `staging/calibrate_phase_b_bridge.cpp`, `staging/fit_phase_b_bridges.py` | **Staging Prototype** (manual calibration) |
| **Runtime, Daemon & `O_DIRECT` Scale** | `staging/memory_fabric_runtime.{h,cpp}`, `staging/memory_fabric_daemon.cpp` | **Integrated Staging** |
| **Direct KV / Dense Embedding Hooks** | Copied engine `/tmp/ember-mf-neural-engine/engine/asi/{asi_dense.c,lila_asi.c}`, `staging/eval_phase_k*.cpp` | **Copied-Engine Prototype** |
| **Cross-Family Interoperability** | `staging/eval_phase_d_cross_family.cpp`, `staging/eval_phase_d2_neural_cross_family.cpp`, `staging/eval_phase_d3_shared_fabric.cpp` | **Staging Prototype** (`D3` canonical `0x03` `q4_0` shared fabric) |
| **Converter (`asi-convert`) Auto-Fabric** | `lila/source/engine/asi/tools/asi_convert.cpp` (read-only) | **Unimplemented / Gap (`G6`)** |
| **Multi-Model Cartridge & Collaboration** | — (`MF-MC1` proposed) | **Unimplemented (`G7`, `G8`)** |
| **Observatory UI** | `outerflow/source/src/components/NeuralMemoryWorkspace*` (paused) | **Prototype / Integrated UI** (live evaluator stream open) |

---

## 4. Maturity & Code Separation Summary (`G0–G9`)

| Goal | Maturity | Code Path Status | Verified Evidence |
|---|---:|---|---|
| **G0** Frozen `0x02` & Persistence | **4** | Integrated Staging | `test_phase_a_persistence` `[PASS 1/5..5/5]`, `0x02` SHA-256 unchanged (`8ffd8b75...`), tail rewrite `0.53 ms` / `6.11 ms` |
| **G1** Ember Cognitive Fidelity | **3** | Integrated Staging | `test_phase_c_epistemic`, `test_d005_portable_state` (`0x0C` lifecycle/reflection/conflict/lobby persistence), `test_cpp_daemon.py` (`15/15` domains), hard room masks (`0` leak) |
| **G2** Compact Native Codebook | **2** | Integrated Staging (`q4_0`) / Unimplemented (Codebook) | `q4_0` `6,592 B/slot` (`48/100` blind vs `52/100` `fp64`); true `~40–160 B/slot` Fabric codebook not yet built |
| **G3** Zero Memory Text Tokens | **3** | Staging Prototypes | `0` UTF-8 text stored/injected in `NB-01..10` & blind `100`; fair same-search trails Text-RAG (`36%` vs `52%` top-1) |
| **G4** No External RAG | **3** | Integrated Staging | Unified `.asi` (`0x02` + `0x03`) co-loads via `liblila_asi.so`; clean-room test pending |
| **G5** Low/Zero Prefill Compute | **2** | Copied-Engine Prototype | `K2-B` `rank==1` `8/8` parity at `K=1..2` (`1.55×` faster); `K>=3` interference (`5–6/8`); `Qwen3.5` `DeltaNet` `0/8` at `K>=5` |
| **G6** Auto `asi-convert` | **1** | Unimplemented | `asi-convert` supports 5 architectures; `0x03` attach & calibration remain manual |
| **G7** One-Brain Multi-Model | **2** | Staging Prototype | `D3` `Qwen3.5↔Qwen3` canonical `q4_0` (`46.7%`/`41.7%` vs `0/60` random, `95.0%` ceiling, `0` leaks, `sha_match=1`); `TinyLlama` partial (`val_cos=0.38/0.53`); single-cartridge multi-`0x02` unbuilt |
| **G8** Collaborative Reasoning | **0** | Unimplemented | `MF-MC1` (`A/B/C/D` controlled benchmark) not yet built |
| **G9** Scale & Observability | **3** | Integrated Staging | `100k` (`66.83 ms` `K=32`, `95.0%`, `34.0 MiB` RSS); `1M` with `-mpopcnt` + 4-thread sharding hit **`47.13 ms` (`K=32`) / `113.78 ms` (`K=128`) p50**, `18/19` (`94.7%`), `277.6 MiB` RSS, `0` leaks/swaps (`ru_majflt=1` on `K=32`, `0` on `K=128`) |

---

## 5. Exact Queued / Unverified Reruns & Top 3 Blockers

### Queued / Pending Reruns
1. **`G9` `1M` Final Polish:** Latency `< 200 ms` p50 is now **verified (`47.13 ms` `K=32`, `113.78 ms` `K=128`)** via `override CFLAGS += $(QUANT_FLAGS)` (`-mpopcnt`), 4-popcount `asi_mf_2bit_score_pre`, and 4-thread `pthread` sharding; remaining items are closing `18/19` (`94.7%` vs `95%`) and `K=32` `ru_majflt=1` (`0` on `K=128`).
2. **`G7` `D3` Follow-Up (`TinyLlama` + MLP Bridge + Epistemic `is_conf=1`):** Re-run `eval_phase_d3_shared_fabric` on `TinyLlama` (now with flushed 5-fact progress logging) and upgrade linear Ridge (`val_cos=0.38–0.70`) to a 2-layer MLP or `G2` codebook.
3. **Post-WSL-restart bridge regeneration:** `/tmp/ember-mf-phase-b/bridge_*.asibrg` was wiped on reboot; regenerate via `./build/calibrate_phase_b_bridge` + `fit_phase_b_bridges.py`, then re-run `./build/test_phase_c_epistemic` and `./build/eval_phase_b_neural_readout q4_0 0`.
5. **Ember Feature-Parity Audit:** Completed in [MEMORY_FABRIC_EMBER_FEATURE_PARITY_AUDIT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_EMBER_FEATURE_PARITY_AUDIT.md).

### Top 3 Blockers
1. **`B-001` (`G2`):** Moving from `6,592 B/slot` `q4_0` continuous traces + `4 MB` bridge to a true Fabric-native learned codebook (`~40–160 B/slot` target with full metadata/evidence/index accounting).
2. **`B-002` (`G5`):** Solving multi-fact KV interference (`K >= 3`) and `DeltaNet`/recurrent state injection so `G5` doesn't bypass recurrent layers.
3. **`B-003` (`G6`):** Wiring automatic Fabric initialization and adapter calibration into `asi-convert` / `asi_dense.c`.

### Recommended Next Experiments (Falsifiable Gates)
1. **Finish Step 3 (`G9`):** Verify `memory_fabric_daemon --bench-cold 1000000` hits **`< 200 ms` p50**, **`>= 95%` planted top-1**, **`0` leaks**, **`0` swaps**, **`0` query major faults**.
2. **Choose next major track:**
   - **`D3` (`G7` leak-free cross-family gate):** 20k–50k stratified tokens, tuned `lambda`, strict word-boundary exact-match, random-bridge control on `100` fresh facts; **or**
   - **`MF-MC1` (`G8` two-Qwen shared-Fabric collaboration):** `A/B/C/D` controlled benchmark on `ASIMF002` with `200+` facts, contradictions & multi-hop; **or**
   - **`G2` Fabric-native codebook design note + ablation:** compare compact VQ/PQ/symbolic codes vs `q4_0` on `100`-fact blind accuracy and total bytes/slot.
