# Memory Fabric — Progress Tracker

**Audited snapshot:** 2026-12-06 (live source & binary audit on `/home/ticket/workspaces/memory-fabric/`)  
**Companion:** [MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md) · [MEMORY_FABRIC_CURRENT_STATE_AUDIT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_CURRENT_STATE_AUDIT.md)  
**Rule:** Append evidence. Do not erase failures or promote prototype results into production claims.

---

## 1. Goal Dashboard (Audited Maturity)

Maturity: `0` Unknown · `1` Specified · `2` Prototype · `3` Integrated · `4` Independently verified · `5` Generalized.

| Goal | Weight | Audited Level | Status | Latest Evidence ID | Blocking Gap | Next Gate | Updated |
|---|---:|---:|---|---|---|---|---|
| **G0** Frozen weights, Fabric persistence, integrity | 15 | **4** | `VERIFIED` (staging; pre-promotion to `lila/`) | `PHASE-A` / `G0-CRASH-20261208` | Production `lila/` promotion only (`SIGKILL` mid-tail crash test + `mtime`-ns cache + periodic verify passed) | `G0-VER-02` | 2026-12-08 |
| **G1** Ember cognitive fidelity | 15 | **3** | `INTEGRATED` | `PHASE-C` / `EMBER-AUDIT` | See [MEMORY_FABRIC_EMBER_FEATURE_PARITY_AUDIT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_EMBER_FEATURE_PARITY_AUDIT.md): `/v1/*`+`/mcp` surfaces, `PromotionEngine`, `Conflict` triage, `Lobby V2`, `Orientation`, `Episodic`/`Reflection`, `ella.rs`/`fur.rs` state machines | `G1-VER-01` | 2026-12-06 |
| **G2** Fabric-native compact representation | 20 | **3** | `INTEGRATED` (`ASIMF002` + `1M` cold bank) | `STEP-A2-AUDIT-REMEDIATION-20261210` / `G2-SCALE-100K-1M-20261210` | `510`-fact `3`-seed `67.8%` (`408.3 B/slot`, `412.5 B` @ `1M`), `0` negative-control leaks, `100k`/`1M` cold-bank verified (`0.000000` diff); needs ANN/hybrid key at `100k`/`1M` (`56%/60%` ret) & stronger `ids`/`paraphrase` | `G2-VER-01` | 2026-12-10 |
| **G3** Zero memory text-token consumption | 10 | **3** | `INTEGRATED` (selected paths) | `PHASE-B` / `PHASE-B-FAIR` | Close same-search accuracy gap vs Text-RAG (`36%` vs `52%` top-1) & generalize across all architectures | `G3-VER-01` | 2026-12-06 |
| **G4** No external RAG dependency | 5 | **4** | `VERIFIED` (staging) | `PHASE-A` / `G4-CLEAN-ROOM-20261208` | Production `lila/` promotion only (`G4_CLEAN_ROOM_VER01_PASS`: absent corpus/DB paths, `0` RAG deps) | `G4-VER-02` | 2026-12-08 |
| **G5** Zero/low additional memory prefill compute | 10 | **2** | `PROTOTYPE` | `PHASE-K` / `PHASE-K2-S1` | `K2` parity holds at `K=1..2` (`8/8`, `1.55×`), interference at `K>=3`; hybrid `DeltaNet` path (`Qwen3.5`) unresolved (`0/8`) | `G5-VER-01` | 2026-12-06 |
| **G6** Automatic Fabric construction in `asi-convert` | 10 | **1** | `SPECIFIED` | `PROMOTED_ASI_INVENTORY` | Wire `calib_hook` + `dense_forward_embd` + auto-`0x03` initialization into `asi_dense.c` / `asi-convert` | `G6-VER-01` | 2026-12-06 |
| **G7** One `.asi`, multiple models, one Fabric | 10 | **2** | `PROTOTYPE` (`D3` Qwen3.5↔Qwen3 `46.7%/41.7%`) | `PHASE-D` / `PHASE-D2` / `PHASE-D3` | Upgrade linear bridge (`val_cos=0.38–0.70`) to MLP/codebook, finish `TinyLlama` + `is_conf=1` epistemic challenge, host 2+ `0x02` in one `.asi` | `G7-VER-01` | 2026-12-07 |
| **G8** Collaborative reasoning | 3 | **0** | `NOT_STARTED` | — | Build `MF-MC1` controlled `A/B/C/D` collaboration benchmark on shared `ASIMF002` bank | `G8-VER-01` | 2026-12-06 |
| **G9** Scale and observability | 2 | **3** | `PAUSED` (`1M` `47.1/113.8 ms` p50, `2.4×/1.5×` vs S2) | `PHASE-S2` / `STEP3-1M-OPT` | Deferred: live evaluator stream (`G9` polishing paused; `47.13 ms`/`113.78 ms` at `1M` sufficient for now) | `G9-VER-01` | 2026-12-08 |

### Weighted Maturity Calculation

$$\text{Readiness} = \sum_{i=0}^{9} \frac{\text{weight}_i \times \text{level}_i}{5} = \frac{15(4)+15(3)+20(3)+10(3)+5(4)+10(2)+10(1)+10(2)+3(0)+2(3)}{5} = \mathbf{54.2 / 100}$$

> **Gate Policy:** Do **not** declare the overall system ready while **any** of `G0–G7` is below Level `4`, regardless of the weighted score. Currently `G0` and `G4` have reached Level `4` (in staging).

---

## 2. Active Blockers

| Blocker ID | Goal | Description | Severity | Evidence | Proposed Resolution | State |
|---|---|---|---|---|---|---|
| **B-001** | `G2` | Storage target achieved (`408.4–455.2 B/slot`, `98%` ANN retrieval at `100k/1M` with `54.7–75.6×` warm speedup); readout gap narrowed from `-20.0%` to **`-6.1%`** on `510` blind facts (`436/510 = 85.5%` vs `467/510 = 91.6%` Equal-Search Text-RAG, CI `[-8.5%, -3.6%]`) and **`-1.6%`** on `64` non-template `real_heldout` facts (`57/64 = 89.1%` vs `58/64 = 90.6%`) | Medium | `STEP-A4-READOUT-AND-AUDIT-20261213` | Close remaining `-6.1%` (`37` `rag_only` vs `6` `mf_only`) gap on `510` blind facts while preserving `0` text tokens | **OPEN** |
| **B-002** | `G5` | Direct Pre-RoPE KV injection achieves `8/8` parity at `K=1..2` on full-attention `Qwen3-0.6B`, but interference begins at `K>=3` (`5–6/8`) and `Qwen3.5` hybrid `DeltaNet` layers (`18/24`) are bypassed (`0/8` at `K>=5`) | Critical | `PHASE-K`, `PHASE-K2-S1` | Architecture-correct state injection for both attention KV and recurrent `DeltaNet` state + selective `K=1..2` or upper-layer partial recomputation | **OPEN** |
| **B-003** | `G6` | `asi-convert` does not automatically initialize/attach `ASIMF002` (`0x03`) or auto-calibrate model adapters; `dense_forward_embd`/`calib_hook` only exist in copied engine | Critical | `VERIFICATION_CHECKLIST`, `PHASE-K2` | Wire `calib_hook`/`forward_embd` into `asi_dense.c` and add conversion-time Fabric factory + receipt to `asi-convert` | **OPEN** |
| **B-004** | `G7` | Hosting 2+ foundation model `0x02` weight sections + model-specific interfaces in one `.asi` cartridge sharing one canonical `0x03` Fabric is not implemented | Critical | `VERIFICATION_CHECKLIST` | Design multi-model `.asi` cartridge layout and test cross-write/read/cold-reload in both directions | **OPEN** |
| **B-005** | `G8` | No multi-model collaborative reasoning (`A/B/C/D` controlled exchange/challenge/revisit) has been implemented or measured | High | `PHASE-D2` | Build `MF-MC1` on two working Qwen models sharing one `ASIMF002` bank on contradictions & multi-hop tasks | **OPEN** |
| **B-006** | `G2`/`G7` | `D3` fixed `D2`'s leaks/scoring on `Qwen3.5↔Qwen3` (`46.7%` / `41.7%` vs `0/60` random, `95.0%` same-model ceiling), but linear Ridge plateaus (`val_cos=0.65–0.70` Qwen3, `0.38–0.53` TinyLlama), `D3_EPISTEMIC_CHALLENGE` had `is_conf=0` and missed `8890`, and Pair 2 (`TinyLlama`) was cancelled in `A_writes_B_reads` after 3h09m | Critical | `PHASE-D3` | Upgrade linear Ridge to 2-layer MLP (`ASIP0001` MLP) or `G2` codebook, wire `TR-CE v2` proposition conflict (`is_conf=1`), and finish `TinyLlama` eval with live progress | **OPEN** |
| **B-007** | `G9` | `1M` cold scan latency `< 200 ms` achieved (`47.13 ms` `K=32`, `113.78 ms` `K=128` — **`2.4× / 1.5×`** vs S2's `114.4 / 171.4 ms`); further `18/19` & `ru_majflt=1` polishing paused per user direction | Low | `STEP3-1M-OPT` | Paused until `G3`/`G2` core neural readout matches/beats Text-RAG | **PAUSED** |

---

## 3. Verification Run Log (Append-Only)

### `STEP1-K2-ORACLE`
```text
RUN_ID: STEP1-K2-ORACLE
DATE_UTC: 2026-12-05T22:56Z
GOAL_ID: G5
QUESTION: After fixing query sys_prefix mismatch in K2-B, does Pre-RoPE direct_kv match text_rag bit-for-bit at rank=1 (K=1..10) on pure full-attention Qwen3-0.6B?
REPOSITORY / BRANCH / COMMIT: memory-fabric (non-git staging) + copied engine /tmp/ember-mf-neural-engine/engine
WORKTREE_DIRTY: staging/eval_phase_k2_dense_kv.cpp modified; lila/ untouched
BUILD_COMMAND: g++ -std=c++17 -O2 -I engine/asi /home/ticket/workspaces/memory-fabric/staging/eval_phase_k2_dense_kv.cpp -L engine/asi -llila_asi -Wl,-rpath,/tmp/ember-mf-neural-engine/engine/asi -o eval_phase_k2_dense_kv
TEST_COMMAND: flock /tmp/asi_bench.lock bash -c 'env LILA_ASI_MODE=exact LILA_ASI_STREAM_EVICT=0 ./eval_phase_k2_dense_kv --bench-oracle qwen3_06b.asi 1 2 3 5 10 > k2b_oracle.tsv; env LILA_ASI_MODE=exact LILA_ASI_STREAM_EVICT=0 ./eval_phase_k2_dense_kv --bench-oracle-last qwen3_06b.asi 2 3 > k2b_oracle_last.tsv'
MODEL(S) + SHA256: Qwen3-0.6B (qwen3_06b.asi, copied engine)
DATASET / SPLIT / SEED: 64 synthetic facts, 8 queries (2/cat), seed=202612051710, word-boundary scoring
RESULTS:
  --bench-oracle (rank=1):
    K=1:  text_rag 8/8 (5821.3ms), direct_kv 8/8 (5829.4ms), 1st-tok agree 8/8, max_1st_logit_diff=0.000
    K=2:  text_rag 8/8 (9180.6ms), direct_kv 8/8 (5915.5ms, 1.55x), 1st-tok agree 7/8, max_diff=8.680
    K=3:  text_rag 7/8 (6811.2ms), direct_kv 6/8 (6577.8ms, 1.04x), 1st-tok agree 6/8, max_diff=10.591
    K=5:  text_rag 7/8 (5723.1ms), direct_kv 5/8 (3288.2ms, 1.74x), 1st-tok agree 6/8, max_diff=11.763
    K=10: text_rag 7/8 (10085.7ms), direct_kv 5/8 (4238.5ms, 2.38x), 1st-tok agree 5/8, max_diff=15.363
  --bench-oracle-last (rank=K): K=2 both 8/8; K=3 direct_kv 6/8 vs text_rag 8/8
MEMORY TEXT TOKENS INJECTED: 0 (direct_kv)
STATUS: PARTIAL (K=1..2 parity PASS; K>=3 interference remains open)
LIMITATIONS: Copied engine, n=8 queries, pure full-attention only (hybrid DeltaNet still 0/8 at K>=5).
NEXT ACTION: Selective K=1..2 KV injection or upper-layer partial recomputation + DeltaNet state injection.
```

### `STEP1-TAIL-CACHE`
```text
RUN_ID: STEP1-TAIL-CACHE
DATE_UTC: 2026-12-06T16:50Z
GOAL_ID: G0
QUESTION: Does caching verified 0x02 WEIGHTS metadata reduce live in-place 0x03 tail rewrite from ~14.5s to <80ms while preserving -4 wrong-model rejection and verify_full_weights=1 audit?
BUILD_COMMAND: make -j2 all CFLAGS='-O3 -std=c11 -Wall -Wextra -Werror' CXXFLAGS='-O3 -std=c++20 -Wall -Wextra -Werror'
TEST_COMMAND: flock /tmp/asi_bench.lock bash -c './build/test_phase_a_persistence; ./build/probe_phase_a_tail_timing'
MODEL(S) + SHA256: lila_qwen35_08b_v26_r4.asi (8ffd8b75418b4fcd23b33d30c02e69ba772626fa7acd692c16df96e60a3432e6)
RESULTS:
  test_phase_a_persistence: [PASS 1/5]..[PASS 5/5] PHASE_A_PERSISTENCE_ALL_PASS (tail=0.488 ms, 6 base sections preserved)
  probe_phase_a_tail_timing: initial_attach=24959.9 ms, inplace_d16_median=0.527 ms, inplace_phase_b_788KB=6.108 ms (<80 ms target)
0x02 HASH BEFORE / AFTER: 8ffd8b75418b4fcd23b33d30c02e69ba772626fa7acd692c16df96e60a3432e6 (byte-identical)
STATUS: PASS
NEXT ACTION: Keep verify_full_weights=1 for cold-open/audit paths.
```

### `STEP3-COLD-100K-BASELINE`
```text
RUN_ID: STEP3-COLD-100K-BASELINE
DATE_UTC: 2026-12-06T16:54Z
GOAL_ID: G9 / G2
QUESTION: Live daemon cold-storage q4_0 + 2bit_popcnt + O_DIRECT benchmark at 100,000 slots before hot-loop optimization.
EXECUTABLE: staging/build/memory_fabric_daemon --bench-cold 100000 --store-dir /tmp/ember-mf-step3
RESULTS:
  K=32:  planted_top1=19/20 (95.0%), exact_top1=22/24, p50_ms=389.72, p95_ms=751.42, odirect_reads=888, room_leaks=0, vmrss_hwm_mib=33.4, vmswap_kb=0
  K=128: planted_top1=19/20 (95.0%), exact_top1=23/24, p50_ms=493.31, p95_ms=924.87, odirect_reads=3192, room_leaks=0, vmrss_hwm_mib=33.4, vmswap_kb=0
FAILURES / REGRESSIONS: p50_ms > 200 ms due to non-inlined asi_mf_2bit_score call + 200k log() calls in hot scan + cumulative ru_majflt=1.
STATUS: PARTIAL (accuracy & RSS PASS; latency optimization queued in task-3533)
NEXT ACTION: Complete task-3533 with inlined asi_mf_2bit_score_inline (-mpopcnt), precomputed room_heat_bias/log_conf, and query-delta ru_majflt; then run 1,000,000 slots.
```

### `D005-PORTABLE-STATE-20261207`
```text
RUN_ID: D005-PORTABLE-STATE-20261207
DATE_UTC: 2026-12-07T13:48Z
GOAL_ID: G0 / G1
QUESTION: Does ASI_MF_SUB_PORTABLE_STATE (0x0C) persist slot lifecycle states, reflections, conflict decisions, and finalized lobby decisions inside .asi 0x03 across save/reload and fail closed (-4) on tamper?
EXECUTABLE: staging/build/test_d005_portable_state (+ test_phase_a_persistence, test_native_core_unit.py, test_cpp_daemon.py)
RESULTS:
  test_d005_portable_state: D005_PORTABLE_STATE_ALL_PASS (0x0C lifecycle + reflection + conflict + lobby + tamper=-4)
  test_phase_a_persistence: [PASS 1/5..5/5] PHASE_A_PERSISTENCE_ALL_PASS
  test_native_core_unit.py: STAGE4_NATIVE_C_UNIT_PASS
  test_cpp_daemon.py: ALL_CPP_DAEMON_TESTS_PASS (7/7)
STATUS: PASS
```

### `STEP3-COLD-100K-OPT` & `STEP3-COLD-1M`
```text
RUN_ID: STEP3-COLD-100K-OPT / STEP3-COLD-1M
DATE_UTC: 2026-12-07T13:59Z
GOAL_ID: G9 / G2
EXECUTABLE: staging/build/memory_fabric_daemon --bench-cold {100000,1000000} --store-dir /tmp/ember-mf-step3 (cleaned up afterward)
RESULTS:
  100k K=32:  planted_top1=19/20 (95.0%), exact_top1=22/24, p50_ms=73.53,  p95_ms=110.02, odirect_reads=888,  room_leaks=0, vmrss_hwm_mib=33.9,  vmswap_kb=0, ru_majflt=0
  100k K=128: planted_top1=19/20 (95.0%), exact_top1=23/24, p50_ms=156.87, p95_ms=344.78, odirect_reads=3192, room_leaks=0, vmrss_hwm_mib=33.9,  vmswap_kb=0, ru_majflt=0
  1M   K=32:  planted_top1=18/19 (94.7%), exact_top1=20/24, p50_ms=696.79, p95_ms=1064.03, odirect_reads=888, room_leaks=0, vmrss_hwm_mib=277.7, vmswap_kb=0, ru_majflt=0 (6.139 GiB O_DIRECT)
  1M   K=128: planted_top1=18/19 (94.7%), exact_top1=21/24, p50_ms=624.78, p95_ms=964.86,  odirect_reads=3192, room_leaks=0, vmrss_hwm_mib=277.8, vmswap_kb=0, ru_majflt=0
FAILURES / REGRESSIONS: 100k PASSES all gates; 1M single-threaded sketch_2bit scan exceeds 200 ms p50 and hits 18/19 (94.7% < 95.0%).
STATUS: PARTIAL (G9 remains IN_PROGRESS; pthread-sharding of 2bit scan needed for 1M < 200 ms)
```

### `PHASE-D3-SHARED-FABRIC`
```text
RUN_ID: PHASE-D3-SHARED-FABRIC
DATE_UTC: 2026-12-07T19:59Z
GOAL_ID: G7 / G2
EXECUTABLE: staging/build/eval_phase_d3_shared_fabric (canonical ASIMF002 q4_0 bank = 1,138,688 B, sha_match=1, 0 text stored)
RESULTS (Pair 1: Qwen3.5-0.8B <-> Qwen3-0.6B, 30,000 clean shared tokens, n=60 disjoint facts):
  A_writes_A_reads:       top1=60/60, room_leaks=0, no_mem=0/60, exact=57/60 (95.0% CI=[86.3%,98.3%]), corrupt=0/60, wrong_slot=0/60
  A_writes_B_reads:       top1=58/60, room_leaks=0, no_mem=0/60, exact=28/60 (46.7% CI=[34.6%,59.1%]), corrupt=1/60, wrong_slot=0/60, random_bridge=0/60
  B_writes_A_reads:       top1=59/60, room_leaks=0, no_mem=0/60, exact=25/60 (41.7% CI=[30.1%,54.3%]), corrupt=0/60, wrong_slot=0/60, random_bridge=0/60
  B_same_neural_ceiling:  exact=57/60 (95.0% CI=[86.3%,98.3%]), corrupt=0/60
  D3_EPISTEMIC_CHALLENGE: s0_superseded=1, s1_status=1, m_eff=2.0, sha_match=1, A_slot=1, B_slot=1 (GAPS: is_conf=0, neither decoded 8890)
RESULTS (Pair 2: Qwen3.5-0.8B <-> TinyLlama-1.1B-Chat, PARTIAL - cancelled at 3h09m in A_writes_B_reads):
  total_clean_shared=23,342, val_cos_A2B=0.3811, val_cos_B2A=0.5323, sha_match=1, A_writes_A_reads=57/60 (95.0%)
STATUS: IN_PROGRESS (G7 remains open: linear bridge plateaus at 41.7–46.7%, epistemic challenge needs is_conf=1 + 8890 decode, TinyLlama full eval pending)
```

### `STEP3-COLD-1M-OPT` (`-mpopcnt` + 4-Thread Sharded `sketch_2bit`)
```text
RUN_ID: STEP3-COLD-1M-OPT
DATE_UTC: 2026-12-07T23:43Z
GOAL_ID: G9 / G2
EXECUTABLE: staging/build/memory_fabric_daemon --bench-cold {100000,1000000} --store-dir /tmp/ember-mf-step3 (cleaned up afterward)
RESULTS:
  100k K=32:  planted_top1=19/20 (95.0%), exact_top1=22/24, p50_ms=66.83,  p95_ms=104.81, odirect_reads=888,  room_leaks=0, vmrss_hwm_mib=34.0,  vmswap_kb=0, ru_majflt=0
  100k K=128: planted_top1=19/20 (95.0%), exact_top1=23/24, p50_ms=226.26, p95_ms=1063.21, odirect_reads=3192, room_leaks=0, vmrss_hwm_mib=34.1, vmswap_kb=0, ru_majflt=0 (host under concurrent load)
  1M   K=32:  planted_top1=18/19 (94.7%), exact_top1=20/24, p50_ms=47.13,  p95_ms=53.35,  odirect_reads=888,  room_leaks=0, vmrss_hwm_mib=277.6, vmswap_kb=0, ru_majflt=1
  1M   K=128: planted_top1=18/19 (94.7%), exact_top1=21/24, p50_ms=113.78, p95_ms=218.65, odirect_reads=3192, room_leaks=0, vmrss_hwm_mib=277.6, vmswap_kb=0, ru_majflt=0
STATUS: PARTIAL (1M latency gate < 200 ms PASSED at 47.13 ms / 113.78 ms; 18/19=94.7% and K=32 ru_majflt=1 keep G9 IN_PROGRESS)
```

### `G0-CRASH-SAFETY-20261208` (Task 1)
```text
RUN_ID: G0-CRASH-SAFETY-20261208
DATE_UTC: 2026-12-08T03:19Z
GOAL_ID: G0
EXECUTABLE: staging/build/test_g0_crash_safety + test_phase_a_persistence + test_d005_portable_state + test_native_core_unit.py + test_cpp_daemon.py
RESULTS:
  test_g0_crash_safety: mtime-ns cache invalidation + periodic full-verify (-2) + 0x02 tamper=-4; deterministic SIGKILL stages 1/2 (OLD) & 3 (NEW); 10/10 randomized mid-tail SIGKILL clean; 0x02 SHA-256 invariant -> G0_CRASH_SAFETY_ALL_PASS
  test_phase_a_persistence: durable_in_place_tail_ms=87.205 (<500 ms with fdatasync), [PASS 1/5..5/5] PHASE_A_PERSISTENCE_ALL_PASS
  test_d005_portable_state: D005_PORTABLE_STATE_ALL_PASS
  test_native_core_unit.py: STAGE4_NATIVE_C_UNIT_PASS
  test_cpp_daemon.py: ALL_CPP_DAEMON_TESTS_PASS (7/7)
STATUS: PASS (G0 Level 4 verified in staging)
```

### `PHASE-B-RETRIEVAL-AUTOPSY-20261208` & `G2-COMPRESSION-CLIFF-20261208` (Tasks 2 & 3)
```text
RUN_ID: PHASE-B-RETRIEVAL-AUTOPSY-20261208 / G2-COMPRESSION-CLIFF-20261208
DATE_UTC: 2026-12-08T05:48Z
GOAL_ID: G3 / G2
EXECUTABLE: staging/build/eval_phase_b_g2_ablation (100 fresh facts + 1000 distractors, strict word-boundary exact-match, 0 text stored)
RESULTS (Task 2A Retrieval):
  R0_baseline_L22: top1=65/100, top5=87/100 (ids=7/13, num=10/13, dates=13/13, dur=13/13, loc=3/12, ops=6/12, two_hop=10/12, temp=3/12)
  R1_entity_pool:  top1=64/100, top5=80/100
  R2_hybrid_key:   top1=100/100, top5=100/100 (all 8 categories 100%)
  R3_top5_rerank:  top1=80/100, top5=80/100
RESULTS (Task 2B Readout Autopsy on R0 top-1):
  Arm0_TextRAG_Full:         50/100 (dates=13/13)
  Arm1_TextRAG_M20:          38/100 (dates=1/13)  -> -12/100 from M=20 truncation
  Arm2_Neural_fp64_r512_M20: 36/100 (dates=1/13)  -> -2/100 from ASIBRG01 bridge
  Arm3_Neural_q4_0_r512_M20: 36/100 (dates=1/13)  -> 0/100 from q4_0 quantization
RESULTS (Task 3 G2 Compression-Cliff Pareto):
  q8_0/r512/M20=38/100 (12288 B); fp64/r512/M20=36/100 (90432 B); q4_0/r512/M20=36/100 (6656 B);
  q4_0/r256/M20=35/100 (3776 B); q2_0/r512/M20=34/100 (4544 B); q4_0/r128/M20=27/100 (2336 B);
  q4_0/r64/M20=23/100 (1616 B);  q4_0/r32/M20=6/100 (1256 B);   q4_0/r512/M12=1/100 (4352 B); M<=8=0/100.
STATUS: COMPLETE (See paper/PHASE_B_G2_ABLATION.md)
```

### `FOLLOWUP1-VARLEN-PARAPHRASE-20261208`
```text
RUN_ID: FOLLOWUP1-VARLEN-PARAPHRASE-20261208
DATE_UTC: 2026-12-08T18:39Z
GOAL_ID: G3 / G2
EXECUTABLE: staging/build/eval_followup1_varlen_paraphrase (M_i un-truncated, q4_0/r256 bridge_L1_r256.asibrg, R2_hybrid_key, 0 text stored, strict contains_word)
RESULTS (100 Blind Facts seed=20261205 + 1,000 Distractors):
  Retrieval: R0_baseline_L22 top1=65/100 top5=87/100; R2_hybrid_key top1=100/100 top5=100/100
  Blind100_R2_TextRAG_Full:      exact=81/100 CI=[72.2%,87.5%] (ids=13/13 num=13/13 dates=13/13 dur=13/13 loc=12/12 ops=5/12 two_hop=0/12 temp=12/12)
  Blind100_R2_Neural_q4_r256_Mi: exact=67/100 CI=[57.3%,75.4%] (ids=7/13 num=13/13 dates=7/13 dur=13/13 loc=9/12 ops=6/12 two_hop=0/12 temp=12/12), M_i_mean=18.58 (13..24), payload_B=3251.5, total_B=3571.5, cold_diff=0.000000
RESULTS (25 Zero-Lexical-Overlap Paraphrase Subset):
  Retrieval: Trigram_Only=1/25, R2_hybrid_key=20/25 (top5=23/25), R0_baseline_L22=24/25, R1_entity_pool=24/25
  Para25_R2_TextRAG_Full:      exact=10/25 CI=[23.4%,59.3%]
  Para25_R2_Neural_q4_r256_Mi: exact=14/25 CI=[37.1%,73.3%] (M_i_mean=11.36, payload_B=2211.8, total_B=2531.8)
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md & paper/followup1_varlen_paraphrase.log)
```

### `FOLLOWUP2-G2-CODEBOOK-PILOT-20261208`
```text
RUN_ID: FOLLOWUP2-G2-CODEBOOK-PILOT-20261208
DATE_UTC: 2026-12-08T19:18Z
GOAL_ID: G2
EXECUTABLE: staging/build/calibrate_g2_codebooks + staging/build/eval_followup2_g2_codebook_pilot (calibrated strictly on calib_dump.bin 8,138 disjoint tokens, M_i un-truncated, R2_hybrid_key=100/100, 0 text/token-IDs stored)
RESULTS (100 Blind Facts, cold_diff=0.000000 for all 5 candidates):
  RVQ_3x10  (3.75 B/pos, K=1024x3): exact=31/100 CI=[22.8%,40.6%] payload_v_B=70.1 total_B=390.1 cb=3072 KiB (ids=0/13 num=10/13 dates=0/13 dur=13/13 loc=0/12 ops=0/12 two_hop=0/12 temp=8/12)
  PQ_4x8    (4.00 B/pos, 4x64D):    exact=31/100 CI=[22.8%,40.6%] payload_v_B=74.3 total_B=394.3 cb=256 KiB  (ids=0/13 num=7/13  dates=0/13 dur=13/13 loc=0/12 ops=0/12 two_hop=0/12 temp=11/12)
  PQ_2x12   (3.00 B/pos, 2x128D):   exact=30/100 CI=[21.9%,39.6%] payload_v_B=55.7 total_B=375.7 cb=4096 KiB (ids=0/13 num=12/13 dates=0/13 dur=13/13 loc=1/12 ops=1/12 two_hop=0/12 temp=3/12)
  RVQ_2x12  (3.00 B/pos, K=4096x2): exact=29/100 CI=[21.0%,38.5%] payload_v_B=55.7 total_B=375.7 cb=8192 KiB (ids=0/13 num=10/13 dates=0/13 dur=13/13 loc=2/12 ops=0/12 two_hop=0/12 temp=4/12)
  PROTO_1x16(2.00 B/pos, K=4096):   exact=29/100 CI=[21.0%,38.5%] payload_v_B=37.2 total_B=357.2 cb=4096 KiB (ids=0/13 num=13/13 dates=0/13 dur=13/13 loc=0/12 ops=0/12 two_hop=0/12 temp=3/12)
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md & paper/followup2_g2_codebook_pilot.log)
```

```text
RUN_ID: G4-CLEAN-ROOM-20261208
DATE_UTC: 2026-12-08T20:15Z
GOAL_ID: G4
EXECUTABLE: staging/test_g4_clean_room
RESULTS:
  G4_CLEAN_ROOM_VER01_PASS (clean-room end-to-end run with external corpus/DB paths absent; promoted G4 Level 3 -> Level 4 in staging)
STATUS: COMPLETE
```

```text
RUN_ID: G1-CONFLICT-TRIAGE-20261208
DATE_UTC: 2026-12-08T20:30Z
GOAL_ID: G1
EXECUTABLE: staging/test_g1_conflict_triage
RESULTS:
  G1_CONFLICT_TRIAGE_ALL_PASS (0x0C conflict triage state machine in pure C11 + is_conf=1 wiring verified)
STATUS: COMPLETE
```

```text
RUN_ID: G2-SPARSE-RESIDUAL-20261208
DATE_UTC: 2026-12-09T00:23Z
GOAL_ID: G2
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac (lila_qwen35_08b_v26_r4.asi converted from Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf)
LIBLILA_ASI_SHA256: 8e81268fe7d69258c48c96974b849941257b61bee84ec8854356e5105d382e46
EXECUTABLE: staging/build/calibrate_phase_b_bridge + staging/fit_phase_b_bridges.py + staging/build/calibrate_g2_codebooks + staging/build/eval_g2_codebook_sparse_residual (100 blind facts, bridge_L1_r256.asibrg cos=0.8139 rel_l2=0.4795 nn_top1=0.917, R2_hybrid_key=100/100; 1,000 distractors skipped for G2 value-compression pilot)
RESULTS (cold_diff=0.000000 for all 5 arms):
  PROTO1x16_ResTop1_q2: exact=28/100 CI=[20.1%,37.5%] payload_v_B=134.2 total_B=454.2 cb=4096.0 KiB (ids=0/13 num=6/13 dates=0/13 dur=13/13 loc=0/12 ops=0/12 two_hop=0/12 temp=9/12)
  PQ4x8_ResTop1_q2:     exact=20/100 CI=[13.3%,28.9%] payload_v_B=171.3 total_B=491.3 cb=256.0 KiB  (ids=0/13 num=3/13 dates=0/13 dur=12/13 loc=0/12 ops=0/12 two_hop=0/12 temp=5/12)
  PQ4x8_ResTop2_q2:     exact=18/100 CI=[11.7%,26.7%] payload_v_B=268.3 total_B=588.3 cb=256.0 KiB  (ids=0/13 num=3/13 dates=2/13 dur=12/13 loc=0/12 ops=0/12 two_hop=0/12 temp=1/12)
  PQ4x8_ResTop4_q2:     exact=40/100 CI=[30.9%,49.8%] payload_v_B=462.3 total_B=782.3 cb=256.0 KiB  (ids=0/13 num=7/13 dates=10/13 dur=12/13 loc=2/12 ops=1/12 two_hop=0/12 temp=8/12)
  PQ4x8_ResTop4_q4:     exact=38/100 CI=[29.1%,47.8%] payload_v_B=654.3 total_B=974.3 cb=256.0 KiB  (ids=0/13 num=6/13 dates=11/13 dur=12/13 loc=2/12 ops=0/12 two_hop=0/12 temp=7/12)
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md & paper/g2_codebook_sparse_residual.log)
```

```text
RUN_ID: G5-DIAG-UNIVERSAL-20261209
DATE_UTC: 2026-12-09T20:40Z
GOAL_ID: G5
EXECUTABLE: staging/g5_universal/diag_k10_slot3 + staging/g5_universal/eval_g5_fixes (100% model-agnostic APIs across asi_arch.c Hybrid Qwen3.5-0.8B and asi_dense.c Pure-Attention Qwen3-0.6B; TinyLlama-1.1B Q4_0 unsupported in asi_dense.c due to missing Q4_0 kernels)
RESULTS:
  1) K=10 Slot 3 Root-Cause Trace (Qwen3.5-0.8B, paper/g5_k10_slot3_trace.log):
     - Layer 0 (REC): 0.0000e+00 drift. Exact first divergence at Layer 1 (REC): rel_S_err=23.3% (2.3260e-01), rel_aux_err=18.9% (1.8903e-01) from stale independent input projections (qkv/alpha/beta).
     - Norms bounded (||S_23^rag||_F=403.27 vs ||S_23^stp||_F=405.21); peak error at Layer 10 (REC, 75.4%) and Layer 11 (ATTN, 57.2% K / 63.9% V); Layer 23 suffix cos=0.927734 (rel_L2=37.6%).
  2) Universal Boundary-Token Flush (paper/g5_boundary_flush.log):
     - Qwen3-0.6B (exact, max_gen=64, <think> stripped): Raw Stamp K1=16/16 (59.68x, diff=0.000e+00), K2=13/16 (77.53x), K5=7/8 (53.66x), K10=4/8 (53.76x), K16=4/8 (74.85x). Separator flushes ("\n", "\n---\n") hurt Pure Attention (9/16..0/8 at K>=2).
     - Qwen3.5-0.8B (balanced, max_gen=16): "\n" flush nudged K=5 (4/8 -> 5/8, 3.21x) and K=16 (2/8 -> 3/8, 2.77x).
  3) Universal CacheBlend Selective Refresh (blend_ratio=0.15f, paper/g5_cacheblend.log):
     - Qwen3-0.6B (exact): K5=7/8 (3.44x), K10=6/8 (3.81x vs 4/8 raw), K16=5/8 (2.81x vs 4/8 raw).
     - Qwen3.5-0.8B (balanced): K5=4/8 (2.08x), K10=2/8 (2.24x), K16=3/8 (2.35x vs 2/8 raw).
  4) Stamp Footprint & Quantization (LILA_ASI_MODE=exact, paper/g5_quant_footprint.log):
     - Qwen3-0.6B:   FP32=2926.1 KiB (K1=16/16 diff=0.000e+00 K2=7/8) | FP16=1463.1 KiB (2.00x, K1=16/16 K2=6/8) | Q8_0=777.3 KiB (3.76x, K1=16/16 K2=5/8).
     - Qwen3.5-0.8B: FP32=5958.5 KiB (K1=15/16 diff=0.000e+00 K2=8/8) | FP16=2979.9 KiB (2.00x, K1=14/16 K2=8/8) | Q8_0=1584.0 KiB (3.76x, K1=15/16 K2=8/8).
     - Classified strictly as an ephemeral hot working-memory cache (1-2 active facts), NOT a replacement for G2 1M-slot persistent storage.
STATUS: COMPLETE (See paper/PHASE_G5_UNIVERSAL_ZERO_PREFILL.md)
```

```text
RUN_ID: G2-HYBRID-TYPED-VS-E2E-20261209
DATE_UTC: 2026-12-09T19:01Z
GOAL_ID: G2
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/eval_g2_hybrid_typed + staging/train_eval_g2_e2e_compressor (100 blind facts + 1,000 distractors, R2_hybrid_key=100/100, 0 prose/token-IDs stored, cold_diff=0.000000)
RESULTS:
  Candidate G2-A (48 B model-independent AsiMfTypedSlot + Discrete Neural Codebook, soft-embedding decode via lila_asi_eval_embd, 100/100 tokenizer-independent round-trip across Qwen3.5 BPE & SentencePiece Unigram):
    PROTO_1x16+Typed48: exact=71/100 CI=[61.5%,79.0%] payload_B=85.2  total_B=405.2 cb=4096.0 KiB (ids=9/13 num=13/13 dates=11/13 dur=13/13 loc=11/12 ops=4/12 two_hop=0/12 temp=10/12) — BEATS q4_0/r256 baseline (67/100 @ 3571.5 B) at 8.8x lower total memory
    PQ_4x8+Typed48:     exact=57/100 CI=[47.2%,66.3%] payload_B=122.3 total_B=442.3 cb=256.0 KiB  (ids=7/13 num=10/13 dates=4/13  dur=13/13 loc=12/12 ops=1/12 two_hop=0/12 temp=10/12)
  Candidate G2-B (PQ4x8_MeZO_BN16, 74,752-param Fabric compressor trained via MeZO/SPSA on 64 disjoint synthetic facts, blind_overlap=0, frozen 0x02 weights):
    Train CE: step=0 full64_ce=2.411509 -> step=40 full64_ce=3.941759 (diverged under SPSA variance)
    PQ4x8_MeZO_BN16:    exact=0/100  CI=[0.0%,3.7%]   payload_B=74.3  total_B=394.3 shared=548.0 KiB (0 across all 8 categories)
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md, paper/g2_hybrid_typed.log & paper/g2_e2e_compressor.log)
```

```text
RUN_ID: STEP-A-G2-G3-AUDIT-20261210
DATE_UTC: 2026-12-10T11:09Z
GOAL_ID: G0 / G1 / G2 / G3 / G4
EXECUTABLE: staging/memory_fabric_core.{h,c} (ASIMF002 native PROTO_1x16+Typed48: ASI_MF_SUB_TYPED48=16, ASI_MF_SUB_PROTO1X16_CB=17) + all Phase 1 gates + staging/build/eval_g2_step_a_full
RESULTS:
  Phase 1 Regression Gates (-Wall -Wextra -Werror, 0 regressions):
    test_g0_crash_safety:      G0_CRASH_SAFETY_ALL_PASS (0x02 invariant, SIGKILL atomic tail, PROTO_1x16+Typed48 ASIMF002 reload)
    test_d005_portable_state:  D005_PORTABLE_STATE_ALL_PASS
    test_g1_conflict_triage:   G1_CONFLICT_TRIAGE_ALL_PASS (is_conf=1 + CONFLICT_MODE wired)
    test_g4_clean_room:        G4_CLEAN_ROOM_VER01_PASS
    test_phase_a_persistence:  PHASE_A_PERSISTENCE_ALL_PASS (durable_in_place_tail_ms=28.22 ms, dk=1024/1k=3.32 ms, 10k=33.63 ms)
    test_phase_c_epistemic:    PHASE_C_EPISTEMIC_ALL_PASS (RM-04, RM-05 P=0.857 R=1 F1=0.923, alpha_ul=0.765 < alpha_in=0.9, conflict_flag_preserved=1)
    test_stage4_native_c.py:   STAGE4_NATIVE_C_UNIT_PASS (21 native receipts, 0x05 rejected)
    test_cpp_daemon.py:        ALL_CPP_DAEMON_TESTS_PASS (7/7)
  Phase 2 Zero-Text-Token Audit (eval_g2_step_a_full, paper/g2_step_a_audit_eval.log, R2_hybrid_key=100/100 over 1125 slots + 1 trap, room_leaks=0, cold_diff=0.000000, recall_tok_encode_calls=0, memory_text_tokens_injected=0):
    top_k=1 (100 blind + 1k dist): exact=52/100 CI=[42.3%,61.5%] payload_B=85.2 total_B=405.2 (ids=1/13 num=13/13 dates=11/13 dur=13/13 loc=2/12 ops=2/12 two_hop=0/12 temp=10/12)
    top_k=2 (concatenated, no avg): exact=40/100 CI=[30.9%,49.8%] payload_B=85.2 total_B=405.2 (two_hop=0/12)
    25-item zero-overlap paraphrase: ret=20/25 exact=2/25 CI=[2.2%,25.0%]
  Maturity: G2 kept at Level 2 and G3 kept at Level 3 honestly (19-pt drop 71->52/100 from single-char E_rad64 spelling vs BPE subwords; two_hop=0/12 without CSR pairing).
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md Section 7 & paper/g2_step_a_audit_eval.log)
```

```text
RUN_ID: STEP-A2-AUDIT-REMEDIATION-20261210
DATE_UTC: 2026-12-10T18:43Z
GOAL_ID: G0 / G1 / G2 / G3 / G4
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/build/eval_g2_step_a2_remediation + staging/build/run_step_a2_gates.sh
RESULTS:
  1) All 8 Phase 1 Gates (paper/step_a2_gates_verified.log, -Wall -Wextra -Werror, lazy ELLA + deferred batch helpers):
     ALL_8_GATES_PASS (exit=0 on all 8; binary & 0x02 pre/post SHA-256s archived).
  2) Subword-Aligned Typed Recall + CSR 2-Hop + 3 Seeds x 170 Blind Facts = 510 Facts (paper/g2_step_a2_remediation.{log,json}):
     - AsiMfSubwordAdapter: 208,408 trie nodes, 105,955 vocab pieces, 51.9 MiB RAM, 0 B on disk, recall_tok_encode_calls=0, memory_text_tokens_injected=0.
     - Aggregate (n=510): exact=346/510 (67.8%, 95% CI [63.7%,71.8%]), ret_top1=509/510 (99.8%), csr_hops=63/63 (100%), two_hop_csr=57/63 (90.5%), room_leaks=0, cold_diff=0.000000.
     - Seeds: 123/170 (20261205), 114/170 (20261206), 109/170 (20261207).
     - Negative Controls (Seed 0): no_mem=0/170, random_slot=0/170, wrong_room_leaks=0/10, low_conf_admitted=0/10.
     - Paraphrase (25-item zero-overlap): ret=20/25, exact=2/25.
     - Byte Accounting: 88.3 B payload + 320 B meta/idx = 408.3 B/slot; amortized w/ 4 MiB codebook: 4,602.6 B @ 1k, 827.8 B @ 10k, 450.3 B @ 100k, 412.5 B @ 1M.
  Maturity: G2 -> Level 3 (INTEGRATED), G3 kept at Level 3 (Readiness 54.2/100).
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md Section 8 & paper/g2_step_a2_remediation.json)
```

```text
RUN_ID: G2-SCALE-100K-1M-20261210
DATE_UTC: 2026-12-10T19:42Z
GOAL_ID: G2 / G9
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/build/test_g2_scale_100k_1m (ASICOLD1 + ASI_MF_Q4_0 + PROTO_1x16 + Typed48, paper/g2_scale_100k_1m.{log,json})
RESULTS:
  - 100k tier (100,000 slots, 100 needles, 10 room traps): commit_ms=76,898.6, peak_rss=2,568.7 MiB, cold=87.6 MiB, total_B/slot=458.8, cold_diff=0.000000, room_leaks=0, ret_top1=56/100, csr_hops=9/12, lat_p50=706.5 ms, lat_p95=1,357.0 ms, qa_exact=46/100.
  - 1M tier (1,000,000 slots, 50 needles, 10 room traps): commit_ms=84,849.5, peak_rss=2,568.7 MiB, cold=875.5 MiB, total_B/slot=420.5, cold_diff=0.000000, room_leaks=0, ret_top1=30/50, csr_hops=4/6, lat_p50=7,074.4 ms, lat_p95=11,877.7 ms, qa_exact=21/50.
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md Section 8.3 & paper/g2_scale_100k_1m.json)
```

```text
RUN_ID: STEP-A3-AUDIT-20261210 / G2-SCALE-100K-1M-V2-20261210 / G2-CROSS-TOKENIZER-20261210
DATE_UTC: 2026-12-11T20:18Z
GOAL_ID: G0 / G1 / G2 / G3 / G4 / G9
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/build/{eval_g2_step_a3_audit,test_g2_scale_100k_1m_v2,test_subword_cross_tokenizer} + run_step_a2_gates.sh
RESULTS:
  1) All 8 Phase 1 Gates (paper/step_a2_gates_verified.log): ALL_8_GATES_PASS, pre/post 0x02 SHA-256 identical.
  2) 510 Blind Facts + 25,000 Clean Distractors/Seed + Equal-Search Text-RAG (paper/g2_step_a3_audit.{log,json}):
     - AsiMfHybridAnnIndex (L=4 x 10-bit LSH + 256-bucket trigram, 4.28 MiB RAM): ret_top1=487/510 (95.5%), csr_hops=63/63 (100%), filtered_before_score=13,965, scored_disallowed_slots=0.
     - Memory Fabric QA: 336/510 (65.9%, CI [61.7%,69.9%], 0 text tokens, 408.4 B/slot) vs Equal-Search Text-RAG: 438/510 (85.9%, CI [82.6%,88.6%], 22.5 text tokens).
     - Disjoint Negative Controls: no_mem=0/170, random_slot=0/170, room_excl_leak=0/10, room_excl_qa=0/10, lowconf_excl_adm=0/10, lowconf_excl_qa=0/10.
  3) 100k & 1M Interleaved Warm/Cold-Page (N=20, POSIX_FADV_DONTNEED) + Equal-Search Text-RAG (paper/g2_scale_100k_1m_v2.{log,json}):
     - 100k: cold=91,823,104 B, packed=886,107,382 B, total_B/slot=455.2, ret=98/100, leaks=0, scored_disallowed=0, warm p50=14.72 vs 738.48 ms (50.2x), cold p50=43.03 vs 748.16 ms (17.4x), MF=67/100 vs Text-RAG=92/100 (25.0 toks).
     - 1M: cold=918,023,104 B, total_B/slot=417.0, peak_rss=2,594.6 MiB, ret=49/50 (98%), leaks=0, scored_disallowed=0, warm p50=117.17 vs 6,956.84 ms (59.4x), cold p50=182.53 vs 10,028.69 ms (54.9x), MF=30/50 vs Text-RAG=43/50 (24.5 toks).
  4) Cross-Tokenizer Subword Adapter (paper/g2_subword_cross_tokenizer.{log,json}):
     - Qwen3.5-0.8B (BPE-248k): 47/50 (94%), 0 recall tok_encode calls; SentencePiece-Unigram: 30/30 lossless; Qwen3-0.6B (BPE-151k): 70,714 subwords mounted (0 tok_encode calls), forward_embd==NULL in liblila_asi.so (0/50).
STATUS: COMPLETE (See paper/G2_CODEBOOK_DESIGN_NOTE.md Section 9)
```

```text
RUN_ID: STEP-A3B-PROVENANCE-20261213
DATE_UTC: 2026-12-13T11:39Z
GOAL_ID: G0 / G1 / G2 / G3 / G4 / G9
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/build/{eval_g2_step_a3_audit,test_g2_scale_100k_1m_v2,test_subword_cross_tokenizer} (-Wall -Wextra -Werror)
PROVENANCE: paper/step_a3_provenance_manifest.txt + paper/g2_step_a3_cases.jsonl (870 lines)
RESULTS:
  1) Source Restoration & Hardening: Restored memory_fabric_ann.h, eval_g2_step_a3_audit.cpp, test_g2_scale_100k_1m_v2.cpp, and test_subword_cross_tokenizer.cpp; compiled all 3 binaries with -O3 -std=c++20 -Wall -Wextra -Werror; added --min-size=1 to /home/ticketlabs/bin/sync_to_windows.sh.
  2) Step A.3 Audit Rerun (paper/g2_step_a3_audit.{log,json}, paper/g2_step_a3_cases.jsonl):
     - ret_top1=487/510 (95.5%), csr_hops=63/63 (100%), filtered_before_score=13,965, scored_disallowed_slots=0.
     - mf_exact=336/510 (65.9%, CI [61.7%,69.9%], 0 text tokens, 408.4 B/slot) vs Equal-Search Text-RAG=438/510 (85.9%, CI [82.6%,88.6%], 22.5 text tokens).
     - Paired McNemar: both=322, mf_only=14, rag_only=116, neither=58; paired_delta_pct=-20.0% CI [-24.0%,-16.0%].
     - Anti-leakage overlap: anchor_overlap=0, distractor_overlap=306. Negative controls: no_mem=0/170, random_slot=0/170, room_excl=(0/10, 0/10), lowconf_excl=(0/10, 0/10).
     - Pre/post 0x02 SHA-256 identical (5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac).
  3) 100k & 1M Scale V2 Rerun w/ mincore & /proc/self/io Cold-Page Proof (paper/g2_scale_100k_1m_v2.{log,json}):
     - 100k: ret=98/100, csr=11/12, leaks=0, scored_disallowed=0, total_B/slot=455.2, packed_scope=full_asimf002_packed_file_stat (886,107,382 B), mincore=(total=22418, before_mean=102.4, after_mean=2007.0), majflt_delta=0, minflt_delta=197, io_rchar_delta=2,304,968,528, io_read_bytes_delta=1,512,181,760, vmswap=0 KiB, warm p50=16.86 vs 724.00 ms (42.9x), cold p50=50.33 vs 963.36 ms (19.1x), MF=67/100 vs Text-RAG=92/100.
     - 1M: ret=49/50, csr=5/6, leaks=0, scored_disallowed=0, total_B/slot=417.0, packed_scope=asicold1_cold_file_only_1m_skip_inmem_pack (918,023,104 B), mincore=(total=224127, before_mean=0.0, after_mean=66.8), majflt_delta=0, minflt_delta=1954, io_rchar_delta=23,041,106,778, io_read_bytes_delta=12,083,478,528, vmswap=0 KiB, warm p50=201.88 vs 13,264.71 ms (65.7x), cold p50=444.44 vs 18,272.11 ms (41.1x), MF=30/50 vs Text-RAG=43/50.
     - Pre/post 0x02 SHA-256 identical (5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac).
STATUS: COMPLETE (G2 remains Maturity Level 3; -20.0% QA readout gap vs Equal-Search Text-RAG remains open)
```

```text
RUN_ID: STEP-A4-READOUT-AND-AUDIT-20261213
DATE_UTC: 2026-12-13T21:38Z
GOAL_ID: G0 / G1 / G2 / G3 / G4 / G9
MODEL_ASI_SHA256: 5b068645eddf1a751cc2f69e8e6705a463ac01b38e62f694eea711af05ff32ac
EXECUTABLE: staging/build/{eval_g2_step_a3_audit,test_g2_scale_100k_1m_v2,test_subword_cross_tokenizer} (-O3 -std=c++20 -Wall -Wextra -Werror)
PROVENANCE: paper/step_a3_provenance_manifest.txt + paper/g2_step_a3_cases.jsonl (998 lines)
RESULTS:
  1) Readout & Audit Hygiene Upgrades: Added cached role-prefix/suffix embeddings in AsiMfSubwordAdapter (0 recall tok_encode calls) + max_gen=32 for both MF and Equal-Search Text-RAG; replaced PRNG distractor noise with zero-PRNG real L22+E_vocab kNN projection across 8-domain prose; audited all 25,000 distractors/seed; added 64-fact non-template real_heldout split; randomized 40-trial counterbalanced warm/cold timing + IQR & 95% bootstrap CI + CPU affinity pinning.
  2) Step A.4 Audit (paper/g2_step_a3_audit.{log,json}, paper/g2_step_a3_cases.jsonl):
     - 510 Blind Facts + 25,000 Distractors/Seed: ret_top1=487/510 (95.5%), csr_hops=63/63 (100%), filtered_before_score=14,291, scored_disallowed_slots=0.
     - mf_exact=436/510 (85.5%, CI [82.2%,88.3%], 0 text tokens, 408.4 B/slot) vs Equal-Search Text-RAG=467/510 (91.6%, CI [88.8%,93.7%], 23.5 text tokens).
     - Paired McNemar: both=430, mf_only=6, rag_only=37, neither=37; paired_delta_pct=-6.1% CI [-8.5%,-3.6%].
     - 64-Fact Non-Template real_heldout: ret_top1=64/64, csr_hops=8/8, mf_exact=57/64 (89.1%) vs Equal-Search Text-RAG=58/64 (90.6%), no_mem=0/64, anchor_ov=0, dist_ov_all25k=0.
     - Full 25k/seed overlap & negative controls: anchor_overlap=0, distractor_exact_overlap_all25k=0, distractor_token_overlap_all25k=0; no_mem=0/170, random_slot=0/170, room_excl=(0/10, 0/10), lowconf_excl=(0/10, 0/10).
  3) 100k & 1M Scale V2 Randomized 40-Trial Benchmark (paper/g2_scale_100k_1m_v2.{log,json}):
     - 100k: ret=98/100, csr=11/12, leaks=0, scored_disallowed=0, total_B/slot=455.2, mincore=(total=22418, before_mean=0.0, after_mean=1290.2), io_read_bytes_delta=1.90 GB, warm p50=13.83 ms (iqr=2.52, CI [13.43,15.09]) vs 756.91 ms (54.7x), cold p50=29.59 ms (iqr=5.29, CI [27.31,31.87]) vs 765.22 ms (25.9x), mf_qa=90/100 vs equal_rag_qa=95/100.
     - 1M: ret=49/50, csr=5/6, leaks=0, scored_disallowed=0, total_B/slot=417.0, mincore=(total=224127, before_mean=0.0, after_mean=66.8), io_read_bytes_delta=16.31 GB, warm p50=211.62 ms (iqr=160.35, CI [161.13,298.73]) vs 16,003.98 ms (75.6x), cold p50=293.61 ms (iqr=531.81, CI [175.24,670.60]) vs 12,766.63 ms (43.5x), mf_qa=37/50 vs equal_rag_qa=46/50.
     - Pre/post 0x02 SHA-256, liblila_asi.so, and embers-diaries tree SHA-256 identical.
STATUS: COMPLETE (G2 remains Maturity Level 3; -6.1% paired delta on 510 blind facts remains open)
```

---

## 4. Decision Log (Append-Only)

| Decision ID | Date | Decision / Hypothesis | Alternatives Considered | Evidence | Consequence | Revisit Condition |
|---|---|---|---|---|---|---|
| **D-001** | 2026-12-06 | Foundation model `0x02` weights remain frozen; Fabric owns its independent neural components/weights and memory state | Writing memories into LLM weight tensors | Architectural contract + Phase A | `0x02` hash must remain invariant on every memory write | Only user-approved architecture change |
| **D-002** | 2026-12-06 | Fabric has its own native vocabulary/codebook, independent of model tokenizers | Storing English / using each model's tokenizer as canonical | Architectural contract | Model interfaces map to one canonical Fabric representation | New benchmark shows better portable scheme |
| **D-003** | 2026-12-06 | Memory recall must add zero natural-language memory tokens; zero prefill compute is a separate stronger goal | Prompt-injected text RAG | Architectural contract + Phase B/K/K2 | Instrument token and compute paths separately | Never merge these metrics |
| **D-004** | 2026-12-06 | Multiple models share one canonical Fabric, with model-specific interfaces | Independent Fabric per model + synchronization | Architectural contract | Cross-write/read/reload tests required | None without explicit architectural review |
| **D-005** | 2026-12-07 | **Portable `.asi` Boundary:** Transient/network-facing surfaces (`HTTP`, `MCP`, live SSE lobby presence, active sessions, Outerflow UI) belong in the **Interface layer**; everything the brain must remember after moving the `.asi` file to a new machine (reflections, conflict decisions, finalized lobby decisions, lifecycle states, episodes, consolidation, provenance/evidence, FUR, LADC, Pairing, ELLA) must be **persisted natively inside `.asi` `0x03` Fabric** | Leaving reflections, conflict decisions, or finalized lobby decisions in external SQLite/sidecars | User architectural ruling | Reclassifies finalized reflections, conflict decisions, finalized lobby decisions, and lifecycle states from interface-only to `0x03` native persistence | Only user-approved architecture change |
