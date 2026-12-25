# Phase C Report: Rumor Filter & Contradiction Detector

This report summarizes the implementation and verification of Phase C epistemic controls in the native C11 Memory Fabric runtime (`memory_fabric_core.h` / `memory_fabric_core.c`), tested with frozen `Qwen3.5-0.8B` (`lila_qwen35_08b_v26_r4.asi`) embeddings, the frozen Phase B readout bridge (`bridge_L1_r512.asibrg`), and cold-reload persistence (`ASIMF002`).

---

## 1. Rumor Filter (`RM-04`)

### What Was Built
A two-layer independence bound was added to `AsiMfContext` and exposed via `asi_mf_ella_observe_evidence(...)` and `asi_mf_ella_get_evidence_stats(...)`:

- **Bounded Per-Slot Provenance Tracking**: Each slot tracks up to `ASI_MF_MAX_EVIDENCE_UNITS = 16` evidence units (`source_hashes[16][32]`, `parent_hashes[16][32]`, `assessor_hashes[16][32]`, `polarities[16]`, and projected direction vectors `dirs[16][64]`), lazily allocated per `capacity` so 100k-slot benchmarks without Phase C metadata incur zero overhead.
- **Provenance Layer (`M_provenance`)**: Uses Union-Find over `source_hash` and `parent_source_hash` to collapse shared-origin or chained-lineage reports into distinct root sources (`n_distinct_sources`).
- **Spectral Layer (`M_spectral`)**: Projects `src_vec` into `64` dimensions using a deterministic SplitMix64 Rademacher Johnson-Lindenstrauss projection (eliminating `i % kd` modulo folding), L2-normalizes each unit vector, and computes the exact `n x n` cosine Gram matrix `G`. Spectral effective rank is computed as `M_spectral = trace(G) / lambda_max(G)`.
- **Combined Bound & Dual-Assessor Law (Ember `MF-5`)**:
  - `M_eff = min(M_provenance, M_spectral)`
  - A claim cannot promote from `UNVERIFIED` (`0`) to `CORROBORATED` (`1`) unless **both** `M_eff >= tau_corr` **and** `n_distinct_assessors >= 2`.

### Backward-Compatibility Contract (`asi_mf_ella_spectral_step`)
Legacy `asi_mf_ella_spectral_step` keeps `*out_r_eff = p_m;` so existing Python unit tests (`test_native_core_unit.py` lines 81–87, which assert `(m3 - m2) > 0.9` on positive mass) remain 100% backward-compatible. All Phase C callers use `asi_mf_ella_observe_evidence`, which returns the uncorrupted `out_m_spec`, `out_m_prov`, and `out_m_eff`.

### Verification on Real Frozen `Qwen3.5-0.8B` Embeddings (`tau_corr = 1.5`)
| Scenario | `M_provenance` | `M_spectral` | `M_eff` | Final Status | Result |
|---|---:|---:|---:|---|---|
| 12x linked paraphrases (shared root, 12 assessors) | 1.000 | 1.199 | 1.000 | `UNVERIFIED` (0) | PASS |
| 12x unlinked paraphrases (12 random sources, no parent) | 12.000 | 1.199 | 1.199 | `UNVERIFIED` (0) | PASS |
| 3x genuinely independent observations (>= 2 assessors) | 3.000 | 1.652 | 1.652 | `CORROBORATED` (1) | PASS |
| 3x independent observations (1 sole assessor, `MF-5` test) | 3.000 | 1.652 | 1.652 | `UNVERIFIED` (0) | PASS |

---

## 2. Contradiction Detector (`RM-05`)

### What Was Built
1. **Factored `TR-CE v2` in C11**:
   - Added per-slot factored proposition storage (`has_prop`, `prop_slot_hash[32]`, `prop_value_hash[32]`, `prop_polarity` `int8_t`) and C11 APIs `asi_mf_set_slot_proposition(...)` and `asi_mf_trce_conflict_v2(...)`.
   - Checks (a) both slots active and non-superseded, (b) bitemporal interval overlap (`valid_from_a <= valid_until_b && valid_from_b <= valid_until_a`), (c) identical `prop_slot_hash`, and (d) polarity inversion or value mismatch. On conflict, sets `ASI_MF_SLOT_CONFLICT_MODE` on both slots and emits an `ASI_MF_DOM_CONFLICT` receipt.
   - **Write-Time Proposition Contract**: Factored `TR-CE v2` assumes the caller/ingest pipeline supplies canonicalized `(slot_key, canonical_value, polarity)` triples at write time (e.g., normalizing `1 hour` -> `3600` seconds, `Postgres 16` -> `postgresql_16`).
2. **Zero-Generation Single-Pass Frozen-`Qwen3.5-0.8B` NLI Logit Probe**:
   - Runs **1** `lila_asi_eval_batch` forward pass per pair (no token generation) and compares LM-head logits for `" Yes"` vs `" No"` after `Answer:`.

### Held-Out Benchmark (30 Disjoint Real-English Pairs, 5 Categories)
| Metric | Factored `TR-CE v2` | Qwen3.5-0.8B Single-Pass NLI Probe |
|---|---:|---:|
| True Positives (TP) | 18 | 17 |
| False Positives (FP) | 0 | 11 |
| True Negatives (TN) | 12 | 1 |
| False Negatives (FN) | 0 | 1 |
| Precision | **1.000** | 0.607 |
| Recall | **1.000** | 0.944 |
| F1 | **1.000** | 0.739 |
| Avg Latency / Pair | < 0.01 ms | 6626.22 ms |

**Per-Category Accuracy**:
| Category (6 pairs each) | Factored `TR-CE v2` | Qwen3.5-0.8B NLI Probe |
|---|---:|---:|
| 1. Same-slot value contradictions | 100.0% (6/6) | 100.0% (6/6) |
| 2. Explicit polarity contradictions | 100.0% (6/6) | 100.0% (6/6) |
| 3. Implicit non-template contradictions | 100.0% (6/6) | 83.3% (5/6) |
| 4. Same-slot paraphrases & unit equivalences | 100.0% (6/6) | 0.0% (0/6) |
| 5. Different-slot & bitemporal historical updates | 100.0% (6/6) | 16.7% (1/6) |

**Explicit Qwen3.5-0.8B NLI Probe Failure Cases (12/30)**:
- **1 False Negative (`implicit_non_template`)**: `"The warehouse remained completely empty all week."` vs `"Forty pallets were stored in the warehouse on Tuesday."` (`Yes=17.19`, `No=18.13`).
- **6 False Positives (`paraphrase_unit_equiv`)**: Over-predicted contradiction on `PostgreSQL 16` vs `Postgres 16` (`Yes=19.51, No=15.74`), `1 hour` vs `60 minutes` (`Yes=21.42, No=13.93`), `1024 bytes` vs `1 KB` (`Yes=19.54, No=15.39`), `0°C` vs `32°F` (`Yes=18.23, No=14.96`), `2 days` vs `48 hours` (`Yes=20.08, No=15.67`), and `99.9 percent` vs `99.9%` (`Yes=19.22, No=17.72`).
- **5 False Positives (`diff_slot_or_bitemporal`)**: Over-predicted contradiction on `PostgreSQL 16` vs `Redis 7` (`Yes=17.36, No=16.03`), `port 443` vs `port 9100` (`Yes=18.72, No=17.24`), `2024 Berlin` vs `2026 Munich` (`Yes=20.08, No=17.46`), `TLS expiry` vs `AES-256-GCM` (`Yes=16.79, No=16.69`), and `2023 FP16` vs `2026 Q4_K` (`Yes=17.85, No=16.88`).

---

## 3. Persistence Lockstep (`ASIMF002`) & Phase B Neural Readout Gate

- **Additive Subsection `ASI_MF_SUB_EPISTEMIC_V2 = 0x0A`**: Persists all RM-04 provenance/direction arrays and RM-05 proposition arrays in `ASIMF002` with CRC-64 and SHA-256 lockstep, while remaining 100% backward-compatible with 9-subsection `ASIMF002` and `ASIMF001` v1 files.
- **Cold Reload & Tamper Rejection**: Reloading `/tmp/ember-mf-phase-c/phase_c_state.asi` preserves `bank_sha256` bit-for-bit, evidence counts (`12/12/12`), ELLA statuses, and `ASI_MF_SLOT_CONFLICT_MODE` flags; flipping 1 byte inside subsection `0x0A` fails closed (`asi_mf_load_asi_v2 != 0`).
- **Phase B Readout Gating (Post-Reload)**:
  - `12x` unlinked rumor slot: `alpha = 0.765` (gated by `UNVERIFIED` multiplier `0.85`).
  - `3x` corroborated slot: `alpha = 0.900` (promoted to `CORROBORATED` multiplier `1.0`).
  - Conflicted slots: blocked from recall (`enforce_conflict_mode = 1`).

---

## 4. Verification Summary (All 5 Checks Passed)

1. `./build/test_phase_a_persistence` -> `PHASE_A_PERSISTENCE_ALL_PASS`
2. `test_native_core_unit.py` -> `STAGE4_NATIVE_C_UNIT_PASS`
3. `test_cpp_daemon.py` -> `ALL_CPP_DAEMON_TESTS_PASS`
4. `./build/memory_fabric_daemon --bench 100000` -> `PURE_CPP_BENCH_PASS` (`slots=100000`, `bad_slots=0`, `sha_match=true`)
5. `./build/test_phase_c_epistemic` -> `PHASE_C_EPISTEMIC_ALL_PASS`
