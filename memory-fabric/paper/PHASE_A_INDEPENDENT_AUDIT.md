# Phase A Independent Audit Report (`ASIMF002` Complete Persistence)

**Status:** **FROZEN** after fixing 3 concrete persistence/validation defects and verifying all Phase A and regression suites.  
**Scope Audited:** `memory_fabric_core.h` (517 lines), `memory_fabric_core.c` (2,711 lines), `memory_fabric_daemon.cpp` (`run_pure_cpp_benchmark` & reload path), `test_phase_a_persistence.cpp`.

---

## 1. Field-by-Field `AsiMfContext` Persistence Trace

Every field in `struct AsiMfContext` (`memory_fabric_core.c` L16–104) was traced across `compute_bank_sha256_v2` (L238–324), `build_mf_v2_section_payload` (L1649–1822), `load_mf_v2_section` (L2070–2250), and post-reload execution:

| Field Group | `AsiMfContext` Fields | Subsection | Hashed in `bank_sha256` | Serialized & Unpacked | Post-Reload Behavior Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dimensions & Epochs** | `capacity`, `d_k`, `d_v`, `d_ctx`, `ella_k_dim`, `n_slots`, `n_fail_slots`, `n_ltm_leaves`, `ltm_leaf_cap`, `csr_rows`, `csr_nnz`, `commit_seq`, `snapshot_epoch`, `clock_ns` | `AsiMemoryFabricHeader` (`128 B`) | Yes (LE) | Yes (`reserved1=ltm_leaf_cap`, `reserved2=clock_ns`) | Exact match (`asi_mf_get_clock_ns`, `asi_mf_get_dims`) |
| **Base Weight Binding** | `has_base_weights_binding`, `base_weights_sha256[32]` | `0x09 SUB_BINDING` | Yes | Yes | `asi_mf_verify_sidecar_binding` passes Model A, fails Model B (`-4`) |
| **Associative Memory** | `K[n * d_k]`, `V[n * d_v]` | `0x01 SUB_KV` | Yes (LE f64) | Yes (LE f64) | `asi_mf_recall` `out_indices`, `out_scores`, `out_v_blend` bitwise identical |
| **Slot Metadata & Temporal** | `slot_flags`, `slot_room`, `slot_scope`, `slot_type`, `slot_stage`, `supersedes_slot`, `superseded_by`, `access_count`, `gamma_gate`, `confidence`, `decay_rate`, `created_at_ns`, `valid_from_ns`, `valid_until_ns`, `last_accessed_ns`, `slot_sha256[n*32]` | `0x02 SUB_SLOT_META` | Yes (LE) | Yes (LE) | +24h Ebbinghaus decay + supersession + room/scope masks identical |
| **Zero-Decay Failure Bank** | `K_fail`, `V_fail`, `fail_severity`, `fail_room`, `fail_scope` | `0x03 SUB_FAIL_FULL` | Yes (LE) | Yes (LE) | Room-scoped failure penalty verified (`PROJECT` vs `PERSONAL`) |
| **FUR & Feedback v2** | `fur_P`, `fur_N_eff`, `fur_U`, `fur_W`, `fur_credit_bias`, `fur_last_hours`, `fur_last_actor` | `0x04 SUB_FUR_FULL` | Yes (LE) | Yes (LE) | Subsequent `asi_mf_fur_update(..., actor=888)` produces identical `(U, bias)` |
| **S-ELLA-Stream** | `ella_cov[n*kd*kd]`, `ella_pos_mass`, `ella_neg_mass`, `ella_r_eff`, `ella_lambda_max`, `ella_status` | `0x05 SUB_ELLA_FULL` | Yes (LE) | Yes (LE) | Subsequent `asi_mf_ella_spectral_step` produces identical `(p_m, lambda_max, status)` |
| **Sparse CSR Graph** | `csr_row_ptr[rows+1]`, `csr_col_idx[nnz]`, `csr_vals[nnz]`, `csr_edge_types[nnz]` | `0x06 SUB_CSR_GRAPH` | Yes (LE) | Yes (LE) | `asi_mf_csr_pairing_select` produces identical slot selection & score |
| **H-MoP-LTM** | `ltm_centroids[nl*d_k]`, `ltm_W[nl*d_v*d_k]` | `0x07 SUB_HMOP_LTM` | Yes (LE) | Yes (LE) | `asi_mf_hmop_ltm_query` produces bitwise-identical `out_v` and `leaf_id` |
| **LADC Heat** | `ladc_heat[8]` | `0x08 SUB_LADC_STATE` | Yes (LE) | Yes (LE) | Subsequent `asi_mf_ladc_step` produces identical `H_next` and `admitted` |
| **Derived / Ephemeral** | `bank_sha256[32]`, `fail_cap`, `receipts`, `receipt_cap`, `receipt_seq` | Header (`bank_sha256`) / Ephemeral (`receipts`) | `bank_sha256` is the output digest | `bank_sha256` verified on load (`-6` on mismatch) | `receipts` intentionally ephemeral audit log, not part of persistent weight state |

---

## 2. Hash Coverage vs. Serialization Coverage

- **Exact 1:1 Parity:** Every persistent field listed in rows 1–10 above is included in **both** `compute_bank_sha256_v2` and `build_mf_v2_section_payload`/`load_mf_v2_section`.
- **Two-Layer Integrity:**
  1. Per-subsection CRC-64 ECMA (`AsiMfSubSectionEntry.checksum`) and outer section CRC-64 ECMA (`AsiMfV2SectionEntry.checksum`) catch transport/storage bit flips (`-4`).
  2. Cryptographic `bank_sha256` (`SHA-256`) recomputed over all unpacked arrays after `load_mf_v2_section` catches semantic/header-vs-payload tampering (`-6`).

---

## 3. Canonical Hashing, Endianness, Alignment, and Structure-Version Assumptions

- **Canonical Hashing & Endianness:**
  - `compute_bank_sha256_v2` and all 9 `ASIMF002` subsection payloads encode integers (`u32`, `i32`, `u64`, `i64`) and IEEE-754 `double`s via explicit little-endian helpers (`put_u32_le`, `put_u64_le`, `put_f64_le` / `get_*_le`, L142–191).
  - **Honest Assumption Documented:** The outer 64B `AsiMfV2Header`, 32B `AsiMfV2SectionEntry`, 128B `AsiMemoryFabricHeader`, and 32B `AsiMfSubSectionEntry` structs are copied via `memcpy` in host-endian order (standard for `.asi` v2 across x86_64/ARM64 little-endian targets, enforced by `_Static_assert` sizes).
  - **Legacy `ASIMF001` (`format_version = 1`):** Preserved for backward compatibility (`compute_bank_sha256_v1` + `load_mf_v1_section`), using native host-endian `memcpy` matching original v1 behavior.
- **Page Alignment:** All outer `.asi` sections are 4 KiB (`ASI_MF_V2_PAGE_SIZE = 4096`) aligned (`align_page`), verified on load (`(s->offset % 4096) == 0`).

---

## 4. Defects Found & Fixed During Audit

Three concrete defects were discovered during read-only inspection and fixed with reproducible regression tests in `test_phase_a_persistence.cpp`:

1. **Defect #1 (`ella_k_dim` Heap-Overflow Hazard in `load_mf_v2_section`):**
   - *Cause:* `asi_mf_create()` allocated `ella_cov` with `expected_kd = min(d_k, ASI_MF_ELLA_K_MAX)`, then `load_mf_v2_section` overwrote `ctx->ella_k_dim = mf_hdr->ella_k_dim` without checking equality (and allowed `d_k=0` / `capacity=0`).
   - *Fix:* Validate `d_k, d_v, d_ctx, capacity > 0` and `mf_hdr->ella_k_dim == expected_kd` before allocation; return `-5` on mismatch.
   - *Reproducible Test:* Crafted `.asi` with `d_k=16, ella_k_dim=32` + valid CRCs -> returns `-5`.
2. **Defect #2 (Unvalidated CSR Pointers & Room/Scope Bounds on Load):**
   - *Cause:* `load_mf_v2_section` accepted arbitrary `slot_room`, `slot_scope`, `fail_room`, `fail_scope`, `csr_rows==0 && csr_nnz>0`, and non-monotonic/out-of-bounds `csr_row_ptr` from untrusted files.
   - *Fix:* Validate `slot_room[i] < 8`, `slot_scope[i] <= 2`, `fail_room[f] < 8`, `fail_scope[f] <= 2`, `csr_row_ptr[0] == 0`, monotonic non-decreasing `csr_row_ptr`, and `csr_row_ptr[csr_rows] == csr_nnz`; return `-5` on violation.
   - *Reproducible Tests:* Crafted `.asi` with `slot_room[0]=99` and crafted `.asi` with `csr_row_ptr[0]=5` -> both return `-5`.
3. **Defect #3 (Outer `0x03` CRC-64 Skipped Above 64 MiB & Missing `0x05` Rejection in Tail-Append):**
   - *Cause:* `asi_mf_load_asi_v2` skipped outer CRC-64 for sections `> 64 MiB` (fine for `0x02` weights during mmap, but `0x03` is read fully into `mf_buf` anyway), and `asi_mf_pack_tail_into_unified_asi` did not reject `0x05` legacy bytecode in `base_model_asi`.
   - *Fix:* Always verify `asi_crc64_ecma(mf_buf, mf_sec->size) == mf_sec->checksum` for `0x03` when `> 64 MiB` (`-4`), and reject `0x05` in `asi_mf_pack_tail_into_unified_asi` (`-3`).

---

## 5. Repeated Unified `.asi` Append/Update Verification

- `test_phase_a_persistence.cpp` (`[PASS 4/4]`) hashed **all 6 non-`0x03` sections** of `lila_qwen35_08b_v26_r4.asi` (`0x01`, `0x02`, `0x04`, `0x08`, `0x09`, `0x11`) with SHA-256, then performed **attach -> grow (8 slots) -> shrink (2 slots) -> grow (8 slots)** in-place updates via `asi_mf_pack_tail_into_unified_asi`:
  - All 6 base sections retained **bit-identical** `type`, `offset`, `size`, `checksum`, and full-section `SHA-256` after every update (`4306.45 ms` per in-place update in `test_phase_a_persistence`, with **0 bytes** of `0x02` rewritten).
  - Both `lila_asi_open` and `asi_mf_load_asi_v2` succeeded after each update.
- **Live Tail-Write Timing Split (`staging/probe_phase_a_tail_timing.cpp`):** To isolate the `0x02` re-hashing cost from the `0x03` tail write, we measured interleaved runs against `lila_qwen35_08b_v26_r4.asi`:
  - **(a) Initial base `.asi` copy + `0x02` SHA-256 + `0x03` tail attach:** `20,983.1 ms`
  - **(b) Subsequent in-place `asi_mf_pack_tail_into_unified_asi(uni, ctx, uni)` (8 slots, `d_k=16, d_v=16`):** `12,382.3–17,587.7 ms` (median **`14,488.5 ms`**)
  - **(c) Standalone `asi_mf_compute_model_weights_sha256` (475 MB `0x02` SHA-256):** `11,382.6–17,328.4 ms` (median **`14,901.8 ms`**)
  - **(d) Isolated `0x03` payload build + write (`asi_mf_pack_asi_v2`, no `0x02` SHA-256):** **`0.35 ms`** median (`0.31–0.35 ms`, one `54.5 ms` flush outlier) for 8 slots at `d_k=16, d_v=16`; **`77.90 ms`** median (`20.20–110.44 ms`) for 8 slots at Phase-B dimensions (`d_k=1024, d_v=10240`, ~788 KB `0x03`).
  - **Takeaway:** On in-place tail updates, **0 bytes of `0x02` are rewritten**, but `asi_mf_pack_tail_into_unified_asi` (`memory_fabric_core.c` L2485) currently re-hashes the entire 475 MB `0x02` section on every call, accounting for >99% of the in-place update latency.

---

## 6. Post-Reload Computational Parity & Benchmark Methodology

- **Post-Reload Execution:** `[PASS 1/4]` verifies actual restored computational state, not byte equality alone: `asi_mf_recall` with `out_v_blend != NULL` (+24h Ebbinghaus decay + failure penalty + room isolation), `asi_mf_fur_update`, `asi_mf_ella_spectral_step`, `asi_mf_csr_pairing_select`, `asi_mf_hmop_ltm_query`, and `asi_mf_ladc_step` all produce bitwise-identical results on original vs cold-reloaded contexts.
- **Benchmark Methodology (`--bench 100000`):**
  - `run_pure_cpp_benchmark` (`memory_fabric_daemon.cpp` L3516–3630) measures **a single-thread linear scan in `asi_mf_recall`** over `N = 100,000` slots at **`d_k = 16, d_v = 16`** (`top_k = 5`, `out_v_blend` computed, `1` failure-check branch with `n_fail_slots = 0`, 1 receipt emitted), excluding `commit_slot` and `.asi` pack/reload.
  - Because `d_k = 16` is 64x smaller than real Qwen3.5 `d_k = 1024`, we also benchmarked realistic `d_k = 1024` (5-run median after warmup in `test_phase_a_persistence`):
    - `d_k = 16, 100,000 slots`: **`10.39 ms`** (matches `--bench 100000` **`11.02 ms`**)
    - `d_k = 1024, 1,000 slots`: **`3.54 ms`**
    - `d_k = 1024, 10,000 slots`: **`39.67 ms`**
- **Per-Slot Storage Footprint (`ASIMF002`):**
  - At Phase-B neural-readout dimensions (`d_k = 1024`, `d_v = 20 x 512 = 10,240`, `ella_k_dim = 32`), each slot consumes **`98,512 B` (`~98.5 KB/slot`)** in `float64`: `K` (`8,192 B`) + `V` (`81,920 B`) + metadata/FUR/ELLA (`120 + 52 + 8,228 = 8,400 B`, `~8.4 KB`).
  - Storing `K`, `V`, and `ella_cov` in `float32` reduces this to `~49.4 KB/slot` (`~49 KB`), and `fp16` reduces it to `~24.8 KB/slot` (`~25 KB`), compared to `~80–100 B` for raw UTF-8 text.

---

## 7. Verification Summary (All Passed After Final Phase A Edit)

- `build/test_phase_a_persistence`: **`PHASE_A_PERSISTENCE_ALL_PASS`** (`[PASS 1/4]`..`[PASS 4/4]` + `[BENCH_SCALING]`)
- `test_native_core_unit.py`: **`STAGE4_NATIVE_C_UNIT_PASS: 21 native receipts, .asi pack/load/tamper/0x05 rejection verified`**
- `test_cpp_daemon.py`: **`ALL_CPP_DAEMON_TESTS_PASS`** (`[1/7]`..`[7/7]`, `--keep-store` exact SHA match)
- `./build/memory_fabric_daemon --bench 100000`: **`PURE_CPP_BENCH_PASS slots=100000 commit_ms=4840.44 slots_per_sec=20659 recall_ms=11.02 top1_slot=50000 pack_ms=19011.28 reload_ms=13591.42 asi_bytes=251215872 bad_slots=0 sha_match=true`**

**Phase A (`memory_fabric_core.h` & `memory_fabric_core.c`) is now FROZEN.**
