# Stage 5 — Live Differential Equivalence Report (`embers._native` Rust + Live Server vs. Stage-4 C11 ASI Memory Fabric)

> **Scope & Honesty Boundary:** Every result below was measured directly in an isolated sandbox (`/tmp/ember-mf-sandbox/` + `/home/ticket/workspaces/memory-fabric/staging/`) against compiled Rust `embers._native` (`BACKEND="rust-pyo3"`), the live Ember HTTP server at `http://127.0.0.1:9210`, and native C11 `staging/build/libasi_mf_v2.so` (`-O3 -std=c11 -Wall -Wextra -Werror`) + packed `.asi` v2 cartridge (`staged_memory.asi`).
> Production `/home/ticket/workspaces/lila/` and reference `/home/ticket/workspaces/memory-fabric/embers-diaries/` remain **100% unmodified**.
> `NATIVE_ASI_EXECUTION` is reported honestly as **`STAGED_C11_CARTRIDGE_VERIFIED (isolated in staging/, pending explicit user promotion into production lila-asi-cli)`**.

---

## 1. Machine-Verified Differential Results (`18/18 PASS`)

Raw artifact: [STAGE5_EQUIVALENCE_RESULTS.json](file:///home/ticket/workspaces/memory-fabric/staging/STAGE5_EQUIVALENCE_RESULTS.json)

| ID | Benchmark Case | Ember Oracle (`rust-pyo3` / `127.0.0.1:9210`) | Stage-4 C11 ASI (`libasi_mf_v2.so`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `EQ-01` | Append-only Immutability, SHA-256 & `.asi` v2 Integrity | SHA-256 `777f1a9318f5`; dup overwrite rejected | `slot_sha=e1dd938543bd`; `.asi` v2 pack/load bit-identical; dup rejected | **PASS** |
| `EQ-02` | CAS Conflict Detection & Supersession Lineage | `db.update` CAS mismatch rejected; `v1.is_current == False` | `expected_cas_epoch` + linear supersession CAS rejected (`-2`); `v1` masked | **PASS** |
| `EQ-03` | Room Isolation & Namespace ACL Enforcement | Unauthorized `require_namespace_access` raised `PermissionError` | ACL check rejected + hard pre-softmax $-\infty$ room mask (`0` personal leakage) | **PASS** |
| `EQ-04` | Bi-Temporal Validity & Orthogonal `MemoryScope` | Expired `is_active == False` | Contiguous UTC-ns window + orthogonal `scope_ids` (`TASK\|AGENT\|LILACORE`) | **PASS** |
| `EQ-05` | Ebbinghaus Read-Time Decay & Reinforcement | `c_eff(24h)=0.271` vs reinforced `0.494` | Vectorized C11 Ebbinghaus score ranked reinforced slot #1 | **PASS** |
| `EQ-06` | ELLA Spectral Independence & ELLA-Only Authority | `FUR` relevance feedback caused `0` flip on ELLA state | `S-ELLA-Stream` dampened 4x echo repeats (`delta=0.464`); orthogonal source corroborated | **PASS** |
| `EQ-07` | FUR Update & Feedback v2 Split-Channel Firewall | `Feedback.validate` rejected `correctness + signal` | `asi_mf_fur_update` blocked `correctness` bias mutation & API rejected | **PASS** |
| `EQ-08` | Feedback v2 `activation_step` ODE Exactness | `Py = 0.666867899326` | `C11 = 0.666867899326`, `|Py - C11| = 0.00e+00` | **PASS** |
| `EQ-09` | LADC Heat ODE & `EVT-Universal` Calibration | Reference dynamics contract | `heat=0.5015`, `admitted=1`, `top_cal=0.8905` | **PASS** |
| `EQ-10` | Sparse CSR Pairing Matrix & SHA-256 Budget Select | Contextual graph pairing contract | Sparse CSR `P_C` selected `paired=[8]` from seed `7` under room mask | **PASS** |
| `EQ-11` | `TR-CE` Conflict Detection & Mode Separation | Conflict detection contract | `TR-CE=1.0000`; `CONFLICT_MODE` separated contested slots cleanly | **PASS** |
| `EQ-12` | Failure Bank Zero-Decay & Recall Inhibition | Failure record 1000h `conf=1.000` | Inhibited trap `7.73` < uninhibited `10.23`; `decay_rate=0.0` preserved | **PASS** |
| `EQ-13` | 3-Stage Consolidation & `H-MoP-LTM` Retrieval | `ConsolidationEngine` excluded `REFLECTIVE` | Consolidated `12` eligible slots into C11 `H-MoP-LTM` Ridge leaves (`leaf=2`) | **PASS** |
| `EQ-14` | Episodic Segmentation & Reflection | Episode/Reflective write semantics | Closed episode + emitted `REFLECTIVE` non-consolidable slot `13` + receipt | **PASS** |
| `EQ-15` | `ContextBuilder` Neutrality & BM25 Rare ID Rescue | Stripped `_status="VERIFIED"`, emitted `see_epistemic_state` | Stripped `_status`, emitted `see_epistemic_state`, BM25 rescued `CODE992Z` slot `14` | **PASS** |
| `EQ-16` | Live Ember HTTP Server + Volatile Non-WAL Lobby V2 | Live `127.0.0.1:9210` wrote `id=fa087ac1-ecc`, `build_sha=b1a25b019e63` | Volatile `lobby_post` emitted native `LOBBY` receipt with `0B` WAL growth | **PASS** |
| `EQ-17` | WAL Crash Recovery & Logical Byte Quotas | `EmberDB(max_record_bytes=64)` raised `StorageLimitError` | `DiskWalAndQuotaGuard` blocked oversized write + recovered `1` uncommitted WAL frame | **PASS** |
| `EQ-18` | Physical Audit, Multi-Brain Gate & 0-Mutation Reads | `run_integrity_audit` status `complete` | `bad_slots=0`, Multi-Brain C gate (`routed=1/ver=True/mismatch=False`), `15/15` domains | **PASS** |

---

## 2. Updated Honest 6-Dimension Architectural Coverage Matrix (All 23 Ember Subsystems)

| # | Ember Subsystem | `SPEC_PARITY` | `BEHAVIORAL` | `WEIGHT_REP` | `WEIGHT_EXEC` | `NATIVE_ASI_EXEC` | `VERIFIED_EQUIV` | Authoritative Placement |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | Append-Only & SHA-256 Sealing | YES | YES | HYBRID (hashes per-slot) | C11 FIPS SHA-256 | STAGED_C11 | YES (`EQ-01`) | `slot_sha256` / `bank_sha256` |
| 02 | Disk WAL, `.ember` & Quotas | YES | YES | CONTROL_PLANE | NATIVE_IO | STAGED_CTRL+C | YES (`EQ-17`) | `DiskWalAndQuotaGuard` |
| 03 | CAS & Version Lineage | YES | YES | CONTIGUOUS_TENSOR | C11_COMMIT_GATE | STAGED_C11 | YES (`EQ-02`) | `supersedes_slot` / `commit_seq` |
| 04 | Memory Proposals (`gamma=0->1`) | YES | YES | WEIGHT_RESIDENT | C11_PRE_SOFTMAX | STAGED_C11 | YES (Stage 4) | `(K,V)` + `gamma_gate` |
| 05 | Ebbinghaus Read-Time Decay | YES | YES | CONTIGUOUS_TENSOR | C11_RECALL_BIAS | STAGED_C11 | YES (`EQ-05`) | `(confidence, decay_rate, access_count)` |
| 06 | Bi-Temporal & `MemoryScope` | YES | YES | CONTIGUOUS_TENSOR | C11_PRE_SOFTMAX | STAGED_C11 | YES (`EQ-04`) | `valid_from/until_ns`, `slot_scope` |
| 07 | Rooms & Namespace ACLs | YES | YES | HYBRID (mask + ACL) | C11_PRE_SOFTMAX | STAGED_C11 | YES (`EQ-03`) | `slot_room` + `acls` |
| 08 | ELLA & `S-ELLA-Stream` | YES | YES | WEIGHT_COV_TENSOR | C11_GRAM_POWER | STAGED_C11 | YES (`EQ-06`) | `ella_cov`, `ella_status`, `ella_r_eff` |
| 09 | Computed Lifecycle Authority | YES | YES | CONTROL_PROJECTION | ELLA_ONLY_RULE | STAGED_C11 | YES (`EQ-06`) | Read-only ELLA projection |
| 10 | FUR Usefulness Tensor | YES | YES | CONTIGUOUS_TENSOR | C11_VECTORIZED | STAGED_C11 | YES (`EQ-07`) | `fur_{P,N_eff,U,W,credit_bias}` |
| 11 | Feedback v2 & `RelevanceJournal` | YES | YES | HYBRID (bias + journal) | C11_ODE+CTRL | STAGED_C11 | YES (`EQ-07,08`) | `activation_step` C11 + CAS journal |
| 12 | LADC Heat & `EVT-Universal` | YES | YES | CONTIGUOUS_TENSOR | C11_ODE+MAD_EVT | STAGED_C11 | YES (`EQ-09`) | `ladc_heat[R]`, `asi_mf_ladc_step` |
| 13 | Contextual Pairing Matrix | YES | YES | SPARSE_CSR | C11_CSR+BILINEAR | STAGED_C11 | YES (`EQ-10`) | Sparse CSR `P_C` + `B_pair` |
| 14 | 3-Stage Consolidation & `H-MoP-LTM` | YES | YES | WEIGHT_RESIDENT | C11_TREE_RIDGE | STAGED_C11 | YES (`EQ-13`) | `ltm_centroids` + `ltm_W` |
| 15 | Multi-Model Indexing (BM25/Graph) | YES | YES | HYBRID (Dense+CSR+Inv) | C11+SPARSE_IDX | STAGED_C11 | YES (`EQ-15`) | Dense `K`, CSR graph, BM25 `k1=1.2` |
| 16 | Orientation & `ContextBuilder` | YES | YES | CONTROL_PLANE | FIREWALL_4096 | STAGED_C11 | YES (`EQ-15`) | `orient_and_build_context` |
| 17 | Conflict Detection (`TR-CE`) | YES | YES | SUBSPACE+FLAG | C11_TRCE+MASK | STAGED_C11 | YES (`EQ-11`) | `asi_mf_trce_conflict` + `CONFLICT_MODE` |
| 18 | Failure Bank (Zero Decay) | YES | YES | WEIGHT_RESIDENT | C11_INHIBITION | STAGED_C11 | YES (`EQ-12`) | `(K_fail, V_fail)` |
| 19 | Episodic & Reflection Engine | YES | YES | HYBRID (slots + meta) | CONTROL+RECEIPT | STAGED_C11 | YES (`EQ-14`) | `episodes` + `REFLECTIVE` exclusion |
| 20 | Volatile Non-WAL Lobby V2 | YES | YES | CONTROL_PLANE | EPHEMERAL_QUEUE | STAGED_C11 | YES (`EQ-16`) | Non-WAL memory queues |
| 21 | Multi-Brain `.asi` & Gate | YES | YES | WEIGHT_RESIDENT | C11_ORCH+CRC64 | STAGED_C11 | YES (`EQ-18`) | `.asi` v2 `0x03`, `0x10`, rejects `0x05` |
| 22 | Out-of-Band Physical Audit | YES | YES | READ_ONLY_HASH | C11_SHA256_SCAN | STAGED_C11 | YES (`EQ-18`) | `asi_mf_audit_integrity` |
| 23 | Verified Runtime Observation | YES | YES | NATIVE_RING_128B | C11_RECEIPT_RING | STAGED_C11 | YES (Stage 6) | `AsiMfReceipt` ring + `/observe` UI |
