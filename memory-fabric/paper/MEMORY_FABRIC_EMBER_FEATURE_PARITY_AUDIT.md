# Memory Fabric — Complete Ember's Diaries Feature-Parity Audit

**Audited Source:** `/home/ticket/workspaces/memory-fabric/embers-diaries/` (branch `codex/ember-split-feedback-candidate04`, commit `0a00371`, `0` dirty lines)  
**Comparison Baseline:** `/home/ticket/workspaces/memory-fabric/staging/` (`memory_fabric_core.{h,c}`, `memory_fabric_runtime.{h,cpp}`, `memory_fabric_daemon.cpp`, `memory_fabric_quant.{h,c}`, `memory_fabric_neural_readout.{h,c}`)  
**Audit Date:** 2026-12-06  
**G1 Gate Rule:** `G1` cannot be marked complete (`>= Level 4`) until every discovered Ember capability is accounted for and every preserved/reimplemented/exposed capability passes verification.

---

## 1. Classification Policy (4 Required Categories)

1. **Preserve natively:** The capability must exist inside Memory Fabric core/runtime itself (`AsiMfContext`, `ASIMF002`, `memory_fabric_quant`, `memory_fabric_runtime`).
2. **Reimplement differently:** Preserve the cognitive behaviour and invariants, but implement them using Fabric-native representations, weights, or C++20/binary structures.
3. **Expose through an interface:** Belongs at the interaction, orchestration, auth, transport, or presentation layer (`memory_fabric_daemon.cpp` / HTTP / MCP / Observatory), integrated with Fabric.
4. **Intentionally exclude:** Excluded only with an explicit architectural justification (e.g., Python-only monkey-patch glue, legacy Candidate 04 opt-in harnesses superseded by consolidated FUR/LADC/ELLA, or read-only incomplete admin stubs).

> **Portable `.asi` Boundary Rule (`D-005`, 2026-12-07):** Anything transient or network-facing (`HTTP`, `MCP`, live SSE lobby presence, active sessions, Outerflow UI) belongs in the **Interface layer**. Anything the brain must still remember after moving the `.asi` file to a new machine (reflections, conflict decisions, finalized lobby decisions, lifecycle states) must be **persisted natively inside `.asi` `0x03` Fabric**.

---

## 2. Executive Parity Summary

- **Strong Native Parity Already Built (`staging/`):** Append-only slots, CAS supersession, hard room/scope gates, Ebbinghaus decay & reinforcement, zero-decay Failure bank (`V_fail`), FUR + Feedback v2 channel firewall, LADC activation/heat ODEs, ELLA spectral + RM-04 provenance/assessor independence (`M_eff = min(M_provenance, M_spectral)`), TR-CE v1/v2 contradiction energy, sparse CSR Pairing, H-MoP-LTM consolidation, out-of-band integrity audit, 15-domain `AsiMfReceipt` ring, C++20 BM25 + SHA-256 deterministic embeddings, crash-safe WAL + symlink-free byte quota guard, in-memory ACLs, volatile Lobby queue, and Observatory HTTP/SSE + capability exchange.
- **Major Missing Parity Surfaces (Blocking `G1` Closure):**
  1. Full `/v1/*` REST API + `/mcp` JSON-RPC (stdio & HTTP) + `AgentRegistry` token auth + `Session` lifecycle.
  2. `PromotionEngine` (`Automatic` / `Consensus` / `Human` / `Hybrid` policy routing) & `Conflict` triage state machine (`open -> investigating -> resolved|accepted_both|superseded`).
  3. `Lobby V2` restart-resilient SQLite working memory + `watchfiles` cross-worker SSE + durable handoff receipts (explicitly kept outside permanent `.asi` memory per `paper/lobby_v2_architecture.md`).
  4. `Orientation` (`orientation::orient` bounded lexical/relation pre-filter), `EpisodicSegmenter`, `ReflectionEngine`, computed `LifecycleState`, and `EmberConfig` TOML/policy loader.
  5. Rust `ella.rs` explicit assessment/confirmation-crossing state machine & `fur.rs` pair/group consensus deduplication (beyond slot-level numerical kernels).

---

## 3. Complete Subsystem-by-Subsystem Feature Mapping

### 3.1 `embers/core/`

| Original Module & Path | Symbols & Purpose (Source-Verified) | Dependencies | Classification | Fabric Equivalent & Current Status | Verification / Acceptance | Open Questions |
|---|---|---|---|---|---|---|
| `embers/core/record.py` | `EmberRecord`: immutable versioned node (`is_current`, `is_active`, `is_head`, `canonical_hash_payload`, `compute_content_hash`, `seal`) | `types`, `edge`, `annotation`, `integrity` | **Reimplement differently** | `AsiMfContext` slot arrays (`ASI_MF_SUB_SLOT_META`) + WAL/cold record (`Partial` — lacks rich JSON provenance fields) | Save/reload `slot_sha256` + CAS lineage parity | How much provenance text/URI belongs in `ASIMF002` vs cold/WAL? |
| `embers/core/types.py` | `RecordType`, `MemoryType`, `MemoryRoom`, `MemoryScope`, `AccessLevel`, `VerifyStatus`, `SourceType`, `ProposalStatus`, `MemoryStatus`, `PromotionMethod`, `PromotionMode`, `ConflictType`, `ConflictStatus`, `SessionStatus`, `DeprecationReason`, `EdgeType` | `enum` | **Preserve natively** | `AsiMfRoomId`, `AsiMfScopeId`, `AsiMfStageId`, `AsiMfMemoryType`, `AsiMfEllaStatus`, `ASI_MF_SLOT_*` (`Partial` — `ProposalStatus`, `PromotionMode`, `ConflictStatus`, `SessionStatus`, `EdgeType` enums incomplete) | Enum parity + invalid-value fail-closed tests | — |
| `embers/core/domain.py` | `MODEL_VERSION`, `call`, `explicit_truth`, `historical_inline_truth`, `epistemically_neutral_data`, `public_epistemic_summary` | `embers._native` | **Intentionally exclude** (PyO3 JSON-RPC wrapper; replaced by direct C11 ABI) | Direct C ABI in `memory_fabric_core.h` (`Implemented`; `public_epistemic_summary` formatter missing) | `test_rust_ember_vs_native_parity.py` | Expose `public_epistemic_summary` in daemon? |
| `embers/core/edge.py` | `EdgeRef`: typed graph edge (`is_active`, `to_dict`, `from_dict`) | `types` | **Preserve natively** | `asi_mf_set_csr_graph` (`ASI_MF_SUB_CSR_GRAPH`) (`Partial` — stores `vals` & `uint8_t edge_types`, lacks string `edge_id`/label) | CSR bounds/monotonicity + pairing tests | Keep labels in daemon metadata or `0x03`? |
| `embers/core/errors.py` | `BatchQuotaExceeded`, `StorageLimitError`, `ConcurrentModificationError` | stdlib | **Expose through an interface** | Negative return codes (`-2`, `-4..-8`) in `wal`/`core` (`Partial` — lacks unified HTTP/MCP JSON error mapper) | Error-code to HTTP/JSON status tests | — |
| `embers/core/evidence.py` | `Evidence`: sealed evidence unit (`canonical_hash_payload`, `compute_content_hash`, `seal`, `verify_integrity`) | `types`, `integrity` | **Reimplement differently** | `asi_mf_ella_observe_evidence` (`source_hash`, `parent_source_hash`, `assessor_hash`) (`Partial` — hash-only natively; URI/text metadata missing) | `test_phase_c_epistemic` RM-04 tests | Sidecar URI/text retention policy |
| `embers/core/failure.py` | `Failure`: zero-decay failure record (`normalize_approach`, `approach_fingerprint`, `is_grounded`, `seal_evidence`) | `evidence`, `integrity` | **Preserve natively** | `asi_mf_commit_failure` + `ASI_MF_SUB_FAIL_FULL` (`Partial` — vector bank done; `approach_fingerprint` string dedup missing) | Zero-decay invariant + failure inhibition test | — |
| `embers/core/feedback.py` | `FeedbackOutcome`, `FeedbackAttribution`, `FeedbackChannel`, `Feedback` | `primary_context` | **Preserve natively** | `asi_mf_fur_update(..., is_correctness_channel, ...)` (`Partial` — firewall done; structured schema/attribution missing) | Channel firewall invariance tests | — |
| `embers/core/integrity.py` | `RecordIntegrityError`, `canonical_bytes`, `content_hash` | `hashlib`, `json` | **Preserve natively** | `sha256_hash.{h,c}`, `asi_mf_bank_sha256`, `asi_mf_audit_integrity` (`Implemented` binary; canonical JSON hash missing in C++) | Tamper/truncation/bit-flip fail-closed tests | — |
| `embers/core/primary_context.py` | `validate_context` facade over Rust `domain.call("context", ...)` | `domain` | **Reimplement differently** | `d_ctx` vector + `asi_mf_csr_pairing_select` (`Missing` explicit string `primary_context` nonblank/conflict validation) | Empty/invalid context rejection test | — |
| `embers/core/proposal.py` | `MemoryProposal` (`add_evidence`, `seal_evidence`, `is_grounded`, `content_fingerprint`) | `types`, `evidence`, `integrity` | **Expose through an interface** | `ASI_MF_SLOT_COMMITTED` (`gamma==0`) + `asi_mf_promote_proposal` (`Partial` — no multi-author evidence list/fingerprint) | Proposal promotion & CAS conflict tests | — |
| `embers/core/proposal_listing.py` | `proposal_listing`: shared MCP/REST proposal DTO formatter | none | **Expose through an interface** | **Missing** in `staging/` | REST/MCP parity test | — |
| `embers/core/session.py` | `Session` (`active -> completed\|abandoned`, `is_open`, `to_record_payload`) | `types` | **Expose through an interface** | **Missing** in `staging/` (daemon only has browser observer cookie sessions) | Session lifecycle transition tests | — |
| `embers/core/agent_view.py` | `AgentView`: Python SDK scoped view (`in_session`, `write`, `propose`, `report_failure`) | `evidence`, `failure`, `proposal` | **Intentionally exclude** (Python SDK ergonomic wrapper; replaced by C ABI + HTTP/MCP daemon) | C ABI + `memory_fabric_daemon` | — | — |

### 3.2 `embers/cognitive/`

| Original Module & Path | Symbols & Purpose | Dependencies | Classification | Fabric Equivalent & Current Status | Verification / Acceptance | Open Questions |
|---|---|---|---|---|---|---|
| `cognitive/decay.py` | `DecayEngine`: exponential decay, reinforcement threshold, urgency ranking | `core.record` | **Preserve natively** | `decay_rate`, `last_accessed_ns`, `asi_mf_reinforce_slot`, `asi_mf_readout_compute_alpha` (**Implemented**) | Decay + reinforcement unit & `NB-01..10` tests | — |
| `cognitive/usefulness.py` | `UsefulnessLedger`, `UsefulnessPolicy`, `derive`, `target_key`, `canonical`, `digest` | `core.record`, `types`, `domain` | **Preserve natively** | `asi_mf_fur_update` + `ASI_MF_SUB_FUR_FULL` (**Implemented** natively; pair/group `target_key` replay ledger missing) | Rust `fur.rs` parity check | Port pair/group consensus ledger? |
| `cognitive/epistemic.py` | `EpistemicLedger`, `enable_epistemic`, `clear_verified_state`, LRU verified cache (cap 16) | `core.domain`, `record`, `usefulness` | **Preserve natively** | `asi_mf_ella_spectral_step`, `asi_mf_ella_observe_evidence`, `0x0A` (`Implemented` numerically; text assessment CRUD/LRU missing) | `test_phase_c_epistemic` + `ella.rs` parity | Port full `ella.rs` state machine to C? |
| `cognitive/feedback_dynamics.py` | `bounded_update`, `pair_weight`, `preview_memory_bias`, `activation_step` | `core.feedback` | **Preserve natively** | `asi_mf_activation_step` & `asi_mf_fur_update` (**Implemented**) | `test_rust_ember_vs_native_parity.py` | — |
| `cognitive/feedback_replay.py` | `RelevanceJournal`, `Credit`, `Dependency`, `RelevanceDecision`, `RevisionConflict` | `feedback_dynamics` | **Reimplement differently** | `asi_mf_fur_update` + `AsiMfReceipt` (`Partial` — no `RevisionConflict` replay journal) | Replay determinism test | — |
| `cognitive/feedback_durable.py` | `DurableRelevanceJournal` (legacy Candidate 04 `.ember` persistence) | `feedback_replay`, `storage.store` | **Intentionally exclude** (superseded by `ASI_MF_SUB_FUR_FULL` + WAL) | `ASI_MF_SUB_FUR_FULL` (**Implemented**) | — | — |
| `cognitive/consolidation.py` | `ConsolidationEngine`: classify, group candidates, summarize, promote to STM | `core.record`, `annotation`, `types` | **Reimplement differently** | `asi_mf_hmop_fit`, `asi_mf_hmop_ltm_query`, `ASI_MF_STAGE_*` (`Partial` — H-MoP-LTM implemented; text summarizer missing) | Consolidation lineage preservation test | Needed for text-only MCP clients? |
| `cognitive/episodic.py` | `Episode`, `EpisodicSegmenter`: surprise/boundary episodic segmentation | `core.record`, `types` | **Reimplement differently** | `ASI_MF_TYPE_EPISODIC` + `n_ep_slots` (`Missing` segmentation logic) | Episode boundary + lineage test | Drive via LADC heat/surprise? |
| `cognitive/reflection.py` | `ReflectionTrigger`, `ReflectionEngine`: generates `ReflectiveAnnotation` | `core.record`, `annotation`, `decay` | **Preserve natively** (`0x03` reflection records) / **Expose through an interface** (daemon trigger policy) | `ASI_MF_SUB_PORTABLE_STATE` (`0x0C`) `asi_mf_record_reflection` (`Partial` — persistence verified in `test_d005_portable_state`; automatic daemon trigger policy pending) | `test_d005_portable_state` PASS | — |
| `cognitive/lifecycle.py` | `LifecycleState`, `LifecycleReport`, `LifecycleEngine` | `core.record`, `decay` | **Preserve natively** (persisted lifecycle states in `0x03`) / **Expose through an interface** (read-only report DTO) | `ASI_MF_SUB_PORTABLE_STATE` (`0x0C`) `asi_mf_set_slot_lifecycle` (`Verified` — survives save/reload + tamper `-4` in `test_d005_portable_state`; read-only report DTO pending) | `test_d005_portable_state` PASS | — |

### 3.3 `embers/engine/`, `embers/storage/`, `db.py`, `db_feedback.py`, `maintenance.py`, `config.py`

| Original Module & Path | Symbols & Purpose | Dependencies | Classification | Fabric Equivalent & Current Status | Verification / Acceptance | Open Questions |
|---|---|---|---|---|---|---|
| `engine/wal.py` | `WALEntry`, `WriteAheadLog` (`PENDING`/`COMMITTED`, fsync, recovery, checkpoint) | `storage.format`, `_native` | **Preserve natively** | `mf_cpp_wal_create`, `mf_cpp_wal_admit_and_write`, `mf_cpp_wal_recover_pending_json` (`Partial` — lacks checkpoint/compaction) | Crash/restart WAL recovery test | — |
| `storage/store.py` | `PhysicalStore`, `WriteGroup`, lock, source epoch, recovery | `format`, `wal`, `record`, `integrity` | **Preserve natively** | `asi_mf_pack_asi_v2`, `load_asi_v2`, `create_cold`, `mf_cpp_wal_*` (**Implemented**) | `test_phase_a_persistence` `[PASS 1/5..5/5]` | — |
| `storage/format.py` | `encode`/`decode` msgpack/JSON codec | `json`, `msgpack` | **Intentionally exclude** (replaced by fixed-layout binary `ASIMF002` + JSONL WAL) | Binary `ASIMF002` + C++ `JsonValue` (**Implemented**) | — | — |
| `engine/writer.py` | `WriteEngine`: locked write, `expected_hash` CAS, deprecate, supersede, callbacks | `record`, `errors`, `store`, `_native` | **Preserve natively** | `asi_mf_commit_slot`, `commit_slot_deferred`, `finalize_batch`, `deprecate_slot` (**Implemented**) | CAS mismatch `-2` + append-only tests | — |
| `engine/reader.py` | `ReadEngine`: `get`, `get_current`, `get_history`, `get_at`, `get_many`, `get_namespace` | `record`, `store`, `index.master` | **Expose through an interface** | `asi_mf_get_slot_v`, `get_slot_epistemic`, `asi_mf_recall` (`Partial` — lacks `get_history` chain walker) | Supersession chain traversal test | — |
| `engine/promotion.py` | `PromotionEngine`: `Automatic`/`Consensus`/`Human`/`Hybrid` + conflict/ELLA gates | `core.types` | **Reimplement differently** | `asi_mf_promote_proposal` (`Partial` — policy engine missing) | Multi-author Consensus/Human gate tests | — |
| `embers/db.py` | `EmberDB` 128-method Python SDK monolith | all core/engine/index | **Intentionally exclude** (replaced by C core + C++20 daemon) | `MemoryFabricRuntime` (`Partial`) | — | — |
| `embers/db_feedback.py` | Legacy Candidate 04 `EmberDB` mixin | `feedback_durable` | **Intentionally exclude** | `asi_mf_fur_update` (**Implemented**) | — | — |
| `embers/maintenance.py` | `run_integrity_audit`, `recover_master_index`, `run_maintenance_cycle`, `maintenance_loop` | `record`, `format`, `_native` | **Preserve natively** | `asi_mf_audit_integrity` (`Partial` — scheduled reflect/consolidate loop & scoped diagnostics missing) | Out-of-band integrity + scheduled cycle test | — |
| `embers/config.py` | `EmberConfig` (Storage, Maintenance, Api, Lobby, Search, Evidence, Retention, Logging, Native) | `dataclasses`, `os` | **Reimplement differently** | `DaemonConfig` (`Partial` — CLI flags only; no TOML/policy loader) | Config precedence & validation tests | — |

### 3.4 `embers/index/` & `embers/query/`

| Original Module & Path | Symbols & Purpose | Dependencies | Classification | Fabric Equivalent & Current Status | Verification / Acceptance | Open Questions |
|---|---|---|---|---|---|---|
| `index/fulltext.py` | `FullTextIndex`: BM25 (`k1=1.2, b=0.75`) + `rare_identifier_hits` + `search_exact` | `_native`, `format` | **Preserve natively** | `mf_cpp_bm25_create/add_doc/search` (`Implemented`; verify `search_exact` parity) | BM25 rare-token rescue parity test | — |
| `index/graph.py` | `GraphIndex`: `neighbors`, `path`, `subgraph`, `edges`, `connected`, `degree` | `_native` | **Preserve natively** | `asi_mf_set_csr_graph`, `asi_mf_csr_pairing_select` (`Partial` — BFS `path`/`subgraph`/`neighbors` API missing) | Graph traversal & CSR parity test | — |
| `index/vector.py` | `VectorIndex`: dense cosine search + persistence | `_native`, `numpy` | **Preserve natively** | `asi_mf_recall` + `asi_mf_2bit_sketch` + `O_DIRECT` (**Implemented**) | `100k`/`1M` scale + `NB-01..10` tests | — |
| `index/timeline.py` | `TimelineIndex`: sorted timestamp `range_query`, `before`, `after` | `_native`, `bisect` | **Reimplement differently** | `enforce_bitemporal` in `asi_mf_recall` (`Partial` — no standalone timeline range query) | Bitemporal range query test | — |
| `index/master.py` | `MasterIndex`: namespace/type/tag/subject/lineage index + epoch reconciliation | `_native`, `format` | **Reimplement differently** | `ASI_MF_SUB_SLOT_META` + daemon maps (`Partial` — lacks tag/subject secondary index) | Metadata filter parity test | — |
| `query/engine.py` | `QueryEngine`: hybrid planner combining Master/Graph/Timeline/Vector/FullText | all `index/*` | **Reimplement differently** | Hybrid BM25 + `asi_mf_recall` in daemon (`Partial` — lacks structured filter/graph/timeline planner) | 715-query `benchmark/` suite | — |

### 3.5 `embers/identity/`, `embers/namespace/`, `embers/lobby/`

| Original Module & Path | Symbols & Purpose | Dependencies | Classification | Fabric Equivalent & Current Status | Verification / Acceptance | Open Questions |
|---|---|---|---|---|---|---|
| `identity/registry.py` | `AgentIdentity`, `AgentRegistry`: hashed bearer token auth persisted in `AGENTS_NS` | `record`, `types` | **Expose through an interface** | **Missing** in `staging/` | Token registration & auth rejection tests | — |
| `namespace/manager.py` | `AccessDeniedError`, `NamespaceInfo`, `NamespaceManager`: read/write/admin ACLs | `_native`, `types`, `format` | **Preserve natively** | `mf_cpp_acl_create/grant/check` (`Partial` — in-memory ACLs done; persistence & `NamespaceInfo` missing) | Unauthorized cross-namespace `-4` test | — |
| `lobby/store.py` | `LobbyStore` (V1): ephemeral board (`open`, `publish`, `corroborate`, `board`, `promote`, `close`), TTL, room gate | `config` | **Preserve natively** | `mf_cpp_lobby_create/post/count/read_json` (`Prototype` — lacks board lifecycle/TTL/corroborate/promote) | V1 lobby lifecycle + room gate tests | — |
| `lobby/context.py` | `resolve_namespace` across REST/MCP | none | **Expose through an interface** | **Missing** in `staging/` | Cross-transport namespace resolution test | — |
| `lobby/working.py` | Lobby V2 provisional working memory (live presence, draft artifacts) vs finalized lobby decisions | `sqlite3`, `types` | **Expose through an interface** (live transient drafts/presence) + **Preserve natively** (finalized lobby decisions promoted into `0x03`) | `ASI_MF_SUB_PORTABLE_STATE` (`0x0C`) `asi_mf_record_lobby_decision` (`Partial` — finalized decision persistence verified in `test_d005_portable_state`; transient Lobby V2 drafts/presence still pending) | `test_d005_portable_state` PASS | — |
| `lobby/realtime_v2.py` | Lobby V2 SSE wakeups backed by `working.py` SQLite + OS file watcher | `asyncio`, `working` | **Expose through an interface** | **Missing** in `staging/` | Cross-worker Lobby V2 SSE test | — |
| `lobby/codex_stop.py` | Opt-in Codex `Stop` CLI hook uploading redacted findings to Lobby V2 | `urllib.request` | **Intentionally exclude** (external harness CLI hook) | N/A | — | — |

### 3.6 `embers/integration/`, `embers/api/`, `embers/mcp/`

| Original Module(s) | Purpose | Classification | Fabric Equivalent & Current Status |
|---|---|---|---|
| `integration/batch_write.py`, `consolidated.py`, `pairing.py`, `write_observation.py`, `embeddings.py`, `observation_journal.py` | Batch write + quota, LADC+FUR+Pairing recall, SHA-256 embeddings, durable non-learning receipts | **Preserve natively** / **Reimplement differently** | **Implemented** in `memory_fabric_core.c` + `memory_fabric_runtime.cpp` |
| `integration/observation_session.py`, `observation_stream.py`, `research_observer.py`, `visualizer_access.py`, `api/observer_routes.py`, `usefulness_routes.py`, `observer_build.py` | Observatory HTML, capability tokens, HttpOnly cookies, read-only SSE `/stream` | **Expose through an interface** | **Implemented** in `memory_fabric_daemon.cpp` (`/observe`, `/v1/observer/*`, `/v1/visualizer/*`) |
| `integration/memory_protocol.py`, `conflict_protocol.py`, `context.py`, `orientation.py`, `usefulness_service.py` | `remember`/`recall`/`orient`, conflict triage & persisted conflict decisions, context builder, FUR snapshots | **Preserve natively** (conflict decisions in `0x03`) + **Expose through an interface** (protocol/orient/context endpoints) | `Partial / Missing` (`asi_mf_trce_conflict_v2` & `asi_mf_fur_update` exist; persisted conflict decisions in `0x03` + HTTP/MCP triage endpoints missing) |
| `integration/{candidate_recall,conflict_policy,feedback_service,lifecycle_bind,research_schema,server_memory}.py`, `api_cli.py`, `experimental_server.py` | Legacy Candidate 04 adapters, Python monkey-patch helpers, Uvicorn entrypoints | **Intentionally exclude** | Superseded by native C/C++20 daemon |
| `api/control.py` | Incomplete read-only Control Center (`403` on writes) | **Intentionally exclude** | Gated until human authority model exists |
| `api/{v1,feedback_routes,http_parity,lobby_v2,research_routes,session_gate,mcp_http}.py` + `embers/mcp/*.py` | Full `/v1/*` REST API, `/mcp` JSON-RPC (stdio & HTTP), session auth middleware, Lobby V2 API, MCP tool surfaces | **Expose through an interface** | **Missing** in `staging/` (daemon only exposes `/v1/memory/batch-commit` + `/v1/staged/*` + Observatory) |

### 3.7 `rust/ember_core/src/` & `benchmark/`

| Original Module | Purpose | Classification | Fabric Equivalent & Current Status |
|---|---|---|---|
| `domain/dynamics.rs` | Activation ODE (`step`), `admit`, `validate_config` (strong-cue recovery) | **Preserve natively** | `asi_mf_activation_step`, `asi_mf_ladc_step` (`Partial` — `validate_config`/`admit` budget wrapper missing) |
| `domain/ella.rs` | ELLA V1 reference reduction, union-find hard groups, `assessment`/`confirm`/`resolve`/`withdraw` state machine | **Preserve natively** | `asi_mf_ella_spectral_step`, `asi_mf_ella_observe_evidence` (`Partial` — state machine missing) |
| `domain/fur.rs` | `memory`/`pair`/`group` FUR derivation & cluster-window deduplication | **Preserve natively** | `asi_mf_fur_update` (`Partial` — `pair`/`group` dedup missing) |
| `domain/orientation.rs` | Deterministic lexical + relation orientation (`limits`, `orient`) | **Expose through an interface** | **Missing** in `staging/` |
| `domain/pairing.rs` & `quota.rs` | Pairing V1 one-hop CSR selection & symlink-free recursive byte quota | **Preserve natively** | `asi_mf_csr_pairing_select`, `mf_cpp_wal_*` (**Implemented**) |
| `lib.rs` | PyO3 JSON-RPC bindings, graph CRUD/BFS, transition validators | **Reimplement differently** | `memory_fabric_core.c` + `runtime.cpp` (`Partial` — BFS & transition validators missing) |
| `benchmark/` (`adapters/*`, `dataset/*`) | 5,000-memory / 715-query benchmark suite across 8 query types (`EmberRestAdapter`, `EmberMcpAdapter`) | **Expose through an interface** | **Missing** in `staging/` (blocked on `/v1/*` & `/mcp` endpoints in daemon) |
