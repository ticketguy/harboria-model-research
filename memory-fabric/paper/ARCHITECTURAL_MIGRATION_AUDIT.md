# Architectural Migration Audit: Original Ember (Layer 1) $\to$ Memory Fabric (Layer 2) $\to$ ASI Native Runtime

> **Audit Purpose:** Replace inflated "full parity / `18/18 PASS`" framing with an exact, code-verified assessment of how much of **Ember's Diaries (`codex/ember-split-feedback-candidate04`)** actually lives in neural weight-space representations, executes through mathematical weight-space operators, runs natively inside the ASI runtime, and has been verified by differential equivalence testing against compiled original Ember (`embers._native`).
> **Method:** Every claim below is verified directly against source code in `embers-diaries/`, `memory-fabric/src/*.py`, `memory-fabric/experiments/*.py`, and `lila/source/engine/experiments/acna/asi_orchestrator.c`. Zero claims are inferred from class names, docstrings, or Python unit test counts.

---

## 1. Honest Status Taxonomy & Representation Principle

A Python class named `Neural*` that stores records in a Python `dict` and evaluates rules in Python `for` loops proves **Python behavioral imitation**, not a neural-weight architecture. Every subsystem in this program must therefore be tracked under **six orthogonal statuses**:

| Status Dimension | Meaning | What Counts as `YES` |
|---|---|---|
| **1. `SPECIFICATION_PARITY`** | Original Ember semantics, edge cases, and invariants are audited and accurately documented | Verified directly from original Python/Rust source (`embers-diaries`) |
| **2. `BEHAVIORAL_PARITY`** | Standalone Python implementation passes targeted behavioral tests | Python tests pass (establishes Python logic only — **not** neural weights or ASI) |
| **3. `WEIGHT_REPRESENTATION`** | Authoritative memory state resides in mathematical weight banks, sparse operators, or structured auxiliary state tensors — not Python dicts | Authoritative state stored in `(K, V)`, sparse matrix `P_C`, dense/structured tensors, or `.asi` binary memory sections (`PARTIAL` if split between arrays and dicts) |
| **4. `WEIGHT_EXECUTION`** | Operations execute inside the unified runtime via weight-space/matrix/tensor mathematics rather than Python dict iteration or isolated benchmark classes | Integrated into the runtime retrieval/update path via vectorized/matrix operators (`STANDALONE_ONLY` if an operator exists in `memory_fabric_v2.py` but is **not wired** into `MemoryFabric`/`CompleteMemoryFabric`) |
| **5. `NATIVE_ASI_EXECUTION`** | Compiled C/Rust kernels operating on `.asi` memory sections and integrated into Lila's native ASI runtime | Executed in compiled native code inside ASI (`PROTOTYPE_C` if present only in `exp09`/`asi_orchestrator.c` via `ctypes` outside production Lila ASI) |
| **6. `VERIFIED_EQUIVALENCE`** | Automated differential testing compares compiled original Ember (`embers._native` + Python) vs. native Layer-2 / ASI on identical trace inputs | Side-by-side execution against compiled `embers._native` under shared workloads (currently **`NO`** across the board because `embers._native` is unbuilt in `.venv`) |

### Representation Nuance (No Forced Dense Matrices)
Not all state belongs inside a dense weight matrix $W \in \mathbb{R}^{d \times d}$:
- **Deterministic control plane** (SHA-256 content hashes, CAS head pointers, WAL records, namespace ACLs, capability tokens, session versions, external observation journals, physical integrity audit reports) is legitimately control-plane infrastructure.
- **Memory architecture state** (associative keys/values, rooms, Ebbinghaus confidence/decay scalars, failure bank, conflict energy, ELLA evidence covariance & truth state, FUR `(U, W, N_eff)`, LADC Heat `H`, contextual pairing edges `P_C`, consolidation trees `H-MoP-LTM`, episode centroids, working-memory staging) *must* use the mathematically appropriate structured neural representation (dense banks, sparse CSR adjacency operators, vectorized auxiliary state tensors, streaming covariance tensors, hierarchical centroid trees) rather than Python dictionaries.

---

## 2. Deliverable A — Complete Architectural Coverage Matrix (All 23 Ember Subsystems)

Inspecting the full `embers-diaries/` tree (`embers/` and `rust/ember_core/`) identifies **23 distinct Layer-1 subsystems** (5 of which were omitted from the previous `18/18` list):

| # | Ember Capability | Spec | Behav (Py) | Weight Rep | Weight Exec | Native ASI | Verif Equiv | Summary Classification |
|---|---|---|---|---|---|---|---|---|
| `01` | Append-Only Store, SHA-256, CAS, Supersession, Rollback | YES | YES | PARTIAL | PARTIAL | NO | NO | `(K,V)` weight-resident; sidecars (`superseded_by`, `deprecated_at`) in Python dicts |
| `02` | Disk WAL, Atomic `.ember` Binary Format & Quotas | **NO** | **NO** | N/A (`CONTROL_PLANE`) | N/A | **NO** | **NO** | **Previously omitted**; no Layer-2 persistent `.asi`/WAL engine or quota enforcer |
| `03` | Bi-Temporal Validity (`valid_from`/`until`) & `MemoryScope` | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** | **Previously omitted**; `MemoryFabricWeightBank` lacks `valid_from`/`valid_until` & `TASK/AGENT/LILACORE` tree |
| `04` | Hard Room Isolation (`PERSONAL\|PROJECT\|TASK\|UNSCOPED`) | YES | YES | PARTIAL | YES | PROTOTYPE_C | NO | `float64` pre-softmax `-\infty` mask in Py (`recall`) and C (`asi_room_masked_recall`) |
| `05` | Ebbinghaus Read-Time Decay + Spaced Repetition | YES | YES | NO (dicts) | PARTIAL | PARTIAL (bias arg) | NO | Access counters/timestamps live in Python dicts; scalar bias injected into softmax |
| `06` | Zero-Decay `FAILURE` Inhibitory Bank | YES | YES | YES (`K_fail,V_fail`) | YES | NO | NO | Vectorized cosine inhibition in Python; missing C kernel in `asi_orchestrator.c` |
| `07` | Semantic Conflict Engine & Mode Separation | YES | YES | PARTIAL | PARTIAL (`TR-CE` standalone) | NO | NO | `MemoryFabric` uses raw cosine + Python dict; **`TR-CE` in `v2` is NOT wired in** |
| `08` | Proposal Staging ($\gamma=0$) + `PromotionPolicy` | YES | YES | NO (dicts) | NO | NO | NO | `ProposalRecord` objects sit in Python dict `self.proposals`; no masked rows in `(K,V)` |
| `09` | ELLA Epistemic Ledger (`ella.rs`, `epistemic.py`) | YES | YES | NO (`S-ELLA` standalone) | NO (`S-ELLA` standalone) | NO | NO | `NeuralELLALedger` is 100% Python Union-Find over dicts; **`S-ELLA-Stream` in `v2` is disconnected** |
| `10` | FUR Usefulness $U, W, N_{\text{eff}}$ + Truth Firewall (`fur.rs`) | YES | YES | NO (dicts) | NO | NO | NO | `NeuralFURTensor` is pure Python dicts (`reports`, `experiences`); not in vectorized tensor or C |
| `11` | Feedback v2 Split Channels & `RelevanceJournal` Replay | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** | **Previously omitted** (`CORRECTNESS` vs `RELEVANCE`, 10 outcomes, bounded `Credit` fold) |
| `12` | LADC Heat ($H=A$) ODE, Strong-Cue Recovery, Latent Probe | YES | YES | PARTIAL | PARTIAL (`EVT` standalone) | PROTOTYPE_C | NO | Scalar `step`/`batch` ODE runs in Py + C `asi_ladc_heat_step`; **`EVTCalibratedLADC` & `HeatGatedRetriever` disconnected** |
| `13` | Pairing Matrix V1 (1-hop contextual edges) | YES | YES | NO (`P_C` standalone) | NO (`P_C` standalone) | PROTOTYPE_C | NO | `NeuralPairingMatrixV1` loops Python dicts; **`BilinearPairingOperator` in `v2` disconnected**; C `asi_pairing_select` drops SHA-256 tie-break & budget |
| `14` | Consolidation / LTM + 3-Stage Routing | PARTIAL | PARTIAL | PARTIAL (`MoP`/`H-MoP` standalone) | PARTIAL | NO | NO | Single `W_ltm` matrix in `MemoryFabric`; **`MoP-LTM`/`H-MoP-LTM` disconnected**; missing `Sensory->STM->LTM` router |
| `15` | Multi-Model Indexing (BM25/Graph/Timeline/Vec) & `ContextBuilder` | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** | **Previously omitted**; no BM25 index or `ContextBuilder` token-budget serializer |
| `16` | Computed Lifecycle Classifier (`lifecycle.py`) | YES | YES | NO | NO | NO | NO | Pure Python `if/elif` wrapper over dict lookups |
| `17` | Episodic Segmentation (`episodic.py`) | YES | YES | NO (computed `centroid_key`) | NO | NO | NO | Pure Python chronological loop computing `centroid_key` post-hoc |
| `18` | Metacognitive Reflection Engine (`reflection.py`) | YES | YES | NO | NO | NO | NO | Pure Python loop generating string templates in Python list |
| `19` | Sessions, Identity Registry, Namespace ACLs, `AgentView`, `audit_write` | YES | YES | N/A (`CONTROL_PLANE`) | NO (Python) | NO | NO | Control-plane logic in Python dicts; not bound to ASI execution identity/store |
| `20` | Context Orientation (`orientation.rs`, Contract 02) | YES | YES | NO | NO | NO | NO | Pure Python regex tokenization + dict grouping in `memory_fabric_complete.py` |
| `21` | Lobby V1 (Volatile) & Lobby V2 (`working.py`, `realtime_v2.py`) | YES | YES | NO | NO | NO | NO | Pure Python in-RAM dicts (`LobbyV2Bank`); zero SQLite/cross-worker `.signal` persistence or weight scratchpad |
| `22` | Independent Physical Integrity Audit & Maintenance Loop | YES | YES | PARTIAL | NO | NO | NO | Python scanner checking in-RAM `(K,V)` SHA-256 hashes (not out-of-band `.asi` disk scanner; no `recover_master_index`) |
| `23` | Observation Infrastructure (`write_observation`, `/observe`, SSE) | YES | LIVE_EVENT_OBS | N/A (`EXTERNAL`) | N/A | NO (mocked in demo) | NO | Real unmodified UI + HTTP/SSE bridge over Python Layer-2; only 5/15 runtime domains emit receipts |

---

### Detailed 9-Field Technical Breakdown per Subsystem

*(Fields: **1.** Original Ember Source, **2.** Exact Semantics & Invariants, **3.** Current Layer-2 Adapter, **4.** Authoritative State Location, **5.** Representation Type, **6.** Execution Mechanism, **7.** ASI Connection, **8.** What Remains Unimplemented, **9.** Equivalence Experiment Needed.)*

#### `01` Append-Only Store, SHA-256 Seals, CAS & Supersession
1. **Original:** `embers/core/{record,integrity}.py`, `embers/engine/{writer,reader}.py`, `rust/ember_core/src/lib.rs`
2. **Invariants:** Recursive canonical UTF-8 JSON (rejects `NaN`/`Inf`), SHA-256 seal covering record + non-default provenance, append-only immutability, `expected_hash` CAS at lineage head, sidecar `superseded`/`deprecated`, non-destructive `get_history()` & temporal rollback.
3. **Current:** `src/memory_fabric.py` (`MemoryFabricWeightBank`, `sha256_canonical`, `write`, `update`, `deprecate`, `get_history`).
4. **State Location:** Arrays `self.K`, `self.V` (floats) + Python list/dicts `slots`, `id_to_idx`, `superseded_by`, `deprecated_at`.
5. **Representation:** **Hybrid** — vectors in contiguous `float64` weight rows (`K, V`); sidecars & metadata in Python dicts.
6. **Execution:** Copy-on-grow prefix preservation on `write/update` + Python sidecar dict lookups (`active_indices_at`).
7. **ASI:** `.asi` section type `5` (`MEMORY_FABRIC`) in `exp09` packed raw `K.tobytes() + V.tobytes()`, but `asi_orchestrator.c` only reads `K, V` in `asi_room_masked_recall`; CAS/supersession/SHA-256 do not exist in C.
8. **Remaining:** Native `.asi` binary table format for `MemoryFabric` slot headers, SHA-256 in C, supersession/deprecation bitmasks in contiguous arrays, on-disk append-only persistence.
9. **Equivalence Experiment:** Replay identical write/update/CAS-race/supersede/deprecate/rollback sequence against compiled `embers._native` + Python and native ASI, asserting identical surviving IDs, CAS failures, and SHA-256 lineage chains.

#### `02` Disk WAL, Atomic `.ember` Persistence & Storage Quotas *(Omitted Previously)*
1. **Original:** `embers/engine/wal.py`, `embers/storage/{store,format}.py`, `rust/ember_core/src/quota.rs`
2. **Invariants:** WAL `PENDING -> write -> COMMITTED` with `fsync`, crash recovery replay, file lock, hard per-namespace/global storage quotas enforced in Rust (`quota.rs`).
3. **Current:** **None** (all Layer-2 `MemoryFabric` state is volatile in-RAM NumPy arrays, lost on process exit; only observer capability/receipt sidecars touch disk).
4. **State Location:** Does not exist.
5. **Representation / Execution / ASI:** None / None / None.
6. **Remaining:** Persistent append-only `.asi` memory-section writer/reader with crash-safe WAL/atomic swap and quota enforcement.
7. **Equivalence Experiment:** Kill writer mid-transaction under quota limit in both original Ember and Layer-2/ASI; verify identical committed state recovery and quota enforcement error codes.

#### `03` Bi-Temporal Validity (`valid_from`, `valid_until`) & `MemoryScope` *(Omitted Previously)*
1. **Original:** `embers/core/record.py`, `embers/core/types.py`, `embers/engine/reader.py`
2. **Invariants:** Dual time axes (transaction time `created_at` vs. valid world time `valid_from..valid_until`), plus structural tree level `MemoryScope ∈ {TASK, AGENT, LILACORE}` orthogonal to `MemoryRoom`.
3. **Current:** **None** (`WeightSlotMetadata` has `created_at_hours` and `room`, missing `valid_from`, `valid_until`, and `MemoryScope`).
4. **State Location / Representation / Execution / ASI:** Unimplemented.
5. **Remaining:** Add bi-temporal validity interval tensor `(valid_from, valid_until)` masked pre-softmax in retrieval + orthogonal `MemoryScope` axis.
6. **Equivalence Experiment:** Query records with overlapping valid windows and mixed `MemoryScope`/`MemoryRoom` combinations in original Ember vs. Layer-2.

#### `04` Hard Room Isolation (`PERSONAL | PROJECT | TASK | UNSCOPED`)
1. **Original:** `embers/core/types.py`, `embers/integration/memory_protocol.py`
2. **Invariants:** Room is stored on write and never inferred from text; `UNSCOPED` never leaks into `PERSONAL` or `PROJECT`; zero cross-room recall bleed.
3. **Current:** `src/memory_fabric.py` (`MemoryRoom`, `MemoryFabricWeightBank.recall(room=...)`).
4. **State Location:** `WeightSlotMetadata.room` (Python objects); translated to `int32 slot_rooms[]` on C call.
5. **Representation:** Python enum per slot (needs contiguous `int8`/`uint8` room-ID tensor in weight bank).
6. **Execution:** Pre-softmax `-\infty` mask in Python (`recall`) AND native C (`asi_room_masked_recall` lines 277-281).
7. **ASI:** `asi_room_masked_recall` compiled in `libasi_orch.so` (tested in `EXP-09` via `ctypes`), but does not check `UNSCOPED` promotion policy or supersession/deprecation masks.
8. **Remaining:** Contiguous `room_ids` + `active_mask` tensors inside `.asi` Section 5 + zero-allocation C execution in Lila runtime.
9. **Equivalence Experiment:** Adversarial identical-key high-confidence cross-room traps (`PERSONAL` vs `PROJECT` vs `UNSCOPED`) executed identically in Ember and ASI C.

#### `05` Ebbinghaus Read-Time Decay + Spaced Repetition
1. **Original:** `embers/cognitive/decay.py`, `embers/config.py`
2. **Invariants:** $\lambda_{\text{eff}} = \lambda_0 / (1 + \eta n)$, $c_{\text{eff}} = \max(c_{\min}, c_0 e^{-\lambda_{\text{eff}} \Delta t})$, short-circuit if $\lambda_0 \le 0$, pure read-time calculation (`sidecars/access/{id}.access`).
3. **Current:** `src/memory_fabric.py` (`effective_confidence`, `access_count`, `last_accessed_hours`).
4. **State Location:** `c_0, decay_rate` in Python `WeightSlotMetadata`; `access_count, last_accessed_hours` in Python dicts.
5. **Representation:** Python objects/dicts (NOT yet contiguous `float64`/`int32` auxiliary state tensors).
6. **Execution:** Scalar Python loop per allowed slot computing `math.log(eff)` before passing `decay_bias` to NumPy/C.
7. **ASI:** `asi_room_masked_recall` accepts a precomputed `const double *decay_bias` pointer computed in Python — it does **not** compute Ebbinghaus decay in C.
8. **Remaining:** Vectorized auxiliary tensors `(c_0, decay_rate, access_count, last_accessed)` + C/ASI Ebbinghaus kernel.
9. **Equivalence Experiment:** Multi-clock access reinforcement + `10,000h` decay comparison between `DecayEngine` and native ASI kernel.

#### `06` Zero-Decay `FAILURE` Inhibitory Bank
1. **Original:** `embers/core/failure.py`, `embers/db.py` (`report_failure`, `promote_failure`)
2. **Invariants:** Deduped by `SHA256({namespace, normalize(approach)})`, $\lambda = 0$ permanently, linkable to `Evidence`, promotable (`promoted_to`) into durable `Proposal`.
3. **Current:** `src/memory_fabric.py` (`K_fail, V_fail, failure_meta, failure_fingerprints, report_failure, check_failure_inhibition`).
4. **State Location:** `K_fail`, `V_fail` float64 matrices + Python dedup dict/list.
5. **Representation:** Weight-resident key/value bank (`K_fail, V_fail`) + Python metadata.
6. **Execution:** Vectorized NumPy cosine similarity `(K_fail @ q) / ...`; `promote_failure()` is missing in Layer-2.
7. **ASI:** **No C kernel exists in `asi_orchestrator.c`** (`EXP-09` Scenario 5 called Python `mf.bank.check_failure_inhibition()`!).
8. **Remaining:** Native ASI C kernel for pre-action failure inhibition, `.asi` Failure section, and `promote_failure` link.
9. **Equivalence Experiment:** Side-by-side normalization + deduplication + `10,000h` persistence + promotion link test vs original Ember.

#### `07` Semantic Conflict Engine & Mode Separation
1. **Original:** `embers/core/conflict.py`, `embers/integration/conflict_{policy,protocol}.py`, `rust/ember_core/src/lib.rs` (`validate_conflict_transition`)
2. **Invariants:** Hinting vs explicit `map_conflict()`, canonical `memory_a < memory_b`, transition FSM, `winner_id` only for `RESOLVED`, never deletes either memory.
3. **Current:** `src/memory_fabric.py` (`map_conflict`, `resolve_conflict`, conflict gate in `recall`) + standalone `TopicResidualConflictEnergy` (`TR-CE`) in `src/memory_fabric_v2.py`.
4. **State Location:** Python dict `bank.conflicts`.
5. **Representation:** Python dict for FSM state; **standalone `TR-CE` operator computes SVD residual conflict in vector space**.
6. **Execution:** **Split/Disconnected!** Runtime `bank.recall()` uses raw `cos(v_a, v_b) < 0.35` instead of `TR-CE`; `TR-CE` is only called directly in standalone benchmarks (`BD-02`, `Suite B`, `EXP-09` Scenario 5 manual helper).
7. **ASI:** No C conflict-energy kernel or conflict-FSM table in `asi_orchestrator.c`.
8. **Remaining:** Wire `TR-CE` directly into unified `MemoryFabric` recall + port `TR-CE` & conflict mode separation to C/ASI + implement `conflict_hints` cleanly.
9. **Equivalence Experiment:** Real neural claims (contradictions vs compatible elaborations vs paraphrases) routed through full Ember + native ASI pipeline vs standalone checks.

#### `08` Proposal Staging ($\gamma=0$) + `PromotionPolicy`
1. **Original:** `embers/core/proposal.py`, `embers/engine/promotion.py`
2. **Invariants:** Staging isolated from recall, `reject()` supersedes proposal cleanly, admission (`PROMOTE | HOLD | REJECT`) via `{AUTOMATIC, CONSENSUS, HUMAN, HYBRID}` strictly distinct from ELLA `VERIFIED`.
3. **Current:** `src/memory_fabric.py` (`ProposalRecord`, `PromotionPolicy`, `evaluate_promotion`).
4. **State Location:** Python dict `self.proposals`.
5. **Representation:** Pure Python dataclass dict (keys/values are NOT staged inside masked `(K, V)` with $\gamma=0$ attention gate).
6. **Execution:** Pure Python rule evaluation; `reject()` method is missing (`evaluate_promotion` omits explicit `REJECT` supersession flow).
7. **ASI:** None (`EXP-09` Scenario 6 ran `evaluate_promotion` in Python).
8. **Remaining:** Masked staging buffer inside `(K, V)` with gate $\gamma_i = 0$ + native promotion gate + `reject()`.
9. **Equivalence Experiment:** Run `AUTOMATIC / CONSENSUS / HUMAN / HYBRID` + rejection + conflict hold side-by-side against `embers.engine.promotion.PromotionEngine`.

#### `09` ELLA Epistemic Ledger (`ella.rs`, `epistemic.py`)
1. **Original:** `rust/ember_core/src/domain/ella.rs`, `embers/cognitive/epistemic.py`
2. **Invariants:** Union-Find hard/soft collapse, invalidation, conservative `min` unit mass, dual-assessor threshold confirmation (`requires_confirmation`, `confirmation_disagreement`), `DISPUTED` conflict overlay, capacity-neutral readouts, `hard_groups` merge/split.
3. **Current:** `src/memory_fabric.py` (`NeuralELLALedger`) + standalone `SchurSpectralELLA` (`S-ELLA`, `S-ELLA-H`, `S-ELLA-Stream`) in `src/memory_fabric_v2.py`.
4. **State Location:** Passed-in Python lists of dicts (`evidence`, `assessments`); `S-ELLA-Stream` maintains covariance $C_2 \in \mathbb{R}^{d \times d}$ only during standalone calls.
5. **Representation:** Python dict lists (`NeuralELLALedger`); **standalone weight-space spectral covariance (`C_2`) in `v2` is NOT stored or updated in `MemoryFabric`**.
6. **Execution:** `NeuralELLALedger.project()` executes 100% Python Union-Find + loops; `SchurSpectralELLA` is disconnected (`BEHAVIORAL_PARITY = YES`, integrated `WEIGHT_EXECUTION = NO`).
7. **ASI:** None in `asi_orchestrator.c`.
8. **Remaining:** Persistent per-target streaming evidence covariance $C_2$ + unit ledger state integrated with `MemoryFabric` + native C/ASI ELLA kernel (`hard_groups` + `S-ELLA-Stream` paraphrase discount + confirmation gate).
9. **Equivalence Experiment:** Identical discrete dependency/confirmation traces vs Rust `ella::project`, plus unlinked paraphrase robustness comparison.

#### `10` FUR Split-Feedback Usefulness $U, W, N_{\text{eff}}$ + Truth Firewall
1. **Original:** `rust/ember_core/src/domain/fur.rs`, `embers/cognitive/usefulness.py`, `embers/integration/usefulness_service.py`
2. **Invariants:** Exact Beta-Binomial posterior $U, W, N_{\text{eff}}$, asymmetric severities ($w_{\text{mislead}} > w_{\text{irrel}}$), attested identity & temporal window clustering, `resolve`/`merge`/`split`, exact Truth Firewall.
3. **Current:** `src/memory_fabric.py` (`NeuralFURTensor`).
4. **State Location:** Python dicts `self.reports`, `self.experiences`, deriving `states` on demand.
5. **Representation:** Pure Python dicts/sets (not stored as vectorized context-keyed auxiliary state tensors `(P, N_eff, U, W)`).
6. **Execution:** Pure Python folding over active experience dicts.
7. **ASI:** None (`asi_orchestrator.c` receives precomputed `double *U` from Python).
8. **Remaining:** Contiguous contextual `(P, N_eff, U, W)` auxiliary state tensors + vectorized update/fold kernel in ASI C (keep attested clustering/identity rules as deterministic control plane feeding the tensor fold).
9. **Equivalence Experiment:** Full FUR trace (duplicate floods, `merge`, `split`, `resolve`, asymmetric severities, Truth Firewall) vs compiled Rust `fur.rs`.

#### `11` Feedback v2 Split Channels & `RelevanceJournal` Replay *(Omitted Previously)*
1. **Original:** `embers/core/feedback.py`, `embers/cognitive/{feedback_durable,feedback_dynamics,feedback_replay}.py`
2. **Invariants:** Strict separation `FeedbackChannel.RELEVANCE` vs `FeedbackChannel.CORRECTNESS` (10 `FeedbackOutcome`, 6 `FeedbackAttribution`), symmetric activation dynamics variant, bounded `RelevanceJournal` replay of immutable `Credit` tuples ($\sum |c| \le 1$, `b = clip(b + r*c, -1, 1)`).
3. **Current:** **Unimplemented** in Layer-2 (only FUR feedback types exist; schema v2 `Feedback`, `RelevanceDecision`, and bounded `Credit` replay journal are missing).
4. **State Location / Representation / Execution / ASI:** None.
5. **Remaining:** Map bounded `Credit` tuples onto contextual bias tensor / sparse replay operator + enforce `RELEVANCE` vs `CORRECTNESS` channel firewall in ASI.
6. **Equivalence Experiment:** Compare bounded `RelevanceJournal` replay (`accept`/`retract`/dependency ordering) against `embers/cognitive/feedback_replay.py`.

#### `12` LADC Heat ($H=A$) ODE, Strong-Cue Recovery & Latent Probe
1. **Original:** `rust/ember_core/src/domain/dynamics.rs`, `embers/integration/{consolidated,candidate_recall}.py`
2. **Invariants:** Explicit ODE step `H(t+dt)`, validation bound $\alpha < \alpha_{\text{limit}}$, $Q=0$ passive cooling, `admit()` ordering by $Q' \cdot H$, rotating latent probe, strict token/result caps.
3. **Current:** `src/memory_fabric.py` (`NeuralLADCHeatEngine`) + standalone `EVTCalibratedLADC` (`EVT-Universal`) & `HeatGatedRetriever` in `src/memory_fabric_v2.py`.
4. **State Location:** `MemoryFabric.activation_states` Python dict (`ctx -> rid -> state`); **C `asi_ladc_heat_step`** computes vector ODE step on contiguous `float64*`; `EVT-Universal` is standalone.
5. **Representation:** Auxiliary dynamical state (scalar floats inside Python dicts today instead of contiguous `(ctx, memory)` float64 tensor).
6. **Execution:** ODE step executes in C/Python vector loop (`PROTOTYPE_C` for step), **but** `EVTCalibratedLADC` cue calibration, `HeatGatedRetriever` readout scaling, `admit()` sorting, and rotating latent probe run only in Python (or standalone in `v2`).
7. **ASI:** `asi_ladc_heat_step` in `asi_orchestrator.c` matches Python/Rust to `1.11e-16`; lacks `validate_config`, `EVT-Universal`, `admit()`, and latent anti-starvation in C.
8. **Remaining:** Wire `EVT-Universal` + `HeatGatedRetriever` into `MemoryFabric` and compile full LADC (EVT + ODE + `admit` + latent rotation) into ASI C.
9. **Equivalence Experiment:** Exact ODE trajectories vs `dynamics.rs`, plus EVT + `HeatGatedRetriever` accuracy at $N=2048\dots 10^{11}$ vs uncalibrated LADC.

#### `13` Pairing Matrix V1 (1-Hop Contextual Edges)
1. **Original:** `rust/ember_core/src/domain/pairing.rs`, `embers/integration/pairing.py`
2. **Invariants:** 1-hop strictly from `direct_ids[0]`, exact `primary_context` matching (distinguishing absent key vs explicit `None`), `W > w0`, $\ge 1$ accepted positive experience, `SHA-256` tie-break, post-admission leftover capacity check (never evicts direct hits).
3. **Current:** `src/memory_fabric.py` (`NeuralPairingMatrixV1`), standalone dense `BilinearPairingOperator` in `src/memory_fabric_v2.py`, and C `asi_pairing_select` in `asi_orchestrator.c`.
4. **State Location:** Edges in Python list `bank.edges`, weights in `fur.experiences`; `BilinearPairingOperator` builds `P_by_ctx` only when manually instantiated.
5. **Representation:** Python dict lists in active `MemoryFabric`; dense `(N x N)` `P_C` in standalone `v2` (note: dense $N^2$ won't scale to $N=10^6+$ without sparse CSR!).
6. **Execution:** Active `MemoryFabric.research_recall()` still calls Python loop `NeuralPairingMatrixV1.select`; `BilinearPairingOperator` is disconnected; C `asi_pairing_select` implements dense row argmax (`e_p @ P_C * m_direct`) but omits `SHA-256` tie-breaking, `accepted` check, and post-admission token budget.
7. **ASI:** `asi_pairing_select` in `libasi_orch.so` (dense toy prototype).
8. **Remaining:** Sparse CSR contextual matrix $P_C$ wired into `MemoryFabric` + native ASI kernel preserving exact `SHA-256` tie-break, `None` vs absent distinction, and post-admission budget gate.
9. **Equivalence Experiment:** Tie-break, missing-vs-`None` context, tight-budget zero-eviction, and zero direct-interference parity test vs `pairing.rs`.

#### `14` Consolidation / LTM + 3-Stage Routing (`Sensory -> STM -> LTM`)
1. **Original:** `embers/cognitive/consolidation.py`
2. **Invariants:** Excludes `REFLECTIVE`; routes records to `sensory | short_term | long_term`; clusters by first-3 tags or 1h window; leaves source records immutable; emits consolidated summary with weighted confidence `+0.1` and reduced decay rate.
3. **Current:** `src/memory_fabric.py` (`consolidate_ltm` single Ridge `W_ltm`) + standalone `MixtureOfProjectorsLTM` (`MoP-LTM`) & `HierarchicalMoPLTM` (`H-MoP-LTM`) in `src/memory_fabric_v2.py`.
4. **State Location:** Single `self.W_ltm` on `MemoryFabricWeightBank`; hierarchical clusters in standalone `H-MoP-LTM` objects.
5. **Representation:** Genuine weight matrices (`W_ltm` / tree of Ridge leaf projectors + spherical centroids in `v2`).
6. **Execution:** Single Ridge matrix executes in `MemoryFabric`, **but** breaks past $N > d$ without `H-MoP-LTM` (which is standalone in `v2`); AND the 3-stage `Sensory -> STM -> LTM` routing + creation of consolidated durable slot are absent from `MemoryFabric`.
7. **ASI:** Not in `asi_orchestrator.c` (C has no Ridge projector or `H-MoP-LTM` tree traversal kernel).
8. **Remaining:** Integrate `H-MoP-LTM` + 3-stage routing into `MemoryFabric` and add native C tree-routing kernel for ASI.
9. **Equivalence Experiment:** Compare 3-stage routing + immutable source preservation + consolidated retrieval accuracy vs `embers/cognitive/consolidation.py`.

#### `15` Multi-Model Indexing & `ContextBuilder` *(Omitted Previously)*
1. **Original:** `embers/index/{master,graph,timeline,vector,fulltext}.py`, `embers/integration/context.py`, `memory_protocol.py` (`recall()`)
2. **Invariants:** 5 synchronized indexes (`Master`, `Graph` Rust-backed BFS/shortest-path, `Timeline` bisect, `Vector`, `FullText` BM25 `k1=1.2, b=0.75`), normalized composite vector+BM25+decay scoring, `ContextBuilder` (`4096` token budget, text/message/JSON serialization using `epistemically_neutral_data`).
3. **Current:** Only flat key cosine + `id_to_idx` in `MemoryFabric`. BM25 `FullTextIndex`, multi-hop `GraphIndex` shortest-path/subgraph, bisect `TimelineIndex`, composite hybrid ranker, and `ContextBuilder` do not exist in Layer-2.
4. **State Location / Representation / Execution / ASI:** Unimplemented.
5. **Remaining:** Build sparse graph adjacency operators + hybrid sparse-lexical/dense-vector retriever + `ContextBuilder` serializer enforcing epistemic neutrality.
6. **Equivalence Experiment:** Hybrid BM25+Vector recall and `ContextBuilder` token-budget serialization parity test vs `MemoryProtocol.recall()`.

#### `16` Computed Lifecycle Classifier
1. **Original:** `embers/cognitive/lifecycle.py`
2. **Invariants:** Non-stored priority ladder (`deprecated -> ARCHIVED`, `open_conflict -> DISPUTED`, `eff_conf <= 0.15 -> STALE`, `<= 0.50 -> WEAKENING`, `access >= 5 -> REINFORCED`, else `ACTIVE`; explicitly ignores legacy `verify_status`).
3. **Current:** `src/memory_fabric_complete.py` (`ComputedLifecycleEngine`).
4. **State Location:** Derived on read from Python dicts (`deprecated_at`, `conflicts`, `access_count`, `effective_confidence`).
5. **Representation:** Python control logic over Python dicts (`BEHAVIORAL_PARITY = YES`, `WEIGHT_REPRESENTATION = NO`). Note: naturally maps to thresholded auxiliary state vector `[deprecated, conflict, eff_conf, access_count]` evaluated identically in C/NumPy without touching dense weights!
6. **Execution:** Python `if/elif`.
7. **ASI:** None.
8. **Remaining:** Evaluate directly over contiguous slot state tensors in NumPy & ASI C.
9. **Equivalence Experiment:** Exhaustive boundary-value sweep (`0.15`, `0.50`, `access=4/5`, `verify_status="verified"`) vs original `LifecycleEngine.classify()`.

#### `17` Episodic Segmentation (`episodic.py`)
1. **Original:** `embers/cognitive/episodic.py`
2. **Invariants:** Chronological 4-signal boundary detector (`dt/30min`, tag Jaccard `<0.3`, namespace change, Laplace-smoothed tag surprisal `/2.0`, split if `max > 0.9` or `mean > 0.5` or `size >= 100`), contiguous episode window retrieval.
3. **Current:** `src/memory_fabric_complete.py` (`NeuralEpisodicSegmenter`).
4. **State Location:** Python dicts `_episodes`, `_record_to_episode` (+ computed `centroid_key` array).
5. **Representation:** Pure Python dict/set structure (`centroid_key` is computed post-hoc and never queried by weight retrieval).
6. **Execution:** Pure Python loop over slot metadata strings/timestamps.
7. **ASI:** None.
8. **Remaining:** Decide cleanly what belongs in weight space (e.g. online vector key-drift / key-surprise signal + episode centroid key bank `K_ep` retrievable by weight attention!) vs symbolic tag/time boundary metadata, and benchmark on ASI.
9. **Equivalence Experiment:** Identical record streams comparing boundary indices + neural surprise vs symbolic tag surprise equivalence.

#### `18` Metacognitive Reflection Engine (`reflection.py`)
1. **Original:** `embers/cognitive/reflection.py`
2. **Invariants:** 24h cooldown per record, triggers on `eff_conf < 0.4`, unresolved conflicts, or custom predicates; emits non-mutating annotations naming stored room/kind (`"unscoped"` if missing, never guesses).
3. **Current:** `src/memory_fabric_complete.py` (`MetacognitiveReflectionEngine`).
4. **State Location:** Python dict `_last_reflected_hours`, list `annotations`.
5. **Representation:** Python dataclasses & formatted strings. (Rightly an auxiliary trigger/diagnostic operator over state tensors rather than dense synaptic weights, though currently all in Python dicts).
6. **Execution:** Python loop + `sha256_canonical`.
7. **ASI:** None.
8. **Remaining:** Trigger predicate evaluation over contiguous state tensors `(eff_conf, conflict_mask, cooldown_ts)` in Layer-2/ASI maintenance pass.
9. **Equivalence Experiment:** Compare reflection triggers, cooldown windowing, `"unscoped"` labeling, and zero rank/room mutation vs `ReflectionEngine.reflect()`.

#### `19` Sessions, Agent Identity Registry, Namespace ACLs, `AgentView`, `audit_write`
1. **Original:** `embers/core/session.py`, `embers/identity/registry.py`, `embers/namespace/manager.py`, `embers/core/agent_view.py`, `embers/db.py` (`audit_write`)
2. **Invariants:** `PUBLIC|INTERNAL|PRIVATE` ACLs, SHA-256 agent tokens, versioned `Session` (`ACTIVE -> COMPLETED | ABANDONED`), strict attribution rejecting `""`/`"system"`, read-only `audit_write` lineage/branch-tree/causal-graph snapshot.
3. **Current:** `src/memory_fabric_complete.py` (`AgentRegistry`, `NamespaceACLManager`, `SessionManager`, `AgentView`, `audit_write`).
4. **State Location:** Python dicts inside `CompleteMemoryFabric` (in-memory only, not persisted to `.asi` store).
5. **Representation:** Legitimately **deterministic control-plane** infrastructure (no reason to encode ACLs or session tokens into neural matrices).
6. **Execution:** Python control logic (`AgentView` checks ACL & logs to session before calling `bank.write/recall`).
7. **ASI:** None (`asi_orchestrator.c` has no ACL/session/attribution awareness).
8. **Remaining:** Bind control-plane ACL/session headers into `.asi` store persistence & runtime request gating inside ASI.
9. **Equivalence Experiment:** Multi-agent unauthorized read/write, `"system"` rejection, session versioning, and branching lineage `audit_write` comparison vs original Ember.

#### `20` Context Orientation (`orientation.rs`, Contract 02)
1. **Original:** `rust/ember_core/src/domain/orientation.rs`, `embers/integration/orientation.py`
2. **Invariants:** Bounded lexical + 1-hop `GraphIndex` territory map grouped by `(subject, primary_context)`, strict bounds & caps (`subjects`, `contexts`, `memories_per_context`, `records`, `candidates`, `relationships`, `response_bytes >= 4096`), fixed-point byte trimming, zero access mutation.
3. **Current:** `src/memory_fabric_complete.py` (`ContextOrientationEngine`).
4. **State Location:** Stateless over `bank.slots` + `bank.edges`.
5. **Representation / Execution:** Python regex tokenizer + dict grouping (notice: Layer-1 `orientation.rs` uses BM25 shortlist + lexical tokens, which legitimately stays symbolic/hybrid rather than pure dense similarity, **except** 1-hop relation expansion should share the sparse graph operator!).
6. **ASI:** None (though `orientation.rs` is already Rust in Layer 1, it is not linked into `libasi_orch.so`).
7. **Remaining:** Compile Rust `orientation.rs` (or C equivalent) with sparse graph operator inside ASI runtime.
8. **Equivalence Experiment:** Run identical bounded shortlist + edge graphs + byte-budget limits through `rust/ember_core` vs Layer-2/ASI.

#### `21` Lobby V1 (Volatile) & Lobby V2 (`working.py`, `realtime_v2.py`)
1. **Original:** `embers/lobby/store.py`, `embers/lobby/working.py`, `embers/lobby/realtime_v2.py`
2. **Invariants:** V1 volatile RAM `{PROJECT, TASK}`, no self-corroboration, unpromoted failure flush on close; V2 SQLite-backed shared task scopes, 7d TTL, author-only correction/withdraw, peer `support/contradiction` contributions, `safe_to_share+redacted` artifact pinning, crash-safe idempotent two-phase `handoff`, cross-worker `.signal`/WAL wakeups.
3. **Current:** `src/memory_fabric.py` (`VolatileLobbyBank`) + `src/memory_fabric_complete.py` (`LobbyV2Bank`).
4. **State Location:** Python dicts in memory (`self.items`, `self.scopes`, `self.handoff_intents`). Note: Layer-1's SQLite durability & cross-worker watcher (`RustNotify`) do **not** exist in Layer-2 `LobbyV2Bank`.
5. **Representation:** Pure Python volatile dicts (neither neural fast-weight working buffer nor crash-durable store).
6. **Execution:** Pure Python dict operations.
7. **ASI:** None.
8. **Remaining:** Durable Lobby V2 backing + fast-weight/provisional scratchpad isolation inside ASI runtime + real two-phase handoff into native Memory Fabric sections.
9. **Equivalence Experiment:** Crash-recovery `handoff` retry, stale-version reject, peer attribution, and close-flush tests against SQLite-backed `embers/lobby/working.py`.

#### `22` Independent Physical Integrity Audit & Maintenance Loop
1. **Original:** `embers/maintenance.py` (`run_integrity_audit`, `get_integrity_audit`, `recover_master_index`, `run_maintenance_cycle`)
2. **Invariants:** Out-of-band physical scan of `.ember` files independent of `MasterIndex` (prevents hiding index drift), detects `hash_mismatch`, `inconsistent_lineage`, orphan sidecars, never auto-repairs, lease heartbeat & stale-epoch detection (`_AUDIT_LEASE_SECONDS=300`), operator-only `recover_master_index`.
3. **Current:** `src/memory_fabric_complete.py` (`IndependentWeightAuditor`).
4. **State Location:** Stateless scanner reading `fabric.bank` in-RAM; does not persist durable audit JSON runs or implement lease heartbeats/`recover_master_index`.
5. **Representation / Execution:** Legitimately **external audit control-plane** infrastructure; runs Python hash check over `K, V` in RAM.
6. **ASI:** None (`asi_validate_cartridge` only checks FNV-1a64 section checksums on `.asi` buffer, not per-slot SHA-256 lineage/sidecars).
7. **Remaining:** Out-of-band binary `.asi` Section-5 disk/buffer integrity auditor + SHA-256 verification inside ASI tooling.
8. **Equivalence Experiment:** Corrupt weight bytes, index maps, and lineage pointers in identical stores and compare finding categories (`hash_mismatch`, `inconsistent_lineage`, `derived_index_inconsistency`) vs `embers/maintenance.py`.

#### `23` Observation Infrastructure (`write_observation`, `/observe`, SSE)
1. **Original:** `embers/integration/{write_observation,observation_journal,observation_session,observation_stream,research_observer,visualizer_access}.py`, `embers/api/{observer_routes,usefulness_routes,observer_build,*.html,*.js}`
2. **Invariants:** Two-phase `prepare -> commit -> deliver -> recover`, external hash-chained SQLite journal, `HttpOnly` cookie exchange, namespace-vector base64url cursors, zero memory/weight/FUR mutation, commit-wakeup SSE without polling.
3. **Current:** `src/memory_fabric_observe.py` (`EmberRealObserverBridge`, `TwoPhaseWriteObserver`, `CommitWakeupBus`) + `src/memory_fabric_observe_server.py`.
4. **State Location:** External sidecar JSON files (`write-observations`, `observation-sessions`, `visualizer-access`, `observer-access`) + in-RAM Python dict event chain `_events_by_ns`.
5. **Representation:** Legitimately **external observation infrastructure** (never part of model weights).
6. **Execution:** Python HTTP/SSE bridge + JSON file sidecars; works live against Ember's unmodified frontend, **but** currently only hooked into 5 Python bridge mutators and `--live-demo` uses synthetic stimulation (`_pulse_loop`).
7. **ASI:** **Not connected to `asi_orchestrator.c`** (compiled C calls in `EXP-09` do NOT emit write/recall/FUR receipts into `TwoPhaseWriteObserver` / `CommitWakeupBus`).
8. **Remaining:** Attach non-mutating receipt emission hooks to real ASI runtime commits/recalls/feedback + disk-persisted hash-chained observation journal.
9. **Equivalence Experiment:** Drive both original Ember API server and ASI-backed `/observe` server with identical MCP/API operations and assert identical SSE frame structure, cursor continuity, revocation `403`, and bit-for-bit zero memory mutation.

---

## 3. Deliverable B — Weight-Residency Map

To see clearly what is vs. is not encoded in weights right now, every data structure across `src/memory_fabric*.py` and `asi_orchestrator.c` falls into one of five architectural tiers:

### Tier 1 — Genuine Weight-Resident / Array Representations (Existing Today)
- **`MemoryFabricWeightBank.K`, `.V`** (`(N, d_k)`, `(N, d_v)` `float64`): Primary associative memory keys & values (`memory_fabric.py`, serialized into Section 5 of `multi_brain_ember.asi`).
- **`MemoryFabricWeightBank.K_fail`, `.V_fail`** (`(F, d_k)`, `(F, d_v)` `float64`): Zero-decay inhibitory Failure bank (`memory_fabric.py`).
- **`MemoryFabricWeightBank.W_ltm`** (`(d_v, d_k)` `float64`): Single regularized Ridge LTM projector (`memory_fabric.py`).
- **Standalone V2/V4 Weights in `memory_fabric_v2.py` (NOT integrated into `MemoryFabric`):**
  - `MixtureOfProjectorsLTM.centroids` + `projectors` (`M` spherical Voronoi Ridge maps)
  - `HierarchicalMoPLTM.root` (B-ary spherical centroid tree + leaf Ridge matrices `W_leaf`)
  - `BilinearPairingOperator.P_by_ctx` (dense `(N, N)` contextual matrix $P_C$)
  - `SchurSpectralELLA.spectral_mass_streaming` covariance $C_2 \in \mathbb{R}^{d \times d}$ (ephemeral per-call)
- **Packed `.asi` v2 Binary Weights in `EXP-09`:** 3 Frozen MLPs (`tanh 48`, `silu 32`, `relu 40`), context-tip prototypes (`3 x 32`), Ridge transport hubs (`T0, T1, T2`), and bilinear synergy readout `W_syn`.

### Tier 2 — Mathematical Weight-Space Operators (Integrated vs. Standalone)
| Operator | Math Mechanism | Status in Live Runtime |
|---|---|---|
| Pre-softmax Room-Masked Attention | $\ell_i = \beta\langle q, k_i\rangle + \ln c_{\text{eff}} + B_{\text{room}}(-\infty)$ | **Integrated** (`MemoryFabricWeightBank.recall`, C `asi_room_masked_recall`) |
| Failure Cosine Inhibition | $\max_j \cos(q, k_{F,j}) \ge \tau$ | **Integrated** in Python (`check_failure_inhibition`); **missing in C** |
| Single Ridge Consolidation | $W_{\text{LTM}} = V_S^\top K_S (K_S^\top K_S + \lambda I)^{-1}$ | **Integrated** (`consolidate_ltm`), **fails past $N > d$** (`W_ltm` single-rank bottleneck) |
| LADC Heat ODE Step | $H(t+\Delta t) = H(t) + (H^* - H(t))(1 - e^{-(u+v)\Delta t})$ | **Integrated** as scalar/vector helper (`NeuralLADCHeatEngine.step`, C `asi_ladc_heat_step`) |
| `SchurSpectralELLA` (`S-ELLA-H` / `-Stream`) | Hadamard $G^{\circ 2k}$ / streaming $C_2$ paraphrase discount | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `NeuralELLALedger`**) |
| `TopicResidualConflictEnergy` (`TR-CE`) | Projected SVD slot $P_{\text{slot}} \cdot D_{\text{val}}$ | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `bank.recall()`**) |
| `EVTCalibratedLADC` (`EVT-Universal`) | Gumbel tail Z-score + dimensional SNR floor | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `MemoryFabric.research_recall()`**) |
| `HeatGatedRetriever` | $\beta(N)\langle q,k\rangle + \lambda_H \ln(H/\epsilon_a)$ | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `bank.recall()`**) |
| `HierarchicalMoPLTM` | $O(\log_B N)$ B-ary Voronoi Ridge tree | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `consolidate_ltm()`**) |
| `BilinearPairingOperator` | $(e_{d_0}^\top P_C) \odot m_{\text{direct}}$ | **STANDALONE ONLY** (`memory_fabric_v2.py` — **not called by `MemoryFabric.research_recall()`**) |

### Tier 3 — Metadata & Control-Plane Structures (Splitting Legitimate Control Plane vs. Misplaced Python Memory State)
1. **Legitimately Deterministic Control-Plane (Rightly NOT Dense Weights):**
   - Canonical SHA-256 hashes (`content_hash`, `parent_hash`), CAS head checks (`_lineage_head`)
   - `AgentRegistry` hashed tokens, `NamespaceACLManager`, `SessionManager`, attribution enforcement
   - Missing Disk WAL & `quota.rs` bounds (not yet implemented in Layer 2)
2. **Memory Architecture State Currently Misplaced in Python Dicts/Lists (Should Become Structured Arrays / Tensors / Sparse Ops):**
   - `slots[idx]` metadata needed during retrieval (`room`, `confidence`, `decay_rate`, `created_at_hours`, `last_accessed_hours`, `access_count`, `superseded_by`, `deprecated_at`) — currently scattered Python objects/dicts scanned in Python loops!
   - `NeuralFURTensor.reports` / `experiences` & derived `{key: {U, W, N_eff}}` — pure Python dict folding instead of contiguous context-keyed `(P, N_eff, U, W)` auxiliary state tensors.
   - `MemoryFabric.activation_states` (`{ctx: {rid: {activation, last_query, last_seen}}}`) — pure Python nested dicts.
   - `bank.edges` & `bank.conflicts` & `bank.proposals` — Python lists/dicts instead of sparse CSR edge matrix `P_C`, conflict/TR-CE state array, and masked staging mask $\gamma=0$ over $(K, V)$.
   - `NeuralELLALedger` inputs (`evidence`, `assessments` dicts) & `reflection` cooldown dicts & `lobby_v2` in-RAM dicts.

### Tier 4 — Native ASI Execution Infrastructure (`asi_orchestrator.c`)
- **8 C functions compiled to `libasi_orch.so` (382 LOC):**
  1. `asi_validate_cartridge` (checks `ASI2` magic, FNV-1a64 checksums, rejects `BYTECODE=99`)
  2. `asi_probe_and_route` (cosine + margin softmax tip routing across brain prototypes)
  3. `asi_verify_brain_output` (finite check + $L_2$ norm bound + logit margin gate)
  4. `asi_transport_latent` (Ridge transport $(h - \mu)T + \mu_{\text{hub}}$)
  5. `asi_bilinear_synergy_logits` (bilinear Kronecker hub readout)
  6. `asi_room_masked_recall` (hard room mask + dot product + externally supplied `decay_bias` + softmax)
  7. `asi_ladc_heat_step` (exact vector ODE step on supplied float pointers)
  8. `asi_pairing_select` (dense `N`-row scan on supplied `P_ctx` — lacks tie-break, `None` vs absent distinction, and budget check)
- **Critical Caveat:** `libasi_orch.so` sits inside `source/engine/experiments/acna/` invoked solely by `exp09_multi_brain_asi_orchestrator.py` and `run_full_ember_parity_audit.py` via `ctypes`. **Zero lines of `asi_orchestrator.c` are integrated into production Lila's `.asi` binary loader or runtime loop**, and it uses `FNV-1a64` rather than canonical `SHA-256`.

### Tier 5 — External Observation & Audit Infrastructure
- `IndependentWeightAuditor`, `TwoPhaseWriteObserver`, `CommitWakeupBus`, `ObservationSessionStore`, `VisualizerAccessManager`, `EmberRealObserverBridge`, and `EmberObserveServer` in `src/memory_fabric_complete.py`, `memory_fabric_observe.py`, `memory_fabric_observe_server.py`. These are rightly external to weight storage, **but** currently only observe Python bridge operations, not native ASI runtime executions.

---

## 4. Deliverable C — Runtime Execution Map

| Operation | Active `MemoryFabric` / `CompleteMemoryFabric` Path | Weight/Tensor Math Exists (Where)? | Native C Kernel Exists? | Truthful Verdict |
|---|---|---|---|---|
| **Write (`write` / `update`)** | NumPy row append + Python `sha256_canonical` + Python dicts | Appends `(K, V)` (`memory_fabric.py`) | **NO** | Row storage is `(K,V)`; lineage/seals/indexing are Python dicts |
| **Hard Room Recall** | Python loop builds logits + `decay_bias` -> NumPy softmax | `recall` (`memory_fabric.py`); `HeatGatedRetriever` disconnected in `v2` | **YES (partial)** `asi_room_masked_recall` | Room mask & softmax run in NumPy & C `ctypes`; Ebbinghaus/conflict/supersession filtering done in Python |
| **Conflict Detection** | Python nested loop checks `cos(v_a, v_b) < 0.35` or `conflicts` dict | **`TR-CE` exists in `v2` (`TopicResidualConflictEnergy`) — DISCONNECTED** | **NO** | Runtime `MemoryFabric` uses naive raw cosine; real `TR-CE` math is unintegrated |
| **ELLA Truth Evaluation** | 100% Python Union-Find + dict checks (`NeuralELLALedger`) | **`S-ELLA` / `S-ELLA-Stream` exist in `v2` — DISCONNECTED** | **NO** | Behavioral Python parity only; continuous spectral ELLA is not wired into runtime |
| **FUR Update ($U, W, N_{\text{eff}}$)** | 100% Python dict folding (`NeuralFURTensor.report/derive`) | Formula matches Beta posterior in scalar Python; no vectorized state tensor | **NO** | Pure Python dicts & loops |
| **LADC Activation & Admit** | Python dict lookup -> vector ODE `step` -> Python sort + slice | ODE matches `dynamics.rs`; **`EVTCalibratedLADC` in `v2` DISCONNECTED** | **YES (partial)** `asi_ladc_heat_step` | Heat ODE step is in C; cue calibration (`EVT`), sorting, latent probe, and budget caps are Python |
| **Pairing Selection** | Python dict scan `NeuralPairingMatrixV1.select` | **`BilinearPairingOperator` in `v2` — DISCONNECTED** | **YES (partial)** `asi_pairing_select` | Runtime still uses Python dict loop; C kernel lacks SHA-256 tie-break & budget gate |
| **Failure Check** | NumPy cosine matmul over `K_fail` (`check_failure_inhibition`) | Vectorized `(K_fail @ q)` (`memory_fabric.py`) | **NO** | Vectorized in NumPy, missing in ASI C |
| **Consolidation / LTM** | Single Ridge fit `W_ltm` (`consolidate_ltm`) | **`H-MoP-LTM` in `v2` — DISCONNECTED** | **NO** | Runtime uses capacity-limited single Ridge matrix; scalable tree in `v2` unused; 3-stage routing missing |
| **Lifecycle / Reflection / Orientation / Episodic / Lobby** | 100% Python loops, regexes, and dataclasses (`memory_fabric_complete.py`) | None wired (`centroid_key` computed post-hoc only) | **NO** | Python behavioral adapters over `MemoryFabricWeightBank` |

---

## 5. Observation Reassessment (§5)

Using the required taxonomy:
- `NOT_OBSERVED`: No runtime instrumentation emits receipts.
- `STATIC_REPLAY`: UI/trace replays synthetic or post-hoc captured snapshots (`asi_memory_observatory.html` fell here and was deleted).
- `LIVE_EVENT_OBSERVATION`: Unmodified Ember `/observe` UI receives real HTTP + SSE frames triggered by live Python calls (`EmberRealObserverBridge`).
- `VERIFIED_RUNTIME_OBSERVATION`: Every event originates directly from committed native ASI / Layer-2 runtime execution receipts with differential verification.

| Domain | Current Status | What It Actually Observes Today | Gap to `VERIFIED_RUNTIME_OBSERVATION` |
|---|---|---|---|
| **1. Committed Memory Fabric Weights** | `LIVE_EVENT_OBSERVATION` (Python bridge) | `TwoPhaseWriteObserver` records `memory_written` after `fab.bank.write()` + seal check; **zero UI display of raw weights** (by Ember's metadata-only UI design). | Hooks exist only in `bridge.commit_write()`, **not** inside bare `bank.write()` or native C/ASI writes. |
| **2. Weight-Space Retrieval & Update** | `LIVE_EVENT_OBSERVATION` (partial) | `bridge.record_research_recall()` records LADC `candidate_ids`, `direct_ids`, `returned_ids`, `budget`. | `bank.recall()`, `HeatGatedRetriever`, and `update()` (supersession) do **not** emit receipts automatically. |
| **3. ELLA Evidence & Verification** | `LIVE_EVENT_OBSERVATION` (manual) | `bridge.record_ella_assessment()` caches latest verdict and pushes an `ella_projection` event. | No automatic commit receipt on evidence attachment; `visualizer.html` maps `VERIFIED/PROVISIONAL/DISPUTED` only to coarse `verify_status`; `S-ELLA-Stream` never emits receipts. |
| **4. FUR Usefulness Calculations** | `LIVE_EVENT_OBSERVATION` (Python bridge) | `bridge.record_fur_feedback()` snapshots exact `before -> after` `(U, W, N_eff)`, experiences, and `truth_before == truth_after` and pushes SSE `patch` / `observer`. | Only sees calls routed through `bridge.record_fur_feedback()`, not `fur.resolve/merge/split` or native ASI kernels. |
| **5. LADC Heat Dynamics** | `LIVE_EVENT_OBSERVATION` (Python ODE) | Records exact `dynamics` array (`Q, U, Q', H_before, H_after, stage, reactivated`) & `observed_heat` into SSE. | C `asi_ladc_heat_step` (`EXP-09`) is not wired to `CommitWakeupBus`; `--live-demo` uses synthetic `_pulse_loop`. |
| **6. Pairing Matrix Operations** | `LIVE_EVENT_OBSERVATION` (Python loop) | Logs `pair_expansion` receipt on `research_recall` and `PAIR_HELPED` edges (`W, N_eff`) into Matrix/Graph. | `BilinearPairingOperator` and C `asi_pairing_select` emit no receipts. |
| **7. Conflict Detection & Mode Separation** | **`NOT_OBSERVED`** | Neither `map_conflict()`, `resolve_conflict()`, bimodal split (`disputed=True`), nor `TR-CE` emit any observation receipts! | Need receipt schema & `/v1/observer` projection for `conflict_detected`, bimodal modes, and `TR-CE` energy. |
| **8. Rooms & Access Isolation** | **`NOT_OBSERVED`** | Room tag (`PERSONAL`/`PROJECT`/`TASK`) and pre-softmax `0.0` cross-room leakage are **not** carried in observation receipts or ACL audit logs. | Need room/ACL enforcement receipt telemetry without leaking private room content across permissions. |
| **9. Failure Inhibition** | **`NOT_OBSERVED`** | `report_failure` & `check_failure_inhibition` emit zero events to `ReadOnlyObservationJournal` or SSE streams! | Need non-leaky failure registration & pre-action inhibition receipts. |
| **10. Consolidation & LTM Retrieval** | **`NOT_OBSERVED`** | `consolidate_ltm`, `MoP-LTM`, and `H-MoP-LTM` emit zero observation receipts (only `consolidated: bool` metadata exists if manually tagged). | Need consolidation cluster, Leaf-Ridge error, and LTM hit receipts. |
| **11. Episodic & Reflection Operations** | **`NOT_OBSERVED`** | `NeuralEpisodicSegmenter` and `MetacognitiveReflectionEngine` are never logged to the observation journal or UI. | Need boundary-trigger and non-mutating reflection receipt types. |
| **12. Context Orientation** | **`NOT_OBSERVED`** | `ContextOrientationEngine.orient()` emits zero receipts (`territory` bounds/edges examined never reach `/observe`). | Need read-only orientation telemetry receipt if desired for research debugging. |
| **13. Lobby State Transitions** | `LIVE_EVENT_OBSERVATION` (volatile Python) | `/v1/observer/lobby` and `/v1/observer/lobby/stream` push `working_memory_changed` from `LobbyV2Bank`. | Requires explicit manual `bus.notify_lobby(scope_id)` call; no SQLite persistence or durable handoff link inside real native runtime. |
| **14. Multi-Brain Orchestration & Verification Gate** | **`NOT_OBSERVED`** in `/observe` | `libasi_orch.so` C probe scores, Verification Gate poison rejections, and bilinear synergy fusion emit zero Ember `/observe` events! | Need Multi-Brain C telemetry receipts (`brain_probes`, `gate_rejected`, `synergy_fused`) verified from native execution. |
| **15. Integrity Audits & Weight Immutability** | **`NOT_OBSERVED`** in `/observe` | `IndependentWeightAuditor` & `snapshot_state_hash()` run only inside offline test scripts (`test_layer2_real_ember_observe.py`), not streamed/surfaced in `/observe`. | Need periodic/on-demand out-of-band physical audit reports surfaced via `/status` or audit endpoints. |

**Bottom Line on Observation:** The HTTP/SSE pipeline (`EmberRealObserverBridge` + `EmberObserveServer` + unmodified `/observe` HTML/JS) faithfully reproduces Ember's real transport, `HttpOnly` capability exchange, namespace isolation, vector cursors, and read-only zero-mutation invariant for **writes, FUR, LADC, ELLA, Pairing, and Lobby**. However, **it is currently `LIVE_EVENT_OBSERVATION` over a Python bridge with synthetic `--live-demo` traffic** — NOT `VERIFIED_RUNTIME_OBSERVATION` over native ASI weights, and **9 of 15 runtime domains** (`Conflicts`, `Rooms`, `Failures`, `LTM`, `Episodes`, `Reflection`, `Orientation`, `Multi-Brain C Gate`, `Integrity Audits`) emit **zero receipts**.

---

## 6. Deliverable D — Migration Gap Analysis

1. **Disconnected Novel Operators (`memory_fabric_v2.py` vs. `memory_fabric.py`):**
   Iterations 2–4 derived and stress-tested 5 genuine weight-space/mathematical upgrades (`S-ELLA-Stream`, `TR-CE`, `EVT-Universal`, `HeatGatedRetriever`, `HierarchicalMoPLTM`, `BilinearPairingOperator`), **none of which are actually called** by `MemoryFabric`, `CompleteMemoryFabric`, or `EmberRealObserverBridge`. The active runtime still runs Iteration-1 Python dicts and naive raw cosine cutoffs.
2. **Memory State Trapped in Python Data Structures:**
   While `(K, V)` and `(K_fail, V_fail)` live in `float64` NumPy arrays, **all auxiliary cognitive state** (`room`, `c_0`, `decay_rate`, `access_count`, `last_accessed`, `superseded`, `deprecated`, `U, W, N_eff`, `H`, `edges`, `conflicts`, `proposals`) lives in scattered Python dicts/lists. A native ASI C runtime cannot execute directly over Python object graphs.
3. **5 Original Ember Subsystems Still Missing Completely:**
   Even at the Python behavioral level, Layer 2 omitted: (a) Disk WAL + quotas, (b) `valid_from`/`valid_until` bi-temporal validity + `MemoryScope`, (c) Feedback v2 `CORRECTNESS`/`RELEVANCE` split channels + bounded `RelevanceJournal` replay, (d) Consolidation 3-stage `Sensory -> STM -> LTM` routing, and (e) Multi-model BM25/Graph/Timeline indexing + `ContextBuilder`.
4. **Native ASI C Layer Is an Isolated Prototype (`exp09` `ctypes` Only):**
   Only 3 partial Memory Fabric kernels exist in `asi_orchestrator.c`, using FNV-1a64 instead of SHA-256, requiring Python to precompute Ebbinghaus decay biases, room integer maps, and dense `N x N` pairing matrices, and never integrated into Lila's production `.asi` runtime.
5. **Zero True Differential Equivalence Testing (`VERIFIED_EQUIVALENCE = NO`):**
   Original Ember (`embers._native` Rust extension) has not been compiled in the workspace virtualenv yet. Every test so far checked our Layer-2 code against assertions written by us from reading docs/source — not differential execution against the live Layer-1 binary.
6. **Synthetic Stimulation vs. Native Receipts:**
   `run_live_demo()` generates synthetic probe ticks on a timer; real observation must passively reflect committed C/ASI runtime receipts without fabricating demo activity when claiming runtime validation.

---

## 7. Deliverable E — Revised 6-Stage Research Roadmap

Following the 6-stage migration hierarchy with **explicit representation fit** per component (dense weights where associative geometry fits; sparse CSR matrices for graphs; structured contiguous auxiliary arrays for scalar dynamical state; deterministic control plane for security/WAL/ACLs):

### Stage 1 — Semantic Preservation (Complete Spec & Live Layer-1 Reference)
- **Work:** Build `embers._native` (Rust `maturin`/cargo build) in a dedicated test harness or isolate Rust `ember_core` binary tests (`cargo test`) inside `.venv` to obtain an **executable Layer-1 oracle**; document exact semantics for the 5 missing subsystems (WAL/quotas, bi-temporal validity/`MemoryScope`, Feedback v2 + `RelevanceJournal`, 3-stage consolidation router, BM25/`ContextBuilder`).
- **Exit Criterion:** Executable Layer-1 oracle runs cleanly and all **23/23** Layer-1 subsystems have exact verified specs.

### Stage 2 — Unified Mathematical & Memory Representation Design
- **Weight-Resident / Associative Banks:** Contiguous `(K, V)`, `(K_fail, V_fail)`, `HierarchicalMoPLTM` centroid/leaf Ridge trees, episode centroid key bank `K_ep`, masked proposal slots ($\gamma_i = 0$ integrated in `(K, V)`).
- **Sparse Operators:** Context-indexed **CSR sparse adjacency operator** $P_C$ (replacing dense $N^2$ matrices for $N \ge 10^6$).
- **Contiguous Auxiliary State Tensors (Zero Python Dicts in Hot Path):** `float64`/`int32`/`uint8` parallel buffers indexed identically to `(K, V)`: `slot_flags` (room, kind, scope, active/superseded/deprecated, $\gamma$-gate), `decay_params` `(c_0, decay_rate, valid_from, valid_until, access_count, last_accessed)`, `fur_ctx_state` `(P, N_eff, U, W)`, `ladc_heat_ctx` `(H, last_Q, last_seen)`, `ella_cov_state` (`C_2` / hard unit pooling arrays).
- **Explicit Control Plane (Outside Weights):** SHA-256 canonical seals, CAS locks, disk WAL & quotas, `AgentRegistry`, ACLs, `SessionManager`, `IndependentWeightAuditor`, and Observation Journal.
- **Exit Criterion:** Formal binary layout specification for `.asi` Section 5 (`MEMORY_FABRIC`) + memory-map ownership table with zero Python dicts on the hot recall/update path.

### Stage 3 — Integrated Weight-Space Computation
- **Work:** Wire `S-ELLA-Stream`, `TR-CE`, `EVT-Universal`, `HeatGatedRetriever`, `HierarchicalMoPLTM`, and sparse CSR `BilinearPairingOperator` directly into `MemoryFabric`'s main execution loop alongside bi-temporal & `Feedback` v2 replay operators (preserving existing Python adapters untouched as baseline comparison).
- **Exit Criterion:** Single unified weight-space engine executes Stages 2–3 math natively over contiguous NumPy tensors (`0` Python object dicts touched during recall/conflict/ELLA/LADC/pairing/consolidation).

### Stage 4 — Native ASI Execution
- **Work:** Port Stage 3 contiguous tensor operators, SHA-256 verification, sparse CSR `Pairing`, `TR-CE`, `EVT-Universal`, `HeatGatedRetriever`, `H-MoP-LTM`, `S-ELLA-Stream`, `FUR` folds, and `Failure` inhibition into C11/Rust kernels compiled cleanly inside Lila's native ASI cartridge runtime (eliminating Python `ctypes` glue on the inference/memory critical path).
- **Exit Criterion:** Native ASI binary cartridge loads `.asi` Section 5 weights + state tensors and executes end-to-end multi-brain inference + memory read/write/update purely in native code.

### Stage 5 — Differential Equivalence Testing (`VERIFIED_EQUIVALENCE`)
- **Work:** Execute identical multi-agent chronological scenario suites (adversarial duplicates, conflicts, stale CAS, room traps, `U=0` recovery, tying pairs, Lobby V2 handoffs, integrity tampering) simultaneously on **(a)** executable original Ember (`embers._native`) and **(b)** native ASI Memory Fabric.
- **Exit Criterion:** `0` invariant regressions on discrete Layer-1 laws (`MF-1..MF-9`), verified numeric parity where exact, and quantified statistical superiority where Layer-2 continuous math fixes Layer-1 blind spots (`S-ELLA-Stream` paraphrases, `TR-CE` neural contradictions, `EVT-Universal` scale, `H-MoP-LTM` $N \gg d$).

### Stage 6 — Verified Runtime Observation (`VERIFIED_RUNTIME_OBSERVATION`)
- **Work:** Emit non-mutating two-phase execution receipts natively from committed ASI transactions across **all 15 domains** (including Conflicts, Rooms, Failures, LTM Consolidation, Episodes/Reflection, Multi-Brain C Probes/Verification Gate, and Out-of-Band Integrity Audits) directly to Ember's unmodified `/observe` UI — with synthetic demo stimulation removed from validation.
- **Exit Criterion:** Real multi-brain ASI run produces live, hash-verified SSE observation across `/observe` with `SHA-256(state_before) == SHA-256(state_after)` proven over native runtime memory buffers.

---

## 8. Deliverable F — Claims Correction Register

The following files contain claims that conflated Python behavioral coverage / standalone formulas / prototype C kernels with full native weight-space migration of Ember, and are being corrected immediately:

| File | Overstated / Imprecise Claim Found | Why It Overstates Reality | Correction Applied |
|---|---|---|---|
| `paper/EMBER_COMPLETE_AUDIT.md` (lines 239–262) | Section 9 titled *"Complete 18/18 Layer-1 <-> Layer-2 Parity Verification Matrix"*; states *"All 18 Ember's Diaries subsystems are implemented natively in Layer-2 Memory Fabric"* with single `PASS` column. | Omits 5 Layer-1 subsystems; `C12–C18` and parts of `C05–C11` are Python behavioral wrappers; conflates Python `PASS` with neural weight execution & ASI execution. | Reframe as **Six-Dimension Architectural Status Matrix**, note omitted 5 subsystems, break every row into `Spec / Behav / Weight Rep / Weight Exec / Native ASI / Verif Equiv`, and link `ARCHITECTURAL_MIGRATION_AUDIT.md`. |
| `paper/THEOREMS.md` (line 4, Section 0) | Opening claims it *"Implements the complete Layer 1 (Ember's Diaries...) cognitive, epistemic, provenance, usefulness, heat-dynamics, and pairing specifications natively inside continuous neural weight space"*; no distinction between integrated runtime vs. standalone `v2` operators. | `S-ELLA`, `TR-CE`, `EVT-Universal`, `HeatGatedRetriever`, `H-MoP-LTM`, and `BilinearPairingOperator` in `memory_fabric_v2.py` are not wired into `MemoryFabric`; FUR/ELLA/Proposals run on Python dicts. | Correct opening scope + add explicit **Implementation Status Boundary** table separating integrated runtime ops vs. standalone `v2` prototypes vs. Python control-plane/behavioral adapters. |
| `ACNA_RESEARCH_RECORD.md` (Section 5, lines 76–101) | Presents `EXP-09` (`libasi_orch.so`) alongside "Live Ember Selective Write-Back" without explicitly bounding how little of Ember runs in C vs. Python and that `libasi_orch.so` is a `ctypes` experiment outside Lila's ASI runtime. | Only `asi_room_masked_recall`, `asi_ladc_heat_step`, and `asi_pairing_select` run in C (`ctypes`); Scenarios 5/6 still invoke Python Ebbinghaus/ELLA/FUR/Failure/Promotion logic. | Add an explicit **Native ASI Scope Boundary** subsection under Section 5 documenting exact C-vs-Python split and prototype `ctypes` boundary. |
| `src/memory_fabric_complete.py` (docstring, lines 1–14) & `src/memory_fabric.py` (lines 1–8) | `memory_fabric_complete.py` states *"Closes all remaining Layer-1 Ember's Diaries capabilities natively over Layer-2 Memory Fabric"*; `memory_fabric.py` describes ELLA/FUR/Lobby as native neural components. | `memory_fabric_complete.py` implements Python behavioral classes (`dict`/`list` loops) over `MemoryFabricWeightBank`; ELLA/FUR/Lobby are Python dicts. | Clarify docstrings in **Section 8 register** (no behavior changes needed; preserve adapters as documented behavioral reference baselines, or add non-breaking header clarifying `EXPERIMENTAL BEHAVIORAL ADAPTER` if appropriate — kept read-only/minimal per plan). |
