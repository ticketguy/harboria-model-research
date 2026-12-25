# Complete Layer-1 Specification Audit: Ember's Diaries $\to$ Layer-2 Memory Fabric Gap Matrix

> **Purpose:** Zero-omission technical audit of `Harboria-Labs/embers-diaries` (Layer 1, **`codex/ember-split-feedback-candidate04`** branch) compiled from local Python and Rust source inspection in `/home/ticket/workspaces/memory-fabric/embers-diaries/` to serve as the ground-truth mathematical & behavioral specification for **Layer 2: Memory Fabric (Neural Weight-Space Implementation)**.

---

## 1. Core Architectural Invariants & Epistemic Axes

### 1.1 Orthogonal Classification Axes (`embers/core/types.py`)
Ember enforces strict separation across three independent axes — **never inferring one from another**:

1. **`RecordType` (12 storage primitives):**
   - Original 6: `DOCUMENT`, `NODE`, `EDGE`, `TIMESERIES`, `VECTOR`, `RAW`
   - Epistemic / Staging 6: `EVIDENCE`, `PROPOSAL`, `CONFLICT`, `SESSION`, `FAILURE`, `FEEDBACK`
   - Durable memory types: `_DURABLE_MEMORY_TYPES = {NODE, DOCUMENT}` (`promote()` writes `NODE`; `MemoryProtocol.remember()` writes `DOCUMENT`).
2. **`MemoryType` (Kind — WHAT it is):** `UNSCOPED`, `RAW`, `SKILL`, `FAILURE`, `EPISODIC`, `CONNECTIVE`, `REFLECTIVE`.
3. **`MemoryRoom` (Door — WHERE it belongs):** `PERSONAL`, `PROJECT`, `TASK`, `UNSCOPED`.
   - Hard door law: `remember()` never guesses room from text; `recall(room=...)` filters strictly by stored room and never promotes `UNSCOPED` into `PERSONAL` or `PROJECT`.
4. **`MemoryScope` (Tree level):** `TASK`, `AGENT`, `LILACORE` (kept strictly separate from `MemoryRoom`).

### 1.2 Append-Only Storage, WAL & Sidecar Overlay (`embers/engine/{writer,reader,wal}.py`, `rust/ember_core/src/lib.rs`)
- **Immutable primary records:** `.ember` MessagePack files are written atomically via temp file + hard-link (`atomic_write_new_file`), guarded by WAL (`PENDING` -> write record -> `COMMITTED`, `fsync` on every step) and file lock (`StoreFileLock`).
- **Mutable read-state lives strictly in sidecars (never mutating sealed records):**
  - `supersessions/{id}.superseded` (`old_id`, `new_id`, `timestamp`)
  - `deprecations/{id}.deprecated` (`record_id`, `reason`, `note`, `written_by`, `timestamp`)
  - `access/{id}.access` (`access_count`, `last_accessed`)
  - Annotations stored separately and overlaid on `ReadEngine.get()`.

---

## 2. Cryptographic Integrity, Provenance & Optimistic Concurrency

### 2.1 Canonical Hashing Law (`embers/core/integrity.py`, `rust/ember_core/src/lib.rs`)
- **Canonicalization:** Recursive deterministic JSON normalization (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`, `allow_nan=False`), rejecting `NaN`/`Inf`, encoding binary `bytes` as `{"$bytes": base64}`, hashed via `SHA-256` hex (`sha256_hex`).
- **Sealed Record Payload (`EmberRecord.canonical_hash_payload()`):**
  - Covers: `record_id`, `version`, `parent_hash`, `namespace`, `record_type`, `data`, `created_at`, `valid_from`, `valid_until`, `supersedes`, `connections`, `parent_id`, `embedding`, `confidence`, `decay_rate`, `written_by`, `origin`, `tags`, `schema_version`, `training_candidate`, `retrieval_candidate`.
  - **Backward-compatible Provenance (#3):** `agent_id`, `session_id`, `creation_reason`, `derived_from` are included in the hash payload *only when non-default*, preserving hash compatibility with pre-provenance stores while preventing post-seal tampering.
- **Lineage Binding:** `update()` sets `version = old.version + 1` and `parent_hash = old.content_hash or old.compute_content_hash()`, then calls `new_record.seal()`.

### 2.2 Optimistic Concurrency / CAS (`WriteEngine.update`, Rust `resolve_cas_head`)
- When `expected_hash` is provided, Ember walks the supersession chain to the current lineage head under the store lock and verifies `head.content_hash == expected_hash`. On mismatch, raises `ConcurrentModificationError` (preventing silent forks/lost updates).

### 2.3 Multi-Agent Attribution & Audit (`AgentView`, `validate_provenance`, `audit_write`)
- `AgentView(db, agent_id, session_id)` stamps `agent_id`, `session_id`, `written_by` on shallow copies before sealing.
- Rust `validate_provenance`: when `enforce_attribution=True`, rejects `None`, `""`, and `"system"` across both `agent_id` and `written_by`.
- `db.audit_write(record_id)` returns a read-only snapshot combining hashes, provenance, branching version tree (`version_children`, `branch_points`, `lineage_heads`), causal graph (`derived_from`, `derived_records`, `caused_by`, `led_to`, `conflicts`), originating proposal, and version-pinned evidence.

---

## 3. Evidence Integrity & Proposal-to-Promotion Pipeline

### 3.1 Evidence (`embers/core/evidence.py`, `embers/db.py`)
- Distinguishes `CLAIM -> EVIDENCE -> SOURCE` from bare `CLAIM -> agent assertion`.
- Fields: `evidence_id`, `source`, `source_type` (`DIRECTLY_OBSERVED | INFERRED | REPORTED | EXPERIMENTALLY_VERIFIED | IMPORTED | MANUALLY_ENTERED`), `reference`, `description`, `observed_at`, optional `agent_id`, `session_id`, and sealed `content_hash`.
- On promotion (or `attach_evidence`), each `Evidence` becomes an immutable `RecordType.EVIDENCE` record carrying an inline `EdgeRef(SUPPORTS -> memory_id)`.
- `attach_evidence()` accepts only durable memories (`NODE | DOCUMENT`) and explicitly rejects pending `PROPOSAL` IDs.

### 3.2 Proposals & Promotion Engine (`embers/core/proposal.py`, `embers/engine/promotion.py`)
- Staging pipeline: `discovery + reason (no CoT) + evidence + confidence + derivation -> MemoryProposal (PENDING)`.
- `MemoryProposal.content_fingerprint()` hashes payload excluding mutable `status`.
- **Rejection:** `db.reject()` supersedes the proposal with `ProposalStatus.REJECTED` + `rejection_reason` — never deleted, never turned into a memory.
- **Promotion (`PromotionEngine`):** Decouples **admission** (`PROMOTE | HOLD | REJECT`) from **epistemic status** (`MemoryStatus.VERIFIED | PROVISIONAL | DISPUTED | SUPERSEDED`, stored in `_status` and `_promotion_method` inside `data` so hash-protected).
- **Default `PromotionPolicy`:**
  - `min_confidence = 0.70`, `verified_confidence = 0.85`, `risk_confidence = 0.50`
  - `require_evidence = True`, `minimum_evidence_items = 1`
  - `consensus_threshold = 2` distinct `{ev.agent_id for ev in proposal.evidence}`
  - `trusted_agents = None`
- **Routing Modes (`PromotionMode`):**
  1. `AUTOMATIC`: passes iff `(not require_evidence or len(evidence) >= min_items)` AND `confidence >= min_confidence` AND `is_trusted(agent_id)` AND `not _has_conflicting_memory(proposal)`. Status = `VERIFIED` if `confidence >= 0.85` else `PROVISIONAL`.
  2. `CONSENSUS`: requires evidence gate + no conflicting memory + `len({ev.agent_id}) >= consensus_threshold`.
  3. `HUMAN`: always `HOLD` for manual `db.promote()`.
  4. `HYBRID`: holds for human if `confidence <= risk_confidence` OR conflicting memory OR untrusted agent; else runs `AUTOMATIC`.

---

## 4. Semantic Conflict Engine & Policy

- **Hinting vs. Mapping (`MemoryProtocol.conflict_hints`):** On `remember()`, checks same-namespace `NODE/DOCUMENT` records sharing `data["subject"]` for differing values on keys not in `_CONFLICT_SKIP_KEYS = {"subject", "content", "memory_type", "room", "verify_status"}`. Produces non-mutating hints only; conflict mapping is an explicit agent act (`map_conflict()`).
- **Canonical Conflict Identity (`embers/core/conflict.py`):**
  - Enforces `memory_a != memory_b` and canonical ordering `memory_a < memory_b`.
  - `pair_fingerprint = content_hash({"namespace", "memory_a", "memory_b", "conflict_type"})` guarantees idempotency while conflict is live (`OPEN | INVESTIGATING`).
  - Writes `RecordType.CONFLICT` + symmetric `EdgeType.CONTRADICTS` edge. Cross-namespace conflicts are rejected; `STORAGE` conflicts cannot be stored as Conflict records.
- **Lifecycle & Rust Transition Law (`validate_conflict_transition`):**
  - Valid transitions from `{OPEN, INVESTIGATING}` to `{INVESTIGATING, RESOLVED, ACCEPTED_BOTH, SUPERSEDED}`.
  - Terminal statuses require non-empty `resolution`.
  - `winner_id` is valid **only** for `RESOLVED` and must equal `memory_a` or `memory_b`.
  - **Neither contradicting memory is ever deleted or overwritten.**

---

## 5. Cognitive Mechanics (Read-Time & Append-Only Formulas)

### 5.1 Ebbinghaus Decay (`embers/cognitive/decay.py`, `embers/config.py`)
$$\lambda_{\text{eff}} = \frac{\lambda_{\text{base}}}{1 + \eta \cdot n_{\text{access}}}, \qquad c_{\text{eff}}(t) = \max\!\Big(c_{\min},\; c_0 \exp\!\big(-\lambda_{\text{eff}} \cdot \Delta t_{\text{hours}}\big)\Big)$$
- Defaults: $\eta = 0.1$ (`reinforcement_bonus`), $c_{\min} = 0.01$ (`min_confidence`), $\Delta t$ measured from `last_accessed or created_at`. Short-circuits returning $c_0$ if $\lambda_{\text{base}} \le 0$.
- **Retention defaults by `MemoryType`:** `FAILURE = 0.0`, `SKILL = 0.005`, `CONNECTIVE = 0.005`, `REFLECTIVE = 0.01`, `RAW = 0.01`, `UNSCOPED = 0.01`, `EPISODIC = 0.02`.

### 5.2 Computed Lifecycle (`embers/cognitive/lifecycle.py`)
Priority classification (never stored as a mutable field; ELLA owns epistemic truth and legacy `verify_status` is ignored):
1. `deprecated` $\implies$ `ARCHIVED`
2. `has_open_conflict` $\implies$ `DISPUTED`
3. `eff_conf <= 0.15` $\implies$ `STALE`
4. `eff_conf <= 0.50` $\implies$ `WEAKENING`
5. `access_count >= 5` $\implies$ `REINFORCED`
6. otherwise $\implies$ `ACTIVE` (the enum retains `VERIFIED` only as a legacy compatibility value)

### 5.3 Consolidation (`embers/cognitive/consolidation.py`)
- Excludes `MemoryType.REFLECTIVE`.
- Incoming routing: `confidence >= 0.7` with `"important"`/`"verified"` tag $\to$ `long_term`; `access_count >= 3` $\to$ `short_term`; else `sensory`.
- Candidate grouping: identical first-3 sorted tags (`size >= 2`) OR same-hour creation window (`size >= 3`).
- Consolidated record: `weighted_conf = sum(c_i * max(n_i, 1)) / sum(max(n_i, 1))`, `confidence = min(weighted_conf + 0.1, 1.0)`, `decay_rate = min(r.decay_rate) * 0.5` (STM transfer `* 0.7`, LTM transfer `* 0.3`), `training_candidate = True`. Sources remain untouched.

### 5.4 Episodic Segmentation (`embers/cognitive/episodic.py`)
Boundary signals between consecutive chronological records:
1. Temporal gap ratio `dt / 30 min` (capped at `1.0`),
2. Tag Jaccard shift: `1.0` if `jaccard < 0.3` else `1 - jaccard` (`0.8` if one empty),
3. Namespace change (`1.0`),
4. Laplace-smoothed tag surprise: $\frac{1}{|T|}\sum_{t \in T} -\log\!\big(\frac{\text{freq}(t) + 1}{N + 1}\big)$ normalized by `surprise_threshold = 2.0`.
- Triggers boundary if `max(scores) > 0.9` OR `mean(scores) > 0.5` OR `episode.size >= 100`.

### 5.5 Reflection (`embers/cognitive/reflection.py`)
- `24h` cooldown per record; triggers on `eff_conf < 0.4` (`insight_score = 1 - eff_conf`), unresolved conflicts, or custom triggers. Emits `ReflectiveAnnotation` without altering room, kind, or rank.

---

## 6. Failures, Sessions, Feedback, Access Control & Ephemeral Lobby

- **Failures (`embers/core/failure.py`):** First-class `RecordType.FAILURE` keyed by `approach_fingerprint = content_hash({"namespace", "approach": normalize(approach)})` (lowercase, collapsed whitespace, stripped trailing punctuation). Grounded via `Evidence`; promotable via `promote_failure()` -> `MemoryProposal` -> `PromotionEngine` -> stamps `promoted_to` on new Failure version.
- **Sessions (`embers/core/session.py`, Rust `validate_session_*`):** `ACTIVE -> COMPLETED | ABANDONED` (append-only versioned). Tracks curated `discoveries`, `failures`, `memory_writes` plus mechanical `get_by_session()`.
- **Feedback (`embers/core/feedback.py`, `embers/db_feedback.py`):** 10 `FeedbackOutcome` values + 6 `FeedbackAttribution` values; stored as `RecordType.FEEDBACK` with `EdgeType.FEEDBACK_ON` edge — never mutates target memory.
- **Namespaces (`embers/namespace/manager.py`) & Agent Registry (`embers/identity/registry.py`):** `PUBLIC | INTERNAL | PRIVATE` ACL (`require_read` / `require_write`); token hashes stored in `_ember_agents`.
- **Ephemeral Lobby (`embers/lobby/store.py`):** Deliberately outside WAL & append-only store; off until `open`; room restricted strictly to `{project, task}` (rejects `personal`, `unscoped`); post types `{failure, discovery, question}`; no self-corroboration; `promote` turns author + corroborations into `Evidence` items on a `MemoryProposal`; `close` auto-flushes unpromoted `failure` posts to durable `report_failure()`.

---

## 7. Multi-Model Indexing & Retrieval Ranking

- **5 Indexes (`embers/index/*`):** `MasterIndex` (O(1) ID/ns/tag/agent/session/lineage), `GraphIndex` (Rust-backed bidirectional adjacency, BFS `neighbors`, shortest `path`, `subgraph`, `connected`), `TimelineIndex` (`bisect` O(log n) range queries), `VectorIndex` (cosine similarity), `FullTextIndex` (BM25 with `k1=1.2, b=0.75`).
- **`MemoryProtocol.recall()` Ranking Formula:**
  1. Fetch up to `2 * top_k` candidates from `VectorIndex` (cosine) and `FullTextIndex` (BM25).
  2. Within each source, min-max normalize scores onto $[0.2, 1.0]$: $\tilde{s} = 0.2 + 0.8 \cdot \frac{s - s_{\min}}{\max(s_{\max} - s_{\min},\, 1)}$ (when `lo == hi`, spread defaults to `1.0`).
  3. Modulate by read-time confidence: $\text{composite} = \tilde{s} \cdot \max(c_{\text{eff}},\, 0.05)$, taking $\max$ across vector and text sources.
  4. Filter strictly by `stored room == want_room` (if requested), sort descending, take `top_k`, increment access sidecars (`record_access`), and pass to `ContextBuilder` (`max_context_tokens = 4096`, ordered by `effective_confidence`).

---

## 7B. Candidate 04 Authoritative Rust Mathematical Kernels (`rust/ember_core/src/domain/`)

On `codex/ember-split-feedback-candidate04`, all truth projection (**ELLA**), usefulness/evidence mass (**FUR**), dynamical retrieval (**LADC**), and contextual pairing (**Pairing Matrix V1**) are governed by deterministic Rust domain kernels (`ember-fur-activation-v1`) strictly decoupling **epistemic truth** from **contextual usefulness** and **activation**.

### 7B.1 ELLA — Canonical Epistemic Ledger & Likelihood Aggregation (`ella.rs`, `embers/cognitive/epistemic.py`)
- **Strict Authority Separation:** Legacy `_status` / `verify_status` / `MemoryProtocol.verify()` annotations are **never** ELLA truth. Memory payloads passed to LADC capacity calculation strip truth markers (`epistemically_neutral_data`) so evidence updates never alter token budgets.
- **Default Policy (`ella_policy_default`):**
  - Evidence-unit strengths (log-odds weights): $s(\text{WEAK}) = \ln(1.5)$, $s(\text{MEDIUM}) = \ln(3.0)$, $s(\text{STRONG}) = \ln(5.0)$ ($0 < w \le m \le s$).
  - Verdict thresholds: $T_{\text{verify}} = 3.0$, $T_{\text{disfavor}} = -3.0$, $\text{dispute\_mass} = 1.0$.
  - Correlation defaults: `soft_same_origin = False`, `soft_same_session = False`, caps `max_evidence = 10000`, `max_assessments = 20000`.
- **Union-Find Independence Collapse (`root`/`join`):**
  - Hard-collapses evidence sharing any of: `evidence_id`, `content_hash`, `reference`, `event_id`, `(source, request_id)`, `derived_from` dependencies, or admin `hard_groups` (`merge`/`split`). Optionally soft-collapses by `origin` (excluding `"unknown"`) or `session_id`. Invalidated evidence (`evidence_overrides[eid].invalidated`) is excluded.
  - **Threshold-Crossing Confirmation:** Crossing `PROVISIONAL` $\to$ `{VERIFIED, DISFAVORED}` marks the assessment `confirmation_required` (`requires_confirmation = True`) until a **distinct** assessor (`assessor_id != parent.assessor_id`) confirms with matching polarity; opposing confirmation triggers `confirmation_disagreement = True`.
- **Unit Score & Verdicts:**
  - If a collapsed unit $g$ has mixed polarities (`SUPPORTS` and `OPPOSES`), it is marked `unresolved` (`unresolved += 1`, contributes zero score, forces dispute).
  - Otherwise, each consistent unit contributes its conservative minimum strength:
    $$m_g = \min_{a \in g} s(a.\text{strength}), \qquad M_+ = \sum_{g:\text{SUPPORTS}} m_g, \quad M_- = \sum_{g:\text{OPPOSES}} m_g, \quad S_{\text{ELLA}} = M_+ - M_-.$$
  - **Base Epistemic Verdict:** `VERIFIED` if $S_{\text{ELLA}} \ge T_{\text{verify}}$; `DISFAVORED` if $S_{\text{ELLA}} \le T_{\text{disfavor}}$; else `PROVISIONAL`.
  - **Dispute & Conflict Overlay:**
    $$\text{dispute} \iff \big(M_+ \ge \text{dispute\_mass} \land M_- \ge \text{dispute\_mass}\big) \lor (\text{unresolved} > 0) \lor \text{confirmation\_disagreement}.$$
    $$\text{public\_epistemic\_state} = \begin{cases} \text{DISPUTED}, & \text{dispute} \lor \text{conflict\_overlay} \in \{\text{open}, \text{investigating}\} \\ \text{base\_epistemic\_verdict}, & \text{otherwise.} \end{cases}$$

### 7B.2 FUR — Split Feedback Dynamics, Effective Mass $N_{\text{eff}}$, Usefulness $U$ & Pair Weight $W$ (`fur.rs`, `usefulness.py`, `feedback_dynamics.py`, `feedback_replay.py`)
- **Truth Firewall ("Useful does not mean true"):** Relevance reports (`CONTRIBUTED | IRRELEVANT | MISLEADING | UNUSED` for memories; `PAIR_HELPED | PAIR_IRRELEVANT | UNUSED` for pairs) never modify source records or ELLA truth (`truth_before == truth_after` asserted on every event). In `Feedback` v2 (`feedback.py`), `FeedbackChannel.CORRECTNESS` cannot carry a relevance signal and cannot alter contextual bias.
- **Default Policy (`UsefulnessPolicy`):**
  - Memory prior: $\kappa_u = 4.0$, $u_0 = 0.5$, $\epsilon = 0.0$, $u_{\max} = 1.0$.
  - Pair prior: $\kappa_w = 4.0$, $w_0 = 0.5$.
  - Severities: $w_{\text{contributed}} = 1.0$, $w_{\text{irrelevant}} = 1.0$, $w_{\text{misleading}} = 2.0$ (enforced $w_{\text{misleading}} > w_{\text{irrelevant}} > 0$).
  - Experience clustering: `session_window = 1800s`, `time_window = 60s` (`[0, 86400]`). Repeated reports within an attested identity or `(actor, session, window)` cluster collapse into **one experience**, preventing spam inflation of $N_{\text{eff}}$. Conflicting report types within an experience mark it `unresolved` until admin `resolve`/`merge`/`split`.
- **Exact Posterior Usefulness & Pair Formulas (`fur::derive`):**
  For each target-context key `canonical([target, context])`, summing over active, `accepted`, non-`UNUSED` experiences:
  $$N_{\text{eff}} = \sum_{e} w(e), \qquad M_{\text{pos}} = \sum_{e:\text{positive}} w(e)$$
  $$W = \frac{\kappa_w w_0 + M_{\text{pos}}}{\kappa_w + N_{\text{eff}}}, \qquad U = \epsilon + (u_{\max} - \epsilon)\frac{\kappa_u u_0 + M_{\text{pos}}}{\kappa_u + N_{\text{eff}}}.$$
- **Bounded Replay Kernel (`feedback_dynamics.py`, `feedback_replay.py`):**
  For explicit `RelevanceJournal` replay (`Credit` with $\sum_c |c.\text{value}| \le 1$):
  $$b_{\text{next}} = \mathrm{clip}(b + r \cdot c,\; -1,\; 1), \qquad W_{\text{pair}} = \max(0,\, b).$$

### 7B.3 LADC — Latent/Active Dynamics & Control (`dynamics.rs`, `consolidated.py`, `candidate_recall.py`)
- **Default Parameters (`ember-fur-activation-v1`):**
  $\alpha = 0.25$, $\epsilon_a = 0.02$, $\rho = 1.0$, $\delta = 0.05$, $\theta = 0.4$ (`threshold`), $q_{\min} = 0.8$, $d_{\min} = 0.8$, `max_seeds = 32`, `max_state_memories = 2048`, `max_results = 10`, `token_budget = 2048`, `memory_token_cap = 512`, `neighborhood_token_cap = 1024`.
- **Exact Continuous-Time Transfer Equations (`dynamics::step`):**
  Given current activation $A \in [\epsilon_a, 1 - \epsilon_a]$, direct score $Q \in [0, 1]$, direct term $d \in [0, 1]$ (`direct = Q` in `batch`), usefulness $U \in [0, 1]$, and elapsed model time $\Delta t \ge 0$:
  $$B = 2U - 1 \in [-1, 1], \qquad m = 1 + \alpha B, \qquad Q' = Q(1 + \alpha B)$$
  $$u = \rho Q', \qquad v = \rho\big((1 - d) + \delta\big), \qquad \tau = u + v$$
  $$A_{\text{eq}} = \epsilon_a + (1 - 2\epsilon_a)\frac{u}{u + v}$$
  $$A(t + \Delta t) = \mathrm{clamp}\!\Big(A(t) + \big(A_{\text{eq}} - A(t)\big)\big(1 - e^{-(u+v)\Delta t}\big),\; \epsilon_a,\; 1 - \epsilon_a\Big), \qquad L = 1 - A.$$
  (Note: Candidate `activation_step` in `feedback_dynamics.py` also supports symmetric modulation $u = \rho \cdot \text{cue}(1 + \mu B)$, $v = \rho((1-d)(1 - \mu B) + \delta)$.)
  Stage classification: `ACTIVE` iff $A \ge \theta$, else `LATENT`. Missing $A$ initializes at floor $\epsilon_a$, never $0$ and never estimated from $U$.
- **Strong-Cue Recovery Theorem (`dynamics::validate_config`):**
  Let $r = \frac{\theta - \epsilon_a}{1 - 2\epsilon_a}$. Even under worst-case adversarial usefulness ($U = 0 \implies B = -1$), sustained strong cues ($Q \ge q_{\min}, d \ge d_{\min}$) guarantee $A_{\text{eq,worst}} > \theta$ iff:
  $$\alpha < 1 - \frac{r}{1 - r} \cdot \frac{(1 - d_{\min}) + \delta}{q_{\min}}$$
  with exact recovery crossing time from floor $\epsilon_a$:
  $$t_{\text{cross}} = \frac{1}{u_{\text{worst}} + v_{\text{worst}}}\ln\!\left(\frac{A_{\text{eq,worst}} - \epsilon_a}{A_{\text{eq,worst}} - \theta}\right).$$
- **Deterministic Admission & Latent Exploration (`dynamics::admit`):**
  1. Filter $Q > 0$ and sort descending by $Q' \cdot A$ (tie-break ascending by `id`).
  2. **Latent Exploration Probe:** Collect candidates with `activation_before < threshold`, sort by `id`, and reserve `latent[(seq - 1) % len(latent)]` at the front of `order`, followed by remaining `ACTIVE` rows (`stage == "ACTIVE"`).
  3. Enforce `item_tokens <= memory_token_cap (512)`, `<= neighborhood_token_cap (1024)`, `total_tokens <= token_budget (2048)`, and `selected_count < max_results (10)` using exact tokenizer counts on epistemically neutral payloads.

### 7B.4 Pairing Matrix V1 (`pairing.rs`, `embers/integration/pairing.py`)
- **Non-Interference Invariant:** `W` **never** influences direct LADC ranking or admission.
- **Exact Selection Rules (`pair_select`):**
  1. Seed only from `primary = direct_ids[0]`.
  2. Inspect outgoing edges of `primary` whose `metadata.primary_context == context` and `target not in direct_ids`.
  3. Look up `W` for `canonical([{"kind":"pair","memory_ids":[primary, target],"relation":edge_type}, context])`; require `W > w0` (neutral) and $\ge 1$ accepted positive experience (`effective_weight > 0`).
  4. Choose highest `W`, breaking ties deterministically by `SHA-256(canonical([primary, target, edge_type, context, edge_id]))`.
  5. **1-hop, max 1 paired output, no recursion:** check token/result capacity *after* selection; if it cannot fit, emit nothing (never displaces direct memories).

---

## 8. Layer-1 $\to$ Layer-2 (Memory Fabric) Neural-Weight Gap Matrix

To move Ember's Diaries from a Python/Rust disk database into **native neural weights (`MEMORY_FABRIC`)**, every Layer-1 guarantee creates a specific mathematical/architectural problem in continuous vector/matrix space:

| Layer-1 Requirement | Naive Neural-Weight Failure Mode | Exact Layer-2 Mathematical Challenge to Solve |
|---|---|---|
| **Append-only immutability + cryptographic sealing** | Fine-tuning / Hebbian outer-product $W \leftarrow W + v k^\top$ mutates existing entries in place | Monotonic block-appendable weight memory $(K_{\le t}, V_{\le t})$ where prior weight rows are read-only & SHA-256 hash-bound (`parent_hash`, CAS head) |
| **Supersession & branching lineage (never delete)** | Updating overwrites old associations; cannot `get_history()` or `get_at(t)` | Append-only versioned key-value rows + sparse causal/supersession transition tensor + versioned read-gate mask (supporting rollback & lineage traversal) |
| **Hard Room isolation (`PERSONAL \| PROJECT \| TASK \| UNSCOPED`)** | Soft attention leaks semantically similar vectors across rooms | Pre-softmax hard orthogonal/block-diagonal room-gate mask $-\infty \cdot (1 - \mathbb{I}_{\text{room}})$ guaranteeing strictly zero cross-room attention mass |
| **Conflict preservation (`CONFLICT` + `winner_id`)** | Softmax/linear superposition averages `"PostgreSQL"` and `"MongoDB"` into hallucination | Bimodal/multi-peak conflict detector on attention weights ($\langle q, k_i\rangle, \langle q, k_j\rangle$ high with $\cos(v_i, v_j)$ low) that suppresses blending and surfaces distinct un-averaged memory modes + `CONFLICT` state |
| **Ebbinghaus read-time decay + spaced-repetition reinforcement** | Decay either mutates stored weights or is ignored in static matrices | Read-time log-confidence bias $\log(\gamma_m c_{\text{eff}}(t))$ added directly inside Hopfield/attention logits without modifying $(K, V)$ weights |
| **Evidence grounding & Promotion gates (`PROPOSAL` $\to$ `NODE`)** | Any model output written straight into weights turns unverified guesses into facts | Two-tier weight staging: `PROPOSAL` rows stay masked ($\gamma = 0$) until `Evidence` tensor + `PromotionEngine` gate (`AUTOMATIC / CONSENSUS / HYBRID`) admits a new durable weight row carrying `(status, promotion_method)` |
| **First-class `FAILURE` anti-repetition** | Models retry failed paths because negative lessons decay or blend into positive memories | Zero-decay ($\lambda=0$) inhibitory failure key-value bank $(K_F, V_F)$ evaluated pre-action so matching normalized `approach` vectors emit an immediate inhibition/warning signal |
| **Consolidation (`Sensory -> STM -> LTM`) without forgetting** | Compressing episodes into one matrix introduces interference/cross-talk | Exact/regularized Ridge/orthogonalized LTM projector $W_{\text{LTM}}$ for `REINFORCED` / `VERIFIED` non-reflective slots while preserving source episodic rows untouched |
| **Graph causality, Provenance, Sessions & Feedback** | Dense weight vectors lose `WHO / WHEN / WHY / derived_from` and outcome attribution | Structural provenance/edge tensor + `AgentView` identity vectors folded into slot integrity hashes + read-only `FEEDBACK` / `SESSION` weight registers |
| **Epistemic Ledger (ELLA): independent evidence collapse, confirmation crossings & truth firewall** | Fine-tuning or naive attention treats every report equally, inflates correlated duplicates, and blends truth with usefulness | Neural-weight evidence graph + Union-Find independence pooling ($\min_{a \in g} s_a$) + confirmation gates projecting canonical `VERIFIED / PROVISIONAL / DISFAVORED / DISPUTED` separately from retrieval capacity |
| **Contextual Usefulness ($U$, $N_{\text{eff}}$) & Split Feedback Channels** | Standard RLHF/gradient updates overwrite base weights and conflate "helpful in context $C$" with "factually true" | Isolated context-keyed relevance tensor $(U, N_{\text{eff}})$ obeying exact Beta-posterior update $\frac{\kappa u_0 + M_{\text{pos}}}{\kappa + N_{\text{eff}}}$ with cluster deduplication and zero gradient bleed into truth or base weights |
| **LADC Dynamical Activation ($H = A$), Relaxation & Strong-Cue Recovery** | Static cosine attention has no temporal working-memory momentum, no active/latent phase boundary, and can starve latent items forever | Exact continuous-time ODE state $A(t+\Delta t)$ with usefulness-modulated excitation $Q(1+\alpha(2U-1))$, guaranteed recovery bound $\alpha < \alpha_{\max}$, and round-robin latent probing under strict token caps |
| **Contextual Pairing Matrix ($W$)** | Multi-hop graph spreading pollutes primary retrieval and inflates hubs regardless of context | Read-only 1-hop contextual edge tensor $W_{u \to v \mid C} > w_0$ that never alters direct LADC selection and fits strictly within leftover budget |
| **Ephemeral Lobby vs. Durable Store** | Writing live multi-brain chatter directly into permanent weights pollutes LTM | Separate volatile in-RAM Lobby scratchpad tensor (room-gated `{project, task}`, corroboration counter, TTL, zero WAL/hash) flushing only unpromoted `failure` vectors on `close` |

---

## 9. Architectural Status Matrix (Six-Dimension Honest Audit)

> **Correction Notice:** An earlier revision of this section labeled these 18 subsystems `PASS` under a single parity column and omitted 5 Layer-1 subsystems (Disk WAL/Quotas, Bi-Temporal `valid_from`/`valid_until` & `MemoryScope`, Feedback v2 `RelevanceJournal`, Consolidation 3-Stage Routing, and Multi-Model Indexing/`ContextBuilder`). Passing Python tests (`18/18` in `run_full_ember_parity_audit.py`) establish **Python behavioral parity only** — not native weight-space execution, ASI runtime completeness, or differential equivalence against compiled `embers._native`. See [`ARCHITECTURAL_MIGRATION_AUDIT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/ARCHITECTURAL_MIGRATION_AUDIT.md) for the complete 23-subsystem audit and 6-stage migration roadmap.

| # | Ember Capability | `SPEC` | `BEHAV (Py)` | `WEIGHT_REP` | `WEIGHT_EXEC` | `NATIVE_ASI` | `VERIF_EQUIV` | Primary Layer-2 File |
|---|---|---|---|---|---|---|---|---|
| `C01` | Append-Only Store, SHA-256 Seals, CAS, Rollback | YES | YES | PARTIAL (`K,V`) | PARTIAL | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C02` | Hard Room Isolation (`PERSONAL \| PROJECT \| TASK \| UNSCOPED`) | YES | YES | PARTIAL | YES | PROTOTYPE_C | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C03` | Ebbinghaus Read-Time Decay + Spaced Repetition | YES | YES | NO (dicts) | PARTIAL | PARTIAL (bias arg) | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C04` | Zero-Decay `FAILURE` Inhibitory Bank | YES | YES | YES (`K_fail,V_fail`) | YES | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C05` | Semantic Conflict Engine + Non-Averaging Split | YES | YES | PARTIAL | PARTIAL (`TR-CE` standalone) | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) / [`memory_fabric_v2.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_v2.py) |
| `C06` | Proposal Staging ($\gamma=0$) + `PromotionPolicy` | YES | YES | NO (dicts) | NO | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C07` | ELLA Epistemic Ledger + Spectral Paraphrase Collapse | YES | YES | NO (`S-ELLA` standalone) | NO (`S-ELLA` standalone) | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) / [`memory_fabric_v2.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_v2.py) |
| `C08` | FUR Split-Feedback Usefulness ($U, W, N_{\text{eff}}$) + Truth Firewall | YES | YES | NO (dicts) | NO | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) |
| `C09` | LADC Heat ($H=A$) ODE + Strong-Cue Recovery + EVT Scaling | YES | YES | PARTIAL | PARTIAL (`EVT` standalone) | PROTOTYPE_C | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) / [`memory_fabric_v2.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_v2.py) |
| `C10` | Pairing Matrix V1 (1-hop contextual edges, non-interfering) | YES | YES | NO (`P_C` standalone) | NO (`P_C` standalone) | PROTOTYPE_C | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) / [`memory_fabric_v2.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_v2.py) |
| `C11` | Consolidation / LTM (excludes `REFLECTIVE`, frozen sources) | PARTIAL | PARTIAL | PARTIAL (`H-MoP` standalone) | PARTIAL | NO | NO | [`memory_fabric.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric.py) / [`memory_fabric_v2.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_v2.py) |
| `C12` | Computed Lifecycle Classifier (ignores legacy `verify_status`) | YES | YES | NO | NO | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) *(behavioral adapter)* |
| `C13` | Episodic Segmentation (4 boundary signals + `size` cap) | YES | YES | NO | NO | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) *(behavioral adapter)* |
| `C14` | Metacognitive Reflection Engine (24h cooldown, non-mutating) | YES | YES | NO | NO | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) *(behavioral adapter)* |
| `C15` | Sessions, Agent Registry, Namespace ACLs, `AgentView`, `audit_write` | YES | YES | N/A (`CONTROL_PLANE`) | NO (Py) | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) |
| `C16` | Context Orientation (`Contract 02` territory & byte budget) | YES | YES | NO | NO | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) *(behavioral adapter)* |
| `C17` | Lobby V2 (TTL, peer contributions, crash-safe idempotent handoff) | YES | YES | NO (volatile dicts) | NO | NO | NO | [`memory_fabric_complete.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_complete.py) *(behavioral adapter)* |
| `C18` | Independent Integrity Audit + Real `/observe` Bridge & SSE | YES | LIVE_EVENT_OBS (5/15 domains) | N/A (`EXTERNAL`) | N/A | NO | NO | [`memory_fabric_observe.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_observe.py) + [`memory_fabric_observe_server.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/src/memory_fabric_observe_server.py) |
| `C19–C23` | Disk WAL/Quotas, Bi-Temporal/Scope, Feedback v2 Replay, 3-Stage Consol., Multi-Model Index/`ContextBuilder` | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** | *Unimplemented — tracked in `ARCHITECTURAL_MIGRATION_AUDIT.md`* |
