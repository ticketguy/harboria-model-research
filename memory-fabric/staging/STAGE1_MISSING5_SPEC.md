# Stage 1 Track 1B Specification: Five Omitted Layer-1 Subsystems (`embers-diaries`)

> **Scope:** Exact code-verified specification of the five Layer-1 subsystems from `/home/ticket/workspaces/memory-fabric/embers-diaries/` omitted from earlier Layer-2 work (`paper/ARCHITECTURAL_MIGRATION_AUDIT.md` matrix rows `02`, `03`, `11`, `14` [3-stage routing], and `15`).
> **Method:** Every symbol, schema, formula, invariant, rejection condition, and edge case below is cited directly from the read source files. Every subsystem concludes with an explicit Layer-2 target mapping across **Weight-Resident / Auxiliary Tensors**, **Sparse CSR / Index Operators**, and **Deterministic Control Plane**.

---

## Subsystem 1: Crash-Safe WAL, Atomic `.ember` Persistence & Byte Quotas

### 1.1 Source Files & Symbols
- `embers/engine/wal.py`: `WAL_BACKEND`, `WALEntry` (L100–117), `WriteAheadLog` (L120–184), Python fallback `_append_wal_pending`, `_append_wal_commit`, `_recover_wal_lines`, `_checkpoint_wal` (L33–95)
- `embers/storage/format.py`: `STORAGE_FORMAT_BACKEND`, `encode`, `decode`, `encode_index`, `decode_index`, `is_msgpack_available`, `backend_name` (L1–68)
- `embers/storage/store.py`: `WriteGroup` (L114–141), `current_write_group`/`bind_write_group`/`reset_write_group` (L98–111), `_StoreTransactionLock` (L143–173), `PhysicalStore` (L176–582)
- `rust/ember_core/src/quota.rs`: `Guard` (L10–17), `usage` (L19–33), `limit` (L37–44), `locked` (L46–56), `commit_reserve` (L58–60), `pending_reserve` (L62–79), `recovery_reserve` (L81–88), `admit_append` (L90–126), `admit` (L128–142), `configure` (L144–159)
- `rust/ember_core/src/lib.rs`: `durable_append` (L287–297), `durable_append_frames` (L302–321), `PendingWalEntry`/`CommittedWalEntry`/`SupersessionEntry` (L323–345), `pending_wal_lines` (L364–413), `compact_wal` (L415–421), `write_synced_temporary_file` (L439–455), `atomic_write_new_file` (L457–478), `replace_path`/`atomic_replace_file` (L480–530), `advance_source_epoch` (L536–557), `StoreFileLock` + `acquire_store_lock` (L562–595), `write_record_transaction` (L694–727), `write_record_batch` (L736–824), `configure_store_quota`/`store_byte_usage` (L826–836), `recover_record_transactions` (L846–892), `python_to_msgpack`/`encode_record`/`decode_record` (L954–1006, L1147–1169)
- `embers/core/errors.py`: `BatchQuotaExceeded` (L11–21), `StorageLimitError` (L24–41), `ConcurrentModificationError` (L44–86)
- `embers/db.py`: `EmberDB.grouped_writes`, `_commit_group`, `_rollback_group`, `drop_staged_tail`, `precheck_write`, `storage_usage`, `checkpoint` (L316–445, L2150–2160)
- `embers/config.py`: `StorageConfig` (L110–116), `load_config` quota/log path guard (L397–405, L475–478)

### 1.2 On-Disk Directory Layout & Serialization Schema
1. **Store Root (`store_path/`)**:
   - `records/{record_id}.ember` — immutable per-record binary payload (`PhysicalStore._write_record_file`, `store.py:427-434`).
   - `wal.jsonl` — append-only newline-delimited JSON WAL (`wal.py:97`).
   - `meta/store.json` — `{"version": "1.0", "created_at": iso8601, "engine": "ember_diaries", "record_count": int, "last_write"?: iso8601}` (`store.py:225-232, 542-558`).
   - `meta/source_epoch.json` — `{"epoch": uint64}` (`store.py:233-235, 389-409`; `lib.rs:536-557`).
   - `meta/storage-limits.json` — `{"max_total_bytes": uint64}` (`quota.rs:35, 154`).
   - `.ember.lock` — Rust `File::lock()` inter-process store lock (`store.py:207`, `lib.rs:586-595`).
   - `.ember.capacity.lock` — Rust `File::lock()` inter-process quota admission lock (`quota.rs:51-53`).
   - Sidecars (never mutate `.ember` files, written via `atomic_replace` / `_quota_atomic_replace` in `embers/engine/writer.py`):
     - `supersessions/{record_id}.superseded` (`{"old_id", "new_id", "timestamp"}`, `writer.py:274-284`, `lib.rs:894-912`).
     - `deprecations/{record_id}.deprecated` (`{"record_id", "reason", "note", "written_by", "timestamp"}`, `writer.py:375-386`).
     - `access/{record_id}.access` (`{"record_id", "access_count", "last_accessed"}`, `writer.py:328-341`).
     - `annotations/{record_id}.annotations.jsonl` (`writer.py:410-418`).
2. **Record Wire Format (`embers/storage/format.py`)**:
   - Primary (`rust-rmpv`): `encode_record` / `decode_record` via `rmpv` MessagePack (`lib.rs:1147-1169`). `decode_record` attempts `rmpv::decode::read_value` consuming the entire buffer; on trailing bytes or decode error, falls back to `serde_json::from_slice` -> `json_to_msgpack`.
   - Python fallback: `msgpack.packb(data, use_bin_type=True)` / `msgpack.unpackb(raw, raw=False)` if installed, else UTF-8 JSON (`json.dumps(data, ensure_ascii=False)`).
   - Index/sidecar format (`encode_index` / `decode_index`): always compact UTF-8 JSON (`indent=None`, `ensure_ascii=False`).
3. **WAL Frame Schema (`lib.rs:323-338`, `wal.py:100-118`)**:
   - `PENDING` frame: `{"wal_id": str, "operation": str, "record_id": str, "data": object, "status": "PENDING", "timestamp": iso8601}`.
   - `COMMITTED` frame: `{"wal_id": str, "status": "COMMITTED", "timestamp": iso8601}`.
   - Framing constraint: every WAL line MUST be a single JSON object containing zero `\n` (`0x0A`) or `\r` (`0x0D`) bytes (`lib.rs:308-313, 1228-1232`).

### 1.3 Locking, Atomic Primitives & Transaction Protocol
1. **Shared Two-Tier Lock (`_StoreTransactionLock`, `store.py:143-173, 204-207`)**:
   - Keyed in `PhysicalStore._shared_locks` by `os.path.normcase(str(self.root.resolve()))` so multiple `EmberDB` handles in one process share one `threading.RLock` + thread-local `depth` counter + Rust `StoreFileLock` (`File::lock()` on `.ember.lock`).
2. **Atomic File Creation (`atomic_write_new_file`, `lib.rs:439-478`)**:
   - Writes payload to PID+counter sibling `.{name}.{pid}.{counter}.tmp` opened with `create_new(true)` (`O_CREAT|O_EXCL`), calls `write_all` -> `flush` -> `sync_all` (`fsync`), closes file, then publishes via `fs::hard_link(&temp, path)` and unlinks `&temp`.
   - Returns `Ok(true)` if newly created, `Ok(false)` if `path` already existed (`AlreadyExists`) — **never overwrites an existing `.ember` file**.
3. **Atomic Replacement (`atomic_replace_file`, `lib.rs:480-530`)**:
   - Writes and `sync_all`s sibling temp file, then atomically replaces destination via `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` on Windows or `fs::rename` on POSIX.
4. **Single-Record Transaction (`write_record_transaction`, `lib.rs:694-727`)**:
   1. Validate `data["data"]["primary_context"]` via `domain::context` if `record_type` in `{"node", "document"}`.
   2. Serialize `PENDING` and `COMMITTED` WAL frames; compute transaction peak bytes:
      $$\text{peak} = |{\text{pending}}| + \max(|{\text{commit}}|,\ \text{commit\_reserve}(\text{wal\_id})) + 2 + |{\text{record\_bytes}}| + |{\text{meta\_bytes}}|$$
   3. Call `quota::admit(&wal_path, peak)` **before** mutating `source_epoch.json`.
   4. Call `advance_source_epoch(root)` (increments `meta/source_epoch.json` atomically).
   5. `durable_append(wal.jsonl, pending)` (`write_all + flush + sync_all`).
   6. `atomic_write_new_file(records/{record_id}.ember, record_bytes)`.
   7. `durable_append(wal.jsonl, commit)`.
   8. `atomic_replace_file(meta/store.json, meta_bytes)` (if provided).
5. **Grouped Batch Transaction (`WriteGroup` / `write_record_batch`, `store.py:114-140, 331-388`, `db.py:345-445`, `lib.rs:736-824`)**:
   - `EmberDB.grouped_writes()` holds `self._store.lock` across the entire block, binds thread-local `ContextVar` `_WRITE_GROUP`, stages records in `WriteGroup` (checking duplicate IDs against `group.by_id` and `file_exists`), keeps index callbacks immediate so batch items see prior staged items while deferring `after_durability=True` observation callbacks until commit.
   - `write_record_batch` verifies equal array lengths and unique `record_ids`, computes summed `peak` (with `meta_bytes` counted once), calls `quota::admit` before `advance_source_epoch`, performs **one** `durable_append_frames` (`fsync`) for all `PENDING` lines, writes and `fsync`s each `.ember` file individually, performs **one** `durable_append_frames` (`fsync`) for all `COMMITTED` lines, and replaces `meta/store.json` once.
   - On `max_total_bytes` refusal when zero `.ember` files from the batch exist on disk, `PhysicalStore.commit_staged` raises `BatchQuotaExceeded(group.records)` (`store.py:365-367`), and `_rollback_group` unindexes non-durable staged records and discards staged receipts (`db.py:395-408`).
6. **Crash Recovery & WAL Compaction (`lib.rs:364-421, 847-892`, `store.py:237-267`)**:
   - `pending_wal_lines` streams `wal.jsonl`, skips empty or malformed JSON lines (torn tail writes), retains the latest `PENDING` entry per `wal_id` not present in `committed`.
   - `recover_record_transactions` runs `quota::admit(..., 0)`, advances `source_epoch` if `pending` is non-empty, and for each `"write"` entry converts `entry.data` via `json_to_msgpack` -> `rmpv::encode`, calls `atomic_write_new_file` (idempotent if `.ember` already landed), and appends `COMMITTED`. Failures are collected in `failed` and raise `RuntimeError` (`store.py:252-254`).
   - `compact_wal` / `checkpoint_wal` rewrites `wal.jsonl` atomically with only remaining uncommitted `PENDING` lines.

### 1.4 Byte Quotas & Mathematical Admission Formulas
1. **Python Pre-WAL Limits (`PhysicalStore._check_write_limits`, `store.py:436-447`)**:
   - `max_record_bytes > 0`: rejects if $|\text{raw}| > \text{max\_record\_bytes}$ with `StorageLimitError("storage.max_record_bytes", max, attempted)` (HTTP `413` in `api/__init__.py:121`).
   - `max_store_bytes > 0`: computes $\text{current} = \sum_{f \in \text{records/*.ember}} \text{size}(f)$; rejects if $\text{current} + \text{extra\_bytes} + |\text{raw}| > \text{max\_store\_bytes}$ with `StorageLimitError("storage.max_store_bytes", max, attempted)` (HTTP `507`).
2. **Rust Total-Store Quota (`rust/ember_core/src/quota.rs`)**:
   - `usage(root)`: recursive sum of `fs::symlink_metadata(&path).len()` across **all files below `root`**. Excludes filesystem block overhead, RAM, and external paths (`store.py:567-568`).
   - `commit_reserve(wal_id)` = $|\text{json\_bytes}(\text{wal\_id})| + 256$.
   - `pending_reserve(root, line)`: for uncommitted `"write"` entries, $\text{commit\_reserve}(\text{wal\_id}) + (|\text{rmpv}(\text{data})| \text{ if } \text{records/\{id\}.ember} \text{ absent else } 0)$.
   - `recovery_reserve(root)`: sum of `pending_reserve` across all uncommitted `PENDING` entries in `wal.jsonl`.
   - **Admission inequality (`quota::admit`, `quota.rs:128-142`)**:
     $$\text{usage}(\text{root}) + \text{recovery\_reserve}(\text{root}) + \text{growth} \le \text{cap}$$
     checked with overflow-safe `checked_add`. If `.ember.capacity.lock` is already held reentrantly on the current thread (`HELD` TLS set), `recovery` reserve is treated as `0` in nested `admit` calls so top-level transaction peak admission is not double-counted.
   - `admit_append` (`quota.rs:90-126`): for standalone `COMMITTED` WAL appends (outside an active capacity guard), requires `{record_id}.ember` to exist on disk (rejects `"cannot commit missing record"` otherwise), subtracts that `wal_id`'s `pending_reserve` from `recovery_reserve`, and checks `usage + reserve + growth <= cap`.

### 1.5 Error Conditions & Edge Cases
- **Symlink Prohibition (`quota.rs:25-27`)**: `usage(root)` fails with `InvalidInput` (`"quota-managed stores cannot contain symlinks"`) on any symlink inside `root`.
- **Immutable Quota Policy (`quota.rs:148-153`)**: Once `meta/storage-limits.json` is written, reconnecting with a different nonzero `max_total_bytes` fails with `"persisted total-byte cap differs; explicit migration required"`. `max_total_bytes = 0` inherits the persisted cap (`config.py:115`). Configuring `max_total_bytes > 0` without `rust-pyo3` raises `RuntimeError("total-store quota requires native storage")` (`store.py:212-213`).
- **Logging Path Separation (`config.py:475-478`)**: Quota-managed stores reject `logging.file` located inside `storage.path` (`ConfigError`).
- **Integer / MessagePack Range (`lib.rs:967-976, 1141-1143`)**: `python_to_msgpack` rejects integers outside `i64`/`u64` and `rmpv::Value::Ext`.
- **Non-finite Floats & Hash Integrity (`integrity.py:32-44`, `lib.rs:1037-1042`)**: `NaN`/`Inf` and non-string dict keys are rejected before sealing (`ValueError` / `TypeError`); `PhysicalStore.read`/`read_strict` verifies `SHA-256` whenever `content_hash is not None`, raising `RecordIntegrityError`.
- **Fallback Asymmetry (`store.py:54-69`)**: Python fallback `_atomic_write_new` uses `exists()` + `temp.rename()` (not `hard_link`), so concurrent multi-process safety requires `rust-pyo3`.

### 1.6 Layer-2 Mapping (`Memory Fabric -> ASI`)
- **Deterministic Control Plane (100%)**: WAL (`PENDING`/`COMMITTED` framing, `fsync`, crash recovery), `.ember`/`.asi` atomic file creation (`hard_link` / `MoveFileExW`), `.ember.lock` / `.ember.capacity.lock` inter-process file locks, `meta/source_epoch.json`, and `quota.rs` recursive byte-cap admission belong strictly in the **deterministic control plane** (Rust/C native storage runtime, never neural weights).
- **Weight-Resident / Auxiliary Tensor**: Only the serialized `embedding` vectors (`K, V`) and scalar tensor sections (e.g. `.asi` Section 5 `MEMORY_FABRIC`) are loaded from persistent binary sections into contiguous `float64`/`int32` memory buffers after WAL/quota admission succeeds.
- **Sparse CSR**: None (adjacency/index persistence lives on disk as `.asi` index sections / JSON sidecars under the same quota budget).

---

## Subsystem 2: Bi-Temporal Validity (`valid_from`, `valid_until`) & Orthogonal `MemoryScope` (`TASK | AGENT | LILACORE`)

### 2.1 Source Files & Symbols
- `embers/core/record.py`: `EmberRecord` time fields (L45–49), `is_current` (L108–110), `is_active` (L113–131), `is_head` (L134–136), `age_seconds` (L138–142), `canonical_hash_payload` (L144–187), `to_dict`/`from_dict` (L233–312)
- `embers/core/edge.py`: `EdgeRef` time fields (L32–35), `is_active` (L37–44), `to_dict`/`from_dict` (L46–73)
- `embers/core/types.py`: `MemoryType` (L32–61), `MemoryRoom` (L64–98), `MemoryScope` (L101–110), `DeprecationReason.EXPIRED` (L284)
- `embers/index/timeline.py`: `TimelineIndex` (L17–133)
- `embers/engine/reader.py`: `ReadEngine.get` (L25–67), `get_history` (L81–96), `get_at` (L98–111)
- `embers/db.py`: `EmberDB.get_at` (L574–576), `timeline` (L2091–2095), `latest` (L2097–2099)
- `embers/query/engine.py`: `QueryEngine.timeline` (L131–137), `latest` (L139–143)

### 2.2 Bi-Temporal Schema & Time Axes
1. **Axis 1 — Transaction / Write Time (`created_at`)**:
   - `EmberRecord.created_at: datetime` (default `datetime.utcnow`, `record.py:46`) and `EdgeRef.created_at: datetime` (`edge.py:33`).
   - Sealed in `canonical_hash_payload()` as `self.created_at.isoformat()` (`record.py:153`).
   - Indexed in `TimelineIndex` per `namespace` as sorted list of `(iso_timestamp: str, record_id: str)` maintained via `bisect.insort` (`timeline.py:29, 57-63`).
   - Point-in-time lineage query `ReadEngine.get_at(record_id, timestamp)` (`reader.py:98-111`) resolves `history = self.get_history(record_id)` (linear `supersession` chain oldest $\to$ newest) and returns the **last** element satisfying `r.created_at <= timestamp` (or `None` if none).
2. **Axis 2 — Valid / World Time (`valid_from`, `valid_until`)**:
   - `valid_from: datetime | None = None`, `valid_until: datetime | None = None` on both `EmberRecord` (`record.py:47-48`) and `EdgeRef` (`edge.py:34-35`).
   - Sealed in `EmberRecord.canonical_hash_payload()` (`record.py:154-155`) as ISO-8601 strings or `None`, so validity bounds are tamper-evident.
   - `EmberRecord.is_active` (`record.py:113-131`):
     $$\text{is\_active}(r, t_{\text{now}}) \iff \neg r.\text{deprecated} \land (r.\text{valid\_from} = \varnothing \lor t_{\text{now}} \ge \text{utc}(r.\text{valid\_from})) \land (r.\text{valid\_until} = \varnothing \lor t_{\text{now}} \le \text{utc}(r.\text{valid\_until}))$$
     (Closed interval $[v_f, v_u]$; open-ended when either bound is `None`).
   - Note: `ConsolidationEngine.create_consolidation_record` sets `valid_from = min(_tz_safe(r.created_at) for r in source_records)` (`consolidation.py:158, 169`).

### 2.3 Orthogonal Axes: `MemoryType` $\times$ `MemoryRoom` $\times$ `MemoryScope`
- **`MemoryType` (`types.py:32-61`)** — *WHAT KIND* of memory: `unscoped | raw | skill | failure | episodic | connective | reflective`.
- **`MemoryRoom` (`types.py:64-98`)** — *WHERE* it belongs (retrieval isolation door): `personal | project | task | unscoped`. Set at write time, never inferred from text, `UNSCOPED` never promoted to `PERSONAL`/`PROJECT`.
- **`MemoryScope` (`types.py:101-110`)** — *TREE LEVEL* in a multi-agent store:
  ```python
  class MemoryScope(str, Enum):
      TASK     = "task"
      AGENT    = "agent"
      LILACORE = "lilacore"
  ```
  - Explicit invariant (`types.py:92-93, 102-106`): *"MemoryScope (task / agent / lilacore) is a different axis: tree level in a multi-agent store. Do not use MemoryScope as the room."*
  - **Layer-1 Implementation Gap Observed**: Although `MemoryScope` is defined in `embers/core/types.py` and re-exported in `embers/__init__.py:34,48`, neither `EmberRecord`, `MasterIndex`, `QueryEngine`, nor `EmberDB` stores, indexes, or filters by `MemoryScope` yet. Layer-2 must materialize `MemoryScope` as an explicit orthogonal `int8`/`uint8` tensor axis (`0=TASK, 1=AGENT, 2=LILACORE`) rather than overloading `MemoryRoom`.

### 2.4 Invariants, Error Conditions & Edge Cases
1. **Naive vs. TZ-Aware Datetime Hazards (Directly Observed)**:
   - `EmberRecord.created_at` and `EdgeRef.created_at` default to `datetime.utcnow` (**naive**!), whereas `datetime.now(timezone.utc)` is **tz-aware** (`record.py:46, 117`, `edge.py:33, 39`).
   - `EmberRecord.is_active` (`record.py:119-129`) and `age_seconds` (`record.py:140-141`) normalize naive `valid_from`/`valid_until`/`created_at` via `.replace(tzinfo=timezone.utc)`.
   - **Bug in `EdgeRef.is_active` (`edge.py:39-44`)**: compares `datetime.now(timezone.utc)` directly with `self.valid_from` / `self.valid_until` *without* naive-to-UTC normalization — raises `TypeError: can't compare offset-naive and offset-aware datetimes` if `EdgeRef` has naive bounds.
   - **Bug in `ReadEngine.get_at` (`reader.py:108`)**: compares `r.created_at <= timestamp` directly without normalizing naive vs aware `datetime`s.
   - **Hazard in `TimelineIndex` (`timeline.py:87-94, 100-111`)**: uses lexicographical ISO-8601 string comparison (`bisect_left((start_iso,))`, `bisect_right((end_iso + "z",))`, default end `"9999-12-31T23:59:59"`). Mixing naive timestamps (no offset suffix) and `+00:00` or non-UTC offsets in the same namespace orders `"2026-01-01T12:00:00+00:00"` vs `"2026-01-01T12:00:00.123456"` incorrectly (`'+'` ASCII `43` < `'.'` ASCII `46`), and `timeline.range_query` does not filter `valid_from`/`valid_until`.
2. **Active Window vs. `ReadEngine.get()` / `QueryEngine`**:
   - `ReadEngine.get()` (`reader.py:25-67`) filters `deprecated` and `superseded` via sidecars, but does **not** filter by `EmberRecord.is_active` (`valid_from` / `valid_until`). Callers expecting valid-time filtering must evaluate `is_active` explicitly or expire records via `DeprecationReason.EXPIRED`.
3. **`get_at` Single-Lineage Assumption (`db.py:850`, `reader.py:98-111`)**:
   - `get_at` walks linear `get_supersession_chain`; if a record was branched (multiple `supersedes` children), `get_history` follows only the sidecar `new_id` pointer.

### 2.5 Layer-2 Mapping (`Memory Fabric -> ASI`)
- **Weight-Resident / Auxiliary Tensors**:
  - Store `created_at_ns: int64[N]`, `valid_from_ns: int64[N]` (`INT64_MIN` sentinel for `None`), `valid_until_ns: int64[N]` (`INT64_MAX` sentinel for `None`), normalized strictly to **UTC nanoseconds** at write/ingest time.
  - Store `scope_ids: uint8[N]` (`0=TASK, 1=AGENT, 2=LILACORE`) orthogonal to `room_ids: uint8[N]` and `type_ids: uint8[N]`.
  - Pre-softmax retrieval mask adds $-\infty$ whenever `t_query < valid_from_ns[i]` or `t_query > valid_until_ns[i]` (when temporal validity gating is enabled) or `scope_ids[i]` is outside the allowed scope mask.
- **Deterministic Control Plane**:
  - Canonical ISO-8601 strings (`created_at`, `valid_from`, `valid_until`) remain in the SHA-256 hash payload and audit record; `get_at(record_id, timestamp)` lineage replay executes over the version-chain DAG in the control plane using UTC-normalized timestamps.

---

## Subsystem 3: Feedback v2 Split Channels, `activation_step` & Canonical `RelevanceJournal`

### 3.1 Source Files & Symbols
- `embers/core/feedback.py`: `FeedbackOutcome` (10 values, L13–23), `FeedbackAttribution` (6 values, L26–32), `FeedbackChannel` (2 values, L35–37), `Feedback` (`validate`, `to_dict`, `from_submission`, `from_dict`, L40–223)
- `embers/cognitive/feedback_dynamics.py`: `DYNAMICS_VERSION` (L14), `_bounded` (L17–22), `bounded_update` (L25–30), `pair_weight` (L33–35), `preview_memory_bias` (L38–52), `activation_step` (L55–87)
- `embers/cognitive/feedback_replay.py`: `REPLAY_VERSION` (L16), `RELATIONS` (L18), `Credit` (L31–53), `Dependency` (L56–63), `RelevanceDecision` (L66–99), `Revision` (L102–120), `Projection` (L123–135), `RevisionConflict` (L138–139), `RelevanceJournal` (L142–273)
- `embers/cognitive/feedback_durable.py`: `_KIND` (L22), `DurableRelevanceJournal` (L38–207)
- `embers/db_feedback.py`: `give_feedback`, `feedback_for`, `get_feedback`, `relevance_journal` (L8–70)

### 3.2 Feedback v2 Schema, Enumerations & Channel Firewall
1. **10 `FeedbackOutcome` values (`feedback.py:13-23`)**:
   `useful`, `irrelevant`, `correct`, `incorrect`, `confirmed`, `contradicted`, `stale`, `misleading`, `successful`, `unsuccessful`.
2. **6 `FeedbackAttribution` values (`feedback.py:26-32`)**:
   `retrieval_failure`, `memory_failure`, `stale_memory`, `reasoning_failure`, `context_failure`, `user_correction`.
3. **2 `FeedbackChannel` values (`feedback.py:35-37`)**:
   `relevance`, `correctness`.
4. **Validation & Channel Separation (`Feedback.validate`, `feedback.py:63-137`)**:
   - Validates `retrieval_context` via `primary_context.validate_context` (`None` or non-blank `str`).
   - `type(schema_version) is int` (rejects `bool`) and `schema_version in (1, 2)`.
   - **v1 (`schema_version == 1`)**: forbids all v2 fields (`channel`, `outcome_id`, `context_id`, `context`, `signal`, `supporting_refs`).
   - **v2 (`schema_version == 2`)**:
     - Requires nonempty stripped `str` for `memory_id`, `agent_id`, `outcome_id`, `context_id`.
     - Requires `isinstance(context, dict)` serializable with `json.dumps(context, allow_nan=False)` (finite JSON only).
     - Forbids legacy `usefulness is not None` and `accuracy is not None`.
     - Requires `supporting_refs` to be `list` of nonempty stripped `str`.
     - **Channel = `RELEVANCE`**:
       - `outcome` $\in \{\text{USEFUL}, \text{IRRELEVANT}, \text{MISLEADING}\}$ (the other 7 outcomes are rejected).
       - `type(signal) in (int, float)` (rejects `bool`), `math.isfinite(signal)`, $-1 \le \text{signal} \le 1$.
       - `USEFUL` $\implies \text{signal} > 0$; `IRRELEVANT | MISLEADING` $\implies \text{signal} \le 0$.
     - **Channel = `CORRECTNESS`**:
       - `outcome` $\in \{\text{CORRECT}, \text{INCORRECT}, \text{CONFIRMED}, \text{CONTRADICTED}\}$.
       - `signal` MUST be `None`.
       - `supporting_refs` MUST be non-empty (`"correctness requires supporting_refs; references are not verification"`).
   - **Auth & Persistence (`from_submission` & `give_feedback`)**:
     - `from_submission` binds authenticated `agent_id` (ignores body attribution as auth), enforces `body["memory_id"] == memory_id` if present, rejects unknown v2 keys (`feedback.py:176-185`).
     - `db.give_feedback` (`db_feedback.py:8-36`) requires target record to exist with `record_type in {NODE, DOCUMENT}` and writes a `RecordType.FEEDBACK` record in `target.namespace` with `EdgeType.FEEDBACK_ON` edge.
   - **ELLA Truth Authority**: Neither `Feedback` (v1 or v2) nor `RelevanceJournal` can mutate ELLA truth state; `preview_memory_bias` explicitly returns `current` unchanged for `CORRECTNESS` and rejects `schema_version != 2`.

### 3.3 Mathematical Formulas (`feedback_dynamics.py`)
1. **Bounded Credit Update (`bounded_update`, L25–30)**:
   For `current` $\in [-1, 1]$, `credit` $\in [-1, 1]$, `rate` $\in [0, 1]$ (all finite `int|float`, `bool` rejected):
   $$\text{bounded\_update}(s, c, r) = \operatorname{clip}(s + r \cdot c,\ -1.0,\ 1.0)$$
2. **Non-Negative Pair Readout (`pair_weight`, L33–35)**:
   $$w_{\text{pair}}(s) = \max(0.0, s), \quad s \in [-1, 1]$$
   (Signed state retains negative inhibition in $[-1, 0)$ while retrieval only emits $\ge 0$ weight.)
3. **Continuous Active/Latent Transfer (`activation_step`, L55–87)**:
   Given $A \in [\varepsilon, 1-\varepsilon]$, $d \in [0, 1]$ (`direct`), $q \in [d, 1]$ (`cue`), $b \in [-1, 1]$ (`bias`), $\Delta t \ge 0$ (`elapsed`), $0 < \varepsilon < 0.5$, $0 \le \mu < 1$, $\delta > 0$, $\rho > 0$ (all finite `int|float`):
   $$u = \rho \cdot q \cdot (1 + \mu b), \qquad v = \rho \cdot \bigl((1 - d)(1 - \mu b) + \delta\bigr), \qquad T = u + v > 0$$
   $$A_{\text{eq}} = \varepsilon + (1 - 2\varepsilon)\frac{u}{T}, \qquad f = -\operatorname{expm1}(-T \cdot \Delta t)$$
   $$A' = \operatorname{clip}\bigl(A + (A_{\text{eq}} - A) \cdot f,\ \varepsilon,\ 1 - \varepsilon\bigr), \qquad L' = 1 - A'$$

### 3.4 Canonical `RelevanceJournal` & `DurableRelevanceJournal`
1. **Data Types (`feedback_replay.py:18-136`)**:
   - Supported pair relations: `RELATIONS = {"explains", "requires", "warns_about", "alternative"}`.
   - `Credit(memory_version, value, to_version=None, relation=None)`: `value` $\in [-1, 1]$; if `to_version is None`, `relation` must be `None`; else `relation in RELATIONS`. Key is `(memory_version, to_version, relation)`.
   - `RelevanceDecision(outcome_id, status, credits, depends_on, report_ids, reason)`:
     - `status` $\in \{\text{"accepted"}, \text{"pending"}, \text{"retracted"}\}$; `reason` non-empty `str`.
     - Tuple fields (`credits`, `depends_on`, `report_ids`) must be exact `tuple`s of typed items with no duplicate `report_ids`, `credit.key`, or `dep.outcome_id`.
     - **Conservation bound**: $\sum_{c \in \text{credits}} |c.\text{value}| \le 1$ (`math.fsum`, `feedback_replay.py:93-94`).
     - `"accepted"` requires non-empty `credits` and `report_ids`; `"pending"`/`"retracted"` forbid `credits`.
2. **Resolution, CAS & Replay Invariants (`RelevanceJournal.resolve` & `_project`)**:
   - `actor` must be in immutable `frozenset` `authorized_resolvers` (`PermissionError` otherwise).
   - `(actor, request_id)` is idempotent; reusing `request_id` with different `decision` or `expected_revision` raises `RevisionConflict`.
   - CAS check: `expected_revision == current_revision` (exception: retry `expected_revision == 0` when `head.revision == 1 and head.decision == decision` returns `head`). Re-submitting identical `decision` to existing head is a no-op returning `head` (no generation bump).
   - `order` is fixed at first resolution of `outcome_id` (`head.order if head else len(self._heads)`).
   - Dependencies: every `dep` in `depends_on` must reference an earlier `outcome_id` (`parent.order < order`) with exact `parent.revision == dep.revision`, and if `status == "accepted"`, `dep.outcome_id` must be currently in `effective_revisions`.
   - **Replay (`_project`, L224–254)**: folds `self._heads` sorted by `order` (never subtracting clipped updates on later corrections!):
     - Non-`"accepted"` -> `inactive[outcome_id] = status`.
     - Any `dep` with `effective.get(dep.outcome_id) != dep.revision` -> `inactive[outcome_id] = "dependency_requires_revalidation"`.
     - Otherwise folds every `Credit` via `bounded_update(state, credit.value, memory_rate|pair_rate)` and records `effective[outcome_id] = head.revision`.
3. **Durable Persistence (`DurableRelevanceJournal`, `feedback_durable.py`)**:
   - Requires `STORE_LOCK_BACKEND == "rust-pyo3"`.
   - Policy record ID = `uuid5(NAMESPACE_URL, json(["ember.canonical-relevance.v1", namespace, context_id]))`. Diffs against persisted policy fail closed (`ValueError("journal policy differs; explicit migration required")`).
   - Revision event ID = `uuid5(NAMESPACE_URL, f"{root_id}:{sequence}")`, hash-chained via `previous_hash == previous.content_hash` (`RecordType.RAW`, `retrieval_candidate=False`, `training_candidate=False`).
   - `_load()` scans physical `store.all_ids()` under lock (failing closed on unreadable, unsealed, or actor/sequence/hash-mismatched records).
   - `_validate_sources()` verifies every `report_id` is a valid v2 `RELEVANCE` `Feedback` record matching `namespace`, `context_id`, `outcome_id`, and exact `context_json`, and every `credit` target (`memory_version` and optional `to_version`) is a durable memory (`NODE|DOCUMENT`) in `namespace` with `credit.memory_version` cited by at least one `report_id`.

### 3.5 Layer-2 Mapping (`Memory Fabric -> ASI`)
- **Weight-Resident / Auxiliary Tensors**:
  - `memory_bias[ctx, slot] ∈ [-1, 1]` (`float64`) and `activation_state[ctx, slot] ∈ [ε, 1-ε]` updated via compiled `activation_step` kernel (supporting `bias` & `μ` parameterization alongside `dynamics.rs`'s `U, α`).
- **Sparse CSR**:
  - `pair_state` `(memory_version, to_version, relation)` mapped into a per-(context, relation) sparse CSR matrix $S_C^{(r)} \in [-1, 1]^{N \times N}$ with readout matrix $W_C^{(r)} = \max(0, S_C^{(r)})$ (`pair_weight`).
- **Deterministic Control Plane**:
  - Feedback v2 ingestion & channel firewall (`RELEVANCE` vs `CORRECTNESS` + `supporting_refs`), `(actor, request_id)` idempotency, `expected_revision` CAS, dependency DAG validation, hash-chained revision log, and ordered `_project()` replay belong in the control plane, emitting deterministic updates into `memory_bias` and CSR $S_C^{(r)}$.

---

## Subsystem 4: 3-Stage Consolidation (`Sensory -> STM -> LTM`) & Ebbinghaus Decay

### 4.1 Source Files & Symbols
- `embers/cognitive/consolidation.py`: `_tz_safe` (L23–30), `ConsolidationEngine` (`classify_incoming`, `find_consolidation_candidates`, `create_consolidation_record`, `_auto_summarize`, `promote_to_short_term`, `promote_to_long_term`, L33–225)
- `embers/cognitive/decay.py`: `DecayEngine` (`effective_confidence`, `should_reinforce`, `decay_summary`, `rank_by_urgency`, L15–109)
- `embers/config.py`: `RetentionConfig` (L165–173)
- `embers/integration/memory_protocol.py`: `MemoryProtocol._decay_rate_by_type` / `_DEFAULT_DECAY_RATE_BY_TYPE` (L80–101)
- `embers/engine/writer.py` / `embers/db.py`: `record_access` sidecar reinforcement (`writer.py:321-354`, `db.py:535-540`)

### 4.2 Stage Routing, Decay Multipliers & Consolidation Rules
1. **Three Stages (Mapped to Namespaces, `consolidation.py:38-53`)**:
   - Defaults: `sensory_namespace="sensory"`, `short_term_namespace="short_term"`, `long_term_namespace="long_term"`, `consolidation_threshold=3`, `importance_threshold=0.7`.
2. **Incoming Classification (`classify_incoming`, L55–72)**:
   - If `record.confidence >= 0.7` AND (`"important" in record.tags` or `"verified" in record.tags`) $\to$ `long_term`.
   - Else if `record.access_count >= 3` $\to$ `short_term`.
   - Else $\to$ `sensory`.
3. **Stage Promotion & Decay Multipliers (Non-Destructive, L189–225)**:
   - **Sensory $\to$ Short-Term (`promote_to_short_term`)**: creates new `EmberRecord` in `short_term_ns`, `tags = record.tags + ["promoted_from_sensory"]`, `confidence = record.confidence`, `decay_rate = record.decay_rate * 0.7`, `origin = f"promoted_from:{record.id}"`, `parent_id = record.id`. Original remains intact in `sensory`.
   - **Short-Term $\to$ Long-Term (`promote_to_long_term`)**: creates new `EmberRecord` in `long_term_ns`, `tags = record.tags + ["promoted_to_long_term"]`, `confidence = min(record.confidence + 0.1, 1.0)`, `decay_rate = record.decay_rate * 0.3`, `origin = f"promoted_from:{record.id}"`, `parent_id = record.id`, `training_candidate = True`. Original remains intact.
4. **Candidate Grouping (`find_consolidation_candidates`, L74–124)**:
   - **Excludes `REFLECTIVE`**: drops any record with `(r.data or {}).get("memory_type") == "reflective"` (`MemoryType.REFLECTIVE.value`).
   - **Tag Groups**: groups records with non-empty `tags` by `tuple(sorted(r.tags[:3]))` (first 3 tags sorted); keeps groups with `len >= 2`.
   - **Temporal Proximity Groups**: sorts remaining records by `_tz_safe(r.created_at)`, buckets by `r.created_at.strftime("%Y-%m-%d-%H")` (1-hour wall buckets); keeps groups with `len >= consolidation_threshold` (3) unless `group_ids` is already a subset of an emitted tag group.
5. **Sleep-Time Consolidation Record (`create_consolidation_record`, L126–173)**:
   - **Non-destructive**: source records are **never** deprecated or modified (`"Sources are NOT deprecated — they remain in the store"`).
   - Payload `data`: `{"consolidated": True, "source_count": N, "source_ids": [...], "summary": summary or _auto_summarize(sources[:5]), "source_data": [r.data for r in sources if r.data]}`.
   - `tags`: `list(union(r.tags) | {"consolidated"})`.
   - **Weighted Confidence + Boost**:
     $$w_i = \max(r_i.\text{access\_count}, 1), \quad \bar{c} = \frac{\sum_i c_i w_i}{\sum_i w_i}, \quad c_{\text{new}} = \min(\bar{c} + 0.1,\ 1.0)$$
     (default `0.5` if $\sum w_i = 0$).
   - **Halved Minimum Decay**:
     $$\lambda_{\text{new}} = 0.5 \cdot \min_i (r_i.\text{decay\_rate})$$
   - `valid_from = min(_tz_safe(r.created_at) for r in source_records)`, `training_candidate = True`, `namespace = namespace or long_term_ns`.

### 4.3 Ebbinghaus Read-Time Decay (`DecayEngine`, `decay.py:15-109`)
- Defaults: `min_confidence = 0.01`, `reinforcement_bonus = 0.1`.
- Default per-`MemoryType` $\lambda_0$ (`config.py:166-173`, `memory_protocol.py:93-101`):
  `failure=0.0`, `skill=0.005`, `connective=0.005`, `raw=0.01`, `reflective=0.01`, `unscoped=0.01`, `episodic=0.02`.
- **Formula (`effective_confidence`, L34–65)**:
  - If $\lambda_0 \le 0$: return $c_0$ (`record.confidence`) immediately (zero-decay invariant for `FAILURE`).
  - $t_{\text{ref}} = \text{utc}(r.\text{last\_accessed} \text{ or } r.\text{created\_at})$; $\Delta t = (t_{\text{now}} - t_{\text{ref}}) / 3600.0$.
  - If $\Delta t \le 0$: return $c_0$.
  - Spaced repetition stability:
    $$S = 1.0 + \eta \cdot n_{\text{access}}, \qquad \lambda_{\text{eff}} = \frac{\lambda_0}{S}, \qquad c_{\text{eff}} = \max\left(c_{\min},\ c_0 \exp(-\lambda_{\text{eff}} \Delta t)\right)$$
- **Edge Cases**:
  - In `find_consolidation_candidates`, `(r.data or {}).get(...)` assumes `r.data` is `dict | None` (raises `AttributeError` if `r.data` is `str`/`list`); `r.created_at.strftime("%Y-%m-%d-%H")` uses raw `created_at` without `_tz_safe`, so mixed UTC/local offsets bucket by wall-clock hour rather than UTC hour.
  - In `DecayEngine.effective_confidence`, passing a naive `now` when `reference_time` is normalized to UTC raises `TypeError`.

### 4.4 Layer-2 Mapping (`Memory Fabric -> ASI`)
- **Weight-Resident / Auxiliary Tensors**:
  - `stage_ids: uint8[N]` (`0=SENSORY, 1=STM, 2=LTM`) + `H-MoP-LTM` (`HierarchicalMoPLTM`) Ridge leaf projectors for `LTM` consolidated representations.
  - Contiguous Ebbinghaus tensors: `base_confidence: float64[N]`, `decay_rate: float64[N]`, `access_count: int32[N]`, `last_accessed_ns: int64[N]` evaluated in vectorized C/NumPy pre-softmax bias (`log(c_eff)`), with `type_ids == REFLECTIVE` masked out of consolidation clustering.
- **Sparse CSR**:
  - `derived_from` / `parent_id` / `source_ids` lineage edges from promoted and consolidated records stored in sparse CSR adjacency matrix.
- **Deterministic Control Plane**:
  - Stage admission rules (`classify_incoming`), `REFLECTIVE` exclusion guard, tag/hour candidate grouping, non-destructive source preservation, and creation of durable consolidated/promoted slots.

---

## Subsystem 5: Multi-Model Indexing (`Master`, `Graph`, `Timeline`, `Vector`, `FullText` BM25) & `ContextBuilder`

### 5.1 Source Files & Symbols
- `embers/index/master.py`: `MasterIndex` (L18–401)
- `embers/index/graph.py` & `rust/ember_core/src/lib.rs`: `GraphIndex` (L20–86), `GraphEdge`/`GraphState` (L20–37), `graph_add_edge` (L75–115), `graph_remove_edge` (L119–139), `graph_query` (L154–279)
- `embers/index/timeline.py`: `TimelineIndex` (L17–133)
- `embers/index/vector.py`: `VectorIndex` (L28–208)
- `embers/index/fulltext.py`: `_tokenize` (L18–22), `_extract_text` (L25–38), `FullTextIndex` (`add`, `remove`, `search`, `rare_identifier_hits`, `search_exact`, L41–257)
- `embers/integration/context.py`: `ContextBuilder` (`_estimate_tokens`, `build_text_context`, `build_message_context`, `build_structured_context`, L23–239)
- `embers/core/domain.py`: `epistemically_neutral_data` (L40–44), `explicit_truth` (L11–13), `public_epistemic_summary` (L47–63)
- `embers/query/engine.py`: `QueryEngine` (`query`, `neighbors`, `path`, `subgraph`, `timeline`, `latest`, `similar`, `search`, `hybrid_search`, L18–229)
- `embers/integration/memory_protocol.py`: `MemoryProtocol.recall` (L218–350)

### 5.2 Five Synchronized Indexes & Scoring Equations
1. **`MasterIndex` (`indexes/master.json`, `master.py`)**:
   - In-memory maps: `_records` (`rid -> {namespace, record_type, created_at, tags, written_by, agent_id, session_id, supersedes, **extra}`), `_namespaces`, `_tags`, `_superseded`, `_supersedes`, `_deprecated`, `_written_by`, `_by_agent`, `_by_session`, branch-aware `_version_children` / `_version_parent`, `indexed_epoch`, `_candidate_seal`.
   - **Epoch & Seal Invariants**:
     - `ensure_current()` calls `EmberDB._ensure_master_index_current()`: under `_store.lock`, if `self._master_index.indexed_epoch != self._store.index_epoch()`, rebuilds from physical `.ember` files via `read_strict()` + verifies `supersessions/*.superseded` and `deprecations/*.deprecated` sidecars (`db.py:185-233`).
     - `_candidate_fingerprint()` hashes `sorted((rid, ns, record_type))` and `sorted((ns, tuple(sorted(ids))))` with `SHA-256`; `get_type_ids()` raises `ValueError` if `_candidate_seal != _candidate_fingerprint()` (`master.py:114-120, 377-383`).
2. **`GraphIndex` (`indexes/graph/adjacency.json`, `graph.py`, `lib.rs:20-279`)**:
   - Rust-owned bidirectional adjacency (`outgoing`, `incoming`) protected by `adjacency.json.lock` and published atomically on every `add_edge` / `remove_edge` (no stale per-process cache).
   - Operations: `neighbors(depth, edge_type, direction in {"outgoing", "incoming", "both"})` (BFS), `path(max_depth)` (shortest BFS over `outgoing`), `subgraph(depth)`, `edges`, `connected`, `degree`, `stats`.
   - `EmberDB._index_record` (`db.py:278-312`) idempotently indexes both `record.connections` and `record.derived_from` (`edge_id = f"df:{record.id}:{target_id}"`, `EdgeType.DERIVED_FROM`).
3. **`TimelineIndex` (`indexes/timeline/timelines.json`, `timeline.py`)**:
   - Per-namespace sorted list of `(iso_timestamp, record_id)` via `bisect.insort`. Supports `range_query`, `before`, `after`, `latest`, `oldest`.
4. **`VectorIndex` (`indexes/vector/vectors.json`, `vector.py`)**:
   - Fixed dimension enforced on first `add()` (`ValueError` on mismatch).
   - Cosine similarity (`float32` NumPy matrix `@` + `argpartition` top-k, or pure-Python loop), skipping zero-norm vectors and filtering `score >= threshold` and `rid not in exclude_ids`.
   - Indexed only when `record.embedding and record.retrieval_candidate` (`db.py:273-274`).
5. **`FullTextIndex` (`indexes/fulltext/inverted.json`, `fulltext.py`)**:
   - Tokenizer: `[a-z0-9]+` lowercased, `len(token) >= 2`. Recursive `_extract_text` extracts strings/numbers across nested `dict`/`list`/`tuple`. Indexed only when `record.retrieval_candidate` (`db.py:267-270`), appending `extra_text=" ".join(record.tags)`.
   - **BM25 (`search`, L137–178)** with $k_1 = 1.2$, $b = 0.75$, $N = \text{total\_docs}$, $\text{avgdl} = \text{avg\_doc\_length or } 1.0$:
     $$\text{idf}(t) = \ln\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right), \quad \text{score}(d, Q) = \sum_{t \in Q} \text{idf}(t) \cdot \frac{\text{tf}(t,d)\,(k_1 + 1)}{\text{tf}(t,d) + k_1 \left(1 - b + b \frac{\text{dl}(d)}{\text{avgdl}}\right)}$$
   - **Rare Identifier Rescue (`rare_identifier_hits`, L180–216)**: deduplicated tokens with `len >= 4`, containing $\ge 1$ letter and $\ge 1$ digit, and $\text{df}(t) \le \text{max\_df}$ (`3`), scored by $\sum \text{idf}(t)$.
   - **`MemoryProtocol.recall` Composite Fusion (`memory_protocol.py:247-282`)**: min-max normalizes vector and BM25 channels separately to $[0.2, 1.0]$, multiplies by $\max(\text{eff\_conf}, 0.05)$, takes `max` across channels per `record_id`, and adds `1.0 + rarity` for `rare_identifier_hits` so exact rare codes strictly outrank `[0.2, 1.0]` dense neighbors.
   - Note: `QueryEngine.hybrid_search` (`query/engine.py:191-229`) uses max-normalized weighted sum $w_t \frac{s_t}{\max s_t} + w_v \frac{s_v}{\max s_v}$ (default $0.5 / 0.5$).

### 5.3 `ContextBuilder` & ELLA Epistemic Neutrality (`context.py`, `domain.py`)
1. **Budget & Estimator (`context.py:34-43`)**:
   - Default `max_tokens = 4096` (also `SearchConfig.max_context_tokens = 4096`, `config.py:154`), `chars_per_token = 4.0`, `_estimate_tokens(text) = int(len(text) / chars_per_token)`.
2. **Epistemic Neutrality (`epistemically_neutral_data`, `domain.py:40-44`, `context.py:99-133, 172-218`)**:
   - Stored records retain `_status` / `verify_status` / verification annotations for auditability, **never** injected into LLM-facing context as truth.
   - `epistemically_neutral_data(data)` strips keys `"_status"` and `"verify_status"` from dict payloads.
   - All three serialization modes inject fixed-length capacity-neutral pointers (`"  epistemic: see_epistemic_state"`, `"see_epistemic_state"`, `"epistemic_state": "see_epistemic_state"`) so ELLA verdict changes cannot perturb token admission capacity (`consolidated.py:89-93`, `context.py:173-177`).
   - `build_text_context` filters out historical validation/verification annotations (`annotation_type == "validation" and context == "verification"`) and emits at most the last 3 non-verification annotations.
3. **Mode Asymmetries & Edge Cases (`context.py:47-230`)**:
   - `build_text_context`: sorts by `effective_confidence` descending, seeds `used_tokens = _estimate_tokens(header)` (note: omits footer token count from budget check!), breaks on `used_tokens + block_tokens > max_tokens`, overwrites `_last_injected`, returns `""` if 0 records fit.
   - `build_message_context`: sorts by `effective_confidence` descending, breaks on `total_chars / chars_per_token > max_tokens`, **appends** to `_last_injected` without clearing prior history.
   - `build_structured_context`: preserves input order (no confidence sort), **does not enforce `max_tokens`**, appends to `_last_injected`.
   - `MasterIndex.persist` (`master.py:140`) writes `"persisted_at": datetime.utcnow().isoformat()` (naive); `FullTextIndex.search_exact` (`fulltext.py:218-242`) checks intersection of token posting sets (unordered bag-of-tokens match, not positional phrase matching).

### 5.4 Layer-2 Mapping (`Memory Fabric -> ASI`)
- **Weight-Resident / Auxiliary Tensors**:
  - `VectorIndex` $\to$ dense `(K, V)` key/value matrices in `.asi` Section 5 + room/scope/temporal/active masks.
  - `TimelineIndex` $\to$ contiguous `created_at_ns: int64[N]` + sorted permutation index for $O(\log N)$ range slicing.
- **Sparse CSR**:
  - `GraphIndex` $\to$ dual CSR matrices (`A_out`, `A_in`) typed by `EdgeType` + edge weight tensor (plus `derived_from` and `FEEDBACK_ON` edges) enabling native C BFS / multi-hop traversal.
  - `FullTextIndex` $\to$ sparse CSR term-document matrix `TF` $[V_{\text{vocab}} \times N]$ + `doc_lengths: int32[N]` + `idf: float64[V_{\text{vocab}}]` for vectorized BM25 (`k1=1.2, b=0.75`) and rare-identifier (`df <= 3`) scoring.
- **Deterministic Control Plane**:
  - `MasterIndex` epoch/fingerprint certification (`indexed_epoch == source_epoch`), `_reconcile_master_index()` from physical store, `ContextBuilder` greedy `4096`-token budget serialization (`text`/`messages`/`structured`), and the `epistemically_neutral_data` + ELLA truth-firewall gate.
