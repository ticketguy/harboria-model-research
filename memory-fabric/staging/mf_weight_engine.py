"""Stage 3: Unified Layer-2 Memory Fabric Engine backed directly by Native C11 Tensors (`libasi_mf_v2.so`).

Architectural separation:
  - Weight-resident dense banks, Failure bank, H-MoP-LTM trees, contiguous auxiliary tensors,
    Sparse CSR Pairing P_C, and the 128-byte AsiMfReceipt ring live natively inside C11 (`NativeMemoryFabric`).
  - Deterministic control plane (Disk WAL + fsync, recursive byte quotas, CAS metadata, ACLs,
    Sessions, AgentRegistry, Feedback v2 firewall + RelevanceJournal, BM25 fulltext index,
    ContextBuilder 4096-token epistemically_neutral_data serializer, volatile non-WAL Lobby V2)
    coordinates identity and durability without forcing cryptographic/security tables into weights.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any
import uuid

import numpy as np

from mf_native_bridge import (
    DOMAIN_NAMES,
    ELLA_CONTESTED,
    ELLA_CORROBORATED,
    ELLA_REFUTED,
    ELLA_UNVERIFIED,
    INT64_MAX,
    INT64_MIN,
    ROOM_PERSONAL,
    ROOM_PROJECT,
    ROOM_TASK,
    ROOM_UNSCOPED,
    SCOPE_AGENT,
    SCOPE_LILACORE,
    SCOPE_TASK,
    STAGE_LTM,
    STAGE_SENSORY,
    STAGE_STM,
    TYPE_CONNECTIVE,
    TYPE_EPISODIC,
    TYPE_FAILURE,
    TYPE_RAW,
    TYPE_REFLECTIVE,
    TYPE_SKILL,
    TYPE_UNSCOPED,
    UINT64_MAX,
    NativeMemoryFabric,
)


ROOM_MAP = {
    "unscoped": ROOM_UNSCOPED,
    "personal": ROOM_PERSONAL,
    "project": ROOM_PROJECT,
    "task": ROOM_TASK,
}

SCOPE_MAP = {
    "task": SCOPE_TASK,
    "agent": SCOPE_AGENT,
    "lilacore": SCOPE_LILACORE,
}

TYPE_MAP = {
    "unscoped": TYPE_UNSCOPED,
    "raw": TYPE_RAW,
    "skill": TYPE_SKILL,
    "failure": TYPE_FAILURE,
    "episodic": TYPE_EPISODIC,
    "connective": TYPE_CONNECTIVE,
    "reflective": TYPE_REFLECTIVE,
}

DEFAULT_DECAY_RATES = {
    "failure": 0.0,
    "skill": 0.005,
    "connective": 0.005,
    "raw": 0.01,
    "reflective": 0.01,
    "unscoped": 0.01,
    "episodic": 0.02,
}


def deterministic_embed(text: str, dim: int) -> np.ndarray:
    """Deterministic unit-normalized feature embedding for text inputs when dense vectors are omitted."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        dig = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(dig[:4], "little") % dim
        sgn = 1.0 if (dig[4] & 1) == 0 else -1.0
        vec[idx] += sgn
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-12 else vec


def to_utc_ns(dt: datetime | int | float | None, default_ns: int = 0) -> int:
    if dt is None:
        return default_ns
    if isinstance(dt, (int, float)):
        return int(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return int(round(dt.timestamp() * 1_000_000_000))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def epistemically_neutral_data(data: Any) -> Any:
    """Strip legacy _status / verify_status keys so ELLA remains the sole epistemic authority."""
    if not isinstance(data, dict):
        return data
    return {k: v for k, v in data.items() if k not in ("_status", "verify_status")}


class StorageQuotaError(Exception):
    def __init__(self, limit_name: str, limit_bytes: int, attempted_bytes: int):
        super().__init__(f"{limit_name}: {attempted_bytes} > {limit_bytes}")
        self.limit_name = limit_name
        self.limit_bytes = limit_bytes
        self.attempted_bytes = attempted_bytes


class ConcurrentModificationError(Exception):
    pass


class DiskWalAndQuotaGuard:
    """Deterministic control-plane crash-safe WAL + atomic write + recursive symlink-free quota check."""

    def __init__(self, store_dir: str | Path | None, *, max_record_bytes: int = 0, max_total_bytes: int = 0):
        self.root = Path(store_dir) if store_dir else None
        self.max_record_bytes = int(max_record_bytes)
        self.max_total_bytes = int(max_total_bytes)
        self._lock = threading.RLock()
        if self.root is not None:
            (self.root / "records").mkdir(parents=True, exist_ok=True)
            (self.root / "meta").mkdir(parents=True, exist_ok=True)
            self.wal_path = self.root / "wal.jsonl"
            policy_path = self.root / "meta" / "storage-limits.json"
            if policy_path.exists():
                pol = json.loads(policy_path.read_text(encoding="utf-8"))
                persisted = int(pol.get("max_total_bytes", 0))
                if self.max_total_bytes > 0 and persisted > 0 and self.max_total_bytes != persisted:
                    raise ValueError("persisted total-byte cap differs; explicit migration required")
                if self.max_total_bytes == 0 and persisted > 0:
                    self.max_total_bytes = persisted
            elif self.max_total_bytes > 0:
                policy_path.write_text(canonical_json({"max_total_bytes": self.max_total_bytes}), encoding="utf-8")

    def usage_bytes(self) -> int:
        if self.root is None or not self.root.exists():
            return 0
        total = 0
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dp = Path(dirpath)
            for name in dirnames + filenames:
                p = dp / name
                if p.is_symlink():
                    raise ValueError("quota-managed stores cannot contain symlinks")
                if p.is_file():
                    total += p.stat().st_size
        return total

    def pending_wal_entries(self) -> list[dict]:
        if self.root is None or not self.wal_path.exists():
            return []
        pending: dict[str, dict] = {}
        committed: set[str] = set()
        with open(self.wal_path, "rb") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                wid = entry.get("wal_id")
                if not wid:
                    continue
                if entry.get("status") == "COMMITTED":
                    committed.add(wid)
                elif entry.get("status") == "PENDING":
                    pending[wid] = entry
        return [v for k, v in pending.items() if k not in committed]

    def _fsync_append(self, line_obj: dict) -> bytes:
        assert self.root is not None
        raw = (canonical_json(line_obj) + "\n").encode("utf-8")
        with open(self.wal_path, "ab") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        return raw

    def admit_and_write(self, record_id: str, payload: dict[str, Any]) -> None:
        encoded = canonical_json(payload).encode("utf-8")
        if self.max_record_bytes > 0 and len(encoded) > self.max_record_bytes:
            raise StorageQuotaError("storage.max_record_bytes", self.max_record_bytes, len(encoded))
        if self.root is None:
            return
        with self._lock:
            wal_id = str(uuid.uuid4())
            pending_obj = {
                "wal_id": wal_id,
                "operation": "write",
                "record_id": record_id,
                "data": payload,
                "status": "PENDING",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            commit_obj = {
                "wal_id": wal_id,
                "status": "COMMITTED",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            pending_sz = len(canonical_json(pending_obj).encode("utf-8")) + 1
            commit_reserve = len(canonical_json(wal_id).encode("utf-8")) + 256
            growth = len(encoded) + pending_sz + commit_reserve
            if self.max_total_bytes > 0:
                cur = self.usage_bytes()
                if cur + growth > self.max_total_bytes:
                    raise StorageQuotaError("storage.max_total_bytes", self.max_total_bytes, cur + growth)
            rec_path = self.root / "records" / f"{record_id}.ember"
            if rec_path.exists():
                raise FileExistsError(f"Immutable record already exists: {record_id}")
            self._fsync_append(pending_obj)
            tmp_path = self.root / "records" / f".{record_id}.{os.getpid()}.tmp"
            with open(tmp_path, "wb") as rf:
                rf.write(encoded)
                rf.flush()
                os.fsync(rf.fileno())
            os.link(tmp_path, rec_path)
            tmp_path.unlink(missing_ok=True)
            self._fsync_append(commit_obj)

    def recover_pending(self) -> list[dict]:
        """Crash-recovery replay for uncommitted PENDING WAL entries."""
        if self.root is None:
            return []
        recovered: list[dict] = []
        with self._lock:
            for entry in self.pending_wal_entries():
                if entry.get("operation") == "write":
                    rid = entry["record_id"]
                    rec_path = self.root / "records" / f"{rid}.ember"
                    if not rec_path.exists():
                        raw = canonical_json(entry["data"]).encode("utf-8")
                        tmp = self.root / "records" / f".recover.{rid}.{os.getpid()}.tmp"
                        with open(tmp, "wb") as rf:
                            rf.write(raw)
                            rf.flush()
                            os.fsync(rf.fileno())
                        os.link(tmp, rec_path)
                        tmp.unlink(missing_ok=True)
                    self._fsync_append({
                        "wal_id": entry["wal_id"],
                        "status": "COMMITTED",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                    recovered.append(entry["data"])
        return recovered


class SparseBM25Index:
    """Layer-1 compatible BM25 (k1=1.2, b=0.75) + rare identifier rescue (df <= 3)."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = {}
        self.doc_lengths: dict[int, int] = {}
        self.total_length = 0

    def add_doc(self, slot_id: int, text: str, tags: list[str] | None = None) -> None:
        full = text + (" " + " ".join(tags) if tags else "")
        tokens = [t for t in re.findall(r"[a-z0-9]+", full.lower()) if len(t) >= 2]
        self.doc_lengths[slot_id] = len(tokens)
        self.total_length += len(tokens)
        for tok in tokens:
            bucket = self.postings.setdefault(tok, {})
            bucket[slot_id] = bucket.get(slot_id, 0) + 1

    def search(self, query: str, active_slots: set[int] | None = None, limit: int = 20) -> list[tuple[int, float]]:
        q_tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
        n = max(len(self.doc_lengths), 1)
        avgdl = self.total_length / n if self.total_length > 0 else 1.0
        scores: dict[int, float] = {}
        rare_hits: dict[int, float] = {}
        for tok in q_tokens:
            bucket = self.postings.get(tok)
            if not bucket:
                continue
            df = len(bucket)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            is_rare = len(tok) >= 4 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok) and df <= 3
            for sid, tf in bucket.items():
                if active_slots is not None and sid not in active_slots:
                    continue
                dl = self.doc_lengths.get(sid, 1)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[sid] = scores.get(sid, 0.0) + idf * (tf * (self.k1 + 1.0) / max(denom, 1e-12))
                if is_rare:
                    rare_hits[sid] = rare_hits.get(sid, 0.0) + 1.0 + idf
        merged = {sid: sc + rare_hits.get(sid, 0.0) for sid, sc in scores.items()}
        return sorted(merged.items(), key=lambda x: -x[1])[:limit]


class UnifiedMemoryFabricEngine:
    """Integrated Stage-3 Runtime: C11 Neural Weight/CSR/Aux Tensors + Stage-1 Control Plane."""

    def __init__(
        self,
        *,
        store_dir: str | Path | None = None,
        capacity: int = 4096,
        d_k: int = 32,
        d_v: int = 32,
        d_ctx: int = 16,
        max_record_bytes: int = 0,
        max_total_bytes: int = 0,
        lib_path: str | Path | None = None,
    ):
        self.d_k = d_k
        self.d_v = d_v
        self.d_ctx = d_ctx
        self.native = NativeMemoryFabric(capacity=capacity, d_k=d_k, d_v=d_v, d_ctx=d_ctx, lib_path=lib_path)
        self.wal_quota = DiskWalAndQuotaGuard(
            store_dir, max_record_bytes=max_record_bytes, max_total_bytes=max_total_bytes
        )
        self.bm25 = SparseBM25Index()

        # Deterministic control-plane tables indexed alongside contiguous C11 slots
        self.slot_meta: list[dict[str, Any]] = []
        self.record_to_slot: dict[str, int] = {}
        self.agents: dict[str, dict[str, Any]] = {}
        self.acls: dict[str, dict[str, set[str]]] = {}  # namespace -> {agent_id: {"read","write"}}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.lobby_queues: dict[str, list[dict[str, Any]]] = {}  # ephemeral non-WAL
        self.episodes: list[dict[str, Any]] = []
        self.active_episode_slots: list[int] = []
        self.csr_edges: list[tuple[int, int, float, int]] = []
        self.feedback_log: list[dict[str, Any]] = []
        self.relevance_journal_requests: dict[tuple[str, str], dict[str, Any]] = {}
        self.relevance_outcome_rev: dict[str, int] = {}
        self.B_pair = np.eye(d_ctx, d_k, dtype=np.float64) * 0.25

    def close(self) -> None:
        self.native.close()

    def bank_sha256(self) -> str:
        return self.native.bank_sha256()

    # ── Identity, ACLs & Sessions (Control Plane + Room Isolation Receipts) ───

    def register_agent(self, name: str, provider: str = "asi", model: str = "native") -> tuple[str, str]:
        aid = f"agent-{uuid.uuid4().hex[:8]}"
        tok = uuid.uuid4().hex
        self.agents[aid] = {
            "agent_id": aid,
            "name": name,
            "provider": provider,
            "model": model,
            "token_sha256": hashlib.sha256(tok.encode("utf-8")).hexdigest(),
        }
        return aid, tok

    def grant_acl(self, namespace: str, agent_id: str, ops: set[str]) -> None:
        self.acls.setdefault(namespace, {})[agent_id] = set(ops)
        self.native.emit_domain_receipt(
            8, op_code=1, room_id=ROOM_MAP.get(namespace, 0),
            metric_a=float(len(ops)), metric_b=1.0,
        )

    def check_acl(self, namespace: str, agent_id: str, op: str) -> None:
        ns_rules = self.acls.get(namespace)
        if not ns_rules:
            return
        if op not in ns_rules.get(agent_id, set()):
            self.native.emit_domain_receipt(
                8, op_code=99, room_id=ROOM_MAP.get(namespace, 0), metric_a=0.0, metric_b=1.0,
            )
            raise PermissionError(f"Agent {agent_id} lacks '{op}' on namespace '{namespace}'")

    def open_session(self, agent_id: str, task: str = "") -> str:
        sid = f"sess-{uuid.uuid4().hex[:10]}"
        self.sessions[sid] = {"session_id": sid, "agent_id": agent_id, "task": task, "status": "active"}
        return sid

    def close_session(self, session_id: str) -> None:
        if session_id in self.sessions:
            self.sessions[session_id]["status"] = "ended"

    # ── Append-Only Commit, CAS, Proposals, Bi-Temporal, MemoryScope ──────────

    def commit_memory(
        self,
        *,
        record_id: str | None = None,
        text: str,
        k_vec: np.ndarray | None = None,
        v_vec: np.ndarray | None = None,
        namespace: str = "memories",
        room: str = "unscoped",
        scope: str = "agent",
        memory_type: str = "unscoped",
        stage: str = "sensory",
        tags: list[str] | None = None,
        confidence: float = 1.0,
        decay_rate: float | None = None,
        valid_from: datetime | int | None = None,
        valid_until: datetime | int | None = None,
        created_at: datetime | int | None = None,
        supersedes_id: str | None = None,
        expected_cas_epoch: int = UINT64_MAX,
        is_proposal: bool = False,
        agent_id: str = "system",
        primary_context: str | None = None,
        derived_from: list[str] | None = None,
    ) -> dict[str, Any]:
        self.check_acl(namespace, agent_id, "write")
        rid = record_id or f"rec-{uuid.uuid4().hex[:12]}"
        if rid in self.record_to_slot:
            raise FileExistsError(f"Immutable append-only violation: {rid} already exists")

        room_id = ROOM_MAP[room]
        scope_id = SCOPE_MAP[scope]
        mem_type_id = TYPE_MAP[memory_type]
        stage_id = {"sensory": STAGE_SENSORY, "stm": STAGE_STM, "ltm": STAGE_LTM}[stage]

        if decay_rate is None:
            decay_rate = DEFAULT_DECAY_RATES.get(memory_type, 0.01)
        if mem_type_id == TYPE_FAILURE:
            decay_rate = 0.0

        ka = deterministic_embed(text, self.d_k) if k_vec is None else np.asarray(k_vec, dtype=np.float64)
        va = deterministic_embed(f"val:{text}", self.d_v) if v_vec is None else np.asarray(v_vec, dtype=np.float64)

        sup_slot = -1
        if supersedes_id is not None:
            if supersedes_id not in self.record_to_slot:
                raise KeyError(f"Unknown supersedes_id: {supersedes_id}")
            sup_slot = self.record_to_slot[supersedes_id]

        c_ns = to_utc_ns(created_at, 0)
        vf_ns = to_utc_ns(valid_from, INT64_MIN)
        vu_ns = to_utc_ns(valid_until, INT64_MAX)
        gamma = 0.0 if is_proposal else 1.0

        payload = {
            "id": rid,
            "namespace": namespace,
            "room": room,
            "scope": scope,
            "memory_type": memory_type,
            "stage": stage,
            "text": text,
            "tags": list(tags or []),
            "confidence": float(confidence),
            "decay_rate": float(decay_rate),
            "supersedes": supersedes_id,
            "agent_id": agent_id,
            "primary_context": primary_context,
            "derived_from": list(derived_from or []),
            "is_proposal": bool(is_proposal),
        }
        # Control plane WAL + quota admission BEFORE mutating native tensors
        self.wal_quota.admit_and_write(rid, payload)

        try:
            sid, sha_hex = self.native.commit_slot(
                ka, va,
                room_id=room_id, scope_id=scope_id, mem_type=mem_type_id, stage_id=stage_id,
                gamma_gate=gamma, confidence=confidence, decay_rate=decay_rate,
                created_at_ns=c_ns, valid_from_ns=vf_ns, valid_until_ns=vu_ns,
                supersedes_slot=sup_slot, expected_cas_epoch=expected_cas_epoch,
            )
        except RuntimeError as e:
            if "error code -2" in str(e):
                raise ConcurrentModificationError(str(e)) from e
            raise

        meta = {
            **payload,
            "slot_id": sid,
            "sha256": sha_hex,
            "deprecated": False,
            "superseded_by": None,
            "access_count": 0,
        }
        if sup_slot >= 0:
            self.slot_meta[sup_slot]["superseded_by"] = rid
        self.slot_meta.append(meta)
        self.record_to_slot[rid] = sid
        if not is_proposal:
            self.bm25.add_doc(sid, text, tags)
        if mem_type_id == TYPE_FAILURE:
            self.native.commit_failure(ka, va, room_id=room_id, scope_id=scope_id, severity=max(confidence, 0.5))
        if derived_from:
            for src_id in derived_from:
                if src_id in self.record_to_slot:
                    self.add_pairing_edge(self.record_to_slot[src_id], sid, 0.75, 1)
        if mem_type_id != TYPE_REFLECTIVE:
            self.active_episode_slots.append(sid)

        return meta

    def promote_proposal(self, record_id: str, expected_cas_epoch: int = UINT64_MAX) -> None:
        sid = self.record_to_slot[record_id]
        self.native.promote_proposal(sid, expected_cas_epoch=expected_cas_epoch)
        self.slot_meta[sid]["is_proposal"] = False
        self.bm25.add_doc(sid, self.slot_meta[sid]["text"], self.slot_meta[sid]["tags"])

    def deprecate_memory(self, record_id: str, expected_cas_epoch: int = UINT64_MAX) -> None:
        sid = self.record_to_slot[record_id]
        self.native.deprecate_slot(sid, expected_cas_epoch=expected_cas_epoch)
        self.slot_meta[sid]["deprecated"] = True

    def add_pairing_edge(self, src_slot: int, dst_slot: int, weight: float, edge_type: int = 1) -> None:
        self.csr_edges.append((int(src_slot), int(dst_slot), float(weight), int(edge_type)))
        n = max(len(self.slot_meta), 1)
        rows: list[list[tuple[int, float, int]]] = [[] for _ in range(n)]
        for s, t, w, et in self.csr_edges:
            if 0 <= s < n and 0 <= t < n:
                rows[s].append((t, w, et))
        row_ptr = [0]
        col_idx: list[int] = []
        vals: list[float] = []
        ets: list[int] = []
        for r in rows:
            for t, w, et in sorted(r, key=lambda x: x[0]):
                col_idx.append(t)
                vals.append(w)
                ets.append(et)
            row_ptr.append(len(col_idx))
        self.native.set_csr_graph(
            np.asarray(row_ptr, dtype=np.int32),
            np.asarray(col_idx, dtype=np.int32),
            np.asarray(vals, dtype=np.float64),
            np.asarray(ets, dtype=np.uint8),
        )

    # ── Recall, ELLA, FUR, LADC, TR-CE, H-MoP-LTM, Multi-Brain ────────────────

    def recall(
        self,
        query_text: str = "",
        *,
        q_vec: np.ndarray | None = None,
        allowed_rooms: list[str] | None = None,
        allowed_scopes: list[str] | None = None,
        query_time: datetime | int | None = None,
        enforce_bitemporal: bool = True,
        enforce_conflict_mode: bool = True,
        fail_penalty_alpha: float = 2.0,
        top_k: int = 5,
        agent_id: str = "system",
        namespace: str | None = None,
    ) -> dict[str, Any]:
        if namespace:
            self.check_acl(namespace, agent_id, "read")
        room_mask = 0xFF
        if allowed_rooms is not None:
            room_mask = 0
            for rm in allowed_rooms:
                room_mask |= (1 << ROOM_MAP[rm])
        scope_mask = 0
        if allowed_scopes is not None:
            for sc in allowed_scopes:
                scope_mask |= (1 << SCOPE_MAP[sc])
        self.native.emit_domain_receipt(8, op_code=2, room_id=room_mask, scope_id=scope_mask, metric_a=float(top_k))

        q = deterministic_embed(query_text, self.d_k) if q_vec is None else np.asarray(q_vec, dtype=np.float64)
        q_ns = to_utc_ns(query_time, 0)
        idxs, scores, v_blend = self.native.recall(
            q,
            allowed_room_mask=room_mask,
            allowed_scope_mask=scope_mask,
            query_time_ns=q_ns,
            enforce_bitemporal=enforce_bitemporal,
            enforce_conflict_mode=enforce_conflict_mode,
            fail_penalty_alpha=fail_penalty_alpha,
            top_k=top_k,
        )
        items = [
            {**self.slot_meta[i], "score": scores[pos]}
            for pos, i in enumerate(idxs)
        ]
        # BM25 lexical rescue overlay over allowed active slots
        bm25_hits = self.bm25.search(query_text, active_slots=set(range(len(self.slot_meta))), limit=top_k) if query_text else []
        return {"items": items, "indices": idxs, "scores": scores, "v_blend": v_blend, "bm25_hits": bm25_hits}

    def give_feedback_v2(
        self,
        *,
        record_id: str,
        agent_id: str,
        channel: str,  # "relevance" | "correctness"
        outcome: str,
        outcome_id: str,
        context_id: str,
        request_id: str,
        expected_revision: int = 0,
        signal: float | None = None,
        supporting_refs: list[str] | None = None,
        src_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if channel not in ("relevance", "correctness"):
            raise ValueError("channel must be 'relevance' or 'correctness'")
        if channel == "relevance":
            if outcome not in ("useful", "irrelevant", "misleading"):
                raise ValueError("relevance channel allows useful/irrelevant/misleading only")
            if signal is None or not math.isfinite(signal) or not (-1.0 <= signal <= 1.0):
                raise ValueError("relevance requires finite signal in [-1, 1]")
            if outcome == "useful" and signal <= 0:
                raise ValueError("useful requires positive signal")
            if outcome != "useful" and signal > 0:
                raise ValueError("irrelevant/misleading cannot have positive signal")
        else:
            if outcome not in ("correct", "incorrect", "confirmed", "contradicted"):
                raise ValueError("correctness channel invalid outcome")
            if signal is not None:
                raise ValueError("correctness forbids signal")
            if not supporting_refs:
                raise ValueError("correctness requires supporting_refs")

        req_key = (agent_id, request_id)
        if req_key in self.relevance_journal_requests:
            return self.relevance_journal_requests[req_key]
        cur_rev = self.relevance_outcome_rev.get(outcome_id, 0)
        if expected_revision != cur_rev:
            raise ConcurrentModificationError(f"Expected rev {expected_revision}, got {cur_rev}")

        sid = self.record_to_slot[record_id]
        ahash = int.from_bytes(hashlib.sha256(agent_id.encode("utf-8")).digest()[:4], "little")
        is_corr = (channel == "correctness")
        u_val, bias_val = self.native.fur_update(
            sid, actor_hash=ahash, signal=float(signal or 0.0),
            is_correctness_channel=is_corr,
        )
        res = {"slot_id": sid, "fur_U": u_val, "credit_bias": bias_val, "revision": cur_rev + 1}
        if is_corr and src_vec is not None:
            pol = 1 if outcome in ("correct", "confirmed") else -1
            r_eff, lam, st = self.native.ella_spectral_step(sid, src_vec, polarity=pol)
            res.update({"ella_pos_mass": r_eff, "ella_lambda_max": lam, "ella_status": st})
        self.relevance_outcome_rev[outcome_id] = cur_rev + 1
        self.relevance_journal_requests[req_key] = res
        self.feedback_log.append({"record_id": record_id, "channel": channel, "outcome": outcome, **res})
        return res

    def check_conflict(self, record_a: str, record_b: str, *, u_subj_k: np.ndarray | None = None, u_topic_v: np.ndarray | None = None) -> float:
        sa = self.record_to_slot[record_a]
        sb = self.record_to_slot[record_b]
        ka = deterministic_embed(self.slot_meta[sa]["text"], self.d_k)
        va = deterministic_embed(f"val:{self.slot_meta[sa]['text']}", self.d_v)
        kb = deterministic_embed(self.slot_meta[sb]["text"], self.d_k)
        vb = deterministic_embed(f"val:{self.slot_meta[sb]['text']}", self.d_v)
        return self.native.trce_conflict(ka, va, kb, vb, u_subj_k=u_subj_k, u_topic_v=u_topic_v, slot_a=sa, slot_b=sb)

    # ── 3-Stage Consolidation (excluding REFLECTIVE) + H-MoP-LTM ──────────────

    def consolidate_ltm(self) -> dict[str, Any]:
        eligible = [
            m for m in self.slot_meta
            if m["memory_type"] != "reflective" and not m["deprecated"] and m["superseded_by"] is None and not m["is_proposal"]
        ]
        if not eligible:
            return {"consolidated": 0}
        K = np.stack([deterministic_embed(m["text"], self.d_k) for m in eligible], axis=0)
        V = np.stack([deterministic_embed(f"val:{m['text']}", self.d_v) for m in eligible], axis=0)
        n_leaves = min(max(1, len(eligible) // 4), 8)
        centroids = K[:n_leaves].copy()
        eye = 1e-6 * np.eye(self.d_k, dtype=np.float64)
        W_leaves = np.zeros((n_leaves, self.d_v, self.d_k), dtype=np.float64)
        assigns = np.argmax(K @ centroids.T, axis=1)
        for li in range(n_leaves):
            mask = assigns == li
            Kc = K[mask] if np.any(mask) else K[:1]
            Vc = V[mask] if np.any(mask) else V[:1]
            W_leaves[li] = Vc.T @ Kc @ np.linalg.inv(Kc.T @ Kc + eye)
        self.native.hmop_fit(centroids, W_leaves, leaf_cap=max(4, len(eligible) // n_leaves))
        return {"consolidated": len(eligible), "n_leaves": n_leaves}

    # ── Episodes, Reflection, Orientation, ContextBuilder, Lobby V2 ───────────

    def close_episode_and_reflect(
        self, title: str, *, agent_id: str = "system", namespace: str = "memories"
    ) -> dict[str, Any]:
        slots = list(self.active_episode_slots)
        self.active_episode_slots.clear()
        ep = {"episode_id": f"ep-{len(self.episodes)+1}", "title": title, "slot_ids": slots}
        self.episodes.append(ep)
        self.native.emit_domain_receipt(11, op_code=1, metric_a=float(len(slots)), metric_b=float(len(self.episodes)))
        refl = self.commit_memory(
            text=f"Reflection on {title}: {len(slots)} memories processed",
            namespace=namespace, memory_type="reflective", stage="ltm", confidence=0.85,
            agent_id=agent_id,
        )
        self.native.emit_domain_receipt(11, op_code=2, slot_id=refl["slot_id"], metric_a=float(len(slots)))
        return {"episode": ep, "reflection_slot": refl["slot_id"]}

    def orient_and_build_context(self, query_text: str, records: list[dict[str, Any]], *, max_tokens: int = 4096) -> str:
        """Exact ContextBuilder: 4096 token budget + epistemically_neutral_data + ORIENTATION receipt."""
        self.native.emit_domain_receipt(12, op_code=1, metric_a=float(len(records)), metric_b=float(max_tokens))
        parts = ["## Memory Context", ""]
        used = int(len(parts[0]) / 4.0)
        included = 0
        for rec in sorted(records, key=lambda r: -float(r.get("confidence", 0.0))):
            clean = epistemically_neutral_data(rec)
            block = (
                f"### Memory [{str(clean.get('id', 'rec'))[:8]}]\n"
                f"  text: {clean.get('text', '')}\n"
                f"  epistemic: see_epistemic_state\n"
                f"  confidence: {float(clean.get('confidence', 0.0)):.2f}\n"
            )
            tok = int(len(block) / 4.0)
            if used + tok > max_tokens:
                break
            parts.append(block)
            used += tok
            included += 1
        self.native.emit_domain_receipt(12, op_code=2, metric_a=float(included), metric_b=float(used))
        return "\n".join(parts) if included else ""

    def lobby_post(self, room: str, agent_id: str, message: str) -> dict[str, Any]:
        """Volatile non-WAL Lobby message: emits DOM_LOBBY receipt without altering WAL or weight SHA."""
        evt = {
            "seq": len(self.lobby_queues.get(room, [])) + 1,
            "room": room,
            "agent_id": agent_id,
            "message": message,
        }
        self.lobby_queues.setdefault(room, []).append(evt)
        self.native.emit_domain_receipt(13, op_code=1, room_id=ROOM_MAP.get(room, 0), metric_a=float(evt["seq"]))
        return evt

    # ── Native Audit & Multi-Brain ────────────────────────────────────────────

    def audit_integrity(self) -> dict[str, Any]:
        ok, sha, bad = self.native.audit_integrity(emit_receipt=True)
        return {"ok": ok, "bank_sha256": sha, "bad_slots": bad}

    def read_receipts(self, after_seq: int = 0, max_count: int = 1024) -> list[dict]:
        return self.native.read_receipts(after_seq=after_seq, max_count=max_count)
