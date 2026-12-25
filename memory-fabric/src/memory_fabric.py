"""Layer 2: Memory Fabric — Pure-NumPy Neural Weight-Space Engine.

Faithfully implements Layer 1 (Ember's Diaries, codex/ember-split-feedback-candidate04)
across neural weight banks (K, V), cryptographic SHA-256 seals, CAS lineage,
pre-softmax hard room isolation, Ebbinghaus read-time decay, zero-decay failure
inhibition, bimodal conflict separation, ELLA V1, FUR, LADC Heat (H = A),
Pairing Matrix V1, Promotion staging, Ridge LTM consolidation, and Volatile Lobby.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Hashing & Enums (exact parity with embers/core/integrity.py & mod.rs)
# ---------------------------------------------------------------------------

def _canonicalize_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not allowed in canonical JSON: {obj}")
        return obj
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float not allowed in canonical JSON: {val}")
        return val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _canonicalize_obj(obj.tolist())
    if isinstance(obj, (bytes, bytearray)):
        return {"$bytes": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, Enum):
        return _canonicalize_obj(obj.value)
    if isinstance(obj, dict):
        return {str(k): _canonicalize_obj(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_obj(x) for x in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic UTF-8 JSON matching Ember/Rust domain::canonical."""
    clean = _canonicalize_obj(obj)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of canonically serialized object."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _text_check(v: Any, name: str, max_bytes: int = 512) -> str:
    if not isinstance(v, str) or not v.strip() or len(v.encode("utf-8")) > max_bytes:
        raise ValueError(f"{name} must be nonempty text of at most {max_bytes} bytes")
    return v


def _finite_float(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be finite")
    val = float(v)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _validate_context(v: Any) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str) or not v.strip():
        raise ValueError("context must be nonblank string or None")
    return v


class MemoryRoom(str, Enum):
    PERSONAL = "personal"
    PROJECT = "project"
    TASK = "task"
    UNSCOPED = "unscoped"


class MemoryType(str, Enum):
    UNSCOPED = "unscoped"
    RAW = "raw"
    SKILL = "skill"
    FAILURE = "failure"
    EPISODIC = "episodic"
    CONNECTIVE = "connective"
    REFLECTIVE = "reflective"


DEFAULT_DECAY_RATES: dict[MemoryType, float] = {
    MemoryType.FAILURE: 0.0,
    MemoryType.SKILL: 0.005,
    MemoryType.CONNECTIVE: 0.005,
    MemoryType.RAW: 0.01,
    MemoryType.REFLECTIVE: 0.01,
    MemoryType.UNSCOPED: 0.01,
    MemoryType.EPISODIC: 0.02,
}


class PromotionMode(str, Enum):
    AUTOMATIC = "automatic"
    CONSENSUS = "consensus"
    HUMAN = "human"
    HYBRID = "hybrid"


@dataclass
class WeightSlotMetadata:
    record_id: str
    namespace: str
    room: MemoryRoom
    memory_type: MemoryType
    version: int
    parent_hash: str | None
    supersedes: str | None
    created_at_hours: float
    confidence: float
    decay_rate: float
    primary_context: str | None
    subject: str | None
    agent_id: str
    session_id: str | None
    content_text: str
    tags: tuple[str, ...]
    data: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    promotion_status: str = "PROVISIONAL"


@dataclass
class ProposalRecord:
    proposal_id: str
    namespace: str
    room: MemoryRoom
    memory_type: MemoryType
    key_vec: np.ndarray
    val_vec: np.ndarray
    confidence: float
    agent_id: str
    evidence: list[dict[str, Any]]
    subject: str | None = None
    primary_context: str | None = None
    content_text: str = ""
    tags: tuple[str, ...] = ()
    status: str = "PENDING"
    rejection_reason: str | None = None


@dataclass
class PromotionPolicy:
    mode: PromotionMode = PromotionMode.AUTOMATIC
    min_confidence: float = 0.70
    verified_confidence: float = 0.85
    risk_confidence: float = 0.50
    require_evidence: bool = True
    minimum_evidence_items: int = 1
    consensus_threshold: int = 2
    trusted_agents: set[str] | None = None


# ---------------------------------------------------------------------------
# Theorem MF-1..MF-4, MF-9: Durable Hash-Bound Weight Manifold & Lobby
# ---------------------------------------------------------------------------

class MemoryFabricWeightBank:
    """Append-only, hash-sealed neural weight bank (K, V) + sidecar overlay + Failure & Lobby banks."""

    def __init__(self, d_k: int, d_v: int, reinforcement_bonus: float = 0.1, min_confidence: float = 0.01):
        self.d_k = d_k
        self.d_v = d_v
        self.reinforcement_bonus = reinforcement_bonus
        self.min_confidence = min_confidence

        # Append-only float64 matrices
        self.K = np.zeros((0, d_k), dtype=np.float64)
        self.V = np.zeros((0, d_v), dtype=np.float64)
        self.slots: list[WeightSlotMetadata] = []
        self.id_to_idx: dict[str, int] = {}

        # Sidecars (mutable overlays separated strictly from immutable (K, V) rows)
        self.superseded_by: dict[str, tuple[str, float]] = {}  # old_id -> (new_id, ts_hours)
        self.deprecated_at: dict[str, tuple[float, str]] = {}  # id -> (ts_hours, reason)
        self.access_count: dict[str, int] = {}
        self.last_accessed_hours: dict[str, float | None] = {}
        self.conflicts: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []

        # Dedicated zero-decay Failure inhibitory bank
        self.K_fail = np.zeros((0, d_k), dtype=np.float64)
        self.V_fail = np.zeros((0, d_v), dtype=np.float64)
        self.failure_meta: list[dict[str, Any]] = []
        self.failure_fingerprints: dict[str, int] = {}

        # Masked Proposal Staging (gamma = 0) & Regularized LTM projector
        self.proposals: dict[str, ProposalRecord] = {}
        self.W_ltm: np.ndarray | None = None
        self.ltm_cluster_records: list[dict[str, Any]] = []

    def _compute_row_seal(self, key_vec: np.ndarray, val_vec: np.ndarray, meta: WeightSlotMetadata) -> str:
        payload = {
            "record_id": meta.record_id,
            "namespace": meta.namespace,
            "room": meta.room.value,
            "memory_type": meta.memory_type.value,
            "version": meta.version,
            "parent_hash": meta.parent_hash,
            "supersedes": meta.supersedes,
            "created_at_hours": meta.created_at_hours,
            "confidence": meta.confidence,
            "decay_rate": meta.decay_rate,
            "primary_context": meta.primary_context,
            "subject": meta.subject,
            "agent_id": meta.agent_id,
            "session_id": meta.session_id,
            "content_text": meta.content_text,
            "tags": list(meta.tags),
            "data": meta.data,
            "key_bytes": key_vec.tobytes(),
            "val_bytes": val_vec.tobytes(),
        }
        return sha256_canonical(payload)

    def _lineage_head(self, record_id: str) -> str:
        cur = record_id
        seen: set[str] = set()
        while cur in self.superseded_by and cur not in seen:
            seen.add(cur)
            cur = self.superseded_by[cur][0]
        return cur

    def verify_integrity(self) -> bool:
        """Verify SHA-256 seals of every committed row in (K, V)."""
        for idx, meta in enumerate(self.slots):
            expected = self._compute_row_seal(self.K[idx], self.V[idx], meta)
            if expected != meta.content_hash:
                return False
        return True

    def write(
        self,
        record_id: str,
        key_vec: np.ndarray,
        val_vec: np.ndarray,
        *,
        namespace: str = "default",
        room: MemoryRoom = MemoryRoom.PROJECT,
        memory_type: MemoryType = MemoryType.EPISODIC,
        confidence: float = 0.85,
        decay_rate: float | None = None,
        created_at_hours: float = 0.0,
        primary_context: str | None = None,
        subject: str | None = None,
        agent_id: str = "agent_alpha",
        session_id: str | None = None,
        content_text: str = "",
        tags: tuple[str, ...] = (),
        data: dict[str, Any] | None = None,
    ) -> WeightSlotMetadata:
        """Append a sealed immutable weight row. Never overwrites existing rows."""
        if record_id in self.id_to_idx:
            raise ValueError(f"Record ID {record_id} already exists; use update() for supersession")
        k = np.asarray(key_vec, dtype=np.float64).reshape(self.d_k)
        v = np.asarray(val_vec, dtype=np.float64).reshape(self.d_v)
        if not (np.all(np.isfinite(k)) and np.all(np.isfinite(v))):
            raise ValueError("Non-finite weight vector")
        _validate_context(primary_context)
        rate = DEFAULT_DECAY_RATES[memory_type] if decay_rate is None else float(decay_rate)

        meta = WeightSlotMetadata(
            record_id=record_id,
            namespace=namespace,
            room=room,
            memory_type=memory_type,
            version=1,
            parent_hash=None,
            supersedes=None,
            created_at_hours=float(created_at_hours),
            confidence=float(confidence),
            decay_rate=rate,
            primary_context=primary_context,
            subject=subject,
            agent_id=_text_check(agent_id, "agent_id"),
            session_id=session_id,
            content_text=content_text,
            tags=tuple(tags),
            data=copy.deepcopy(data or {}),
        )
        meta.content_hash = self._compute_row_seal(k, v, meta)

        # Copy-on-grow preserving exact prefix bits
        new_K = np.empty((self.K.shape[0] + 1, self.d_k), dtype=np.float64)
        new_V = np.empty((self.V.shape[0] + 1, self.d_v), dtype=np.float64)
        if self.K.shape[0] > 0:
            new_K[:-1] = self.K
            new_V[:-1] = self.V
        new_K[-1] = k
        new_V[-1] = v
        self.K = new_K
        self.V = new_V

        idx = len(self.slots)
        self.slots.append(meta)
        self.id_to_idx[record_id] = idx
        self.access_count[record_id] = 0
        self.last_accessed_hours[record_id] = None
        return meta

    def update(
        self,
        old_id: str,
        new_id: str,
        new_key_vec: np.ndarray,
        new_val_vec: np.ndarray,
        *,
        expected_hash: str | None = None,
        timestamp_hours: float = 0.0,
        confidence: float | None = None,
        content_text: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> WeightSlotMetadata:
        """Append a superseding version without modifying old_id's weights. Enforces CAS."""
        if old_id not in self.id_to_idx:
            raise ValueError(f"Unknown record_id: {old_id}")
        head_id = self._lineage_head(old_id)
        head_meta = self.slots[self.id_to_idx[head_id]]
        if expected_hash is not None and head_meta.content_hash != expected_hash:
            raise ValueError("ConcurrentModificationError: CAS expected_hash mismatch at lineage head")
        if new_id in self.id_to_idx:
            raise ValueError(f"Duplicate new_id: {new_id}")

        k = np.asarray(new_key_vec, dtype=np.float64).reshape(self.d_k)
        v = np.asarray(new_val_vec, dtype=np.float64).reshape(self.d_v)
        meta = WeightSlotMetadata(
            record_id=new_id,
            namespace=head_meta.namespace,
            room=head_meta.room,
            memory_type=head_meta.memory_type,
            version=head_meta.version + 1,
            parent_hash=head_meta.content_hash,
            supersedes=head_id,
            created_at_hours=float(timestamp_hours),
            confidence=head_meta.confidence if confidence is None else float(confidence),
            decay_rate=head_meta.decay_rate,
            primary_context=head_meta.primary_context,
            subject=head_meta.subject,
            agent_id=head_meta.agent_id,
            session_id=head_meta.session_id,
            content_text=head_meta.content_text if content_text is None else content_text,
            tags=head_meta.tags,
            data=copy.deepcopy(head_meta.data if data is None else data),
        )
        meta.content_hash = self._compute_row_seal(k, v, meta)

        new_K = np.empty((self.K.shape[0] + 1, self.d_k), dtype=np.float64)
        new_V = np.empty((self.V.shape[0] + 1, self.d_v), dtype=np.float64)
        new_K[:-1] = self.K
        new_V[:-1] = self.V
        new_K[-1] = k
        new_V[-1] = v
        self.K = new_K
        self.V = new_V

        idx = len(self.slots)
        self.slots.append(meta)
        self.id_to_idx[new_id] = idx
        self.access_count[new_id] = 0
        self.last_accessed_hours[new_id] = None
        self.superseded_by[head_id] = (new_id, float(timestamp_hours))
        return meta

    def deprecate(self, record_id: str, timestamp_hours: float, reason: str = "deprecated") -> None:
        if record_id not in self.id_to_idx:
            raise ValueError(f"Unknown record_id: {record_id}")
        self.deprecated_at[record_id] = (float(timestamp_hours), reason)

    def get_history(self, record_id: str) -> list[WeightSlotMetadata]:
        """Traverse backward to genesis and forward through supersession sidecars."""
        if record_id not in self.id_to_idx:
            return []
        cur = record_id
        while True:
            meta = self.slots[self.id_to_idx[cur]]
            if meta.supersedes is None or meta.supersedes not in self.id_to_idx:
                break
            cur = meta.supersedes
        chain = [self.slots[self.id_to_idx[cur]]]
        while cur in self.superseded_by:
            nxt = self.superseded_by[cur][0]
            chain.append(self.slots[self.id_to_idx[nxt]])
            cur = nxt
        return chain

    def effective_confidence(self, record_id: str, now_hours: float) -> float:
        """Read-time Ebbinghaus forgetting curve matching embers/cognitive/decay.py."""
        meta = self.slots[self.id_to_idx[record_id]]
        if meta.decay_rate <= 0.0:
            return meta.confidence
        last_acc = self.last_accessed_hours.get(record_id)
        ref = meta.created_at_hours if last_acc is None else last_acc
        elapsed = float(now_hours) - float(ref)
        if elapsed <= 0.0:
            return meta.confidence
        n_acc = self.access_count.get(record_id, 0)
        stability = 1.0 + n_acc * self.reinforcement_bonus
        eff_decay = meta.decay_rate / stability
        eff = meta.confidence * math.exp(-eff_decay * elapsed)
        return max(eff, self.min_confidence)

    def record_access(self, record_id: str, now_hours: float) -> None:
        if record_id in self.id_to_idx:
            self.access_count[record_id] = self.access_count.get(record_id, 0) + 1
            self.last_accessed_hours[record_id] = float(now_hours)

    def map_conflict(self, memory_a: str, memory_b: str, conflict_type: str = "factual") -> dict[str, Any]:
        if memory_a == memory_b:
            raise ValueError("Cannot map self-conflict")
        if memory_a not in self.id_to_idx or memory_b not in self.id_to_idx:
            raise ValueError("Both memories must exist")
        a, b = (memory_a, memory_b) if memory_a < memory_b else (memory_b, memory_a)
        ns_a = self.slots[self.id_to_idx[a]].namespace
        ns_b = self.slots[self.id_to_idx[b]].namespace
        if ns_a != ns_b:
            raise ValueError("Cross-namespace conflict forbidden")
        fp = sha256_canonical({"namespace": ns_a, "memory_a": a, "memory_b": b, "conflict_type": conflict_type})
        if fp in self.conflicts and self.conflicts[fp]["status"] in ("OPEN", "INVESTIGATING"):
            return self.conflicts[fp]
        c = {
            "conflict_id": fp,
            "namespace": ns_a,
            "memory_a": a,
            "memory_b": b,
            "conflict_type": conflict_type,
            "status": "OPEN",
            "winner_id": None,
            "resolution": None,
        }
        self.conflicts[fp] = c
        return c

    def resolve_conflict(self, conflict_id: str, status: str, resolution: str, winner_id: str | None = None) -> dict[str, Any]:
        c = self.conflicts[conflict_id]
        if status not in ("INVESTIGATING", "RESOLVED", "ACCEPTED_BOTH", "SUPERSEDED"):
            raise ValueError("Invalid terminal/active conflict status")
        if not resolution.strip():
            raise ValueError("Resolution required")
        if status == "RESOLVED" and winner_id not in (c["memory_a"], c["memory_b"]):
            raise ValueError("winner_id must be memory_a or memory_b for RESOLVED")
        if status != "RESOLVED" and winner_id is not None:
            raise ValueError("winner_id only permitted for RESOLVED")
        c["status"] = status
        c["resolution"] = resolution
        c["winner_id"] = winner_id
        return c

    def open_conflict_overlay_for(self, record_id: str) -> str:
        for c in self.conflicts.values():
            if c["status"] in ("OPEN", "INVESTIGATING") and (c["memory_a"] == record_id or c["memory_b"] == record_id):
                return c["status"].lower()
        return "none"

    def active_indices_at(self, at_hours: float | None = None, room: MemoryRoom | None = None, namespace: str | None = None) -> list[int]:
        out = []
        for idx, meta in enumerate(self.slots):
            if at_hours is not None and meta.created_at_hours > at_hours:
                continue
            sup = self.superseded_by.get(meta.record_id)
            if sup is not None and (at_hours is None or sup[1] <= at_hours):
                continue
            dep = self.deprecated_at.get(meta.record_id)
            if dep is not None and (at_hours is None or dep[0] <= at_hours):
                continue
            if room is not None and meta.room != room:
                continue
            if namespace is not None and meta.namespace != namespace:
                continue
            out.append(idx)
        return out

    def recall(
        self,
        query_k: np.ndarray,
        *,
        room: MemoryRoom | None = None,
        namespace: str | None = None,
        now_hours: float = 0.0,
        at_hours: float | None = None,
        beta: float = 12.0,
        use_decay_bias: bool = True,
        conflict_key_thresh: float = 0.80,
        conflict_val_thresh: float = 0.35,
        conflict_mass_thresh: float = 0.20,
        enable_conflict_gate: bool = True,
        track_access: bool = False,
    ) -> dict[str, Any]:
        """Pre-softmax room-masked Hopfield/attention recall with bimodal conflict separation."""
        q = np.asarray(query_k, dtype=np.float64).reshape(self.d_k)
        eval_time = now_hours if at_hours is None else at_hours
        if self.K.shape[0] == 0:
            return {"output": None, "weights": np.zeros(0), "room_leakage": 0.0, "disputed": False, "modes": []}

        # Pre-softmax mask (-inf outside room/time/version mask)
        allowed = set(self.active_indices_at(at_hours=at_hours, room=room, namespace=namespace))
        logits = np.full(self.K.shape[0], -np.inf, dtype=np.float64)
        q_norm = max(float(np.linalg.norm(q)), 1e-12)
        cos_keys = np.zeros(self.K.shape[0], dtype=np.float64)

        for idx in allowed:
            k_i = self.K[idx]
            meta = self.slots[idx]
            bias = math.log(max(self.effective_confidence(meta.record_id, eval_time), self.min_confidence)) if use_decay_bias else 0.0
            logits[idx] = beta * float(np.dot(q, k_i)) + bias
            k_norm = max(float(np.linalg.norm(k_i)), 1e-12)
            cos_keys[idx] = float(np.dot(q, k_i)) / (q_norm * k_norm)

        if not np.any(np.isfinite(logits)):
            return {"output": None, "weights": np.zeros(self.K.shape[0]), "room_leakage": 0.0, "disputed": False, "modes": []}

        max_logit = float(np.max(logits[np.isfinite(logits)]))
        exp_l = np.where(np.isfinite(logits), np.exp(logits - max_logit), 0.0)
        weights = exp_l / np.sum(exp_l)

        room_leakage = 0.0
        if room is not None:
            for idx, meta in enumerate(self.slots):
                if meta.room != room:
                    room_leakage += float(weights[idx])

        # Bimodal Conflict Detection (Theorem MF-4): check explicit live conflicts OR opposing high-mass peaks
        top_idxs = [int(i) for i in np.argsort(-weights) if weights[i] >= conflict_mass_thresh and cos_keys[i] >= conflict_key_thresh]
        disputed = False
        conflict_modes: list[dict[str, Any]] = []
        # Check explicit live conflicts between active returned high-weight candidates
        if enable_conflict_gate and len(top_idxs) >= 2:
            for i_pos in range(len(top_idxs)):
                for j_pos in range(i_pos + 1, len(top_idxs)):
                    ia, ib = top_idxs[i_pos], top_idxs[j_pos]
                    va, vb = self.V[ia], self.V[ib]
                    na, nb = max(float(np.linalg.norm(va)), 1e-12), max(float(np.linalg.norm(vb)), 1e-12)
                    cos_v = float(np.dot(va, vb)) / (na * nb)
                    ida, idb = self.slots[ia].record_id, self.slots[ib].record_id
                    pair_live_conflict = any(
                        c["status"] in ("OPEN", "INVESTIGATING")
                        and {c["memory_a"], c["memory_b"]} == {ida, idb}
                        for c in self.conflicts.values()
                    )
                    if pair_live_conflict or cos_v < conflict_val_thresh:
                        disputed = True
                        break
                if disputed:
                    break

        if disputed:
            for idx in top_idxs:
                meta = self.slots[idx]
                conflict_modes.append({
                    "record_id": meta.record_id,
                    "weight": float(weights[idx]),
                    "value": self.V[idx].copy(),
                    "content_text": meta.content_text,
                    "epistemic_overlay": "DISPUTED",
                })
            out = None
        else:
            out = weights @ self.V

        if track_access:
            for idx in allowed:
                if weights[idx] >= 0.1:
                    self.record_access(self.slots[idx].record_id, eval_time)

        return {
            "output": out,
            "weights": weights,
            "room_leakage": room_leakage,
            "disputed": disputed,
            "modes": conflict_modes,
            "top_id": self.slots[int(np.argmax(weights))].record_id,
        }

    # --- Failure bank (lambda = 0) ---
    def report_failure(self, approach: str, key_vec: np.ndarray, val_vec: np.ndarray, confidence: float = 0.95, namespace: str = "default") -> str:
        norm_approach = " ".join(approach.strip().lower().split()).rstrip(".,;:!?")
        fp = sha256_canonical({"namespace": namespace, "approach": norm_approach})
        if fp in self.failure_fingerprints:
            return fp
        k = np.asarray(key_vec, dtype=np.float64).reshape(self.d_k)
        v = np.asarray(val_vec, dtype=np.float64).reshape(self.d_v)
        new_K = np.empty((self.K_fail.shape[0] + 1, self.d_k), dtype=np.float64)
        new_V = np.empty((self.V_fail.shape[0] + 1, self.d_v), dtype=np.float64)
        if self.K_fail.shape[0] > 0:
            new_K[:-1] = self.K_fail
            new_V[:-1] = self.V_fail
        new_K[-1] = k
        new_V[-1] = v
        self.K_fail = new_K
        self.V_fail = new_V
        idx = len(self.failure_meta)
        self.failure_fingerprints[fp] = idx
        self.failure_meta.append({
            "fingerprint": fp,
            "approach": norm_approach,
            "confidence": float(confidence),
            "decay_rate": 0.0,
            "namespace": namespace,
        })
        return fp

    def check_failure_inhibition(self, query_k: np.ndarray, now_hours: float = 0.0, threshold: float = 0.85) -> dict[str, Any]:
        """Pre-action zero-decay failure scan."""
        del now_hours  # lambda == 0 -> completely invariant to elapsed hours
        if self.K_fail.shape[0] == 0:
            return {"inhibited": False, "max_similarity": 0.0, "matched": None}
        q = np.asarray(query_k, dtype=np.float64).reshape(self.d_k)
        qn = max(float(np.linalg.norm(q)), 1e-12)
        kn = np.maximum(np.linalg.norm(self.K_fail, axis=1), 1e-12)
        sims = (self.K_fail @ q) / (kn * qn)
        best = int(np.argmax(sims))
        max_sim = float(sims[best])
        meta = self.failure_meta[best]
        eff_conf = meta["confidence"]  # zero-decay invariant
        return {
            "inhibited": max_sim >= threshold,
            "max_similarity": max_sim,
            "effective_confidence": eff_conf,
            "matched": meta if max_sim >= threshold else None,
        }

    # --- Proposal Staging & PromotionEngine ---
    def submit_proposal(self, prop: ProposalRecord) -> str:
        self.proposals[prop.proposal_id] = prop
        return prop.proposal_id

    def evaluate_promotion(self, proposal_id: str, policy: PromotionPolicy, *, now_hours: float = 0.0) -> dict[str, Any]:
        p = self.proposals[proposal_id]
        has_conflict = any(
            m.subject == p.subject and m.namespace == p.namespace and p.subject is not None
            and m.content_text != p.content_text
            for m in self.slots
        )
        ev_ok = (not policy.require_evidence) or (len(p.evidence) >= policy.minimum_evidence_items)
        distinct_assessors = {e.get("agent_id") for e in p.evidence if e.get("agent_id")}
        trusted = policy.trusted_agents is None or p.agent_id in policy.trusted_agents

        decision = "HOLD"
        if policy.mode == PromotionMode.HUMAN:
            decision = "HOLD"
        elif policy.mode == PromotionMode.CONSENSUS:
            if ev_ok and not has_conflict and len(distinct_assessors) >= policy.consensus_threshold:
                decision = "PROMOTE"
        elif policy.mode == PromotionMode.HYBRID:
            if p.confidence > policy.risk_confidence and not has_conflict and trusted and ev_ok and p.confidence >= policy.min_confidence:
                decision = "PROMOTE"
        else:  # AUTOMATIC
            if ev_ok and p.confidence >= policy.min_confidence and trusted and not has_conflict:
                decision = "PROMOTE"

        if decision != "PROMOTE":
            return {"decision": decision, "promoted_record_id": None, "epistemic_verdict": None}

        p.status = "PROMOTED"
        # Crucially: Admission != ELLA VERIFIED (Theorem MF-9)
        meta = self.write(
            record_id=f"mem_{p.proposal_id}",
            key_vec=p.key_vec,
            val_vec=p.val_vec,
            namespace=p.namespace,
            room=p.room,
            memory_type=p.memory_type,
            confidence=p.confidence,
            created_at_hours=now_hours,
            primary_context=p.primary_context,
            subject=p.subject,
            agent_id=p.agent_id,
            content_text=p.content_text,
            tags=p.tags,
            data={"_promotion_method": policy.mode.value, "_status": "provisional"},
        )
        return {"decision": "PROMOTE", "promoted_record_id": meta.record_id, "epistemic_verdict": "PROVISIONAL"}

    # --- Ridge LTM Consolidation (excludes REFLECTIVE, never mutates sources) ---
    def consolidate_ltm(self, record_ids: list[str], *, reg: float = 1e-8) -> dict[str, Any]:
        idxs = [self.id_to_idx[rid] for rid in record_ids if self.slots[self.id_to_idx[rid]].memory_type != MemoryType.REFLECTIVE]
        if len(idxs) < 2:
            raise ValueError("Need >= 2 non-reflective records to consolidate")
        K_s = self.K[idxs]
        V_s = self.V[idxs]
        # W_ltm = V_s^T K_s (K_s^T K_s + reg I)^-1  (maps k -> v)
        gram = K_s.T @ K_s + reg * np.eye(self.d_k, dtype=np.float64)
        W_ltm = V_s.T @ K_s @ np.linalg.inv(gram)
        self.W_ltm = W_ltm
        recon = K_s @ W_ltm.T
        rel_err = float(np.linalg.norm(recon - V_s) / max(float(np.linalg.norm(V_s)), 1e-12))

        weights = [max(self.access_count.get(self.slots[i].record_id, 0), 1) for i in idxs]
        w_conf = sum(self.slots[i].confidence * w for i, w in zip(idxs, weights)) / sum(weights)
        new_conf = min(w_conf + 0.1, 1.0)
        new_rate = min(self.slots[i].decay_rate for i in idxs) * 0.5
        summary = {
            "source_ids": [self.slots[i].record_id for i in idxs],
            "consolidated_confidence": new_conf,
            "consolidated_decay_rate": new_rate,
            "recon_rel_error": rel_err,
            "training_candidate": True,
        }
        self.ltm_cluster_records.append(summary)
        return summary

    def snapshot_weight_hashes(self) -> dict[str, str]:
        return {
            "K_sha256": hashlib.sha256(self.K.tobytes()).hexdigest(),
            "V_sha256": hashlib.sha256(self.V.tobytes()).hexdigest(),
            "K_fail_sha256": hashlib.sha256(self.K_fail.tobytes()).hexdigest(),
            "V_fail_sha256": hashlib.sha256(self.V_fail.tobytes()).hexdigest(),
            "num_slots": str(len(self.slots)),
        }


class VolatileLobbyBank:
    """In-RAM volatile Lobby strictly restricted to {PROJECT, TASK}; flushes only unpromoted FAILUREs on close()."""

    def __init__(self, durable_bank: MemoryFabricWeightBank):
        self.durable_bank = durable_bank
        self.is_open = False
        self.posts: dict[str, dict[str, Any]] = {}

    def open(self) -> None:
        self.is_open = True

    def post(self, post_id: str, *, room: MemoryRoom, post_type: str, author_id: str, text: str, key_vec: np.ndarray, val_vec: np.ndarray) -> dict[str, Any]:
        if not self.is_open:
            raise ValueError("Lobby is closed")
        if room not in (MemoryRoom.PROJECT, MemoryRoom.TASK):
            raise ValueError(f"Lobby forbids room {room.value}; only PROJECT and TASK permitted")
        if post_type not in ("failure", "discovery", "question"):
            raise ValueError(f"Invalid lobby post_type: {post_type}")
        entry = {
            "post_id": post_id,
            "room": room,
            "post_type": post_type,
            "author_id": author_id,
            "text": text,
            "key_vec": np.asarray(key_vec, dtype=np.float64).copy(),
            "val_vec": np.asarray(val_vec, dtype=np.float64).copy(),
            "corroborations": [],
            "promoted": False,
        }
        self.posts[post_id] = entry
        return entry

    def corroborate(self, post_id: str, agent_id: str) -> None:
        if not self.is_open:
            raise ValueError("Lobby is closed")
        p = self.posts[post_id]
        if agent_id == p["author_id"]:
            raise ValueError("Self-corroboration forbidden in Lobby")
        if agent_id not in p["corroborations"]:
            p["corroborations"].append(agent_id)

    def close(self) -> list[str]:
        """Discard ephemeral chatter and flush strictly unpromoted FAILURE posts into durable failure bank."""
        flushed: list[str] = []
        for p in self.posts.values():
            if p["post_type"] == "failure" and not p["promoted"]:
                fp = self.durable_bank.report_failure(p["text"], p["key_vec"], p["val_vec"])
                flushed.append(fp)
        self.posts.clear()
        self.is_open = False
        return flushed


# ---------------------------------------------------------------------------
# Theorem MF-5: Neural-Weight ELLA V1 Epistemic Projection (exact rust/ella.rs)
# ---------------------------------------------------------------------------

class NeuralELLALedger:
    """Exact port of rust/ember_core/src/domain/ella.rs with capacity-neutral stub."""

    @staticmethod
    def defaults() -> dict[str, Any]:
        return {
            "strengths": {
                "WEAK": math.log(1.5),
                "MEDIUM": math.log(3.0),
                "STRONG": math.log(5.0),
            },
            "T_verify": 3.0,
            "T_disfavor": -3.0,
            "dispute_mass": 1.0,
            "soft_same_origin": False,
            "soft_same_session": False,
            "max_evidence": 10000,
            "max_assessments": 20000,
        }

    @staticmethod
    def validate_policy(p: dict[str, Any]) -> dict[str, Any]:
        w = _finite_float(p["strengths"]["WEAK"], "WEAK")
        m = _finite_float(p["strengths"]["MEDIUM"], "MEDIUM")
        s = _finite_float(p["strengths"]["STRONG"], "STRONG")
        tv = _finite_float(p["T_verify"], "T_verify")
        td = _finite_float(p["T_disfavor"], "T_disfavor")
        dm = _finite_float(p["dispute_mass"], "dispute_mass")
        if not (0.0 < w <= m <= s and tv > 0.0 and td < 0.0 and dm > 0.0):
            raise ValueError("invalid ELLA policy")
        return p

    @staticmethod
    def _root(parents: dict[str, str], x: str) -> str:
        r = x
        while parents[r] != r:
            r = parents[r]
        return r

    @classmethod
    def _join(cls, parents: dict[str, str], a: str, b: str) -> None:
        if a not in parents or b not in parents:
            return
        x, y = cls._root(parents, a), cls._root(parents, b)
        if x != y:
            lo, hi = (x, y) if x < y else (y, x)
            parents[hi] = lo

    @classmethod
    def project(
        cls,
        *,
        target_memory_id: str,
        target_memory_version: str,
        evidence: list[dict[str, Any]],
        assessments: list[dict[str, Any]],
        hard_groups: list[list[str]] | None = None,
        policy: dict[str, Any] | None = None,
        conflict_overlay: str = "none",
        revision: int = 0,
    ) -> dict[str, Any]:
        pol = cls.validate_policy(policy or cls.defaults())
        if len(evidence) > pol["max_evidence"] or len(assessments) > pol["max_assessments"]:
            raise ValueError("ELLA cap exceeded")

        ev_map: dict[str, dict[str, Any]] = {}
        for e in evidence:
            eid = _text_check(e.get("id"), "evidence record id")
            if eid in ev_map:
                raise ValueError("duplicate evidence record ID")
            ev_map[eid] = e

        parents = {eid: eid for eid in ev_map}
        identities: dict[str, str] = {}
        aliases: dict[str, str] = {}
        dangling = 0

        for eid, e in sorted(ev_map.items()):
            for field in ("evidence_id", "content_hash", "reference", "event_id"):
                val = e.get(field)
                if isinstance(val, str) and val:
                    key = f"{field}:{val}"
                    if key in identities:
                        cls._join(parents, eid, identities[key])
                    else:
                        identities[key] = eid
            req = e.get("request_id")
            if isinstance(req, str) and req:
                src = e.get("source") or ""
                key = f"request:{src}:{req}"
                if key in identities:
                    cls._join(parents, eid, identities[key])
                else:
                    identities[key] = eid
            if isinstance(e.get("evidence_id"), str):
                aliases[e["evidence_id"]] = eid

        for eid, e in sorted(ev_map.items()):
            for dep in e.get("derived_from") or []:
                dname = _text_check(dep, "dependency")
                tgt = dname if dname in ev_map else aliases.get(dname)
                if tgt is not None:
                    cls._join(parents, eid, tgt)
                else:
                    dangling += 1

        for grp in hard_groups or []:
            if grp:
                first = _text_check(grp[0], "group id")
                for other in grp[1:]:
                    cls._join(parents, first, _text_check(other, "group id"))

        hard_count = len({cls._root(parents, eid) for eid in parents})
        soft: dict[str, str] = {}
        soft_links = 0
        for eid, e in sorted(ev_map.items()):
            for enabled, field in (("soft_same_origin", "origin"), ("soft_same_session", "session_id")):
                if pol[enabled]:
                    val = e.get(field)
                    if isinstance(val, str) and val and not (field == "origin" and val == "unknown"):
                        k = f"{field}:{val}"
                        if k in soft:
                            if cls._root(parents, eid) != cls._root(parents, soft[k]):
                                soft_links += 1
                                cls._join(parents, eid, soft[k])
                        else:
                            soft[k] = eid

        units: dict[str, list[dict[str, Any]]] = {}
        started = False
        for a in assessments:
            if a.get("target_memory_id") != target_memory_id or a.get("target_memory_version") != target_memory_version:
                continue
            started = True
            if a.get("status") != "accepted":
                continue
            if a.get("requires_confirmation") is True:
                has_conf = any(
                    b.get("confirmation_of") == a.get("assessment_id")
                    and b.get("status") == "accepted"
                    and b.get("assessor_id") != a.get("assessor_id")
                    and b.get("polarity") == a.get("polarity")
                    for b in assessments
                )
                if not has_conf:
                    continue
            parent_ref = a.get("confirmation_of")
            if isinstance(parent_ref, str):
                if not any(b.get("assessment_id") == parent_ref and b.get("status") == "accepted" for b in assessments):
                    continue
            eid = a["evidence_id"]
            e = ev_map.get(eid)
            if e is not None and e.get("invalidated") is not True:
                units.setdefault(cls._root(parents, eid), []).append(a)

        plus = 0.0
        minus = 0.0
        accepted = 0
        unresolved = 0
        for uid, u_assess in sorted(units.items()):
            pols = {a["polarity"] for a in u_assess}
            if len(pols) != 1:
                unresolved += 1
                continue
            mag = min(float(pol["strengths"][a["strength"]]) for a in u_assess)
            polarity = next(iter(pols))
            if polarity == "SUPPORTS":
                plus += mag
            else:
                minus += mag
            accepted += 1

        score = plus - minus
        if score >= pol["T_verify"]:
            base = "VERIFIED"
        elif score <= pol["T_disfavor"]:
            base = "DISFAVORED"
        else:
            base = "PROVISIONAL"

        conf_disagree = any(
            a.get("status") == "confirmation_required"
            and isinstance(a.get("confirmation_of"), str)
            and any(
                p.get("assessment_id") == a["confirmation_of"]
                and p.get("status") == "confirmation_required"
                and p.get("target_memory_id") == a.get("target_memory_id")
                and p.get("target_memory_version") == a.get("target_memory_version")
                and p.get("evidence_id") == a.get("evidence_id")
                and p.get("polarity") != a.get("polarity")
                for p in assessments
            )
            for a in assessments
        )

        dispute = (plus >= pol["dispute_mass"] and minus >= pol["dispute_mass"]) or unresolved > 0 or conf_disagree
        public = "DISPUTED" if (dispute or conflict_overlay in ("open", "investigating")) else base

        return {
            "base_epistemic_verdict": base,
            "public_epistemic_state": public,
            "score": score,
            "support_mass": plus,
            "opposition_mass": minus,
            "raw_evidence_count": len(ev_map),
            "accepted_unit_count": accepted,
            "hard_collapsed_count": len(ev_map) - hard_count,
            "soft_cluster_count": soft_links,
            "dangling_dependency_count": dangling,
            "assessment_started": started,
            "epistemic_revision": revision,
            "evidence_dispute": dispute,
            "confirmation_disagreement": conf_disagree,
            "conflict_overlay": conflict_overlay,
        }

    @staticmethod
    def epistemically_neutral_row(memory_id: str, content_text: str) -> dict[str, Any]:
        """Constant-token capacity-neutral wrapper matching docs/ella-v1-checkpoint.md."""
        return {
            "memory_id": memory_id,
            "content": content_text,
            "truth_status": "see_epistemic_metadata",
            "truth_projection": {
                "source": "epistemic_metadata",
                "projection_version": "ella-v1",
            },
        }


# ---------------------------------------------------------------------------
# Theorem MF-6: Split-Channel FUR Tensor (exact rust/fur.rs)
# ---------------------------------------------------------------------------

class NeuralFURTensor:
    """Exact port of rust/ember_core/src/domain/fur.rs with experience clustering, resolve, merge, split."""

    @staticmethod
    def default_policy() -> dict[str, Any]:
        return {
            "kappa_u": 4.0,
            "u0": 0.5,
            "epsilon": 0.0,
            "u_max": 1.0,
            "kappa_w": 4.0,
            "w0": 0.5,
            "severity": {"contributed": 1.0, "irrelevant": 1.0, "misleading": 2.0},
            "cluster": {"session_window": 1800.0, "time_window": 60.0},
        }

    def __init__(self, policy: dict[str, Any] | None = None):
        self.policy = self.validate_policy(policy or self.default_policy())
        self.reports: dict[str, dict[str, Any]] = {}
        self.experiences: dict[str, dict[str, Any]] = {}
        self.seq = 0

    @staticmethod
    def validate_policy(p: dict[str, Any]) -> dict[str, Any]:
        if _finite_float(p["kappa_u"], "kappa_u") <= 0.0 or _finite_float(p["kappa_w"], "kappa_w") <= 0.0:
            raise ValueError("prior strength must be positive")
        for k in ("u0", "w0", "epsilon", "u_max"):
            if not (0.0 <= _finite_float(p[k], k) <= 1.0):
                raise ValueError("invalid prior/floor/ceiling")
        if p["epsilon"] >= p["u_max"]:
            raise ValueError("invalid floor/ceiling")
        sev = p["severity"]
        if any(_finite_float(sev[k], k) <= 0.0 for k in ("contributed", "irrelevant", "misleading")):
            raise ValueError("severities must be positive")
        if sev["misleading"] <= sev["irrelevant"]:
            raise ValueError("misleading severity must exceed irrelevant severity")
        return copy.deepcopy(p)

    @staticmethod
    def normalize_target(t: dict[str, Any]) -> dict[str, Any]:
        kind = t["kind"]
        ids = list(t["memory_ids"])
        if kind == "memory" and len(ids) != 1:
            raise ValueError("memory target needs 1 id")
        if kind == "pair":
            if len(ids) != 2 or t.get("relation") not in ("explains", "requires", "warns_about", "alternative"):
                raise ValueError("invalid pair target")
            return {"kind": "pair", "memory_ids": ids, "relation": t["relation"]}
        if kind == "group":
            return {"kind": "group", "memory_ids": sorted(ids), "relation": None}
        return {"kind": kind, "memory_ids": ids, "relation": None}

    @staticmethod
    def _valid_type(kind: str, typ: str) -> bool:
        allowed = {
            "memory": ("CONTRIBUTED", "IRRELEVANT", "MISLEADING", "UNUSED"),
            "pair": ("PAIR_HELPED", "PAIR_IRRELEVANT", "UNUSED"),
            "group": ("GROUP_SUCCESS", "GROUP_FAILURE", "UNUSED"),
        }
        return typ in allowed.get(kind, ())

    def _consensus(self, exp: dict[str, Any]) -> None:
        types = {
            self.reports[rid]["feedback_type"]
            for rid in exp["reports"]
            if self.reports[rid]["feedback_type"] != "UNUSED"
        }
        exp["_non_unused_types"] = types
        self._apply_consensus_types(exp, types)

    @staticmethod
    def _apply_consensus_types(exp: dict[str, Any], types: set[str]) -> None:
        if len(types) > 1:
            exp["resolution_status"] = "unresolved"
            exp["resolved_feedback_type"] = None
        else:
            exp["resolution_status"] = "accepted"
            exp["resolved_feedback_type"] = next(iter(types), "UNUSED")

    def report(
        self,
        *,
        target: dict[str, Any],
        context: str | None,
        feedback_type: str,
        actor: str = "agent_alpha",
        session_id: str | None = None,
        now: float = 0.0,
        identity: dict[str, str] | None = None,
        identity_verified: bool = False,
        experience_id: str | None = None,
    ) -> dict[str, Any]:
        t = self.normalize_target(target)
        _validate_context(context)
        if not self._valid_type(t["kind"], feedback_type):
            raise ValueError(f"feedback_type {feedback_type} invalid for {t['kind']}")
        self.seq += 1
        eid = f"evt:{self.seq}"
        rid = f"{eid}:report"
        rep = {
            "id": rid,
            "target": t,
            "context": context,
            "feedback_type": feedback_type,
            "actor": actor,
            "session_id": session_id,
            "identity": identity,
            "created_at": float(now),
        }
        self.reports[rid] = rep

        candidates = [
            e for e in self.experiences.values()
            if e["active"] and e["target"] == t and e["context"] == context
        ]
        found = None
        if experience_id:
            found = next((e for e in candidates if e["id"] == experience_id), None)
            if found is None:
                raise ValueError("experience_id does not match target/context")
        elif identity_verified and identity is not None:
            ikey = [identity["source"], identity["value"]]
            matches = [
                e for e in candidates
                if (ikey in e["identity_aliases"] if "identity_aliases" in e else e["identity_key"] == ikey)
            ]
            if len(matches) > 1:
                raise ValueError("identity was split; explicit experience_id required")
            found = matches[0] if matches else None
        else:
            win = self.policy["cluster"]["time_window" if session_id is None else "session_window"]
            for e in reversed(candidates):
                elapsed = float(now) - e["created_at"]
                if (
                    e["identity_key"] is None
                    and e["cluster_actor"] == actor
                    and e["cluster_session"] == session_id
                    and 0.0 <= elapsed <= win
                    and win > 0.0
                ):
                    found = e
                    break

        if found is None:
            exp = {
                "id": f"{eid}:experience",
                "target": t,
                "context": context,
                "reports": [],
                "active": True,
                "created_at": float(now),
                "updated_at": float(now),
                "identity_key": [identity["source"], identity["value"]] if (identity_verified and identity) else None,
                "cluster_actor": actor,
                "cluster_session": session_id,
                "manual_resolution": False,
                "resolution_status": "accepted",
                "resolved_feedback_type": "UNUSED",
                "_non_unused_types": set(),
            }
            self.experiences[exp["id"]] = exp
        else:
            exp = found

        exp["reports"].append(rid)
        exp["updated_at"] = float(now)
        if feedback_type != "UNUSED":
            exp.setdefault("_non_unused_types", set()).add(feedback_type)
        if feedback_type == "UNUSED" and exp["manual_resolution"]:
            pass
        elif exp["manual_resolution"]:
            exp["resolution_status"] = "unresolved"
            exp["resolved_feedback_type"] = None
            exp["manual_resolution"] = False
        else:
            self._apply_consensus_types(exp, exp.setdefault("_non_unused_types", set()))
        return exp

    def resolve(self, experience_id: str, status: str, feedback_type: str | None, *, now: float = 0.0) -> dict[str, Any]:
        exp = self.experiences[experience_id]
        if not exp["active"]:
            raise ValueError("active experience required")
        if status not in ("accepted", "unresolved"):
            raise ValueError("invalid status")
        if status == "accepted" and not self._valid_type(exp["target"]["kind"], feedback_type or ""):
            raise ValueError("invalid feedback_type")
        if status == "unresolved" and feedback_type is not None:
            raise ValueError("unresolved requires None feedback_type")
        exp["resolution_status"] = status
        exp["resolved_feedback_type"] = feedback_type
        exp["manual_resolution"] = True
        exp["updated_at"] = float(now)
        return exp

    def merge(self, experience_ids: list[str], *, now: float = 0.0) -> dict[str, Any]:
        old = [self.experiences[eid] for eid in experience_ids]
        if len(old) < 2 or any(not e["active"] for e in old):
            raise ValueError("need >= 2 active experiences")
        t0, c0 = old[0]["target"], old[0]["context"]
        if any(e["target"] != t0 or e["context"] != c0 for e in old):
            raise ValueError("merge cannot cross target/context")
        self.seq += 1
        eid = f"evt:{self.seq}"
        all_reps = [r for e in old for r in e["reports"]]
        aliases = []
        for e in old:
            for k in e.get("identity_aliases", [e["identity_key"]]):
                if k is not None and k not in aliases:
                    aliases.append(k)
            e["active"] = False
            e["updated_at"] = float(now)
        merged = {
            "id": f"{eid}:experience:0",
            "target": copy.deepcopy(t0),
            "context": c0,
            "reports": all_reps,
            "active": True,
            "created_at": float(now),
            "updated_at": float(now),
            "manual_resolution": False,
            "identity_key": None,
            "identity_aliases": aliases,
            "cluster_actor": None,
            "cluster_session": None,
            "parents": list(experience_ids),
        }
        self._consensus(merged)
        self.experiences[merged["id"]] = merged
        return merged

    def split(self, experience_id: str, partitions: list[list[str]], *, now: float = 0.0) -> list[dict[str, Any]]:
        old = self.experiences[experience_id]
        if not old["active"] or len(partitions) < 2:
            raise ValueError("invalid split")
        flat = [r for p in partitions for r in p]
        if len(flat) != len(old["reports"]) or set(flat) != set(old["reports"]):
            raise ValueError("partitions must conserve every report exactly once")
        self.seq += 1
        eid = f"evt:{self.seq}"
        old["active"] = False
        old["updated_at"] = float(now)
        aliases = old.get("identity_aliases") or ([old["identity_key"]] if old["identity_key"] else [])
        children = []
        for idx, part in enumerate(partitions):
            child = {
                "id": f"{eid}:experience:{idx}",
                "target": copy.deepcopy(old["target"]),
                "context": old["context"],
                "reports": list(part),
                "active": True,
                "created_at": float(now),
                "updated_at": float(now),
                "manual_resolution": False,
                "identity_key": None,
                "identity_aliases": copy.deepcopy(aliases),
                "cluster_actor": None,
                "cluster_session": None,
                "parents": [experience_id],
            }
            self._consensus(child)
            self.experiences[child["id"]] = child
            children.append(child)
        return children

    def derive(self) -> dict[str, dict[str, Any]]:
        """Exact fold computing U, W, N_eff, positive_mass matching rust/fur.rs::derive."""
        p = self.policy
        out: dict[str, dict[str, Any]] = {}
        for exp in self.experiences.values():
            if not exp["active"] or exp["target"]["kind"] == "group":
                continue
            key = canonical_json([exp["target"], exp["context"]])
            if key not in out:
                is_pair = exp["target"]["kind"] == "pair"
                out[key] = {
                    "target": exp["target"],
                    "context": exp["context"],
                    "positive_mass": 0.0,
                    "N_eff": 0.0,
                    "experiences": [],
                    "metric": "W" if is_pair else "U",
                    "value": p["w0"] if is_pair else p["epsilon"] + (p["u_max"] - p["epsilon"]) * p["u0"],
                }
            st = out[key]
            typ = exp["resolved_feedback_type"]
            w = 0.0
            if exp["resolution_status"] == "accepted" and typ != "UNUSED":
                positive = typ in ("CONTRIBUTED", "PAIR_HELPED")
                sev_key = "contributed" if positive else ("misleading" if typ == "MISLEADING" else "irrelevant")
                w = float(p["severity"][sev_key])
                st["N_eff"] += w
                if positive:
                    st["positive_mass"] += w
            st["experiences"].append({
                "id": exp["id"],
                "effective_weight": w,
                "resolution_status": exp["resolution_status"],
                "feedback_type": typ,
            })

        for st in out.values():
            is_pair = st["metric"] == "W"
            k = p["kappa_w" if is_pair else "kappa_u"]
            pr = p["w0" if is_pair else "u0"]
            f = (k * pr + st["positive_mass"]) / (k + st["N_eff"])
            st["value"] = f if is_pair else (p["epsilon"] + (p["u_max"] - p["epsilon"]) * f)
        return out


# ---------------------------------------------------------------------------
# Theorem MF-7: LADC Heat (H = A) Engine (exact rust/dynamics.rs)
# ---------------------------------------------------------------------------

class NeuralLADCHeatEngine:
    """Exact port of rust/ember_core/src/domain/dynamics.rs (ember-fur-activation-v1)."""

    MODEL = "ember-fur-activation-v1"

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "model_version": cls.MODEL,
            "alpha": 0.25,
            "epsilon_a": 0.02,
            "rho": 1.0,
            "delta": 0.05,
            "threshold": 0.4,
            "q_min": 0.8,
            "d_min": 0.8,
            "model_time_unit": "explicit model unit",
            "max_elapsed": 1000000.0,
            "max_seeds": 32,
            "max_state_memories": 2048,
            "max_results": 10,
            "token_budget": 2048,
            "memory_token_cap": 512,
            "neighborhood_token_cap": 1024,
        }

    @classmethod
    def validate_config(cls, v: dict[str, Any]) -> dict[str, Any]:
        d = cls.defaults()
        if set(v.keys()) != set(d.keys()):
            raise ValueError("unsupported or missing config fields")
        if v["model_version"] != cls.MODEL or v["model_time_unit"] != "explicit model unit":
            raise ValueError("unsupported model version/time unit")
        a = _finite_float(v["alpha"], "alpha")
        e = _finite_float(v["epsilon_a"], "epsilon_a")
        rho = _finite_float(v["rho"], "rho")
        delta = _finite_float(v["delta"], "delta")
        t = _finite_float(v["threshold"], "threshold")
        q = _finite_float(v["q_min"], "q_min")
        direct = _finite_float(v["d_min"], "d_min")
        max_el = _finite_float(v["max_elapsed"], "max_elapsed")
        if not (0.0 <= a < 1.0 and 0.0 < e < 0.5 and rho > 0.0 and delta > 0.0 and e < t < 1.0 - e and 0.0 < q <= 1.0 and 0.0 <= direct <= 1.0 and max_el > 0.0):
            raise ValueError("invalid activation parameter domain")

        ratio = (t - e) / (1.0 - 2.0 * e)
        limit = 1.0 - (ratio / (1.0 - ratio)) * ((1.0 - direct) + delta) / q
        if not (a < limit):
            raise ValueError(f"strong-cue recovery fails: alpha must be < {limit}")

        u = rho * q * (1.0 - a)
        opp = rho * ((1.0 - direct) + delta)
        total = u + opp
        eq = e + (1.0 - 2.0 * e) * u / total
        crossing = math.log((eq - e) / (eq - t)) / total
        return {
            "config": copy.deepcopy(v),
            "guarantees": {
                "strong_cue_recovery": "PASS",
                "alpha_upper_exclusive": limit,
                "worst_case_equilibrium": eq,
                "threshold": t,
                "crossing_time_from_floor": crossing,
            },
        }

    @classmethod
    def step(cls, cfg: dict[str, Any], *, activation: float, Q: float, direct: float, U: float, elapsed: float) -> dict[str, Any]:
        cls.validate_config(cfg)
        e = float(cfg["epsilon_a"])
        alpha = float(cfg["alpha"])
        rho = float(cfg["rho"])
        delta = float(cfg["delta"])
        threshold = float(cfg["threshold"])
        a = _finite_float(activation, "activation")
        q = _finite_float(Q, "Q")
        d = _finite_float(direct, "direct")
        u_val = _finite_float(U, "U")
        dt = _finite_float(elapsed, "elapsed")
        if not (e <= a <= 1.0 - e and 0.0 <= u_val <= 1.0 and 0.0 <= q <= 1.0 and 0.0 <= d <= 1.0 and 0.0 <= dt <= cfg["max_elapsed"]):
            raise ValueError("invalid activation input")

        b = 2.0 * u_val - 1.0
        multiplier = 1.0 + alpha * b
        qp = q * multiplier
        excitation = rho * qp
        opposition = rho * ((1.0 - d) + delta)
        total = excitation + opposition
        equilibrium = e + (1.0 - 2.0 * e) * excitation / total
        # Exact parity with Rust: a + (equilibrium - a) * (-(-total * dt).exp_m1())
        next_a = a + (equilibrium - a) * (-math.expm1(-total * dt))
        next_a = max(e, min(1.0 - e, next_a))
        return {
            "Q": q,
            "direct": d,
            "U": u_val,
            "B": b,
            "alpha": alpha,
            "multiplier": multiplier,
            "Q_prime": qp,
            "u": excitation,
            "v": opposition,
            "activation_before": a,
            "equilibrium": equilibrium,
            "activation": next_a,
            "heat": next_a,
            "latent": 1.0 - next_a,
            "threshold": threshold,
            "stage": "ACTIVE" if next_a >= threshold else "LATENT",
            "reactivated": (a < threshold) and (next_a >= threshold),
            "elapsed": dt,
        }

    @classmethod
    def batch(
        cls,
        cfg: dict[str, Any],
        *,
        context: str | None,
        scores: dict[str, float],
        prior: dict[str, dict[str, Any]],
        usefulness: dict[str, dict[str, Any]],
        fur_policy: dict[str, Any],
        elapsed: float,
        sequence: int,
    ) -> dict[str, Any]:
        cls.validate_config(cfg)
        _validate_context(context)
        ids = sorted(set(prior.keys()) | set(scores.keys()))
        state: dict[str, dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        default_u = fur_policy["epsilon"] + (fur_policy["u_max"] - fur_policy["epsilon"]) * fur_policy["u0"]
        for rid in ids:
            q = float(scores[rid]) if rid in scores else 0.0
            key = canonical_json([{"kind": "memory", "memory_ids": [rid], "relation": None}, context])
            st = usefulness.get(key)
            u_val = float(st["value"]) if st is not None else float(default_u)
            a_prev = float(prior[rid]["activation"]) if rid in prior else float(cfg["epsilon_a"])
            r = cls.step(cfg, activation=a_prev, Q=q, direct=q, U=u_val, elapsed=elapsed)
            r["id"] = rid
            r["context"] = context
            r["N_eff"] = float(st["N_eff"]) if st is not None else 0.0
            state[rid] = {
                "activation": r["activation"],
                "last_query": q,
                "last_seen": sequence if rid in scores else prior[rid]["last_seen"],
            }
            rows.append(r)
        return {"state": state, "rows": rows, "pair_expansion": "NOT CONNECTED"}

    @classmethod
    def admit(cls, cfg: dict[str, Any], *, rows: list[dict[str, Any]], sequence: int, token_counts: dict[str, int] | None = None) -> dict[str, Any]:
        cls.validate_config(cfg)
        ranked = [r for r in rows if r["Q"] > 0.0]
        ranked.sort(key=lambda r: (-(r["Q_prime"] * r["activation"]), r["id"]))
        latent = sorted([r for r in ranked if r["activation_before"] < cfg["threshold"]], key=lambda r: r["id"])
        reserved = latent[(sequence - 1) % len(latent)]["id"] if latent else None

        order: list[str] = []
        if reserved is not None:
            order.append(reserved)
        for r in ranked:
            if r["id"] != reserved and r["stage"] == "ACTIVE":
                order.append(r["id"])

        if token_counts is None:
            return {"order": order, "admitted": order[:cfg["max_results"]], "latent_inspected": reserved}

        admitted: list[str] = []
        total_tok = 0
        for rid in order:
            if len(admitted) >= cfg["max_results"]:
                break
            item_tok = token_counts[rid]
            if item_tok <= cfg["memory_token_cap"] and item_tok <= cfg["neighborhood_token_cap"] and (total_tok + item_tok) <= cfg["token_budget"]:
                admitted.append(rid)
                total_tok += item_tok
        return {"order": order, "admitted": admitted, "total_tokens": total_tok, "latent_inspected": reserved}


# ---------------------------------------------------------------------------
# Theorem MF-8: Pairing Matrix V1 (exact rust/pairing.rs)
# ---------------------------------------------------------------------------

class NeuralPairingMatrixV1:
    """Exact port of rust/ember_core/src/domain/pairing.rs::select."""

    @staticmethod
    def select(
        *,
        context: str | None,
        neutral: float,
        direct_ids: list[str],
        edges: list[dict[str, Any]],
        fur_states: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        _validate_context(context)
        if not direct_ids:
            return None
        primary = direct_ids[0]
        best: tuple[float, str, dict[str, Any]] | None = None

        for edge in edges:
            if edge.get("source") != primary:
                continue
            md = edge.get("metadata") or {}
            # Missing key is strictly distinct from explicit primary_context=None
            if "primary_context" not in md or md["primary_context"] != context:
                continue
            tgt = edge["target"]
            if tgt in direct_ids:
                continue
            target_obj = {"kind": "pair", "memory_ids": [primary, tgt], "relation": edge["edge_type"]}
            key = canonical_json([target_obj, context])
            st = fur_states.get(key)
            if st is None or st.get("metric") != "W":
                continue
            w = float(st["value"])
            if w <= neutral:
                continue
            if not any(e["resolution_status"] == "accepted" and e["effective_weight"] > 0.0 for e in st["experiences"]):
                continue
            ident = canonical_json([primary, tgt, edge["edge_type"], context, edge["edge_id"]])
            cid = hashlib.sha256(ident.encode("utf-8")).hexdigest()
            if best is None or w > best[0] or (w == best[0] and cid < best[1]):
                row = {
                    "source": primary,
                    "target": tgt,
                    "relation": edge["edge_type"],
                    "context": context,
                    "W": w,
                    "edge_id": edge["edge_id"],
                    "canonical_edge_id": cid,
                    "role": "PAIRED",
                }
                best = (w, cid, row)

        return best[2] if best is not None else None


# ---------------------------------------------------------------------------
# Unified Facade: MemoryFabric
# ---------------------------------------------------------------------------

class MemoryFabric:
    """Complete Layer-2 Memory Fabric unifying all Ember Layer-1 behaviors natively in weight space."""

    def __init__(self, d_k: int = 32, d_v: int = 32):
        self.bank = MemoryFabricWeightBank(d_k=d_k, d_v=d_v)
        self.ella = NeuralELLALedger()
        self.fur = NeuralFURTensor()
        self.ladc = NeuralLADCHeatEngine()
        self.pairing = NeuralPairingMatrixV1()
        self.lobby = VolatileLobbyBank(self.bank)
        self.activation_states: dict[str, dict[str, Any]] = {}
        self.ladc_config = self.ladc.defaults()
        self.seq = 0

    def research_recall(
        self,
        *,
        context: str | None,
        direct_scores: dict[str, float],
        elapsed: float,
        token_counts: dict[str, int],
        edges: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Full consolidated recall: FUR U -> LADC Heat step -> Admission -> Pairing Matrix V1."""
        self.seq += 1
        ctx_key = canonical_json(context)
        prior = self.activation_states.get(ctx_key, {})
        fur_states = self.fur.derive()
        batch_res = self.ladc.batch(
            self.ladc_config,
            context=context,
            scores=direct_scores,
            prior=prior,
            usefulness=fur_states,
            fur_policy=self.fur.policy,
            elapsed=elapsed,
            sequence=self.seq,
        )
        self.activation_states[ctx_key] = batch_res["state"]
        admit_res = self.ladc.admit(self.ladc_config, rows=batch_res["rows"], sequence=self.seq, token_counts=token_counts)
        direct_ids = admit_res["admitted"]

        paired = self.pairing.select(
            context=context,
            neutral=self.fur.policy["w0"],
            direct_ids=direct_ids,
            edges=edges if edges is not None else self.bank.edges,
            fur_states=fur_states,
        )
        pair_admitted = None
        if paired is not None:
            ptok = token_counts.get(paired["target"], self.ladc_config["memory_token_cap"] + 1)
            rem_budget = self.ladc_config["token_budget"] - admit_res["total_tokens"]
            if (
                len(direct_ids) < self.ladc_config["max_results"]
                and ptok <= self.ladc_config["memory_token_cap"]
                and ptok <= self.ladc_config["neighborhood_token_cap"]
                and ptok <= rem_budget
            ):
                pair_admitted = paired

        return {
            "direct_ids": direct_ids,
            "primary_memory_id": direct_ids[0] if direct_ids else None,
            "pair_expansion": pair_admitted,
            "rows": batch_res["rows"],
            "latent_inspected": admit_res["latent_inspected"],
        }
