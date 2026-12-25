"""Layer 2: Complete Ember Architecture Parity + Read-Only Observation Engine.

Closes all remaining Layer-1 Ember's Diaries capabilities natively over
Layer-2 Memory Fabric (`memory_fabric.py` / `memory_fabric_v2.py`):
  1. ComputedLifecycleEngine (embers/cognitive/lifecycle.py)
  2. NeuralEpisodicSegmenter (embers/cognitive/episodic.py)
  3. MetacognitiveReflectionEngine (embers/cognitive/reflection.py)
  4. AgentRegistry, NamespaceACLManager, SessionManager, AgentView, audit_write
  5. ContextOrientationEngine (rust/ember_core/src/domain/orientation.rs)
  6. LobbyV2Bank (embers/lobby/working.py)
  7. IndependentWeightAuditor (embers/maintenance.py)
  8. ReadOnlyObservationJournal, ResearchObserverManager, export_outerflow_trace
  9. CompleteMemoryFabric unified facade with bit-for-bit state-hash invariance
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np

from memory_fabric import (
    MemoryFabric,
    MemoryFabricWeightBank,
    MemoryRoom,
    MemoryType,
    NeuralELLALedger,
    ProposalRecord,
    WeightSlotMetadata,
    _text_check,
    _validate_context,
    canonical_json,
    sha256_canonical,
)


def _session_ref(session_id: str | None) -> str | None:
    if not session_id:
        return None
    return "session-sha256:" + hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()


def _tokenize_text(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower())) if isinstance(text, str) else set()


# ---------------------------------------------------------------------------
# 1. Computed Lifecycle Classifier (exact embers/cognitive/lifecycle.py)
# ---------------------------------------------------------------------------

class LifecycleState(str, Enum):
    ACTIVE = "active"
    VERIFIED = "verified"  # legacy compatibility enum value; classifier never derives truth here
    REINFORCED = "reinforced"
    WEAKENING = "weakening"
    STALE = "stale"
    DISPUTED = "disputed"
    ARCHIVED = "archived"


class ComputedLifecycleEngine:
    """Computed (non-stored) lifecycle classification matching embers/cognitive/lifecycle.py."""

    def __init__(
        self,
        *,
        reinforced_access_threshold: int = 5,
        weakening_threshold: float = 0.50,
        stale_threshold: float = 0.15,
    ):
        self.reinforced_access_threshold = int(reinforced_access_threshold)
        self.weakening_threshold = float(weakening_threshold)
        self.stale_threshold = float(stale_threshold)

    def classify(
        self,
        bank: MemoryFabricWeightBank,
        record_id: str,
        *,
        now_hours: float = 0.0,
        has_open_conflict: bool | None = None,
    ) -> dict[str, Any]:
        """Classify a record strictly read-only without mutating access stats.

        Priority ladder:
          1. deprecated -> ARCHIVED
          2. open/investigating conflict -> DISPUTED
          3. eff_conf <= stale_threshold (0.15) -> STALE
          4. eff_conf <= weakening_threshold (0.50) -> WEAKENING
          5. access_count >= reinforced_access_threshold (5) -> REINFORCED
          6. else -> ACTIVE (never derives truth from legacy verify_status)
        """
        if record_id not in bank.id_to_idx:
            raise KeyError(f"Unknown record_id: {record_id}")
        eff_conf = bank.effective_confidence(record_id, float(now_hours))
        n_acc = int(bank.access_count.get(record_id, 0))
        if has_open_conflict is None:
            open_conf = bank.open_conflict_overlay_for(record_id) in ("open", "investigating")
        else:
            open_conf = bool(has_open_conflict)

        if record_id in bank.deprecated_at:
            state = LifecycleState.ARCHIVED
        elif open_conf:
            state = LifecycleState.DISPUTED
        elif eff_conf <= self.stale_threshold:
            state = LifecycleState.STALE
        elif eff_conf <= self.weakening_threshold:
            state = LifecycleState.WEAKENING
        elif n_acc >= self.reinforced_access_threshold:
            state = LifecycleState.REINFORCED
        else:
            state = LifecycleState.ACTIVE

        return {
            "record_id": record_id,
            "state": state.value,
            "effective_confidence": round(float(eff_conf), 4),
            "access_count": n_acc,
            "has_open_conflict": open_conf,
        }


# ---------------------------------------------------------------------------
# 2. Episodic Segmentation Engine (exact embers/cognitive/episodic.py)
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    episode_id: str
    namespace: str
    record_ids: list[str]
    start_hours: float
    end_hours: float
    tags: tuple[str, ...]
    boundary_reasons: list[str]
    centroid_key: np.ndarray
    size: int
    importance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "namespace": self.namespace,
            "record_ids": list(self.record_ids),
            "start_hours": self.start_hours,
            "end_hours": self.end_hours,
            "tags": list(self.tags),
            "boundary_reasons": list(self.boundary_reasons),
            "size": self.size,
            "importance": round(self.importance, 4),
        }


class NeuralEpisodicSegmenter:
    """Chronological 4-signal episodic segmenter matching embers/cognitive/episodic.py."""

    def __init__(
        self,
        *,
        gap_threshold_hours: float = 0.5,  # 30 minutes
        jaccard_threshold: float = 0.3,
        surprise_threshold: float = 2.0,
        max_episode_size: int = 100,
    ):
        self.gap_threshold_hours = float(gap_threshold_hours)
        self.jaccard_threshold = float(jaccard_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.max_episode_size = int(max_episode_size)
        self._episodes: dict[str, Episode] = {}
        self._record_to_episode: dict[str, str] = {}

    def segment(
        self,
        bank: MemoryFabricWeightBank,
        *,
        namespace: str | None = None,
        gap_threshold_hours: float | None = None,
        jaccard_threshold: float | None = None,
        surprise_threshold: float | None = None,
        max_episode_size: int | None = None,
    ) -> list[Episode]:
        """Pure read-only segmentation of current records into coherent Episodes."""
        gap_h = self.gap_threshold_hours if gap_threshold_hours is None else float(gap_threshold_hours)
        jac_t = self.jaccard_threshold if jaccard_threshold is None else float(jaccard_threshold)
        sur_t = self.surprise_threshold if surprise_threshold is None else float(surprise_threshold)
        max_sz = self.max_episode_size if max_episode_size is None else int(max_episode_size)

        active_idxs = bank.active_indices_at(at_hours=None, room=None, namespace=namespace)
        if not active_idxs:
            return []

        items = [(bank.slots[i], bank.K[i]) for i in active_idxs]
        items.sort(key=lambda pair: (pair[0].created_at_hours, pair[0].record_id))

        tag_counts: dict[str, int] = {}
        total_docs = 0

        def _compute_surprise(tags: tuple[str, ...]) -> tuple[float, float]:
            nonlocal total_docs
            total_docs += 1
            if not tags:
                return 0.0, 0.0
            s = 0.0
            for t in tags:
                freq = tag_counts.get(t, 0)
                prob = (freq + 1.0) / (total_docs + 1.0)
                s += -math.log(prob)
                tag_counts[t] = freq + 1
            mean_s = s / len(tags)
            norm_s = 1.0 if mean_s > sur_t else (mean_s / sur_t)
            return mean_s, norm_s

        episodes: list[Episode] = []
        ep_index = 0

        def _finalize(cur_slots: list[WeightSlotMetadata], cur_keys: list[np.ndarray], reasons: list[str]) -> Episode:
            nonlocal ep_index
            ep_index += 1
            tag_set = sorted({t for m in cur_slots for t in m.tags})
            mean_k = np.mean(np.stack(cur_keys, axis=0), axis=0)
            nk = float(np.linalg.norm(mean_k))
            if nk > 1e-12:
                mean_k = mean_k / nk
            size = len(cur_slots)
            imp = (min(size / 10.0, 1.0) + min(len(tag_set) / 5.0, 1.0)) / 2.0
            return Episode(
                episode_id=f"ep_{ep_index:04d}_{cur_slots[0].record_id}",
                namespace=cur_slots[-1].namespace,
                record_ids=[m.record_id for m in cur_slots],
                start_hours=cur_slots[0].created_at_hours,
                end_hours=cur_slots[-1].created_at_hours,
                tags=tuple(tag_set),
                boundary_reasons=list(reasons),
                centroid_key=mean_k,
                size=size,
                importance=imp,
            )

        # Account first record's tags in surprisal baseline (matching episodic.py flow)
        cur_slots = [items[0][0]]
        cur_keys = [items[0][1]]
        cur_reasons: list[str] = ["genesis"]
        for t in items[0][0].tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1
        total_docs = 1

        for idx in range(1, len(items)):
            prev = items[idx - 1][0]
            curr, curr_k = items[idx]

            scores: list[float] = []
            reasons: list[str] = []

            # 1. Temporal gap
            dt = max(0.0, curr.created_at_hours - prev.created_at_hours)
            gap_score = 1.0 if dt > gap_h else (dt / gap_h if gap_h > 0.0 else 1.0)
            scores.append(gap_score)
            if gap_score > 0.9:
                reasons.append("temporal_gap")

            # 2. Tag Jaccard shift
            prev_tags = set(prev.tags)
            curr_tags = set(curr.tags)
            if prev_tags and curr_tags:
                union = prev_tags | curr_tags
                jacc = len(prev_tags & curr_tags) / len(union) if union else 0.0
                tag_score = 1.0 if jacc < jac_t else (1.0 - jacc)
                scores.append(tag_score)
                if tag_score > 0.9:
                    reasons.append("tag_shift")
            elif prev_tags or curr_tags:
                scores.append(0.8)
                reasons.append("tag_presence_shift")

            # 3. Namespace change
            if curr.namespace != prev.namespace:
                scores.append(1.0)
                reasons.append("namespace_change")

            # 4. Laplace-smoothed Shannon tag surprisal
            _, surp_norm = _compute_surprise(curr.tags)
            scores.append(surp_norm)
            if surp_norm > 0.9:
                reasons.append("surprisal")

            is_boundary = False
            if scores and (max(scores) > 0.9 or (sum(scores) / len(scores)) > 0.5):
                is_boundary = True
                if not reasons:
                    reasons.append("mean_signal_exceeded")

            if is_boundary:
                ep = _finalize(cur_slots, cur_keys, cur_reasons)
                episodes.append(ep)
                cur_slots = [curr]
                cur_keys = [curr_k]
                cur_reasons = reasons
            else:
                cur_slots.append(curr)
                cur_keys.append(curr_k)

            if len(cur_slots) >= max_sz:
                ep = _finalize(cur_slots, cur_keys, cur_reasons + ["max_episode_size"])
                episodes.append(ep)
                cur_slots = []
                cur_keys = []
                cur_reasons = []

        if cur_slots:
            episodes.append(_finalize(cur_slots, cur_keys, cur_reasons))

        for ep in episodes:
            self._episodes[ep.episode_id] = ep
            for rid in ep.record_ids:
                self._record_to_episode[rid] = ep.episode_id
        return episodes

    def get_episode_for_record(self, record_id: str) -> Episode | None:
        eid = self._record_to_episode.get(record_id)
        return self._episodes.get(eid) if eid else None

    def get_contiguous_episodes(self, episode_id: str, window: int = 2) -> list[Episode]:
        ordered = sorted(self._episodes.values(), key=lambda e: (e.start_hours, e.episode_id))
        idx = next((i for i, e in enumerate(ordered) if e.episode_id == episode_id), None)
        if idx is None:
            return []
        return ordered[max(0, idx - window) : min(len(ordered), idx + window + 1)]


# ---------------------------------------------------------------------------
# 3. Metacognitive Reflection Engine (exact embers/cognitive/reflection.py)
# ---------------------------------------------------------------------------

@dataclass
class ReflectiveAnnotation:
    annotation_id: str
    target_record_id: str
    namespace: str
    stored_room: str
    stored_kind: str
    trigger: str
    summary: str
    created_at_hours: float
    confidence: float
    insight_score: float
    tags: tuple[str, ...]
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotation_id": self.annotation_id,
            "target_record_id": self.target_record_id,
            "namespace": self.namespace,
            "stored_room": self.stored_room,
            "stored_kind": self.stored_kind,
            "trigger": self.trigger,
            "summary": self.summary,
            "created_at_hours": self.created_at_hours,
            "confidence": round(self.confidence, 4),
            "insight_score": round(self.insight_score, 4),
            "tags": list(self.tags),
            "content_hash": self.content_hash,
        }


class MetacognitiveReflectionEngine:
    """Append-only reflection engine matching embers/cognitive/reflection.py.

    Never guesses room/kind (reports stored values or 'unscoped') and never
    mutates target memory confidence, room, kind, access stats, or rank.
    """

    def __init__(
        self,
        *,
        low_confidence_threshold: float = 0.4,
        cooldown_hours: float = 24.0,
    ):
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.cooldown_hours = float(cooldown_hours)
        self._last_reflected_hours: dict[str, float] = {}
        self._custom_triggers: list[tuple[str, float, Callable[[WeightSlotMetadata], bool]]] = []
        self.annotations: list[ReflectiveAnnotation] = []

    def register_trigger(
        self, name: str, check_fn: Callable[[WeightSlotMetadata], bool], priority: float = 0.5
    ) -> None:
        self._custom_triggers.append((name, float(priority), check_fn))

    def _can_reflect(self, record_id: str, now_hours: float) -> bool:
        last = self._last_reflected_hours.get(record_id)
        if last is None:
            return True
        return (float(now_hours) - last) >= self.cooldown_hours

    def reflect(
        self,
        bank: MemoryFabricWeightBank,
        *,
        namespace: str | None = None,
        now_hours: float = 0.0,
        custom_triggers: list[tuple[str, float, Callable[[WeightSlotMetadata], bool]]] | None = None,
    ) -> list[ReflectiveAnnotation]:
        emitted: list[ReflectiveAnnotation] = []
        triggers = list(self._custom_triggers) + list(custom_triggers or [])

        for idx in bank.active_indices_at(at_hours=None, room=None, namespace=namespace):
            meta = bank.slots[idx]
            if not self._can_reflect(meta.record_id, now_hours):
                continue

            stored_room = meta.room.value if meta.room is not None else "unscoped"
            stored_kind = meta.memory_type.value if meta.memory_type is not None else "unscoped"
            rec_annotations: list[ReflectiveAnnotation] = []

            # 1. Confidence decay trigger
            eff_conf = bank.effective_confidence(meta.record_id, float(now_hours))
            if eff_conf < self.low_confidence_threshold:
                aid = f"refl_{len(self.annotations) + len(rec_annotations) + 1}_{meta.record_id}"
                summary = (
                    f"This {stored_room} {stored_kind} is fading. "
                    f"Confidence has decayed to {eff_conf:.2f} (base: {meta.confidence:.2f}). "
                    f"Reflect does not change the room or the kind."
                )
                ann = ReflectiveAnnotation(
                    annotation_id=aid,
                    target_record_id=meta.record_id,
                    namespace=meta.namespace,
                    stored_room=stored_room,
                    stored_kind=stored_kind,
                    trigger="confidence_decay",
                    summary=summary,
                    created_at_hours=float(now_hours),
                    confidence=eff_conf,
                    insight_score=1.0 - eff_conf,
                    tags=("decay", "needs_reinforcement", f"room:{stored_room}", f"kind:{stored_kind}"),
                )
                ann.content_hash = sha256_canonical(ann.to_dict())
                rec_annotations.append(ann)

            # 2. Open conflict trigger
            for c in bank.conflicts.values():
                if c["status"] in ("OPEN", "INVESTIGATING") and (
                    c["memory_a"] == meta.record_id or c["memory_b"] == meta.record_id
                ):
                    aid = f"refl_{len(self.annotations) + len(rec_annotations) + 1}_{meta.record_id}"
                    summary = (
                        f"This {stored_room} {stored_kind} has an unresolved conflict "
                        f"({c['conflict_type']}: {c['memory_a']} vs {c['memory_b']}). "
                        f"Reflect does not change the room or the kind."
                    )
                    ann = ReflectiveAnnotation(
                        annotation_id=aid,
                        target_record_id=meta.record_id,
                        namespace=meta.namespace,
                        stored_room=stored_room,
                        stored_kind=stored_kind,
                        trigger="conflict_detection",
                        summary=summary,
                        created_at_hours=float(now_hours),
                        confidence=0.5,
                        insight_score=0.8,
                        tags=("conflict", "needs_resolution", f"room:{stored_room}", f"kind:{stored_kind}"),
                    )
                    ann.content_hash = sha256_canonical(ann.to_dict())
                    rec_annotations.append(ann)

            # 3. Custom triggers
            for name, prio, fn in triggers:
                if fn(meta):
                    aid = f"refl_{len(self.annotations) + len(rec_annotations) + 1}_{meta.record_id}"
                    summary = (
                        f"Custom trigger '{name}' activated for this {stored_room} {stored_kind}. "
                        f"Reflect does not change the room or the kind."
                    )
                    ann = ReflectiveAnnotation(
                        annotation_id=aid,
                        target_record_id=meta.record_id,
                        namespace=meta.namespace,
                        stored_room=stored_room,
                        stored_kind=stored_kind,
                        trigger=name,
                        summary=summary,
                        created_at_hours=float(now_hours),
                        confidence=eff_conf,
                        insight_score=prio,
                        tags=("custom_trigger", name, f"room:{stored_room}", f"kind:{stored_kind}"),
                    )
                    ann.content_hash = sha256_canonical(ann.to_dict())
                    rec_annotations.append(ann)

            if rec_annotations:
                self._last_reflected_hours[meta.record_id] = float(now_hours)
                self.annotations.extend(rec_annotations)
                emitted.extend(rec_annotations)

        return emitted


# ---------------------------------------------------------------------------
# 4. Identity Registry, Namespace ACLs, Sessions, AgentView, audit_write
# ---------------------------------------------------------------------------

@dataclass
class AgentIdentity:
    agent_id: str
    name: str
    provider: str
    model: str
    created_at_hours: float


class AgentRegistry:
    """Hashed-token agent registration matching embers/identity/registry.py."""

    def __init__(self):
        self._records: dict[str, dict[str, Any]] = {}

    def register(
        self, name: str, *, provider: str = "unknown", model: str = "unknown", now_hours: float = 0.0
    ) -> tuple[AgentIdentity, str]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        agent_id = f"agent-{uuid.uuid4()}"
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        ident = AgentIdentity(
            agent_id=agent_id,
            name=name.strip(),
            provider=provider,
            model=model,
            created_at_hours=float(now_hours),
        )
        self._records[agent_id] = {
            "identity": ident,
            "token_hash": token_hash,
        }
        return ident, token

    def authenticate(self, agent_id: str, token: str) -> AgentIdentity:
        rec = self._records.get(agent_id)
        if rec is None:
            raise PermissionError("unknown agent")
        if hashlib.sha256(token.encode("utf-8")).hexdigest() != rec["token_hash"]:
            raise PermissionError("invalid token")
        return rec["identity"]

    def get(self, agent_id: str) -> AgentIdentity | None:
        rec = self._records.get(agent_id)
        return rec["identity"] if rec else None


class AccessLevel(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    PRIVATE = "private"


class AccessDeniedError(PermissionError):
    """Raised when a caller lacks namespace read or write ACL permission."""


@dataclass
class NamespaceInfo:
    name: str
    access_level: AccessLevel = AccessLevel.PRIVATE
    owner: str = "system"
    description: str = ""
    allowed_readers: list[str] = field(default_factory=list)
    allowed_writers: list[str] = field(default_factory=list)


class NamespaceACLManager:
    """Namespace ACL manager matching embers/namespace/manager.py."""

    def __init__(self):
        self._namespaces: dict[str, NamespaceInfo] = {}

    def create(
        self,
        name: str,
        *,
        access_level: AccessLevel = AccessLevel.PRIVATE,
        owner: str = "system",
        description: str = "",
    ) -> NamespaceInfo:
        if name in self._namespaces:
            raise ValueError(f"Namespace '{name}' already exists")
        info = NamespaceInfo(
            name=name,
            access_level=access_level,
            owner=owner,
            description=description,
        )
        self._namespaces[name] = info
        return info

    def get(self, name: str) -> NamespaceInfo | None:
        return self._namespaces.get(name)

    def check_read(self, namespace: str, caller: str) -> bool:
        ns = self._namespaces.get(namespace)
        if ns is None:
            return True  # Unregistered namespaces are open by default
        if ns.access_level in (AccessLevel.PUBLIC, AccessLevel.INTERNAL):
            return True
        return caller == ns.owner or caller in ns.allowed_readers

    def check_write(self, namespace: str, caller: str) -> bool:
        ns = self._namespaces.get(namespace)
        if ns is None:
            return True
        if ns.access_level == AccessLevel.PUBLIC:
            return True
        return caller == ns.owner or caller in ns.allowed_writers

    def require_read(self, namespace: str, caller: str) -> None:
        if not self.check_read(namespace, caller):
            raise AccessDeniedError(f"Caller '{caller}' lacks read access to '{namespace}'")

    def require_write(self, namespace: str, caller: str) -> None:
        if not self.check_write(namespace, caller):
            raise AccessDeniedError(f"Caller '{caller}' lacks write access to '{namespace}'")

    def grant_read(self, namespace: str, caller: str) -> None:
        ns = self._namespaces.get(namespace)
        if ns and caller not in ns.allowed_readers:
            ns.allowed_readers.append(caller)

    def grant_write(self, namespace: str, caller: str) -> None:
        ns = self._namespaces.get(namespace)
        if ns and caller not in ns.allowed_writers:
            ns.allowed_writers.append(caller)

    def revoke_read(self, namespace: str, caller: str) -> None:
        ns = self._namespaces.get(namespace)
        if ns and caller in ns.allowed_readers:
            ns.allowed_readers.remove(caller)

    def revoke_write(self, namespace: str, caller: str) -> None:
        ns = self._namespaces.get(namespace)
        if ns and caller in ns.allowed_writers:
            ns.allowed_writers.remove(caller)


class SessionStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


@dataclass
class SessionRecord:
    session_id: str
    namespace: str
    agent_id: str
    task: str
    status: SessionStatus
    started_at_hours: float
    ended_at_hours: float | None = None
    summary: str = ""
    discoveries: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    memory_writes: list[str] = field(default_factory=list)
    version: int = 1
    parent_hash: str | None = None
    content_hash: str = ""

    def seal(self) -> str:
        payload = {
            "session_id": self.session_id,
            "namespace": self.namespace,
            "agent_id": self.agent_id,
            "task": self.task,
            "status": self.status.value,
            "started_at_hours": self.started_at_hours,
            "ended_at_hours": self.ended_at_hours,
            "summary": self.summary,
            "discoveries": list(self.discoveries),
            "failures": list(self.failures),
            "memory_writes": list(self.memory_writes),
            "version": self.version,
            "parent_hash": self.parent_hash,
        }
        self.content_hash = sha256_canonical(payload)
        return self.content_hash


class SessionManager:
    """Append-only versioned Session ledger matching embers/core/session.py."""

    def __init__(self):
        self._versions: dict[str, list[SessionRecord]] = {}

    def start_session(
        self,
        *,
        namespace: str = "default",
        agent_id: str,
        task: str = "",
        session_id: str | None = None,
        now_hours: float = 0.0,
    ) -> SessionRecord:
        sid = session_id or f"sess-{uuid.uuid4()}"
        if sid in self._versions:
            raise ValueError(f"Session '{sid}' already exists")
        rec = SessionRecord(
            session_id=sid,
            namespace=namespace,
            agent_id=_text_check(agent_id, "agent_id"),
            task=task,
            status=SessionStatus.ACTIVE,
            started_at_hours=float(now_hours),
            version=1,
            parent_hash=None,
        )
        rec.seal()
        self._versions[sid] = [rec]
        return copy.deepcopy(rec)

    def get_session(self, session_id: str) -> SessionRecord | None:
        hist = self._versions.get(session_id)
        return copy.deepcopy(hist[-1]) if hist else None

    def get_history(self, session_id: str) -> list[SessionRecord]:
        return [copy.deepcopy(s) for s in self._versions.get(session_id, [])]

    def _append_version(self, session_id: str, mutator: Callable[[SessionRecord], None]) -> SessionRecord:
        hist = self._versions.get(session_id)
        if not hist:
            raise KeyError(f"Unknown session_id: {session_id}")
        prev = hist[-1]
        nxt = copy.deepcopy(prev)
        nxt.version = prev.version + 1
        nxt.parent_hash = prev.content_hash
        mutator(nxt)
        nxt.seal()
        hist.append(nxt)
        return copy.deepcopy(nxt)

    def record_discovery(self, session_id: str, item_id: str) -> SessionRecord:
        def _mut(s: SessionRecord) -> None:
            if item_id not in s.discoveries:
                s.discoveries.append(item_id)
        return self._append_version(session_id, _mut)

    def record_failure(self, session_id: str, failure_id: str) -> SessionRecord:
        def _mut(s: SessionRecord) -> None:
            if failure_id not in s.failures:
                s.failures.append(failure_id)
        return self._append_version(session_id, _mut)

    def record_memory_write(self, session_id: str, record_id: str) -> SessionRecord:
        def _mut(s: SessionRecord) -> None:
            if record_id not in s.memory_writes:
                s.memory_writes.append(record_id)
        return self._append_version(session_id, _mut)

    def complete_session(self, session_id: str, *, summary: str = "", now_hours: float = 0.0) -> SessionRecord:
        def _mut(s: SessionRecord) -> None:
            if s.status != SessionStatus.ACTIVE:
                raise ValueError("Only active session can be completed")
            s.status = SessionStatus.COMPLETED
            s.ended_at_hours = float(now_hours)
            s.summary = summary
        return self._append_version(session_id, _mut)

    def abandon_session(self, session_id: str, *, summary: str = "", now_hours: float = 0.0) -> SessionRecord:
        def _mut(s: SessionRecord) -> None:
            if s.status != SessionStatus.ACTIVE:
                raise ValueError("Only active session can be abandoned")
            s.status = SessionStatus.ABANDONED
            s.ended_at_hours = float(now_hours)
            s.summary = summary
        return self._append_version(session_id, _mut)


def validate_attribution(agent_id: Any, *, enforce: bool = True) -> str:
    if not isinstance(agent_id, str) or not agent_id.strip():
        if enforce:
            raise ValueError("Attribution required: agent_id cannot be empty")
        return "system"
    cleaned = agent_id.strip()
    if enforce and cleaned.lower() == "system":
        raise ValueError("Attribution required: 'system' is rejected when enforce_attribution=True")
    return cleaned


class AgentView:
    """Scoped agent handle enforcing attribution, ACLs, and session logging."""

    def __init__(
        self,
        fabric: "CompleteMemoryFabric",
        *,
        agent_id: str,
        session_id: str | None = None,
        enforce_attribution: bool = True,
    ):
        self.fabric = fabric
        self.agent_id = validate_attribution(agent_id, enforce=enforce_attribution)
        self.session_id = session_id

    def write(
        self,
        record_id: str,
        key_vec: np.ndarray,
        val_vec: np.ndarray,
        *,
        namespace: str = "default",
        **kwargs: Any,
    ) -> WeightSlotMetadata:
        self.fabric.acl.require_write(namespace, self.agent_id)
        kwargs.setdefault("room", MemoryRoom.PROJECT)
        kwargs.setdefault("memory_type", MemoryType.EPISODIC)
        kwargs.pop("agent_id", None)
        kwargs.pop("session_id", None)
        meta = self.fabric.bank.write(
            record_id,
            key_vec,
            val_vec,
            namespace=namespace,
            agent_id=self.agent_id,
            session_id=self.session_id,
            **kwargs,
        )
        if self.session_id and self.fabric.sessions.get_session(self.session_id) is not None:
            self.fabric.sessions.record_memory_write(self.session_id, record_id)
        return meta

    def recall(
        self,
        query_k: np.ndarray,
        *,
        namespace: str = "default",
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.fabric.acl.require_read(namespace, self.agent_id)
        return self.fabric.bank.recall(query_k, namespace=namespace, **kwargs)


def audit_write(
    bank: MemoryFabricWeightBank,
    ella: NeuralELLALedger,
    record_id: str,
    *,
    evidence: list[dict[str, Any]] | None = None,
    assessments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only provenance, version tree, causal/conflict & ELLA snapshot (exact db.audit_write)."""
    if record_id not in bank.id_to_idx:
        raise KeyError(f"Unknown record_id: {record_id}")
    idx = bank.id_to_idx[record_id]
    meta = bank.slots[idx]
    recomputed_seal = bank._compute_row_seal(bank.K[idx], bank.V[idx], meta)
    seal_valid = recomputed_seal == meta.content_hash

    history = bank.get_history(record_id)
    version_children: dict[str, list[str]] = {}
    for m in bank.slots:
        if m.supersedes:
            version_children.setdefault(m.supersedes, []).append(m.record_id)
    branch_points = [rid for rid, kids in version_children.items() if len(kids) > 1]
    lineage_heads = [m.record_id for m in history if m.record_id not in bank.superseded_by]

    derived_from = list(meta.data.get("derived_from", []))
    derived_records = [
        m.record_id
        for m in bank.slots
        if record_id in (m.data.get("derived_from") or [])
    ]
    rel_conflicts = [
        copy.deepcopy(c)
        for c in bank.conflicts.values()
        if c["memory_a"] == record_id or c["memory_b"] == record_id
    ]
    prop_id = record_id[4:] if record_id.startswith("mem_") else record_id
    orig_prop = bank.proposals.get(prop_id)
    epistemic = ella.project(
        target_memory_id=record_id,
        target_memory_version=str(meta.version),
        evidence=evidence or [],
        assessments=assessments or [],
        conflict_overlay=bank.open_conflict_overlay_for(record_id),
    )

    return {
        "record_id": record_id,
        "namespace": meta.namespace,
        "seal_valid": seal_valid,
        "content_hash": meta.content_hash,
        "provenance": {
            "agent_id": meta.agent_id,
            "session_ref": _session_ref(meta.session_id),
            "version": meta.version,
            "parent_hash": meta.parent_hash,
            "supersedes": meta.supersedes,
        },
        "version_tree": {
            "chain_ids": [m.record_id for m in history],
            "version_children": version_children,
            "branch_points": branch_points,
            "lineage_heads": lineage_heads,
        },
        "causal_graph": {
            "derived_from": derived_from,
            "derived_records": derived_records,
            "conflicts": rel_conflicts,
        },
        "originating_proposal_id": orig_prop.proposal_id if orig_prop else None,
        "epistemic": epistemic,
    }


# ---------------------------------------------------------------------------
# 5. Context Orientation (exact port of rust/ember_core/src/domain/orientation.rs)
# ---------------------------------------------------------------------------

class ContextOrientationEngine:
    """Bounded read-only territory map grouped by exact (subject, primary_context)."""

    DEFAULT_LIMITS = {
        "subjects": 5,
        "contexts": 10,
        "memories_per_context": 3,
        "records": 20,
        "candidates": 100,
        "relationships": 24,
        "preview_chars": 240,
        "response_bytes": 32768,
    }
    MAX_CAPS = {
        "subjects": 20,
        "contexts": 40,
        "memories_per_context": 10,
        "records": 100,
        "candidates": 500,
        "relationships": 100,
        "preview_chars": 1000,
        "response_bytes": 131072,
    }
    LEXICAL_FIELDS = ("subject", "primary_context", "content", "tags")

    @classmethod
    def validate_limits(cls, limits: dict[str, int] | None) -> dict[str, int]:
        budget = dict(cls.DEFAULT_LIMITS)
        if limits is not None:
            if not isinstance(limits, dict):
                raise ValueError("limits must be object")
            for k, n in limits.items():
                if k not in cls.MAX_CAPS:
                    raise ValueError(f"unknown limit: {k}")
                if type(n) is not int or n <= 0 or n > cls.MAX_CAPS[k]:
                    raise ValueError(f"invalid {k}")
                budget[k] = n
        if budget["response_bytes"] < 4096:
            raise ValueError("response_bytes must be at least 4096")
        return budget

    @classmethod
    def orient(
        cls,
        bank: MemoryFabricWeightBank,
        *,
        clues: str,
        namespace: str = "default",
        hints: dict[str, str | None] | None = None,
        signals: list[str] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Execute Contract 02 orientation with zero access reinforcement."""
        if not isinstance(clues, str) or not clues.strip() or len(clues) > 2048:
            raise ValueError("invalid clues")
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace is required")
        clean_hints = dict(hints or {})
        if not set(clean_hints.keys()).issubset({"subject", "primary_context"}):
            raise ValueError("unsupported hint field")
        for v in clean_hints.values():
            if v is not None and (not isinstance(v, str) or len(v) > 256):
                raise ValueError("invalid hints")

        enabled = list(signals) if signals is not None else ["subject", "primary_context", "content", "tags", "relations"]
        sig_set = set(enabled)
        if len(sig_set) != len(enabled) or any(s not in (*cls.LEXICAL_FIELDS, "relations") for s in sig_set):
            raise ValueError("invalid signals")
        if not any(f in sig_set for f in cls.LEXICAL_FIELDS):
            raise ValueError("at least one lexical signal required")

        budget = cls.validate_limits(limits)
        words = _tokenize_text(clues)
        hint_words = {
            f: _tokenize_text(clean_hints.get(f) or "")
            for f in ("subject", "primary_context")
        }

        current_indices = bank.active_indices_at(at_hours=None, room=None, namespace=namespace)
        rec_map: dict[str, WeightSlotMetadata] = {}
        for idx in current_indices:
            m = bank.slots[idx]
            rec_map[m.record_id] = m

        rows: dict[str, dict[str, Any]] = {}
        ranks: dict[str, tuple[int, int, int, str]] = {}
        skipped = 0

        def _load(rid: str) -> tuple[dict[str, Any], tuple[int, int, int, str]] | None:
            nonlocal skipped
            rec = rec_map.get(rid)
            if rec is None:
                return None
            if len(rid) > 256 or (rec.subject and len(rec.subject) > 256) or (rec.primary_context and len(rec.primary_context) > 256):
                skipped += 1
                return None
            field_texts = {
                "subject": _tokenize_text(rec.subject or ""),
                "primary_context": _tokenize_text(rec.primary_context or ""),
                "content": _tokenize_text(rec.content_text or ""),
                "tags": {t.lower() for t in rec.tags},
            }
            matched: dict[str, Any] = {}
            unique_terms: set[str] = set()
            hint_cnt = 0
            for f in cls.LEXICAL_FIELDS:
                if f not in sig_set:
                    continue
                toks = field_texts[f]
                mt = sorted(words & toks)
                ht = sorted(hint_words.get(f, set()) & toks)
                if mt or ht:
                    unique_terms.update(mt)
                    hint_cnt += len(ht)
                    matched[f] = {"clue_terms": mt, "hint_terms": ht}
            rank = (-len(unique_terms), -hint_cnt, -len(matched), rid)
            pchars = budget["preview_chars"]
            content = rec.content_text or ""
            row = {
                "id": rid,
                "subject": rec.subject,
                "primary_context": rec.primary_context,
                "preview": content[:pchars],
                "preview_truncated": len(content) > pchars,
                "signals": matched,
                "relationships": [],
                "provenance": {
                    "agent_id": rec.agent_id,
                    "session_ref": _session_ref(rec.session_id),
                    "version": rec.version,
                },
                "ranking": {
                    "unique_clue_terms": len(unique_terms),
                    "hint_terms": hint_cnt,
                    "matching_fields": len(matched),
                },
            }
            return row, rank

        shortlist_cap = budget["candidates"]
        shortlisted_ids = sorted(rec_map.keys())[:shortlist_cap]
        for rid in shortlisted_ids:
            loaded = _load(rid)
            if loaded is not None:
                row, rank = loaded
                if row["signals"]:
                    rows[rid] = row
                    ranks[rid] = rank

        seeds = sorted(rows.keys(), key=lambda k: ranks[k])
        examined = 0
        if "relations" in sig_set:
            edges_by_src: dict[str, list[dict[str, Any]]] = {}
            for e in bank.edges:
                edges_by_src.setdefault(e["source"], []).append(e)
            for src in seeds:
                for edge in edges_by_src.get(src, []):
                    if examined >= budget["relationships"]:
                        break
                    examined += 1
                    tgt = edge["target"]
                    if tgt not in rows:
                        if len(rows) >= budget["candidates"]:
                            continue
                        loaded = _load(tgt)
                        if loaded is None:
                            continue
                        rows[tgt], ranks[tgt] = loaded
                    rows[tgt]["relationships"].append({
                        "from_id": src,
                        "to_id": tgt,
                        "type": str(edge.get("edge_type", ""))[:128],
                        "label": str((edge.get("metadata") or {}).get("primary_context") or "")[:128],
                    })

        ordered = sorted(rows.keys(), key=lambda k: ranks[k])
        territory: list[dict[str, Any]] = []
        returned: list[str] = []
        contexts_count = 0

        for rid in ordered:
            row = rows[rid]
            si = next((i for i, s in enumerate(territory) if s["subject"] == row["subject"]), None)
            if si is None and len(territory) >= budget["subjects"]:
                continue
            ci = None
            if si is not None:
                ci = next(
                    (j for j, c in enumerate(territory[si]["contexts"]) if c["primary_context"] == row["primary_context"]),
                    None,
                )
            if ci is None and contexts_count >= budget["contexts"]:
                continue
            if len(returned) >= budget["records"]:
                break
            if si is not None and ci is not None:
                if len(territory[si]["contexts"][ci]["memories"]) >= budget["memories_per_context"]:
                    continue
            if si is None:
                territory.append({"subject": row["subject"], "contexts": []})
                si = len(territory) - 1
            if ci is None:
                territory[si]["contexts"].append({"primary_context": row["primary_context"], "memories": []})
                ci = len(territory[si]["contexts"]) - 1
                contexts_count += 1
            territory[si]["contexts"][ci]["memories"].append(row)
            returned.append(rid)

        out: dict[str, Any] = {
            "method": "orientation-lexical-v1",
            "clues": clues,
            "hints": clean_hints,
            "namespace": namespace,
            "enabled_signals": enabled,
            "bounds": budget,
            "coverage": "bounded lexical + 1-hop graph shortlist, not exhaustive",
            "candidate_ids": ordered,
            "territory": territory,
            "returned_ids": returned,
            "diagnostics": {
                "shortlist_count": len(shortlisted_ids),
                "shortlist_capped": len(rec_map) > shortlist_cap,
                "edges_examined": examined,
                "skipped_oversize_labels": skipped,
                "candidate_ids_omitted": 0,
                "byte_budget_trimmed": False,
            },
            "decision": "agent_selects_context",
            "response_bytes": 0,
        }

        while True:
            for _ in range(8):
                sz = len(json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
                if out["response_bytes"] == sz:
                    break
                out["response_bytes"] = sz
            if len(json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) <= budget["response_bytes"]:
                break
            out["diagnostics"]["byte_budget_trimmed"] = True
            if out["candidate_ids"]:
                out["candidate_ids"].pop()
                out["diagnostics"]["candidate_ids_omitted"] += 1
            elif out["territory"]:
                s_last = out["territory"][-1]
                c_last = s_last["contexts"][-1]
                removed_row = c_last["memories"].pop()
                if not c_last["memories"]:
                    s_last["contexts"].pop()
                if not s_last["contexts"]:
                    out["territory"].pop()
                out["returned_ids"] = [rid for rid in out["returned_ids"] if rid != removed_row["id"]]
            else:
                raise ValueError("echoed request exceeds response budget")

        return out


# ---------------------------------------------------------------------------
# 6. Lobby V2 Operational Semantics (exact port of embers/lobby/working.py)
# ---------------------------------------------------------------------------

class WorkingError(ValueError):
    pass


class LobbyV2Bank:
    """Provisional Lobby V2 with TTL, peer attribution, artifacts, and crash-safe handoff."""

    TTL_SECONDS = 7 * 86400
    MAX_ITEMS_PER_SCOPE = 1000
    MAX_EVENTS_PER_SCOPE = 2000
    MAX_CLAIM_BYTES = 4096
    MAX_EVIDENCE = 16
    MAX_ARTIFACT_BYTES = 16384
    MAX_OBSERVED_CONTRIBUTIONS = 16
    KINDS = {"finding", "failure", "question", "outcome"}
    UNCERTAINTY = {"unverified", "observed", "contradicted", "resolved"}

    def __init__(
        self,
        durable_bank: MemoryFabricWeightBank,
        sessions: SessionManager,
        acl: NamespaceACLManager,
    ):
        self.durable_bank = durable_bank
        self.sessions = sessions
        self.acl = acl
        self.scopes: dict[str, dict[str, Any]] = {}
        self.members: dict[str, dict[str, str]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.events_log: dict[str, list[dict[str, Any]]] = {}
        self.floor_seq: dict[str, int] = {}
        self.handoff_intents: dict[str, dict[str, Any]] = {}
        self.handoffs: dict[str, dict[str, Any]] = {}
        self._event_seq = 0

    def _session(self, session_id: str, actor: str) -> SessionRecord:
        s = self.sessions.get_session(session_id)
        if s is None or s.status != SessionStatus.ACTIVE or s.agent_id != actor:
            raise PermissionError("active owned session required")
        return s

    def _scope(self, scope_id: str, session_id: str, actor: str, op: str, *, allow_closed: bool = False) -> tuple[dict[str, Any], str]:
        s = self._session(session_id, actor)
        scope = self.scopes.get(scope_id)
        if scope is None or (scope["status"] != "open" and not allow_closed):
            raise WorkingError("shared task is not open")
        if s.namespace != scope["namespace"] or s.task != scope["task"]:
            raise PermissionError("session task or namespace does not match shared task")
        role = self.members.get(scope_id, {}).get(actor)
        if role is None:
            raise PermissionError("shared-task membership required")
        if op == "write":
            self.acl.require_write(scope["namespace"], actor)
        else:
            self.acl.require_read(scope["namespace"], actor)
        return scope, role

    def _emit_event(self, scope_id: str, item_id: str, version: int, kind: str, now_ts: float) -> None:
        self._event_seq += 1
        evs = self.events_log.setdefault(scope_id, [])
        evs.append({"cursor": self._event_seq, "item_id": item_id, "version": version, "change": kind, "at": now_ts})
        if len(evs) > self.MAX_EVENTS_PER_SCOPE:
            dropped = evs.pop(0)
            self.floor_seq[scope_id] = dropped["cursor"]

    @staticmethod
    def _clean_ref(value: Any) -> str:
        if not isinstance(value, str) or len(value) > 512:
            raise WorkingError("invalid evidence reference")
        if re.fullmatch(r"lobby-artifact:[0-9a-f-]{36}", value):
            return value
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise WorkingError("evidence reference must be a clean HTTPS URL")
        if re.search(r"(?i)(token|secret|password|key)=", value):
            raise WorkingError("sensitive evidence reference")
        return value

    def create_scope(
        self,
        session_id: str,
        actor: str,
        *,
        task: str,
        namespace: str = "default",
        room: str = "task",
        now: float | None = None,
    ) -> dict[str, Any]:
        s = self._session(session_id, actor)
        if not task or task != s.task or namespace != s.namespace or room not in ("task", "project"):
            raise WorkingError("scope must match the active session task and namespace")
        self.acl.require_write(namespace, actor)
        scope_id = str(uuid.uuid4())
        ts = time.time() if now is None else float(now)
        self.scopes[scope_id] = {
            "id": scope_id,
            "namespace": namespace,
            "task": task,
            "room": room,
            "owner": actor,
            "status": "open",
            "created": ts,
        }
        self.members[scope_id] = {actor: "owner"}
        self.events_log[scope_id] = []
        self.floor_seq[scope_id] = 0
        return {"scope_id": scope_id, "task": task, "namespace": namespace, "room": room}

    def grant(self, scope_id: str, session_id: str, actor: str, grantee: str) -> dict[str, Any]:
        scope, role = self._scope(scope_id, session_id, actor, "write")
        if role != "owner":
            raise PermissionError("shared-task owner required")
        if not grantee or grantee == actor:
            raise WorkingError("different agent required")
        if not self.acl.check_read(scope["namespace"], grantee):
            raise PermissionError("grantee lacks namespace read access")
        self.members[scope_id].setdefault(grantee, "member")
        self._emit_event(scope_id, "", 0, "membership_changed", time.time())
        return {"scope_id": scope_id, "agent_id": grantee, "role": "member"}

    def revoke(self, scope_id: str, session_id: str, actor: str, grantee: str) -> dict[str, Any]:
        _, role = self._scope(scope_id, session_id, actor, "write")
        if role != "owner" or grantee == actor:
            raise PermissionError("shared-task owner required")
        self.members[scope_id].pop(grantee, None)
        self._emit_event(scope_id, "", 0, "membership_changed", time.time())
        return {"scope_id": scope_id, "revoked": grantee}

    def upload_artifact(
        self,
        scope_id: str,
        session_id: str,
        actor: str,
        *,
        content: str,
        safe_to_share: bool = False,
        redacted: bool = False,
        client_artifact_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        self._scope(scope_id, session_id, actor, "write")
        if safe_to_share is not True or redacted is not True:
            raise WorkingError("explicit safe_to_share and redacted required")
        if not isinstance(content, str) or not content or len(content.encode("utf-8")) > self.MAX_ARTIFACT_BYTES:
            raise WorkingError("invalid or oversized artifact")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        ts = time.time() if now is None else float(now)
        if client_artifact_id:
            for a in self.artifacts.values():
                if a["scope_id"] == scope_id and a["agent_id"] == actor and a["submission_key"] == client_artifact_id:
                    if a["digest"] != digest:
                        raise WorkingError("artifact key reused with different content")
                    return {"reference": "lobby-artifact:" + a["id"], "sha256": a["digest"], "expires_at": a["expires"]}
        aid = str(uuid.uuid4())
        self.artifacts[aid] = {
            "id": aid,
            "scope_id": scope_id,
            "agent_id": actor,
            "content": content,
            "digest": digest,
            "created": ts,
            "expires": ts + self.TTL_SECONDS,
            "submission_key": client_artifact_id,
            "retained": False,
        }
        return {"reference": "lobby-artifact:" + aid, "sha256": digest, "expires_at": ts + self.TTL_SECONDS}

    def get_artifact(self, scope_id: str, session_id: str, actor: str, artifact_id: str, *, now: float | None = None) -> dict[str, Any]:
        scope, _ = self._scope(scope_id, session_id, actor, "read", allow_closed=True)
        ts = time.time() if now is None else float(now)
        art = self.artifacts.get(artifact_id)
        if art is None or art["scope_id"] != scope_id or (art["expires"] <= ts and not art["retained"]):
            raise WorkingError("artifact unavailable")
        if scope["status"] != "open" and not art["retained"]:
            raise WorkingError("artifact unavailable")
        if hashlib.sha256(art["content"].encode("utf-8")).hexdigest() != art["digest"]:
            raise WorkingError("artifact integrity failure")
        return {"reference": "lobby-artifact:" + art["id"], "sha256": art["digest"], "content": art["content"]}

    def _build_payload(self, data: dict[str, Any], actor: str, session_id: str) -> dict[str, Any]:
        if data.get("share") is not True:
            raise WorkingError("explicit share=true required")
        kind = data.get("kind")
        uncertainty = data.get("uncertainty", "unverified")
        claim = data.get("claim")
        if kind not in self.KINDS or uncertainty not in self.UNCERTAINTY or not isinstance(claim, str) or not claim.strip():
            raise WorkingError("kind, uncertainty and nonempty claim required")
        if len(claim.encode("utf-8")) > self.MAX_CLAIM_BYTES:
            raise WorkingError("claim too large")
        clean_ev = []
        for row in data.get("evidence_refs", []):
            ref = self._clean_ref(row.get("reference"))
            obs = row.get("observed_at")
            if not isinstance(obs, str) or not obs:
                raise WorkingError("observed_at required")
            datetime.fromisoformat(obs.replace("Z", "+00:00"))
            clean_ev.append({
                "evidence_id": str(uuid.uuid4()),
                "reference": ref,
                "source": str(row.get("source", "agent-declared"))[:100],
                "observed_at": obs,
                "agent_id": actor,
                "session_id": session_id,
                "availability": "external",
            })
        return {
            "kind": kind,
            "claim": claim.strip(),
            "uncertainty": uncertainty,
            "uncertainty_note": str(data.get("uncertainty_note", ""))[:500],
            "approach": str(data.get("approach", ""))[:200],
            "evidence_status": "attached" if clean_ev else data.get("evidence_status", "unavailable"),
            "evidence_refs": clean_ev,
            "contributions": [],
        }

    def _prune(self, scope_id: str, ts: float) -> int:
        cnt = 0
        for row in self.items.values():
            if row["scope_id"] == scope_id and row["status"] == "active" and row["expires"] <= ts:
                row["status"] = "expired"
                row["version"] += 1
                self._emit_event(scope_id, row["id"], row["version"], "removed", ts)
                cnt += 1
        return cnt

    def submit(
        self, scope_id: str, session_id: str, actor: str, data: dict[str, Any], *, now: float | None = None
    ) -> dict[str, Any]:
        self._scope(scope_id, session_id, actor, "write")
        ts = time.time() if now is None else float(now)
        self._prune(scope_id, ts)
        key = data.get("client_submission_id")
        if not isinstance(key, str) or not 1 <= len(key) <= 128:
            raise WorkingError("client_submission_id required (1-128 chars)")
        payload = self._build_payload(data, actor, session_id)
        digest = sha256_canonical(data)
        payload["_submission_digest"] = digest

        for ev in payload["evidence_refs"]:
            if ev["reference"].startswith("lobby-artifact:"):
                aid = ev["reference"].split(":", 1)[1]
                art = self.artifacts.get(aid)
                if art is None or art["scope_id"] != scope_id or art["expires"] <= ts or art["agent_id"] != actor:
                    raise WorkingError("artifact unavailable or not owned by submitter")
                ev["content_digest"] = art["digest"]
                ev["availability"] = "lobby"

        for old in self.items.values():
            if old["scope_id"] == scope_id and old["agent_id"] == actor and old["submission_id"] == key:
                if old["payload"]["_submission_digest"] != digest:
                    raise WorkingError("submission key reused with different content")
                return self._view(old)

        item_id = str(uuid.uuid4())
        row = {
            "id": item_id,
            "scope_id": scope_id,
            "agent_id": actor,
            "session_id": session_id,
            "submission_id": key,
            "version": 1,
            "status": "active",
            "payload": payload,
            "created": ts,
            "updated": ts,
            "expires": ts + self.TTL_SECONDS,
        }
        self.items[item_id] = row
        self._emit_event(scope_id, item_id, 1, "changed", ts)
        return self._view(row)

    def change(
        self,
        scope_id: str,
        session_id: str,
        actor: str,
        item_id: str,
        *,
        version: int,
        correction: str | None = None,
        withdraw: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        self._scope(scope_id, session_id, actor, "write")
        ts = time.time() if now is None else float(now)
        if item_id in self.handoff_intents:
            raise WorkingError("handoff in progress; retry handoff first")
        row = self.items.get(item_id)
        if row is None or row["scope_id"] != scope_id or row["agent_id"] != actor:
            raise PermissionError("only the author may change this item")
        if row["status"] != "active" or row["expires"] <= ts:
            raise WorkingError("item no longer active")
        if row["version"] != version:
            raise WorkingError("stale version")
        if not withdraw:
            if not isinstance(correction, str) or not correction.strip() or len(correction.encode("utf-8")) > self.MAX_CLAIM_BYTES:
                raise WorkingError("valid correction required")
            row["payload"]["claim"] = correction.strip()
            row["payload"]["uncertainty"] = "unverified"
        row["version"] += 1
        row["status"] = "withdrawn" if withdraw else "active"
        row["updated"] = ts
        self._emit_event(scope_id, item_id, row["version"], "removed" if withdraw else "changed", ts)
        return self._view(row)

    def contribute(
        self,
        scope_id: str,
        session_id: str,
        actor: str,
        item_id: str,
        data: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        self._scope(scope_id, session_id, actor, "write")
        ts = time.time() if now is None else float(now)
        if item_id in self.handoff_intents:
            raise WorkingError("handoff in progress; retry handoff first")
        row = self.items.get(item_id)
        if row is None or row["scope_id"] != scope_id or row["status"] != "active" or row["expires"] <= ts:
            raise WorkingError("item no longer active")
        if row["agent_id"] == actor:
            raise WorkingError("author must correct their own item")
        key = data.get("client_contribution_id")
        kind = data.get("kind")
        note = data.get("note")
        if not isinstance(key, str) or not 1 <= len(key) <= 128 or kind not in ("support", "contradiction"):
            raise WorkingError("contribution id and support/contradiction kind required")
        if not isinstance(note, str) or not note.strip() or len(note.encode("utf-8")) > self.MAX_CLAIM_BYTES:
            raise WorkingError("valid contribution note required")
        digest = sha256_canonical(data)
        for existing in row["payload"]["contributions"]:
            if existing["agent_id"] == actor and existing["client_contribution_id"] == key:
                if existing["digest"] != digest:
                    raise WorkingError("contribution key reused with different content")
                return self._view(row)
        row["payload"]["contributions"].append({
            "contribution_id": str(uuid.uuid4()),
            "client_contribution_id": key,
            "digest": digest,
            "kind": kind,
            "note": note.strip(),
            "agent_id": actor,
            "session_id": session_id,
            "created_at": ts,
        })
        row["version"] += 1
        row["updated"] = ts
        self._emit_event(scope_id, item_id, row["version"], "changed", ts)
        return self._view(row)

    def handoff(
        self,
        scope_id: str,
        session_id: str,
        actor: str,
        item_id: str,
        *,
        key_vec: np.ndarray | None = None,
        val_vec: np.ndarray | None = None,
        now_hours: float = 0.0,
        now: float | None = None,
        simulate_crash_before_commit: bool = False,
    ) -> dict[str, Any]:
        """Crash-safe two-phase idempotent durable handoff to Failure or Proposal."""
        scope, _ = self._scope(scope_id, session_id, actor, "write", allow_closed=True)
        ts = time.time() if now is None else float(now)
        row = self.items.get(item_id)
        if row is None or row["scope_id"] != scope_id or row["agent_id"] != actor:
            raise PermissionError("author must request durable handoff")
        if item_id in self.handoffs:
            r = self.handoffs[item_id]
            return {"item_id": item_id, "version": r["version"], "durable_id": r["durable_id"], "kind": r["durable_kind"]}

        intent = self.handoff_intents.get(item_id)
        if intent is None:
            if row["status"] != "active" or row["expires"] <= ts:
                raise WorkingError("item no longer active")
            ver = row["version"]
            durable_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ember-lobby-v2:{item_id}:{ver}"))
            dkind = "failure" if row["payload"]["kind"] == "failure" else "proposal"
            intent = {
                "item_id": item_id,
                "scope_id": scope_id,
                "version": ver,
                "durable_id": durable_id,
                "durable_kind": dkind,
                "payload": copy.deepcopy(row["payload"]),
                "agent_id": actor,
                "session_id": session_id,
            }
            self.handoff_intents[item_id] = intent
            for ev in row["payload"]["evidence_refs"]:
                if ev["reference"].startswith("lobby-artifact:"):
                    aid = ev["reference"].split(":", 1)[1]
                    if aid in self.artifacts:
                        self.artifacts[aid]["retained"] = True

        if simulate_crash_before_commit:
            raise RuntimeError("Simulated crash after committing handoff intent")

        payload = intent["payload"]
        durable_id = intent["durable_id"]
        dkind = intent["durable_kind"]
        k_vec = np.ones(self.durable_bank.d_k, dtype=np.float64) / math.sqrt(self.durable_bank.d_k) if key_vec is None else np.asarray(key_vec, dtype=np.float64)
        v_vec = np.ones(self.durable_bank.d_v, dtype=np.float64) / math.sqrt(self.durable_bank.d_v) if val_vec is None else np.asarray(val_vec, dtype=np.float64)

        if dkind == "failure":
            fp = self.durable_bank.report_failure(
                payload["approach"] or payload["claim"][:120],
                k_vec,
                v_vec,
                confidence=0.95,
                namespace=scope["namespace"],
            )
            durable_id = fp
            if self.sessions.get_session(session_id) is not None:
                self.sessions.record_failure(session_id, durable_id)
        else:
            if durable_id not in self.durable_bank.proposals:
                room = MemoryRoom.PROJECT if scope["room"] == "project" else MemoryRoom.TASK
                ev_list = [
                    {"agent_id": c["agent_id"], "kind": c["kind"], "note": c["note"]}
                    for c in payload["contributions"]
                ] or [{"agent_id": actor, "kind": "reported", "session_ref": _session_ref(session_id)}]
                prop = ProposalRecord(
                    proposal_id=durable_id,
                    namespace=scope["namespace"],
                    room=room,
                    memory_type=MemoryType.EPISODIC,
                    key_vec=k_vec,
                    val_vec=v_vec,
                    confidence=0.5,
                    agent_id=actor,
                    evidence=ev_list,
                    subject=scope["task"],
                    primary_context=f"lobby:{scope['room']}",
                    content_text=payload["claim"],
                    tags=("lobby_handoff", f"uncertainty:{payload['uncertainty']}"),
                )
                self.durable_bank.submit_proposal(prop)
            if self.sessions.get_session(session_id) is not None:
                self.sessions.record_discovery(session_id, durable_id)

        self.handoffs[item_id] = {
            "item_id": item_id,
            "version": intent["version"],
            "durable_id": durable_id,
            "durable_kind": dkind,
            "accepted": ts,
        }
        self.handoff_intents.pop(item_id, None)
        return {"item_id": item_id, "version": intent["version"], "durable_id": durable_id, "kind": dkind}

    def close_scope(self, scope_id: str, session_id: str, actor: str, *, now: float | None = None) -> dict[str, Any]:
        _, role = self._scope(scope_id, session_id, actor, "write")
        if role != "owner":
            raise PermissionError("shared-task owner required")
        ts = time.time() if now is None else float(now)
        expired = 0
        for row in self.items.values():
            if row["scope_id"] == scope_id and row["status"] == "active":
                row["status"] = "expired"
                row["version"] += 1
                self._emit_event(scope_id, row["id"], row["version"], "removed", ts)
                expired += 1
        self.scopes[scope_id]["status"] = "closed"
        self._emit_event(scope_id, "", 0, "scope_closed", ts)
        return {"scope_id": scope_id, "status": "closed", "expired": expired}

    def observation(
        self, scope_id: str, session_id: str, actor: str, *, after: int = 0, limit: int = 100
    ) -> dict[str, Any]:
        """Read-only Lobby cursor poll matching embers/lobby/working.py::observation."""
        if type(after) is not int or after < 0 or type(limit) is not int or not (1 <= limit <= 100):
            raise WorkingError("invalid event cursor or limit")
        self._scope(scope_id, session_id, actor, "read", allow_closed=True)
        floor = self.floor_seq.get(scope_id, 0)
        evs = self.events_log.get(scope_id, [])
        last = evs[-1]["cursor"] if evs else 0
        if after < floor or after > last:
            return {"reset": True, "reason": "missed_history" if after < floor else "invalid_cursor", "events": [], "cursor": last}
        changes = [e for e in evs if e["cursor"] > after][:limit]
        return {"reset": False, "events": changes, "cursor": changes[-1]["cursor"] if changes else after}

    def observation_snapshot(
        self, scope_id: str, session_id: str, actor: str, *, now: float | None = None
    ) -> dict[str, Any]:
        """Strictly read-only bounded snapshot matching embers/lobby/working.py."""
        scope, _ = self._scope(scope_id, session_id, actor, "read", allow_closed=True)
        ts = time.time() if now is None else float(now)
        items_out = []
        for row in sorted(self.items.values(), key=lambda r: -r["updated"]):
            if row["scope_id"] != scope_id:
                continue
            status = "expired" if row["status"] == "active" and row["expires"] <= ts else row["status"]
            payload = row["payload"]
            ev_summaries = [
                {
                    "evidence_id": e["evidence_id"],
                    "source": e.get("source"),
                    "observed_at": e.get("observed_at"),
                    "agent_id": e.get("agent_id"),
                    "availability": e.get("availability", "external"),
                }
                for e in payload.get("evidence_refs", [])
            ]
            contribs = payload.get("contributions", [])
            contrib_summaries = [
                {
                    "agent_id": c["agent_id"],
                    "kind": c["kind"],
                    "created_at": c["created_at"],
                    "evidence": [],
                }
                for c in contribs[-self.MAX_OBSERVED_CONTRIBUTIONS :]
            ]
            items_out.append({
                "item_id": row["id"],
                "scope_id": scope_id,
                "agent_id": row["agent_id"],
                "kind": payload["kind"],
                "claim": payload["claim"] if status == "active" else None,
                "uncertainty": payload["uncertainty"],
                "uncertainty_note": payload.get("uncertainty_note") if status == "active" else None,
                "status": status,
                "version": row["version"],
                "evidence_status": payload.get("evidence_status", "unavailable"),
                "evidence": ev_summaries,
                "contributions": contrib_summaries,
                "contributions_truncated": len(contribs) > self.MAX_OBSERVED_CONTRIBUTIONS,
                "created_at": row["created"],
                "updated_at": row["updated"],
                "expires_at": row["expires"],
                "evidence_count": len(payload["evidence_refs"]),
                "contribution_count": len(contribs),
                "handoff": self.handoffs.get(row["id"]),
                "handoff_pending": row["id"] in self.handoff_intents,
            })
        return {
            "scope": {
                "scope_id": scope_id,
                "namespace": scope["namespace"],
                "task": scope["task"],
                "status": scope["status"],
                "created_at": scope["created"],
                "members": sorted(self.members.get(scope_id, {}).keys()),
            },
            "items": items_out[: self.MAX_ITEMS_PER_SCOPE],
            "cursor": self.events_log[scope_id][-1]["cursor"] if self.events_log.get(scope_id) else 0,
            "observed_at": ts,
            "item_limit": self.MAX_ITEMS_PER_SCOPE,
        }

    def _view(self, row: dict[str, Any]) -> dict[str, Any]:
        payload = copy.deepcopy(row["payload"])
        payload.pop("_submission_digest", None)
        return {
            "item_id": row["id"],
            "scope_id": row["scope_id"],
            "agent_id": row["agent_id"],
            "version": row["version"],
            "status": row["status"],
            "created_at": row["created"],
            "updated_at": row["updated"],
            "expires_at": row["expires"],
            **payload,
        }


# ---------------------------------------------------------------------------
# 7. Independent Physical & Weight Integrity Audit (embers/maintenance.py)
# ---------------------------------------------------------------------------

class IndependentWeightAuditor:
    """Out-of-band integrity scanner over physical (K, V), seals, sidecars, and lineage."""

    MAX_FINDINGS = 256

    @classmethod
    def run_integrity_audit(
        cls,
        fabric: MemoryFabric,
        namespaces: list[str],
        actor: str,
        *,
        acl: NamespaceACLManager | None = None,
    ) -> dict[str, Any]:
        if not namespaces or any(not isinstance(n, str) or not n.strip() for n in namespaces):
            raise ValueError("namespaces must be nonempty")
        scope = tuple(dict.fromkeys(namespaces))
        if acl is not None:
            for ns in scope:
                acl.require_write(ns, actor)

        bank = fabric.bank
        report: dict[str, Any] = {
            "run_id": str(uuid.uuid4()),
            "namespaces": list(scope),
            "initiator": actor,
            "status": "complete",
            "certified": False,
            "records_examined": 0,
            "finding_counts": {},
            "findings": [],
            "findings_truncated": 0,
        }

        def _add_finding(cat: str, reason: str, rid: str | None = None, ns: str | None = None) -> None:
            report["finding_counts"][cat] = report["finding_counts"].get(cat, 0) + 1
            if len(report["findings"]) < cls.MAX_FINDINGS:
                entry = {"category": cat, "reason": reason}
                if ns in scope and rid is not None:
                    entry.update({"namespace": ns, "record_id": rid})
                report["findings"].append(entry)
            else:
                report["findings_truncated"] += 1

        if bank.K.shape[0] != len(bank.slots) or bank.V.shape[0] != len(bank.slots):
            _add_finding("derived_index_inconsistency", "weight matrix row count differs from slot metadata")

        records_in_scope: dict[str, WeightSlotMetadata] = {}
        children: dict[str, list[str]] = {}

        for idx, meta in enumerate(bank.slots):
            if meta.namespace not in scope:
                continue
            report["records_examined"] += 1
            if bank.id_to_idx.get(meta.record_id) != idx:
                _add_finding("derived_index_inconsistency", "id_to_idx differs from physical row", meta.record_id, meta.namespace)
            if not meta.content_hash:
                _add_finding("legacy_unsealed", "record has no content seal", meta.record_id, meta.namespace)
            else:
                if idx < bank.K.shape[0] and idx < bank.V.shape[0]:
                    expected = bank._compute_row_seal(bank.K[idx], bank.V[idx], meta)
                    if expected != meta.content_hash:
                        _add_finding("hash_mismatch", "weight or metadata content seal differs", meta.record_id, meta.namespace)
                else:
                    _add_finding("missing_physical", "weight row missing for slot", meta.record_id, meta.namespace)
            records_in_scope[meta.record_id] = meta
            if meta.supersedes:
                children.setdefault(meta.supersedes, []).append(meta.record_id)

        for rid, meta in records_in_scope.items():
            for src_id in meta.data.get("derived_from") or []:
                if src_id not in bank.id_to_idx:
                    _add_finding("missing_source_reference", "derivation source absent", rid, meta.namespace)
            if meta.supersedes:
                parent = records_in_scope.get(meta.supersedes)
                if parent is None:
                    _add_finding("inconsistent_lineage", "version parent missing or outside scope", rid, meta.namespace)
                elif meta.version != parent.version + 1 or meta.parent_hash != parent.content_hash:
                    _add_finding("inconsistent_lineage", "version or parent hash differs", rid, meta.namespace)

        for old_id, (new_id, _) in bank.superseded_by.items():
            if old_id in records_in_scope and new_id not in children.get(old_id, []):
                _add_finding("inconsistent_lineage", "supersession sidecar inconsistent with child pointer", old_id, records_in_scope[old_id].namespace)
            if old_id not in bank.id_to_idx:
                _add_finding("inconsistent_lineage", "orphan supersession sidecar has no physical source")

        for rid in bank.deprecated_at:
            if rid not in bank.id_to_idx:
                _add_finding("inconsistent_lineage", "orphan deprecation sidecar has no physical source")

        report["certified"] = report["status"] == "complete" and not report["finding_counts"]
        return report

    @staticmethod
    def run_maintenance_cycle(
        fabric: "CompleteMemoryFabric", namespaces: list[str], *, now_hours: float = 0.0
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for ns in namespaces:
            anns = fabric.reflection.reflect(fabric.bank, namespace=ns, now_hours=now_hours)
            active_non_refl = [
                fabric.bank.slots[i].record_id
                for i in fabric.bank.active_indices_at(namespace=ns)
                if fabric.bank.slots[i].memory_type != MemoryType.REFLECTIVE
            ]
            consolidated = False
            if len(active_non_refl) >= 2:
                fabric.bank.consolidate_ltm(active_non_refl)
                consolidated = True
            results[ns] = {"reflections": len(anns), "consolidated": consolidated}
        return results


# ---------------------------------------------------------------------------
# 8. Read-Only Observation Journal, Research Observer & Outerflow Trace Export
# ---------------------------------------------------------------------------

class ReadOnlyObservationJournal:
    """Hash-chained commit-before-notify event journal outside retrieval/FUR."""

    def __init__(self):
        self._by_ns: dict[str, list[dict[str, Any]]] = {}
        self._keys_by_ns: dict[str, dict[str, dict[str, Any]]] = {}
        self._seq = 0

    def append(
        self,
        *,
        namespace: str,
        actor: str,
        action: str,
        event_key: str,
        session_id: str | None = None,
        context: str | None = None,
        observation: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        transitions: list[dict[str, Any]] | None = None,
        multi_brain: dict[str, Any] | None = None,
        timestamp_hours: float = 0.0,
    ) -> dict[str, Any]:
        ns_keys = self._keys_by_ns.setdefault(namespace, {})
        if event_key in ns_keys:
            return copy.deepcopy(ns_keys[event_key])

        chain = self._by_ns.setdefault(namespace, [])
        rev = len(chain) + 1
        prev_seal = chain[-1]["seal"] if chain else None
        self._seq += 1

        obs_clean = copy.deepcopy(observation or {})
        if session_id and "session_ref" not in obs_clean:
            obs_clean["session_ref"] = _session_ref(session_id)

        event = {
            "id": f"obs_{self._seq:06d}",
            "namespace": namespace,
            "revision": rev,
            "observation_revision": rev,
            "previous": prev_seal,
            "actor": actor,
            "action": action,
            "created_at_hours": float(timestamp_hours),
            "context": context,
            "session_ref": _session_ref(session_id),
            "observation": obs_clean,
            "report": copy.deepcopy(report or {}),
            "transitions": copy.deepcopy(transitions or []),
            "multi_brain": copy.deepcopy(multi_brain or {}),
        }
        event["seal"] = sha256_canonical(event)
        chain.append(event)
        ns_keys[event_key] = event
        return copy.deepcopy(event)

    def read(self, namespace: str | None = None) -> list[dict[str, Any]]:
        if namespace is not None:
            self.verify_chain(namespace)
            return copy.deepcopy(self._by_ns.get(namespace, []))
        out: list[dict[str, Any]] = []
        for ns in sorted(self._by_ns.keys()):
            self.verify_chain(ns)
            out.extend(copy.deepcopy(self._by_ns[ns]))
        out.sort(key=lambda e: (e["created_at_hours"], e["id"]))
        return out

    def verify_chain(self, namespace: str) -> bool:
        chain = self._by_ns.get(namespace, [])
        prev_seal = None
        for idx, e in enumerate(chain):
            if e["revision"] != idx + 1 or e.get("previous") != prev_seal:
                raise ValueError("Observation journal chain break")
            body = {k: v for k, v in e.items() if k != "seal"}
            if sha256_canonical(body) != e.get("seal"):
                raise ValueError("Observation journal integrity failure")
            prev_seal = e["seal"]
        return True


class ResearchObserverManager:
    """Delegated capability-scoped read-only observer matching research_observer.py."""

    PROTOCOL = "ember-agent-observer.v1"

    def __init__(
        self,
        journal: ReadOnlyObservationJournal,
        fabric: "CompleteMemoryFabric",
    ):
        self.journal = journal
        self.fabric = fabric
        self._grants: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _code_to_id(code: str) -> str:
        if not isinstance(code, str) or len(code) != 48 or any(c not in "0123456789abcdef" for c in code):
            raise PermissionError("Invalid observer capability")
        return hashlib.sha256(code.encode("utf-8")).hexdigest()

    def issue(
        self,
        actor: str,
        *,
        ttl_seconds: int = 3600,
        namespaces: list[str] | None = None,
        session_id: str | None = None,
        span_sessions: bool = True,
        observer_target: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        if observer_target is not None and observer_target != actor:
            raise PermissionError("Agents may delegate observation of themselves only")
        if type(ttl_seconds) is not int or not (60 <= ttl_seconds <= 86400):
            raise ValueError("ttl_seconds must be 60..86400")
        if namespaces is not None:
            for ns in namespaces:
                self.fabric.acl.require_read(ns, actor)
            namespaces = list(dict.fromkeys(namespaces))
        if not span_sessions:
            s = self.fabric.sessions.get_session(session_id or "")
            if s is None or s.agent_id != actor or s.status != SessionStatus.ACTIVE:
                raise PermissionError("Active own session required")

        ts = time.time() if now_ts is None else float(now_ts)
        code = secrets.token_hex(24)
        obs_id = self._code_to_id(code)
        grant = {
            "observer_id": obs_id,
            "observed_agent_id": actor,
            "scope": "agent-activity:read",
            "namespaces": namespaces,
            "session_id": None if span_sessions else session_id,
            "span_sessions": span_sessions,
            "created_at": ts,
            "expires_at": ts + ttl_seconds,
            "revoked": False,
        }
        self._grants[obs_id] = grant
        return {
            "code": code,
            "observer_id": obs_id,
            "observed_agent_id": actor,
            "scope": grant["scope"],
            "expires_at": grant["expires_at"],
            "viewer_path": "/observe#code=" + code,
        }

    def verify(self, code: str, *, now_ts: float | None = None) -> dict[str, Any]:
        obs_id = self._code_to_id(code)
        g = self._grants.get(obs_id)
        ts = time.time() if now_ts is None else float(now_ts)
        if g is None or g.get("revoked") or g["expires_at"] <= ts:
            raise PermissionError("Observer capability expired or revoked")
        if g.get("session_id"):
            s = self.fabric.sessions.get_session(g["session_id"])
            if s is None or s.agent_id != g["observed_agent_id"] or s.status != SessionStatus.ACTIVE:
                raise PermissionError("Observed session ended")
        return g

    def revoke(self, observer_id: str, actor: str) -> dict[str, Any]:
        g = self._grants.get(observer_id)
        if g is None:
            raise PermissionError("Observer capability unavailable")
        if g["observed_agent_id"] != actor:
            raise PermissionError("Only the observed agent may revoke this capability")
        g["revoked"] = True
        return {"observer_id": observer_id, "revoked": True}

    @staticmethod
    def _project_event(e: dict[str, Any]) -> dict[str, Any]:
        obs = e.get("observation") or {}
        rep = e.get("report") or {}
        transitions = e.get("transitions") or []
        dynamics = obs.get("dynamics") or []
        stage = lambda yes: "OBSERVED" if yes else "NOT OBSERVED"
        pipeline = {
            "query": stage(bool(obs.get("query")) or bool(dynamics)),
            "context": stage(e.get("context") is not None),
            "write": stage(bool(obs.get("memory_ids"))),
            "retrieval": stage(bool(obs) and not obs.get("memory_ids")),
            "direct_memory": stage(bool(obs.get("direct_ids"))),
            "LADC_reactivation": stage(any(d.get("reactivated") for d in dynamics)),
            "pair_expansion": stage(bool(obs.get("pair_expansion"))),
            "returned_memory": stage(bool(obs.get("returned_ids"))),
            "agent_use": (
                "REPORTED"
                if rep.get("feedback_type") in ("CONTRIBUTED", "PAIR_HELPED", "GROUP_SUCCESS", "MISLEADING")
                else "NOT OBSERVED"
            ),
            "feedback": stage(bool(rep) or e["action"] == "resolve"),
            "evidence": stage(bool(obs.get("evidence_ids"))),
            "U_W_update": stage(bool(transitions)),
        }
        return {
            "event_id": e["id"],
            "revision": e["revision"],
            "namespace": e["namespace"],
            "session": e["session_ref"],
            "context": e["context"],
            "observed_agent_id": e["actor"],
            "action": e["action"],
            "timestamp_hours": e["created_at_hours"],
            "pipeline": pipeline,
            "observation": obs,
            "report": rep,
            "transitions": transitions,
            "multi_brain": e.get("multi_brain") or {},
        }

    def page(
        self,
        code: str,
        *,
        cursor: int = 0,
        limit: int = 20,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        g = self.verify(code, now_ts=now_ts)
        if type(limit) is not int or not (1 <= limit <= 50):
            raise ValueError("limit must be 1..50")
        events = []
        for e in self.journal.read():
            if e["actor"] != g["observed_agent_id"]:
                continue
            if g["namespaces"] is not None and e["namespace"] not in g["namespaces"]:
                continue
            if not self.fabric.acl.check_read(e["namespace"], g["observed_agent_id"]):
                continue
            if g["session_id"] and e["session_ref"] != _session_ref(g["session_id"]):
                continue
            events.append(e)
        slice_evs = events[cursor : cursor + limit]
        return {
            "protocol": self.PROTOCOL,
            "observer_id": g["observer_id"],
            "observed_agent_id": g["observed_agent_id"],
            "events": [self._project_event(e) for e in slice_evs],
            "cursor": cursor + len(slice_evs),
            "more": (cursor + len(slice_evs)) < len(events),
            "read_only": True,
        }


# ---------------------------------------------------------------------------
# 9. CompleteMemoryFabric Unified Facade & Outerflow Trace Export
# ---------------------------------------------------------------------------

class CompleteMemoryFabric:
    """Unified Layer-2 Memory Fabric containing all 18 Ember capabilities."""

    def __init__(self, d_k: int = 32, d_v: int = 32):
        self.base = MemoryFabric(d_k=d_k, d_v=d_v)
        self.bank = self.base.bank
        self.ella = self.base.ella
        self.fur = self.base.fur
        self.ladc = self.base.ladc
        self.pairing = self.base.pairing

        self.lifecycle = ComputedLifecycleEngine()
        self.episodic = NeuralEpisodicSegmenter()
        self.reflection = MetacognitiveReflectionEngine()
        self.registry = AgentRegistry()
        self.acl = NamespaceACLManager()
        self.sessions = SessionManager()
        self.orientation = ContextOrientationEngine()
        self.lobby_v2 = LobbyV2Bank(self.bank, self.sessions, self.acl)
        self.auditor = IndependentWeightAuditor()
        self.journal = ReadOnlyObservationJournal()
        self.observer = ResearchObserverManager(self.journal, self)

    def agent_view(
        self, agent_id: str, *, session_id: str | None = None, enforce_attribution: bool = True
    ) -> AgentView:
        return AgentView(self, agent_id=agent_id, session_id=session_id, enforce_attribution=enforce_attribution)

    def snapshot_state_hash(self) -> str:
        """Cryptographic fingerprint proving zero mutation across read-only observations."""
        bank = self.bank
        payload = {
            "weight_hashes": bank.snapshot_weight_hashes(),
            "access_count": sorted(bank.access_count.items()),
            "last_accessed_hours": sorted((k, v) for k, v in bank.last_accessed_hours.items()),
            "superseded_by": sorted((k, list(v)) for k, v in bank.superseded_by.items()),
            "deprecated_at": sorted((k, list(v)) for k, v in bank.deprecated_at.items()),
            "conflicts": sorted((k, v) for k, v in bank.conflicts.items()),
            "proposals": sorted(
                (pid, {"status": p.status, "confidence": p.confidence})
                for pid, p in bank.proposals.items()
            ),
        }
        return sha256_canonical(payload)


def export_outerflow_trace(
    *,
    fabric: CompleteMemoryFabric,
    steps: list[dict[str, Any]],
    brains: list[dict[str, Any]],
    audit_report: dict[str, Any],
    read_only_hash_before: str,
    read_only_hash_after: str,
    title: str = "Ember Layer-2 Memory Fabric + Multi-Brain .asi Observatory",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export standalone & Outerflow-compatible 3D/2D simulation trace JSON."""
    room_angles = {
        MemoryRoom.PROJECT.value: (0.0, -3.5, 0.0, 2.8),
        MemoryRoom.PERSONAL.value: (-3.2, -3.5, 2.2, 1.8),
        MemoryRoom.TASK.value: (3.2, -3.5, 2.2, 1.8),
        MemoryRoom.UNSCOPED.value: (0.0, -3.5, -3.2, 1.4),
    }

    nodes: list[dict[str, Any]] = []
    # 3 Frozen Brains + C Orchestrator upper ring
    brain_positions = [(-2.6, 2.8, 0.0), (2.6, 2.8, -1.6), (2.6, 2.8, 1.6)]
    for i, br in enumerate(brains):
        px, py, pz = brain_positions[i % len(brain_positions)]
        nodes.append({
            "id": br["id"],
            "label": br["label"],
            "group": "brain",
            "room": "brain",
            "memory_type": br.get("arch", "mlp"),
            "pos": [px, py, pz],
            "sha256": br["sha256"],
            "frozen": True,
        })
    nodes.append({
        "id": "c_orchestrator",
        "label": "C Orchestrator + Gate",
        "group": "orchestrator",
        "room": "orchestrator",
        "memory_type": "c11_kernel",
        "pos": [0.0, 1.2, 0.0],
        "frozen": True,
    })

    # Memory bank nodes arranged cleanly by Room in 3D space
    room_buckets: dict[str, list[WeightSlotMetadata]] = {}
    for m in fabric.bank.slots:
        room_buckets.setdefault(m.room.value, []).append(m)

    for rname, members in room_buckets.items():
        cx, cy, cz, rad = room_angles.get(rname, (0.0, -3.5, 0.0, 2.0))
        n = max(1, len(members))
        for k, m in enumerate(members):
            ang = 2.0 * math.pi * k / n
            x = cx + rad * math.cos(ang)
            z = cz + rad * math.sin(ang)
            y = cy + 0.35 * math.sin(2.0 * ang)
            lc = fabric.lifecycle.classify(fabric.bank, m.record_id, now_hours=0.0)
            nodes.append({
                "id": m.record_id,
                "label": m.content_text[:48] or m.record_id,
                "group": "memory",
                "room": rname,
                "memory_type": m.memory_type.value,
                "subject": m.subject,
                "primary_context": m.primary_context,
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "confidence": m.confidence,
                "decay_rate": m.decay_rate,
                "lifecycle": lc["state"],
                "content_hash": m.content_hash[:16],
                "tags": list(m.tags),
            })

    # Failure bank anchors
    for idx, fm in enumerate(fabric.bank.failure_meta):
        ang = 2.0 * math.pi * idx / max(1, len(fabric.bank.failure_meta))
        nodes.append({
            "id": f"fail_{idx}",
            "label": f"FAIL: {fm['approach'][:34]}",
            "group": "failure",
            "room": "failure_bank",
            "memory_type": "failure",
            "pos": [round(-4.2 + 0.9 * math.cos(ang), 3), -1.4, round(-1.8 + 0.9 * math.sin(ang), 3)],
            "confidence": fm["confidence"],
            "decay_rate": 0.0,
            "lifecycle": "active",
            "fingerprint": fm["fingerprint"][:16],
        })

    # Edges: Pairing Matrix, Conflicts, Provenance
    edges: list[dict[str, Any]] = []
    for e in fabric.bank.edges:
        edges.append({
            "from": e["source"],
            "to": e["target"],
            "kind": "pairing",
            "label": e["edge_type"],
            "context": (e.get("metadata") or {}).get("primary_context"),
        })
    for c in fabric.bank.conflicts.values():
        edges.append({
            "from": c["memory_a"],
            "to": c["memory_b"],
            "kind": "conflict",
            "label": c["conflict_type"],
            "status": c["status"],
        })
    for m in fabric.bank.slots:
        for src in m.data.get("derived_from") or []:
            if src in fabric.bank.id_to_idx:
                edges.append({
                    "from": m.record_id,
                    "to": src,
                    "kind": "derived_from",
                    "label": "derived_from",
                })

    episodes = [ep.to_dict() for ep in fabric.episodic.segment(fabric.bank)]
    trace = {
        "schema_version": "ember-memory-fabric-observatory.v1",
        "outerflow_compatible": True,
        "title": title,
        "read_only": True,
        "read_only_invariance": {
            "hash_before_observation": read_only_hash_before,
            "hash_after_observation": read_only_hash_after,
            "zero_mutation_verified": read_only_hash_before == read_only_hash_after,
        },
        "brains": brains,
        "nodes": nodes,
        "edges": edges,
        "episodes": episodes,
        "reflections": [a.to_dict() for a in fabric.reflection.annotations],
        "audit": audit_report,
        "steps": steps,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    return trace
