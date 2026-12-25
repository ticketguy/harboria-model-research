"""Layer-2 Native Implementation of Ember's Real Observation Architecture.

Implements Ember's exact Layer-1 observation contracts directly over Layer-2
`CompleteMemoryFabric` (`memory_fabric_complete.py`):
  - Two-Phase Durable Write Observations (`write_observation.py`: prepare -> deliver -> recover)
  - Opaque HttpOnly Observation Sessions (`observation_session.py`)
  - Namespace Visualizer Capabilities (`visualizer_access.py`: EMBER-XXXXX-...)
  - Delegated Research Observer Capabilities & Namespace-Vector Cursors (`research_observer.py`)
  - Namespace Observatory Snapshot, Diff Patcher & Tokenization (`usefulness_service.py`, `observation_stream.py`)
  - Commit-Wakeup Event Bus driving `/v1/observer/stream`, `/v1/visualizer-stream/{ns}`, `/v1/observer/lobby/stream`

Strictly Read-Only Guarantee: no view, snapshot, exchange, tokenization, or SSE read
ever mutates `(K, V)` weights, `access_count`, `last_accessed_hours`, ELLA truth, or FUR state.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import heapq
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from memory_fabric import MemoryRoom, MemoryType, canonical_json, sha256_canonical
from memory_fabric_complete import CompleteMemoryFabric, SessionStatus, _session_ref


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atomic_save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + secrets.token_hex(8) + ".tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()


def public_payload(value: Any) -> Any:
    """Redact raw bearer credentials/tokens and replace session IDs with session-sha256:..."""
    if isinstance(value, dict):
        return {
            k: (
                _session_ref(str(v))
                if k in ("session_id", "cluster_session") and v is not None
                else public_payload(v)
            )
            for k, v in value.items()
            if k.lower() not in ("token", "authorization", "x-ember-token")
        }
    if isinstance(value, list):
        return [public_payload(v) for v in value]
    return value


def sse_frame(event: str, data: Any, revision: Any = None) -> bytes:
    id_line = f"id: {revision}\n" if revision is not None else ""
    body = json.dumps(public_payload(data), ensure_ascii=False, separators=(",", ":"))
    return (f"{id_line}event: {event}\ndata: {body}\n\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Commit Wakeup Bus (exact embers/integration/observation_stream.py semantics)
# ---------------------------------------------------------------------------

class CommitWakeupBus:
    """In-process commit notification bus. Wakeups carry zero memory data or secrets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._listeners: dict[tuple[str, str | None], dict[str, threading.Event]] = {}

    def register(self, kind: str, target: str | None) -> tuple[str, threading.Event]:
        token = secrets.token_hex(8)
        ev = threading.Event()
        with self._lock:
            self._listeners.setdefault((kind, target), {})[token] = ev
        return token, ev

    def unregister(self, kind: str, target: str | None, token: str) -> None:
        with self._lock:
            bucket = self._listeners.get((kind, target))
            if bucket:
                bucket.pop(token, None)
                if not bucket:
                    self._listeners.pop((kind, target), None)

    def notify_namespace(self, namespace: str) -> None:
        with self._lock:
            evs = list(self._listeners.get(("ns", namespace), {}).values())
            evs.extend(self._listeners.get(("observer", None), {}).values())
        for ev in evs:
            ev.set()

    def notify_lobby(self, scope_id: str) -> None:
        with self._lock:
            evs = list(self._listeners.get(("lobby", scope_id), {}).values())
        for ev in evs:
            ev.set()


# ---------------------------------------------------------------------------
# 2. Two-Phase Durable Write Observations (embers/integration/write_observation.py)
# ---------------------------------------------------------------------------

class TwoPhaseWriteObserver:
    """Fsync'd prepare() -> commit -> deliver() -> boot recover(), zero fake events."""

    def __init__(self, state_dir: Path) -> None:
        self.dir = state_dir / "write-observations"
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _receipt_path(self, record_id: str) -> Path:
        return self.dir / (hashlib.sha256(record_id.encode("utf-8")).hexdigest() + ".json")

    def prepare(
        self,
        *,
        record_id: str,
        content_hash: str,
        namespace: str,
        actor: str,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> Path:
        data = {
            "record_id": record_id,
            "content_hash": content_hash,
            "namespace": namespace,
            "actor": actor,
            "session_ref": _session_ref(session_id),
            "request_id": request_id,
            "prepared_at": time.time(),
        }
        p = self._receipt_path(record_id)
        _atomic_save_json(p, data)
        return p

    def deliver(self, bridge: "EmberRealObserverBridge", record_id: str) -> bool:
        p = self._receipt_path(record_id)
        if not p.exists():
            return False
        pending = json.loads(p.read_text(encoding="utf-8"))
        bank = bridge.fabric.bank
        if record_id not in bank.id_to_idx:
            return False
        idx = bank.id_to_idx[record_id]
        meta = bank.slots[idx]
        if meta.namespace != pending["namespace"] or meta.content_hash != pending["content_hash"]:
            raise ValueError("Write receipt does not match committed Layer-2 record")
        if bank._compute_row_seal(bank.K[idx], bank.V[idx], meta) != meta.content_hash:
            raise ValueError("Layer-2 record failed SHA-256 integrity seal before observation delivery")

        source_ids = [
            src for src in (meta.data.get("derived_from") or [])
            if isinstance(src, str) and src in bank.id_to_idx
            and bank.slots[bank.id_to_idx[src]].namespace == meta.namespace
        ][:32]
        consolidated = bool(meta.data.get("consolidated"))
        prov = {
            "creator_agent": meta.agent_id,
            "originating_agent": meta.agent_id,
            "created_at": _iso_utc(time.time()),
            "version": meta.version,
            "source_ids": source_ids,
            "consolidated": consolidated,
            "source_limit": 32,
            "session_ref": pending.get("session_ref") or _session_ref(meta.session_id),
        }
        req = f"memory-write:{meta.record_id}:{meta.content_hash[:16]}"
        obs = {
            "operation": "memory_consolidated" if consolidated else "memory_written",
            "memory_ids": [meta.record_id],
            "context": meta.primary_context,
            "session_ref": prov["session_ref"],
            "origin_request_id": pending.get("request_id"),
            "source_ids": source_ids,
            "provenance": prov,
            "durable_content_hash": meta.content_hash,
            "memory_committed_at": prov["created_at"],
        }
        bridge._append_journal_event(
            namespace=meta.namespace,
            actor=pending["actor"],
            action="observation",
            event_key=req,
            request_id=req,
            session_id=meta.session_id,
            observation=obs,
            source_revision=None,
        )
        p.unlink(missing_ok=True)
        return True

    def recover(self, bridge: "EmberRealObserverBridge") -> dict[str, int]:
        """Startup-only recovery: deliver committed records; drop uncommitted stale receipts."""
        delivered = 0
        dropped = 0
        for p in sorted(self.dir.glob("*.json")):
            pending = json.loads(p.read_text(encoding="utf-8"))
            if self.deliver(bridge, pending["record_id"]):
                delivered += 1
            else:
                p.unlink(missing_ok=True)
                dropped += 1
        return {"delivered": delivered, "dropped": dropped}


# ---------------------------------------------------------------------------
# 3. Opaque Observation Sessions & Rate Limiter (observation_session.py)
# ---------------------------------------------------------------------------

class AttemptLimited(Exception):
    pass


class ObservationSessionStore:
    AGENT_COOKIE = "ember_observe_agent"
    NS_COOKIE = "ember_observe_ns"
    _DUMMY = "0" * 64
    _WINDOW = 60.0
    FAILURE_LIMIT = 8

    def __init__(self, state_dir: Path) -> None:
        self.dir = state_dir / "observation-sessions"
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._guard = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    @staticmethod
    def _digest(token: str | None) -> str:
        raw = token if isinstance(token, str) and len(token) == 43 else ""
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def issue(self, *, kind: str, grant_id: str, expires_at: float, namespace: str | None = None) -> str:
        if kind not in ("observer", "visualizer"):
            raise ValueError("Unknown observation session")
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        _atomic_save_json(self.dir / (digest + ".json"), {
            "v": 1,
            "token_sha256": digest,
            "kind": kind,
            "grant_id": grant_id,
            "namespace": namespace,
            "expires_at": float(expires_at),
            "created_at": time.time(),
        })
        return token

    def resolve(self, token: str | None) -> dict[str, Any]:
        digest = self._digest(token)
        p = self.dir / (digest + ".json")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            stored = data.get("token_sha256", "") if isinstance(data, dict) else ""
        except (OSError, ValueError):
            data = None
            stored = ""
        match = hmac.compare_digest(stored or self._DUMMY, digest)
        if not match or not isinstance(data, dict) or data.get("expires_at", 0.0) <= time.time():
            raise PermissionError("Observation session expired or revoked")
        if data.get("kind") not in ("observer", "visualizer"):
            raise PermissionError("Observation session expired or revoked")
        return data

    def invalidate_grant(self, grant_id: str) -> None:
        if not grant_id:
            return
        for p in self.dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("grant_id") == grant_id:
                p.unlink(missing_ok=True)

    def _prune(self, key: str, now: float) -> deque[float] | None:
        q = self._failures.get(key)
        if not q:
            return None
        while q and now - q[0] > self._WINDOW:
            q.popleft()
        if not q:
            self._failures.pop(key, None)
            return None
        return q

    def begin_attempt(self, client_key: str) -> str:
        now = time.monotonic()
        with self._guard:
            q = self._prune(client_key, now)
            if q and len(q) >= self.FAILURE_LIMIT:
                raise AttemptLimited()
        return client_key

    def note_failure(self, client_key: str) -> bool:
        now = time.monotonic()
        with self._guard:
            q = self._prune(client_key, now) or self._failures.setdefault(client_key, deque())
            q.append(now)
            return len(q) >= self.FAILURE_LIMIT

    def clear_failures(self, client_key: str) -> None:
        with self._guard:
            self._failures.pop(client_key, None)


# ---------------------------------------------------------------------------
# 4. Namespace Visualizer Access Codes (visualizer_access.py)
# ---------------------------------------------------------------------------

class VisualizerAccessManager:
    """Expiring read-only EMBER-XXXXX-XXXXX-XXXXX-XXXXX namespace viewing codes."""

    PREFIX = "visualizer-access-"

    def __init__(self, state_dir: Path, sessions: ObservationSessionStore, fabric: CompleteMemoryFabric) -> None:
        self.dir = state_dir / "visualizer-access"
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.obs_sessions = sessions
        self.fabric = fabric

    @staticmethod
    def normalize(code: Any) -> str:
        if not isinstance(code, str) or len(code) > 100:
            raise PermissionError("Invalid or expired viewing code")
        value = code.upper().replace("-", "").replace(" ", "")
        if len(value) == 25 and value.startswith("EMBER"):
            value = value[5:]
        if len(value) != 20 or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567" for c in value):
            raise PermissionError("Invalid or expired viewing code")
        return value

    @classmethod
    def grant_id(cls, code: str) -> str:
        return cls.PREFIX + hashlib.sha256(cls.normalize(code).encode("utf-8")).hexdigest()

    def issue(self, namespace: str, actor: str, *, ttl_seconds: int = 900, session_id: str | None = None) -> dict[str, Any]:
        self.fabric.acl.require_read(namespace, actor)
        if type(ttl_seconds) is not int or not (60 <= ttl_seconds <= 3600):
            raise ValueError("ttl_seconds must be 60..3600")
        if session_id:
            s = self.fabric.sessions.get_session(session_id)
            if s is None or s.agent_id != actor or s.status != SessionStatus.ACTIVE:
                raise PermissionError("Active caller-owned session required")
        secret = base64.b32encode(secrets.token_bytes(12)).decode("ascii").rstrip("=")
        code = "EMBER-" + "-".join(secret[i : i + 5] for i in range(0, 20, 5))
        gid = self.grant_id(code)
        now = time.time()
        data = {
            "kind": "visualizer-access.v1",
            "grant_id": gid,
            "actor": actor,
            "namespace": namespace,
            "session_id": session_id,
            "created_at": now,
            "expires_at": now + ttl_seconds,
            "scope": "visualizer:read",
            "revoked": False,
        }
        _atomic_save_json(self.dir / f"{gid}.json", data)
        return {
            "code": code,
            "grant_id": gid,
            "namespace": namespace,
            "expires_at": data["expires_at"],
            "scope": "visualizer:read",
            "viewer_path": "/observe#code=" + code,
        }

    def verify(self, code: Any, namespace: str | None = None) -> dict[str, Any]:
        return self.verify_id(self.grant_id(code), namespace)

    def verify_id(self, gid: Any, namespace: str | None = None) -> dict[str, Any]:
        if not isinstance(gid, str) or not gid.startswith(self.PREFIX):
            raise PermissionError("Invalid or expired viewing code")
        p = self.dir / f"{gid}.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PermissionError("Invalid or expired viewing code") from None
        if data.get("revoked") or data.get("expires_at", 0.0) <= time.time():
            raise PermissionError("Invalid or expired viewing code")
        if namespace is not None and namespace != data.get("namespace"):
            raise PermissionError("Viewing code does not authorize this namespace")
        self.fabric.acl.require_read(data["namespace"], data["actor"])
        if data.get("session_id"):
            s = self.fabric.sessions.get_session(data["session_id"])
            if s is None or s.agent_id != data["actor"] or s.status != SessionStatus.ACTIVE:
                raise PermissionError("Viewing session has ended")
        return data

    def revoke(self, gid: str, actor: str) -> dict[str, Any]:
        p = self.dir / f"{gid}.json"
        if not isinstance(gid, str) or not gid.startswith(self.PREFIX) or not p.is_file():
            raise PermissionError("Only the issuing agent can revoke this view")
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("actor") != actor:
            raise PermissionError("Only the issuing agent can revoke this view")
        data["revoked"] = True
        _atomic_save_json(p, data)
        self.obs_sessions.invalidate_grant(gid)
        return {"grant_id": gid, "revoked": True}


# ---------------------------------------------------------------------------
# 5. Ember Real Observer Bridge over Layer-2 CompleteMemoryFabric
# ---------------------------------------------------------------------------

class EmberRealObserverBridge:
    """Connects Layer-2 CompleteMemoryFabric to Ember's exact /observe API & SSE protocols."""

    OBSERVER_PROTOCOL = "ember-agent-observer.v1"
    VISUALIZER_PROTOCOL = "ember-observation.v2"
    MAX_NAMESPACES = 128

    def __init__(self, fabric: CompleteMemoryFabric, state_dir: Path | str) -> None:
        self.fabric = fabric
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.bus = CommitWakeupBus()
        self.write_obs = TwoPhaseWriteObserver(self.state_dir)
        self.obs_sessions = ObservationSessionStore(self.state_dir)
        self.vis_access = VisualizerAccessManager(self.state_dir, self.obs_sessions, self.fabric)
        self._observer_dir = self.state_dir / "observer-access"
        self._observer_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        # Committed observation ledger ordered per namespace (never mutates memory)
        self._events_by_ns: dict[str, list[dict[str, Any]]] = {}
        self._keys_by_ns: dict[str, dict[str, dict[str, Any]]] = {}
        self._fur_rev_by_ns: dict[str, int] = {}
        self._ladc_states: dict[str, dict[str, dict[str, Any]]] = {}
        self._ladc_cfg = self.fabric.ladc.defaults()
        self._ladc_seq = 0
        self._ella_cache: dict[str, dict[str, Any]] = {}
        self._creation_meta: dict[str, dict[str, Any]] = {}

    # ── Durable Observation Append & Startup Recovery ───────────────────────

    def _append_journal_event(
        self,
        *,
        namespace: str,
        actor: str,
        action: str,
        event_key: str,
        request_id: str | None = None,
        session_id: str | None = None,
        observation: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        transitions: list[dict[str, Any]] | None = None,
        experiences: list[dict[str, Any]] | None = None,
        truth_before: Any = None,
        truth_after: Any = None,
        source_revision: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            ns_keys = self._keys_by_ns.setdefault(namespace, {})
            if event_key in ns_keys:
                return copy.deepcopy(ns_keys[event_key])
            chain = self._events_by_ns.setdefault(namespace, [])
            rev = len(chain) + 1
            prev_seal = chain[-1]["seal"] if chain else None
            now_ts = time.time()
            obs = copy.deepcopy(observation or {})
            if session_id and "session_ref" not in obs:
                obs["session_ref"] = _session_ref(session_id)
            ev: dict[str, Any] = {
                "id": request_id or f"evt_{namespace}_{rev:06d}",
                "namespace": namespace,
                "revision": rev,
                "observation_revision": rev,
                "source_journal_revision": source_revision,
                "previous": prev_seal,
                "actor": actor,
                "request_id": request_id or f"req_{uuid.uuid4().hex[:12]}",
                "action": action,
                "created_at": now_ts,
                "session_id": session_id,
                "observation": obs,
                "report": copy.deepcopy(report) if report else None,
                "transitions": copy.deepcopy(transitions or []),
                "experiences": copy.deepcopy(experiences or []),
                "truth_before": copy.deepcopy(truth_before),
                "truth_after": copy.deepcopy(truth_after),
                "model_version": "ember-layer2-memory-fabric.v1",
                "configuration_revision": 1,
            }
            ev["seal"] = sha256_canonical(ev)
            chain.append(ev)
            ns_keys[event_key] = ev
        self.bus.notify_namespace(namespace)
        return copy.deepcopy(ev)

    # ── Layer-2 Mutators with Exact Ember Observation Emission ──────────────

    def commit_write(
        self,
        record_id: str,
        key_vec: np.ndarray,
        val_vec: np.ndarray,
        *,
        namespace: str = "default",
        room: MemoryRoom = MemoryRoom.PROJECT,
        memory_type: MemoryType = MemoryType.EPISODIC,
        confidence: float = 0.85,
        primary_context: str | None = None,
        subject: str | None = None,
        agent_id: str = "agent_alpha",
        session_id: str | None = None,
        content_text: str = "",
        tags: tuple[str, ...] = (),
        data: dict[str, Any] | None = None,
        request_id: str | None = None,
        simulate_crash_before_commit: bool = False,
        simulate_crash_after_commit: bool = False,
    ) -> dict[str, Any]:
        """Execute two-phase write: pre-compute seal -> prepare -> bank.write -> deliver -> wake."""
        k = np.asarray(key_vec, dtype=np.float64).reshape(self.fabric.bank.d_k)
        v = np.asarray(val_vec, dtype=np.float64).reshape(self.fabric.bank.d_v)
        from memory_fabric import DEFAULT_DECAY_RATES, WeightSlotMetadata

        probe_meta = WeightSlotMetadata(
            record_id=record_id,
            namespace=namespace,
            room=room,
            memory_type=memory_type,
            version=1,
            parent_hash=None,
            supersedes=None,
            created_at_hours=0.0,
            confidence=float(confidence),
            decay_rate=DEFAULT_DECAY_RATES[memory_type],
            primary_context=primary_context,
            subject=subject,
            agent_id=agent_id,
            session_id=session_id,
            content_text=content_text,
            tags=tuple(tags),
            data=copy.deepcopy(data or {}),
        )
        expected_hash = self.fabric.bank._compute_row_seal(k, v, probe_meta)

        self.write_obs.prepare(
            record_id=record_id,
            content_hash=expected_hash,
            namespace=namespace,
            actor=agent_id,
            session_id=session_id,
            request_id=request_id,
        )
        if simulate_crash_before_commit:
            raise RuntimeError("Simulated crash before bank.write commit")

        meta = self.fabric.bank.write(
            record_id,
            k,
            v,
            namespace=namespace,
            room=room,
            memory_type=memory_type,
            confidence=confidence,
            created_at_hours=0.0,
            primary_context=primary_context,
            subject=subject,
            agent_id=agent_id,
            session_id=session_id,
            content_text=content_text,
            tags=tags,
            data=data,
        )
        if simulate_crash_after_commit:
            raise RuntimeError("Simulated crash after bank.write before observation deliver")

        self.write_obs.deliver(self, record_id)
        return {"record_id": meta.record_id, "content_hash": meta.content_hash, "namespace": namespace}

    def record_fur_feedback(
        self,
        *,
        namespace: str,
        actor: str,
        target: dict[str, Any],
        context: str | None,
        feedback_type: str,
        session_id: str | None = None,
        identity: dict[str, str] | None = None,
        identity_verified: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        norm_t = self.fabric.fur.normalize_target(target)
        k_str = canonical_json([norm_t, context])

        # Truth Firewall snapshot before feedback
        mids = norm_t["memory_ids"]
        truth_before = {rid: self._ella_verdict(rid) for rid in mids if rid in self.fabric.bank.id_to_idx}

        with self._lock:
            before_all = self.fabric.fur.derive()
            before_st = copy.deepcopy(before_all.get(k_str))
            exp = self.fabric.fur.report(
                target=norm_t,
                context=context,
                feedback_type=feedback_type,
                actor=actor,
                session_id=session_id,
                now=ts,
                identity=identity,
                identity_verified=identity_verified,
            )
            after_all = self.fabric.fur.derive()
            after_st = copy.deepcopy(after_all.get(k_str))
            self._fur_rev_by_ns[namespace] = self._fur_rev_by_ns.get(namespace, 0) + 1
            fur_rev = self._fur_rev_by_ns[namespace]

        truth_after = {rid: self._ella_verdict(rid) for rid in mids if rid in self.fabric.bank.id_to_idx}

        def _compact_st(s: dict[str, Any] | None) -> dict[str, Any] | None:
            if s is None:
                return None
            return {
                "metric": s["metric"],
                "value": s["value"],
                "N_eff": s["N_eff"],
                "context": s["context"],
                "target": s["target"],
                "experiences": s["experiences"],
            }

        req_id = f"fur-{uuid.uuid4().hex[:12]}"
        clean_exp = {k: copy.deepcopy(v) for k, v in exp.items() if not str(k).startswith("_")}
        ev = self._append_journal_event(
            namespace=namespace,
            actor=actor,
            action="report",
            event_key=req_id,
            request_id=req_id,
            session_id=session_id,
            report={
                "target": norm_t,
                "context": context,
                "feedback_type": feedback_type,
                "session_id": session_id,
                "identity": identity,
                "query_request_id": req_id,
            },
            transitions=[{
                "key": [norm_t, context],
                "before": _compact_st(before_st),
                "after": _compact_st(after_st),
                "modulation": "beta_posterior_u_w",
            }],
            experiences=[clean_exp],
            truth_before=truth_before,
            truth_after=truth_after,
            source_revision=fur_rev,
        )
        return ev

    def record_research_recall(
        self,
        *,
        namespace: str,
        actor: str,
        query_text: str,
        context: str | None,
        query_vec: np.ndarray | None = None,
        elapsed: float = 0.8,
        session_id: str | None = None,
        room: MemoryRoom | None = None,
        edges: list[dict[str, Any]] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run actual LADC Heat ODE + Pairing Matrix V1 over active namespace rows & record receipt."""
        t0 = time.perf_counter()
        indices = self.fabric.bank.active_indices_at(at_hours=None, room=room, namespace=namespace)
        if not indices:
            raise ValueError(f"No active memories in namespace '{namespace}'")

        if query_vec is None:
            # Synthesize deterministic cue vector close to top slot if none provided
            q = self.fabric.bank.K[indices[0]].copy()
        else:
            q = np.asarray(query_vec, dtype=np.float64).reshape(self.fabric.bank.d_k)
        qn = max(float(np.linalg.norm(q)), 1e-12)

        scores: dict[str, float] = {}
        token_counts: dict[str, int] = {}
        for idx in indices:
            m = self.fabric.bank.slots[idx]
            kn = max(float(np.linalg.norm(self.fabric.bank.K[idx])), 1e-12)
            raw_cos = float(np.dot(q, self.fabric.bank.K[idx])) / (qn * kn)
            scores[m.record_id] = max(0.0, min(1.0, raw_cos))
            token_counts[m.record_id] = max(8, len((m.content_text or "").split()) * 2)

        ctx_key = canonical_json([namespace, context])
        with self._lock:
            self._ladc_seq += 1
            seq = self._ladc_seq
            prior = self._ladc_states.get(ctx_key, {})
            fur_states = self.fabric.fur.derive()
            batch_res = self.fabric.ladc.batch(
                self._ladc_cfg,
                context=context,
                scores=scores,
                prior=prior,
                usefulness=fur_states,
                fur_policy=self.fabric.fur.policy,
                elapsed=float(elapsed),
                sequence=seq,
            )
            self._ladc_states[ctx_key] = batch_res["state"]
            admit_res = self.fabric.ladc.admit(
                self._ladc_cfg, rows=batch_res["rows"], sequence=seq, token_counts=token_counts
            )
            direct_ids = admit_res["admitted"]
            ns_edges = edges if edges is not None else [
                e for e in self.fabric.bank.edges
                if e.get("source") in scores and e.get("target") in scores
            ]
            paired = self.fabric.pairing.select(
                context=context,
                neutral=self.fabric.fur.policy["w0"],
                direct_ids=direct_ids,
                edges=ns_edges,
                fur_states=fur_states,
            )
            returned_ids = list(direct_ids)
            if paired is not None and paired["target"] not in returned_ids:
                returned_ids.append(paired["target"])
            fur_rev = self._fur_rev_by_ns.get(namespace, 0)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        observed_heat = {r["id"]: round(float(r["heat"]), 6) for r in batch_res["rows"]}
        truth_snap = {rid: self._ella_verdict(rid) for rid in scores}
        req_id = f"recall-{uuid.uuid4().hex[:12]}"
        obs_payload = {
            "operation": "research_recall",
            "query": query_text,
            "context": context,
            "direct_ids": direct_ids,
            "returned_ids": returned_ids,
            "candidate_ids": sorted(scores.keys()),
            "pair_expansion": paired,
            "dynamics": batch_res["rows"],
            "observed_heat": observed_heat,
            "heat_source": "layer2-ladc-ode (ember-fur-activation-v1)",
            "latency_ms": latency_ms,
            "budget": {
                "token_count": int(admit_res.get("total_tokens", 0)),
                "token_budget": int(self._ladc_cfg["token_budget"]),
                "tokenizer": "slot-word-estimate",
            },
            **(extra_meta or {}),
        }
        return self._append_journal_event(
            namespace=namespace,
            actor=actor,
            action="ember_research_recall",
            event_key=req_id,
            request_id=req_id,
            session_id=session_id,
            observation=obs_payload,
            truth_before=truth_snap,
            truth_after=truth_snap,
            source_revision=fur_rev,
        )

    def record_ella_assessment(
        self,
        *,
        namespace: str,
        actor: str,
        target_memory_id: str,
        evidence: list[dict[str, Any]],
        assessments: list[dict[str, Any]],
        session_id: str | None = None,
    ) -> dict[str, Any]:
        verdict = self.fabric.ella.project(
            target_memory_id=target_memory_id,
            target_memory_version="1",
            evidence=evidence,
            assessments=assessments,
            conflict_overlay=self.fabric.bank.open_conflict_overlay_for(target_memory_id),
        )
        self._ella_cache[target_memory_id] = verdict
        req_id = f"ella-{uuid.uuid4().hex[:12]}"
        return self._append_journal_event(
            namespace=namespace,
            actor=actor,
            action="resolve",
            event_key=req_id,
            request_id=req_id,
            session_id=session_id,
            observation={
                "operation": "ella_projection",
                "memory_ids": [target_memory_id],
                "evidence_ids": [e["id"] for e in evidence],
                "epistemic": verdict,
            },
            truth_after=verdict,
            source_revision=self._fur_rev_by_ns.get(namespace, 0),
        )

    def _ella_verdict(self, record_id: str) -> dict[str, Any]:
        cached = self._ella_cache.get(record_id)
        if cached is not None:
            return cached
        pub = "PROVISIONAL"
        if self.fabric.bank.open_conflict_overlay_for(record_id) in ("open", "investigating"):
            pub = "DISPUTED"
        return {"base_epistemic_verdict": "PROVISIONAL", "public_epistemic_state": pub}

    @staticmethod
    def _ella_to_verify_status(public_state: str) -> str:
        return {
            "VERIFIED": "verified",
            "PROVISIONAL": "hypothesis",
            "DISPUTED": "contested",
            "DISFAVORED": "incorrect",
        }.get(public_state, "unverified")

    # ── Research Observer Capabilities & Vector Cursors (research_observer.py) ─

    @staticmethod
    def _code_to_id(code: Any) -> str:
        if not isinstance(code, str) or len(code) != 48 or any(c not in "0123456789abcdef" for c in code):
            raise PermissionError("Invalid observer capability")
        return hashlib.sha256(code.encode("utf-8")).hexdigest()

    def issue_observer(
        self,
        actor: str,
        *,
        ttl_seconds: int = 3600,
        namespaces: list[str] | None = None,
        session_id: str | None = None,
        span_sessions: bool = True,
        observer_target: str | None = None,
        lobby_scope_id: str | None = None,
        lobby_session_id: str | None = None,
        include_existing_baseline: bool = False,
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
        if lobby_scope_id is not None:
            if not isinstance(lobby_scope_id, str) or not lobby_session_id:
                raise ValueError("Lobby scope and session required")
            self.fabric.lobby_v2.observation_snapshot(lobby_scope_id, lobby_session_id, actor)

        baseline: dict[str, int] = {}
        if not include_existing_baseline:
            with self._lock:
                for ns, chain in self._events_by_ns.items():
                    if (namespaces is None or ns in namespaces) and self.fabric.acl.check_read(ns, actor):
                        for e in chain:
                            if e["actor"] == actor:
                                baseline[ns] = max(baseline.get(ns, 0), e["revision"])

        code = secrets.token_hex(24)
        obs_id = self._code_to_id(code)
        now = time.time()
        grant = {
            "observer_id": obs_id,
            "authorized_observer": "capability-holder:" + uuid.uuid4().hex,
            "observed_agent_id": actor,
            "scope": "agent-activity:read",
            "namespaces": namespaces,
            "session_id": None if span_sessions else session_id,
            "span_sessions": span_sessions,
            "created_at": now,
            "expires_at": now + ttl_seconds,
            "baseline": baseline,
            "revoked": False,
            "lobby_scope_id": lobby_scope_id,
            "lobby_session_id": lobby_session_id,
        }
        _atomic_save_json(self._observer_dir / (obs_id + ".json"), grant)
        return {
            "code": code,
            "observer_id": obs_id,
            "authorized_observer": grant["authorized_observer"],
            "observed_agent_id": actor,
            "scope": grant["scope"],
            "span_sessions": span_sessions,
            "expires_at": grant["expires_at"],
            "lobby_scope_id": lobby_scope_id,
            "viewer_path": "/observe#code=" + code,
        }

    def verify_observer_code(self, code: Any) -> dict[str, Any]:
        return self.verify_observer_id(self._code_to_id(code))

    def verify_observer_id(self, observer_id: Any) -> dict[str, Any]:
        if not isinstance(observer_id, str) or len(observer_id) != 64 or any(c not in "0123456789abcdef" for c in observer_id):
            raise PermissionError("Observer capability unavailable")
        p = self._observer_dir / (observer_id + ".json")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PermissionError("Observer capability unavailable") from None
        if data.get("revoked") or data.get("expires_at", 0.0) <= time.time():
            raise PermissionError("Observer capability expired or revoked")
        if data.get("session_id"):
            s = self.fabric.sessions.get_session(data["session_id"])
            if s is None or s.agent_id != data["observed_agent_id"] or s.status != SessionStatus.ACTIVE:
                raise PermissionError("Observed session ended")
        return data

    def revoke_observer(self, observer_id: str, actor: str) -> dict[str, Any]:
        p = self._observer_dir / (observer_id + ".json")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PermissionError("Observer capability unavailable") from None
        if data.get("observed_agent_id") != actor:
            raise PermissionError("Only the observed agent may revoke this capability")
        data["revoked"] = True
        _atomic_save_json(p, data)
        self.obs_sessions.invalidate_grant(observer_id)
        return {"observer_id": observer_id, "revoked": True}

    def decode_observer_cursor(self, value: str | None, grant: dict[str, Any]) -> dict[str, int]:
        if value is None or value == "":
            return dict(grant.get("baseline") or {})
        if not isinstance(value, str) or len(value) > 180000:
            raise ValueError("Invalid observer cursor")
        try:
            d = json.loads(base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)).decode("utf-8"))
        except Exception:
            raise ValueError("Invalid observer cursor") from None
        if d.get("observer_id") != grant["observer_id"]:
            raise ValueError("Cursor belongs to another observer")
        seen = d.get("seen")
        if not isinstance(seen, dict) or len(seen) > self.MAX_NAMESPACES:
            raise ValueError("Invalid observer cursor")
        merged = {**grant.get("baseline", {}), **seen}
        return {k: max(int(v), int(grant.get("baseline", {}).get(k, 0))) for k, v in merged.items()}

    def encode_observer_cursor(self, seen: dict[str, int], grant: dict[str, Any]) -> str:
        raw = json.dumps({"observer_id": grant["observer_id"], "seen": seen}, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def _event_metadata(e: dict[str, Any]) -> dict[str, Any]:
        obs = e.get("observation") or {}
        r = e.get("report") or {}
        exps = e.get("experiences") or []
        contexts = list(dict.fromkeys(
            [x.get("context") for x in exps if x.get("context") is not None]
            + [d.get("after", {}).get("context") for d in e.get("transitions", []) if d.get("after")]
        ))
        context = obs.get("context", r.get("context", contexts[0] if len(contexts) == 1 else None))
        session = obs.get("session_id") or r.get("session_id") or e.get("session_id")
        ids = list(dict.fromkeys(
            obs.get("memory_ids", [])
            + obs.get("candidate_ids", [])
            + obs.get("returned_ids", [])
            + r.get("target", {}).get("memory_ids", [])
            + [m for x in exps for m in x["target"]["memory_ids"]]
        ))
        return {
            "namespace": e["namespace"],
            "session": obs.get("session_ref") or _session_ref(session),
            "context": context,
            "contexts": contexts,
            "memory_ids": ids,
            "event_type": obs.get("operation") or r.get("feedback_type") or e["action"],
        }

    def _project_observer_event(self, e: dict[str, Any]) -> dict[str, Any]:
        meta = self._event_metadata(e)
        obs = e.get("observation") or {}
        r = e.get("report") or {}
        changes = []
        for delta in e.get("transitions", [])[:100]:
            def _st(s: dict[str, Any] | None) -> dict[str, Any] | None:
                return {k: s.get(k) for k in ("metric", "value", "N_eff", "context", "target")} if s else None
            changes.append({"before": _st(delta.get("before")), "after": _st(delta.get("after")), "modulation": delta.get("modulation")})

        memories = []
        fur_all = self.fabric.fur.derive()
        bank = self.fabric.bank
        for rid in list(dict.fromkeys(meta["memory_ids"] + obs.get("source_ids", [])))[:100]:
            if rid not in bank.id_to_idx:
                continue
            idx = bank.id_to_idx[rid]
            m = bank.slots[idx]
            if m.namespace != e["namespace"]:
                continue
            verdict = self._ella_verdict(rid)
            u_state = next(
                (s for s in fur_all.values() if s["target"]["kind"] == "memory" and s["target"]["memory_ids"] == [rid] and s["context"] == m.primary_context),
                None,
            )
            prov = obs.get("provenance") if (obs.get("operation", "").startswith("memory_") and rid in obs.get("memory_ids", [])) else {
                "creator_agent": m.agent_id,
                "created_at": _iso_utc(e["created_at"]),
                "version": m.version,
                "source_ids": list(m.data.get("derived_from") or []),
                "consolidated": bool(m.data.get("consolidated")),
                "session_ref": _session_ref(m.session_id),
            }
            if obs.get("operation", "").startswith("memory_") and rid in obs.get("memory_ids", []):
                prov = {**prov, "creation_event": e["id"], "originating_agent": e["actor"]}
            memories.append({
                "id": rid,
                "namespace": m.namespace,
                "subject": m.subject,
                "primary_context": m.primary_context,
                "preview": (m.content_text or "")[:500],
                "verify_status": self._ella_to_verify_status(verdict["public_epistemic_state"]),
                "epistemic": verdict,
                "provenance": prov,
                "usefulness": u_state,
            })

        visible = {m["id"] for m in memories}
        relationships = []
        for m in memories:
            for src in m["provenance"].get("source_ids", []):
                if src in visible and len(relationships) < 100:
                    relationships.append({"from": m["id"], "to": src, "type": "derived_from", "kind": "recorded_provenance"})
            for edge in bank.edges:
                if edge.get("source") == m["id"] and edge.get("target") in visible and len(relationships) < 100:
                    relationships.append({"from": m["id"], "to": edge["target"], "type": str(edge.get("edge_type"))[:128], "kind": "stored_relation"})

        stage = lambda yes: "OBSERVED" if yes else "NOT OBSERVED"
        out = {
            **meta,
            "epistemic": obs.get("epistemic"),
            "event_id": e["id"],
            "revision": e["revision"],
            "timestamp": e["created_at"],
            "source_journal_revision": e.get("source_journal_revision"),
            "observed_agent_id": e["actor"],
            "request_id": obs.get("origin_request_id") if obs.get("memory_ids") else e["request_id"],
            "action": e["action"],
            "affected_experience_ids": [x["id"] for x in e.get("experiences", [])][:100],
            "experiences": [
                {
                    "id": x["id"],
                    "target": x["target"],
                    "resolution_status": x.get("resolution_status"),
                    "outcome": x.get("resolved_feedback_type"),
                    "active": x.get("active"),
                }
                for x in e.get("experiences", [])[:100]
            ],
            "relationships": relationships,
            "changes": changes,
            "memories": memories,
            "dynamics": obs.get("dynamics", [])[:100],
            "actual_H": obs.get("observed_heat", {}),
            "heat_source": obs.get("heat_source"),
            "query": obs.get("query"),
            "returned_ids": obs.get("returned_ids", [])[:100],
            "feedback": {k: r.get(k) for k in ("target", "context", "feedback_type", "query_request_id")} if r else None,
            "direct_ids": obs.get("direct_ids", [])[:100],
            "pair_expansion": obs.get("pair_expansion"),
            "candidate_ids": obs.get("candidate_ids", [])[:100],
            "budget": obs.get("budget"),
            "truth_before": e.get("truth_before"),
            "truth_after": e.get("truth_after"),
            "pipeline": {
                "query": stage(bool(obs.get("query")) or bool(obs.get("dynamics"))),
                "context": stage(meta["context"] is not None),
                "write": stage(bool(obs.get("memory_ids"))),
                "retrieval": stage(bool(obs) and not obs.get("memory_ids")),
                "direct_memory": stage(bool(obs.get("direct_ids"))),
                "LADC_reactivation": stage(any(x.get("reactivated") for x in obs.get("dynamics", []))),
                "pair_expansion": stage(bool(obs.get("pair_expansion"))),
                "returned_memory": stage(bool(obs.get("returned_ids"))),
                "agent_use": "REPORTED" if r.get("feedback_type") in ("CONTRIBUTED", "PAIR_HELPED", "GROUP_SUCCESS", "MISLEADING") else "NOT OBSERVED",
                "feedback": stage(bool(r) or e["action"] == "resolve"),
                "evidence": stage(bool(e.get("experiences")) or bool(obs.get("evidence_ids"))),
                "U_W_update": stage(bool(changes)),
            },
        }
        return public_payload(out)

    def observer_page(
        self,
        grant: dict[str, Any],
        *,
        cursor: str | None = None,
        filters: dict[str, str] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        grant = self.verify_observer_id(grant["observer_id"])
        seen = self.decode_observer_cursor(cursor, grant)
        filters = filters or {}
        if set(filters) - {"namespace", "session", "context", "memory", "event_type"}:
            raise ValueError("Invalid observer filters")
        if type(limit) is not int or not (1 <= limit <= 50):
            raise ValueError("limit must be 1..50")

        buckets: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            for ns, chain in self._events_by_ns.items():
                if grant.get("namespaces") is not None and ns not in grant["namespaces"]:
                    continue
                if not self.fabric.acl.check_read(ns, grant["observed_agent_id"]):
                    continue
                for e in chain:
                    if e["actor"] == grant["observed_agent_id"] and e["revision"] > seen.get(ns, 0):
                        buckets.setdefault(ns, []).append(e)

        heap: list[tuple[float, str, int]] = []
        for ns, evs in buckets.items():
            evs.sort(key=lambda e: e["revision"])
            heapq.heappush(heap, (evs[0]["created_at"], ns, 0))

        out: list[dict[str, Any]] = []
        scanned = 0
        while heap and len(out) < limit and scanned < 500:
            _, ns, i = heapq.heappop(heap)
            e = buckets[ns][i]
            meta = self._event_metadata(e)
            seen[ns] = e["revision"]
            scanned += 1
            if i + 1 < len(buckets[ns]):
                heapq.heappush(heap, (buckets[ns][i + 1]["created_at"], ns, i + 1))
            if grant.get("session_id") and meta["session"] != _session_ref(grant["session_id"]):
                continue
            if any((v not in meta["memory_ids"] if k == "memory" else meta.get(k) != v) for k, v in filters.items() if v):
                continue
            out.append(self._project_observer_event(e))

        return {
            "protocol": self.OBSERVER_PROTOCOL,
            "observer_id": grant["observer_id"],
            "observed_agent_id": grant["observed_agent_id"],
            "events": out,
            "cursor": self.encode_observer_cursor(seen, grant),
            "more": bool(heap),
            "limits": {"events": limit, "namespaces": self.MAX_NAMESPACES, "event_bytes": 32768, "page_bytes": 262144},
            "scope": grant["scope"],
            "span_sessions": grant["span_sessions"],
        }

    # ── Namespace Observatory Snapshot & Diff Patch (usefulness_service.py) ─

    def visualizer_snapshot(
        self,
        namespace: str,
        actor: str,
        *,
        after: int = 0,
        limit: int = 100,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Strict read-only snapshot matching embers/integration/usefulness_service.py::snapshot."""
        self.fabric.acl.require_read(namespace, actor)
        if type(after) is not int or after < 0:
            raise ValueError("negative revision")
        with self._lock:
            chain = copy.deepcopy(self._events_by_ns.get(namespace, []))
            fur_all = copy.deepcopy(self.fabric.fur.derive())
            fur_reports = [copy.deepcopy(r) for r in self.fabric.fur.reports.values()]
            fur_exps = [copy.deepcopy(e) for e in self.fabric.fur.experiences.values()]
            fur_rev = self._fur_rev_by_ns.get(namespace, 0)

        if after > len(chain):
            raise ValueError("cursor ahead of journal")

        events = chain[after : after + limit]
        if request_id is not None:
            events = [
                e for e in events
                if request_id in (e.get("request_id"), (e.get("report") or {}).get("query_request_id"), (e.get("observation") or {}).get("origin_request_id"))
            ]
        if session_id is not None:
            sref = _session_ref(session_id)
            events = [
                e for e in events
                if session_id in ((e.get("report") or {}).get("session_id"), e.get("session_id"))
                or (e.get("observation") or {}).get("session_ref") == sref
            ]

        bank = self.fabric.bank
        ns_indices = bank.active_indices_at(namespace=namespace)
        ns_ids = [bank.slots[i].record_id for i in ns_indices[:100]]
        ns_id_set = set(ns_ids)

        heat_events: dict[str, dict[str, Any]] = {}
        for e in chain:
            obs = e.get("observation") or {}
            if "observed_heat" in obs:
                for rid in obs["observed_heat"]:
                    heat_events[rid] = e

        states_list = [
            s for s in fur_all.values()
            if all(r in ns_id_set for r in s["target"]["memory_ids"])
        ]
        experiences = [
            e for e in fur_exps
            if all(r in ns_id_set for r in e["target"]["memory_ids"])
        ]
        reports = [
            r for r in fur_reports
            if all(r_id in ns_id_set for r_id in r["target"]["memory_ids"])
        ]

        nodes: list[dict[str, Any]] = []
        for idx in ns_indices[:100]:
            m = bank.slots[idx]
            rid = m.record_id
            observed = next(
                (
                    e["observation"] for e in reversed(events)
                    if rid in (e.get("observation") or {}).get("returned_ids", [])
                    or rid in (e.get("observation") or {}).get("candidate_ids", [])
                ),
                {},
            )
            he = heat_events.get(rid)
            measured = (he.get("observation") or {}) if he else {}
            r_list = [r for r in reports if r["target"]["kind"] == "memory" and r["target"]["memory_ids"] == [rid]]
            creation = next(
                (
                    e for e in chain
                    if (e.get("observation") or {}).get("operation", "").startswith("memory_")
                    and rid in (e.get("observation") or {}).get("memory_ids", [])
                ),
                None,
            )
            src_ids = [s for s in (m.data.get("derived_from") or []) if s in ns_id_set][:32]
            prov = {
                "creator_agent": m.agent_id,
                "created_at": _iso_utc(creation["created_at"] if creation else time.time()),
                "version": m.version,
                "source_ids": src_ids,
                "consolidated": bool(m.data.get("consolidated")),
                "session_ref": _session_ref(m.session_id),
            }
            if creation:
                prov.update({"creation_event": creation["id"], "originating_agent": creation["actor"]})
            verdict = self._ella_verdict(rid)
            dyn_row = next((d for d in measured.get("dynamics", []) if d.get("id") == rid), None)
            cand_ids = observed.get("candidate_ids", [])
            nodes.append({
                "id": rid,
                "provenance": prov,
                "subject": m.subject,
                "primary_context": m.primary_context,
                "preview": (m.content_text or "")[:500],
                "verify_status": self._ella_to_verify_status(verdict["public_epistemic_state"]),
                "epistemic": verdict,
                "usefulness": [s for s in states_list if s["target"]["kind"] == "memory" and s["target"]["memory_ids"] == [rid]][:30],
                "heat": (measured.get("observed_heat") or {}).get(rid),
                "heat_source": measured.get("heat_source"),
                "heat_observed_at": he["created_at"] if he else None,
                "heat_context": measured.get("context"),
                "dynamics": dyn_row,
                "active": (dyn_row["stage"] == "ACTIVE") if dyn_row else None,
                "latent": dyn_row.get("latent") if dyn_row else None,
                "reactivated": dyn_row.get("reactivated") if dyn_row else None,
                "candidate": rid in cand_ids,
                "returned": rid in observed.get("returned_ids", []),
                "candidate_position": cand_ids.index(rid) if rid in cand_ids else None,
                "used": any(r["feedback_type"] == "CONTRIBUTED" for r in r_list),
                "unused": any(r["feedback_type"] == "UNUSED" for r in r_list),
            })

        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str, str]] = set()
        for e in bank.edges:
            src, tgt, et = e.get("source"), e.get("target"), str(e.get("edge_type"))[:128]
            if src in ns_id_set and tgt in ns_id_set and len(edges) < 100:
                ident = (src, tgt, et, str(e.get("edge_id")))
                if ident not in seen_edges:
                    seen_edges.add(ident)
                    edges.append({
                        "from": src,
                        "to": tgt,
                        "type": et,
                        "kind": "stored_relation",
                        "context": (e.get("metadata") or {}).get("primary_context"),
                        "traversed": None,
                        "used": None,
                    })
        for n in nodes:
            for src in n["provenance"]["source_ids"]:
                if src in ns_id_set and len(edges) < 200 and not any(ed["from"] == n["id"] and ed["to"] == src for ed in edges):
                    edges.append({
                        "from": n["id"], "to": src, "type": "derived_from", "kind": "recorded_provenance",
                        "traversed": None, "used": None,
                    })
        for s in states_list:
            t = s["target"]
            if t["kind"] == "pair" and all(r in ns_id_set for r in t["memory_ids"]) and len(edges) < 200:
                edges.append({
                    "from": t["memory_ids"][0],
                    "to": t["memory_ids"][1],
                    "type": t["relation"],
                    "kind": "pair_evidence",
                    "context": s["context"],
                    "W": s["value"],
                    "N_eff": s["N_eff"],
                    "received_feedback": True,
                    "traversed": None,
                    "used": None,
                })

        unresolved = sum(1 for e in experiences if e["resolution_status"] == "unresolved")
        duplicate_count = sum(max(0, len(e["reports"]) - 1) for e in experiences)

        def _compact_exp(exp: dict[str, Any]) -> dict[str, Any]:
            clean = {k: v for k, v in exp.items() if not str(k).startswith("_")}
            return {
                **clean,
                "report_count": len(clean["reports"]),
                "reports": clean["reports"][:20],
                "reports_truncated": len(clean["reports"]) > 20,
            }

        next_after = events[-1]["revision"] if events else after
        return public_payload({
            "namespace": namespace,
            "revision": len(chain),
            "source_journal_revision": fur_rev,
            "policy": self.fabric.fur.policy,
            "nodes": nodes,
            "edges": edges,
            "states": states_list[:100],
            "experiences": [_compact_exp(e) for e in experiences[:100]],
            "reports": reports[:200],
            "events": events,
            "next_after": next_after,
            "diagnostics": {
                "candidate_count": sum(len((e.get("observation") or {}).get("candidate_ids", [])) for e in events),
                "returned_count": sum(len((e.get("observation") or {}).get("returned_ids", [])) for e in events),
                "experience_count": len(experiences),
                "resolved": len(experiences) - unresolved,
                "unresolved": unresolved,
                "duplicate_reports_collapsed": duplicate_count,
                "pair_edges": sum(1 for s in states_list if s["metric"] == "W"),
                "storage": {"ledger_canonical_json_bytes": len(json.dumps(chain, default=str).encode("utf-8"))},
            },
            "flags": [],
            "pipeline": {
                "query": "observed when recorded",
                "context": "exact agent supplied",
                "direct_candidates": "observed when exposed",
                "LADC_reactivation": "Layer-2 LADC continuous-time ODE when recorded",
                "pair_expansion": "Pairing Matrix V1 (1-hop, non-interfering)",
                "judgment": "ELLA standalone ledger",
                "budget": "see request observations",
                "return": "observed",
                "agent_feedback": "active",
                "evidence_structure": "active",
                "state_update": "Layer-2 FUR U/W + LADC H; read-only observation never mutates weights",
            },
            "limits": {"nodes": 100, "edges": 200, "experiences": 100, "reports": 200, "events": limit, "bytes": 262144},
            "truncated": len(ns_indices) > 100 or len(experiences) > 100 or len(reports) > 200,
        })

    @staticmethod
    def _collection_item_key(kind: str, item: dict[str, Any]) -> str:
        if kind in ("nodes", "experiences", "reports"):
            return str(item["id"])
        fields = [item["target"], item["context"]] if kind == "states" else [
            item["kind"], item["from"], item["to"], item["type"], item.get("context"),
        ]
        return json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def visualizer_patch(cls, previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
        cols = ("nodes", "edges", "states", "experiences", "reports")
        changes: dict[str, Any] = {}
        for kind in cols:
            old = {cls._collection_item_key(kind, x): x for x in previous.get(kind, [])}
            new = {cls._collection_item_key(kind, x): x for x in current.get(kind, [])}
            changes[kind] = {
                "upsert": [v for k, v in new.items() if old.get(k) != v],
                "remove": [k for k in old if k not in new],
            }
        return {
            "collections": changes,
            "events": current["events"],
            "meta": {k: v for k, v in current.items() if k not in cols and k != "events"},
        }

    def tokenize_preview(self, namespace: str, actor: str, memory_id: str) -> dict[str, Any]:
        self.fabric.acl.require_read(namespace, actor)
        bank = self.fabric.bank
        if memory_id not in bank.id_to_idx:
            raise KeyError("Memory not available")
        meta = bank.slots[bank.id_to_idx[memory_id]]
        if meta.namespace != namespace:
            raise KeyError("Memory not available")
        raw = (meta.content_text or "").encode("utf-8")
        text = raw[:4096].decode("utf-8", errors="ignore")
        try:
            import tiktoken  # type: ignore

            enc = tiktoken.get_encoding(os.environ.get("EMBER_TOKEN_ENCODING", "cl100k_base"))
            ids = enc.encode(text, disallowed_special=())
            tok_name = "tiktoken:" + enc.name
            toks = []
            for i in ids[:96]:
                b = enc.decode_single_token_bytes(i)
                toks.append({"id": i, "text": b.decode("utf-8", errors="replace"), "bytes_hex": b.hex()})
            tot = len(ids)
        except ImportError:
            pieces = re.findall(r"\s+|\S+", text)
            tok_name = "utf8-word-pieces"
            toks = []
            for p in pieces[:96]:
                b = p.encode("utf-8")
                tid = int(hashlib.sha256(b).hexdigest()[:6], 16)
                toks.append({"id": tid, "text": p, "bytes_hex": b.hex()})
            tot = len(pieces)

        return {
            "memory_id": memory_id,
            "tokenizer": tok_name,
            "scope": "content preview only; not rendered retrieval context or model internals",
            "input_bytes": len(text.encode("utf-8")),
            "input_truncated": len(raw) > 4096,
            "token_count": tot,
            "tokens": toks,
            "tokens_truncated": tot > 96,
        }
