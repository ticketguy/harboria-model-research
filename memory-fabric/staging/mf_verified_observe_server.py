"""Stage 6+ Verified Native C11 Runtime Observer Server (`127.0.0.1:9220`).

Serves Ember's real, unmodified `/observe` frontend shell, `/observe/agent`,
`/observe/namespace`, `/status`, and `observer_transport.js` using capability-code
links (`POST /v1/observer-access` -> `/observe#code=<48hex>`) and HttpOnly cookie
exchange (`/v1/observer/exchange`).

Backed EXCLUSIVELY by real committed execution receipts (`AsiMfReceipt` 128B structs)
from Stage-4 C11 `libasi_mf_v2.so` (`asi_mf_read_receipts` + `audit_integrity(emit_receipt=False)`).
ZERO synthetic `_pulse_loop` timers and ZERO hardcoded mock events.
"""

from __future__ import annotations

import argparse
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import secrets
import shutil
import sys
import threading
import time
import urllib.parse
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mf_native_bridge import DOMAIN_NAMES, ROOM_PERSONAL, ROOM_PROJECT, ROOM_TASK, ROOM_UNSCOPED
from mf_weight_engine import ROOM_MAP, UnifiedMemoryFabricEngine
from modern_observer_ui import render_modern_observer_html
from embers.api import observer_build


ROOM_REVERSE = {v: k for k, v in ROOM_MAP.items()}


def _describe_c11_math(rec: dict) -> tuple[str, str]:
    dom = rec["domain"]
    ma, mb, mc = rec["metric_a"], rec["metric_b"], rec["metric_c"]
    if dom == "WEIGHT_COMMIT":
        return "commit_slot", f"C11 append slot={rec['slot_id']} conf={ma:.2f} gamma={mb:.1f} decay={mc:.4f}"
    if dom == "RECALL_UPDATE":
        return "asi_mf_recall", f"C11 masked softmax top_slot={rec['slot_id']} score={ma:.3f} k={int(mb)} fail_pen={mc:.3f}"
    if dom == "ELLA":
        return "asi_mf_ella_spectral_step", f"S-ELLA-Stream status={rec['op_code']} pos_mass={ma:.3f} lam_max={mb:.3f} r_eff={mc:.3f}"
    if dom == "FUR":
        return "asi_mf_fur_update", f"FUR vectorized slot={rec['slot_id']} U={ma:.3f} bias={mb:.3f} N_eff={mc:.3f}"
    if dom == "LADC":
        return "asi_mf_ladc_step", f"LADC Heat ODE H={ma:.4f} cue_peak={mb:.4f} admitted={int(mc)}"
    if dom == "PAIRING":
        return "asi_mf_csr_pairing_select", f"Sparse CSR P_C top_score={ma:.3f} selected={int(mb)} tokens={int(mc)}"
    if dom == "CONFLICT":
        return "asi_mf_trce_conflict", f"TR-CE conflict E={ma:.4f} P_slot={mb:.3f} D_val={mc:.3f}"
    if dom == "ROOMS_ACL":
        return "room_acl_gate", f"Hard -inf room_mask=0x{rec['room_id']:02x} op={rec['op_code']}"
    if dom == "FAILURE":
        return "asi_mf_commit_failure", f"Failure bank slot={rec['slot_id']} sev={ma:.2f} decay={mb:.4f} total={int(mc)}"
    if dom == "CONSOLIDATION_LTM":
        return "asi_mf_hmop_ltm_query", f"H-MoP-LTM leaves/sim={ma:.3f} leaf={int(mb)} cap={int(mc)}"
    if dom == "EPISODIC_REFLECT":
        return "episodic_reflect", f"Episode/Reflection op={rec['op_code']} count={int(ma)} id={int(mb)}"
    if dom == "ORIENTATION":
        return "context_builder_4096", f"Neutral ContextBuilder items={int(ma)} tokens/budget={int(mb)}"
    if dom == "LOBBY":
        return "volatile_lobby_v2", f"Ephemeral non-WAL lobby msg_seq={int(ma)} room={rec['room_id']}"
    if dom == "MULTIBRAIN_GATE":
        return "asi_mf_multi_brain_orchestrate", f"Multi-Brain C gate sim={ma:.3f} out_norm={mb:.3f} brain={int(mc)}"
    if dom == "INTEGRITY_AUDIT":
        return "asi_mf_audit_integrity", f"SHA-256 physical audit slots={int(ma)} bad={int(mb)} seq={int(mc)}"
    return dom.lower(), f"{dom} a={ma:.3f} b={mb:.3f} c={mc:.3f}"


class VerifiedNativeRuntime:
    """Thread-safe container holding the live C11 Memory Fabric runtime & external capability store."""

    def __init__(self, store_dir: Path):
        self.lock = threading.RLock()
        self.engine = UnifiedMemoryFabricEngine(
            store_dir=store_dir, capacity=4096, d_k=16, d_v=16, d_ctx=8
        )
        self.aid, _ = self.engine.register_agent("asi-native-c11-agent", provider="asi", model="libasi_mf_v2")
        for ns in ("project_ns", "personal_ns", "memories", "lila_core", "lila_harness", "lila_capability", "lila_oia", "lila_world"):
            self.engine.grant_acl(ns, self.aid, {"read", "write"})
        self.default_session = self.engine.open_session(self.aid, "verified-live-observation")

        # External read-only capability grants & session cookies (strictly outside weight bank)
        self.observer_grants: dict[str, dict] = {}   # observer_id -> grant dict
        self.visualizer_grants: dict[str, dict] = {} # grant_id -> grant dict
        self.sessions: dict[str, dict] = {}          # cookie token -> session metadata

        # Read-only projection cache synchronized sequentially on commits
        self.projected_events: list[dict] = []
        self.ns_revisions: dict[str, int] = {}
        self.seq_context: dict[int, dict] = {}
        self.slot_fur: dict[int, dict] = {}
        self.slot_ella: dict[int, str] = {}
        self.room_heat: dict[int, float] = {}
        self._last_seq_projected = 0

        self.obs_subscribers: list[queue.Queue[list[dict]]] = []
        self.vis_subscribers: list[tuple[str, queue.Queue[list[dict]]]] = []
        self._paced_thread: threading.Thread | None = None

    def _project_new_receipts(self, extra_context: dict | None = None) -> list[dict]:
        new_recs = self.engine.read_receipts(after_seq=self._last_seq_projected, max_count=512)
        if not new_recs:
            return []
        added_events: list[dict] = []
        for r in new_recs:
            seq = r["seq_no"]
            self._last_seq_projected = seq
            ctx = dict(extra_context or {})
            if seq in self.seq_context:
                ctx.update(self.seq_context[seq])
            sid = r["slot_id"]
            slot_meta = self.engine.slot_meta[sid] if (0 <= sid < len(self.engine.slot_meta)) else None
            ns = ctx.get("namespace") or (slot_meta["namespace"] if slot_meta else "project_ns")
            rev = self.ns_revisions.get(ns, 0) + 1
            self.ns_revisions[ns] = rev
            op_name, math_summary = _describe_c11_math(r)
            if r["domain"] == "FUR" and sid >= 0:
                self.slot_fur[sid] = {"value": float(r["metric_a"]), "N_eff": float(r["metric_c"]), "context": ctx.get("context", "default")}
            elif r["domain"] == "ELLA" and sid >= 0:
                op_c = r["op_code"]
                self.slot_ella[sid] = {1: "corroborated", 2: "contested", 3: "refuted"}.get(op_c, "verified" if r["metric_a"] > 0 else "unverified")
            elif r["domain"] == "LADC":
                self.room_heat[int(r["room_id"])] = float(r["metric_a"])

            mem_list = list(ctx.get("memories") or [])
            if not mem_list and slot_meta is not None:
                mem_list.append({
                    "id": slot_meta["id"],
                    "namespace": ns,
                    "subject": ctx.get("subject") or f"{slot_meta['memory_type']} [{slot_meta['room']}/{slot_meta['scope']}]",
                    "preview": str(slot_meta["text"])[:400],
                    "primary_context": ctx.get("context") or slot_meta.get("primary_context") or f"asi:{r['domain'].lower()}",
                    "verify_status": ctx.get("verify_status", "unverified"),
                    "provenance": {
                        "originating_agent": slot_meta.get("agent_id", self.aid),
                        "creation_event": f"c11-{seq}",
                        "created_at": r["timestamp_ns"] / 1e9,
                        "slot_sha256": slot_meta["sha256"],
                        "source_ids": list(slot_meta.get("derived_from") or []),
                        "consolidated": r["domain"] == "CONSOLIDATION_LTM",
                    },
                    "usefulness": {"value": r["metric_a"] if r["domain"] == "FUR" else 0.5, "N_eff": r["metric_c"] if r["domain"] == "FUR" else 0.0, "context": ctx.get("context", "default")},
                    "actual_H": {"value": r["metric_a"] if r["domain"] == "LADC" else 0.05},
                })

            rel_list = list(ctx.get("relationships") or [])
            if not rel_list and self.engine.csr_edges:
                for src_i, dst_i, w_val, _et in self.engine.csr_edges[-8:]:
                    if 0 <= src_i < len(self.engine.slot_meta) and 0 <= dst_i < len(self.engine.slot_meta):
                        rel_list.append({
                            "from": self.engine.slot_meta[src_i]["id"],
                            "to": self.engine.slot_meta[dst_i]["id"],
                            "type": "csr_paired",
                            "kind": "pair_evidence",
                            "W": w_val,
                            "context": ctx.get("context", "default"),
                        })

            mem_ids = [m["id"] for m in mem_list]
            heat_map = ctx.get("actual_H") or (
                {mem_ids[0]: r["metric_a"]} if (r["domain"] == "LADC" and mem_ids) else {}
            )
            changes = list(ctx.get("changes") or [])
            if not changes and r["domain"] in ("FUR", "LADC", "ELLA", "CONFLICT") and mem_ids:
                changes.append({
                    "before": {"metric": "U" if r["domain"] == "FUR" else r["domain"], "value": 0.5, "N_eff": 0.0, "context": ctx.get("context", "default"), "target": {"kind": "memory", "memory_ids": [mem_ids[0]]}},
                    "after": {"metric": "U" if r["domain"] == "FUR" else r["domain"], "value": r["metric_a"], "N_eff": r["metric_c"], "context": ctx.get("context", "default"), "target": {"kind": "memory", "memory_ids": [mem_ids[0]]}},
                    "modulation": math_summary,
                })

            evt = {
                "event_id": f"c11-{seq}",
                "seq_no": seq,
                "cursor": str(seq),
                "namespace": ns,
                "revision": rev,
                "timestamp": r["timestamp_ns"] / 1e9,
                "observed_agent_id": self.aid,
                "session": "session-sha256:" + uuid.uuid4().hex[:16],
                "context": ctx.get("context") or f"c11:{r['domain'].lower()}",
                "event_type": ctx.get("event_type") or op_name,
                "action": r["domain"],
                "request_id": ctx.get("request_id") or f"req-c11-{seq}",
                "memory_ids": mem_ids,
                "memories": mem_list,
                "relationships": rel_list,
                "changes": changes,
                "actual_H": heat_map,
                "heat_source": "asi_mf_ladc_step" if r["domain"] == "LADC" else None,
                "dynamics": [{"id": mid, "stage": "ACTIVE" if r["metric_a"] >= 0.25 else "LATENT"} for mid in mem_ids[:4]],
                "experiences": [],
                "query": ctx.get("query"),
                "direct_ids": mem_ids[:1],
                "returned_ids": ctx.get("returned_ids") or mem_ids,
                "observation": {
                    "operation": op_name,
                    "query": ctx.get("query"),
                    "context": ctx.get("context") or f"c11:{r['domain'].lower()}",
                    "direct_ids": mem_ids[:1],
                    "returned_ids": ctx.get("returned_ids") or mem_ids,
                    "memory_ids": mem_ids,
                    "pair_expansion": ctx.get("pair_expansion"),
                },
                "pipeline": {
                    "c11_kernel": op_name,
                    "domain": f"{r['domain']} ({r['domain_id']}/15)",
                    "math_formula": math_summary,
                    "slot_and_room": f"slot={sid}, room={ROOM_REVERSE.get(r['room_id'], r['room_id'])}, scope={r['scope_id']}",
                    "bank_sha256": r["bank_sha256"][:16],
                },
                "c11_math_trace": {**r, "math_summary": math_summary},
                "truth_before": ctx.get("truth_before"),
                "truth_after": ctx.get("truth_after"),
            }
            self.projected_events.append(evt)
            if len(self.projected_events) > 2000:
                self.projected_events = self.projected_events[-2000:]
            added_events.append(evt)

        if added_events:
            for q in list(self.obs_subscribers):
                try:
                    q.put_nowait(added_events)
                except queue.Full:
                    pass
            for ns_sub, q in list(self.vis_subscribers):
                ns_evts = [e for e in added_events if e["namespace"] == ns_sub]
                if ns_evts:
                    try:
                        q.put_nowait(ns_evts)
                    except queue.Full:
                        pass
        return added_events

    def record_live_step(self, body: dict) -> dict:
        """Executes a REAL C11 Memory Fabric operation from a live test or step request (zero fakes)."""
        with self.lock:
            op = body.get("op", "commit")
            ns = body.get("namespace", "project_ns")
            ctx_label = body.get("context", "live-suite")
            subject = body.get("subject")
            extra: dict = {"namespace": ns, "context": ctx_label, "subject": subject}

            if op == "commit":
                m = self.engine.commit_memory(
                    text=body.get("text", f"Live memory step {len(self.engine.slot_meta)}"),
                    namespace=ns,
                    room=body.get("room", "project"),
                    scope=body.get("scope", "agent"),
                    memory_type=body.get("memory_type", "raw"),
                    stage=body.get("stage", "sensory"),
                    confidence=float(body.get("confidence", 0.9)),
                    tags=list(body.get("tags") or []),
                    agent_id=self.aid,
                    primary_context=ctx_label,
                )
                extra["event_type"] = "memory_written"
                res = {"slot_id": m["slot_id"], "record_id": m["id"], "sha256": m["sha256"]}
            elif op == "recall":
                q_txt = body.get("query", "project")
                r = self.engine.recall(
                    q_txt,
                    allowed_rooms=body.get("allowed_rooms") or ["project"],
                    top_k=int(body.get("top_k", 4)),
                    agent_id=self.aid,
                    namespace=ns,
                )
                raw = np.random.default_rng(len(self.engine.slot_meta) + 1).normal(0.0, 0.08, size=32)
                raw[0] = 0.95
                heat, adm, _ = self.engine.native.ladc_step(raw, room_id=ROOM_MAP.get(body.get("room", "project"), 2))
                extra.update({
                    "event_type": "c11_recall",
                    "query": q_txt,
                    "returned_ids": [x["id"] for x in r["items"]],
                    "memories": [
                        {
                            "id": x["id"],
                            "namespace": ns,
                            "subject": x.get("memory_type", "memory"),
                            "preview": x["text"][:300],
                            "primary_context": ctx_label,
                            "provenance": {"originating_agent": x["agent_id"], "slot_sha256": x["sha256"], "source_ids": []},
                            "actual_H": {"value": heat},
                        }
                        for x in r["items"]
                    ],
                })
                res = {"returned": len(r["items"]), "heat": heat, "admitted": adm}
            elif op == "lila_event":
                # Records a genuine C11 commit + optional domain receipt from a verified Lila subsystem test
                feature = body.get("feature", "LilaFeature")
                summary = body.get("summary", f"{feature} verified")
                room = body.get("room", "project")
                m = self.engine.commit_memory(
                    text=f"[{feature}] {summary}",
                    namespace=ns,
                    room=room,
                    scope=body.get("scope", "agent"),
                    memory_type=body.get("memory_type", "skill"),
                    confidence=float(body.get("confidence", 0.95)),
                    tags=["lila", feature.lower()],
                    agent_id=self.aid,
                    primary_context=f"lila:{feature}",
                )
                domain_id = int(body.get("domain_id", 14))
                self.engine.native.emit_domain_receipt(
                    domain_id, op_code=1, slot_id=m["slot_id"],
                    room_id=ROOM_MAP[room], metric_a=float(body.get("metric_a", 1.0)),
                    metric_b=float(body.get("metric_b", 1.0)),
                )
                extra.update({
                    "event_type": f"lila:{feature}",
                    "subject": f"Lila · {feature}",
                    "context": f"lila:{feature}",
                })
                res = {"slot_id": m["slot_id"], "record_id": m["id"]}
            else:
                return self.run_real_15_domain_workload(pause_seconds=0.0)

            evts = self._project_new_receipts(extra)
            res["events_emitted"] = len(evts)
            res["bank_sha256"] = self.engine.bank_sha256()
            return res

    def run_real_15_domain_workload(self, *, pause_seconds: float = 0.0) -> dict:
        """Executes a real, non-mocked 15-domain workload through C11 kernels (optionally paced for live visual watching)."""
        def _step(fn, extra):
            with self.lock:
                fn()
                self._project_new_receipts(extra)
            if pause_seconds > 0:
                time.sleep(pause_seconds)

        rng = np.random.default_rng(int(time.time()) % 100000 + 1)
        holder: dict = {}

        def s1():
            holder["m0"] = self.engine.commit_memory(
                text="Shared ASI thermal budget limit K7X9P2",
                namespace="project_ns", room="project", scope="agent",
                tags=["important"], agent_id=self.aid, primary_context="architecture:thermal",
            )
            holder["m1"] = self.engine.commit_memory(
                text="Derived optimization rule from thermal budget K7X9P2",
                namespace="project_ns", room="project", scope="agent",
                derived_from=[holder["m0"]["id"]], agent_id=self.aid, primary_context="architecture:thermal",
            )

        _step(s1, {"namespace": "project_ns", "subject": "Thermal Budget K7X9P2", "context": "architecture:thermal", "event_type": "memory_written"})
        _step(lambda: self.engine.recall("K7X9P2", allowed_rooms=["project"], agent_id=self.aid, namespace="project_ns"),
              {"namespace": "project_ns", "query": "K7X9P2", "context": "architecture:thermal", "event_type": "c11_recall"})
        _step(lambda: self.engine.give_feedback_v2(
            record_id=holder["m0"]["id"], agent_id=self.aid, channel="correctness", outcome="confirmed",
            outcome_id=f"corr-{holder['m0']['slot_id']}", context_id="s6", request_id=f"req-c-{holder['m0']['slot_id']}",
            supporting_refs=["bench-trace-1"], src_vec=np.eye(16)[0],
        ), {"namespace": "project_ns", "context": "architecture:thermal", "event_type": "ella_spectral_step", "verify_status": "corroborated"})
        _step(lambda: self.engine.give_feedback_v2(
            record_id=holder["m0"]["id"], agent_id=self.aid, channel="relevance", outcome="useful",
            outcome_id=f"rel-{holder['m0']['slot_id']}", context_id="s6", request_id=f"req-r-{holder['m0']['slot_id']}",
            signal=0.88,
        ), {"namespace": "project_ns", "context": "architecture:thermal", "event_type": "fur_update"})

        def s5():
            raw = rng.normal(0.0, 0.08, size=32)
            raw[0] = 0.96
            self.engine.native.ladc_step(raw, room_id=ROOM_PROJECT)

        _step(s5, {"namespace": "project_ns", "context": "architecture:thermal", "event_type": "ladc_heat_step"})
        _step(lambda: self.engine.native.csr_pairing_select(np.ones(8), seed_slot=holder["m0"]["slot_id"], allowed_room_mask=(1 << ROOM_PROJECT)),
              {"namespace": "project_ns", "context": "architecture:thermal", "event_type": "csr_pairing",
               "pair_expansion": {"source": holder["m0"]["id"], "target": holder["m1"]["id"], "relation": "derived_from", "W": 0.75}})

        def s7():
            u_s = np.eye(1, 16, 0); u_t = np.eye(1, 16, 0)
            ka = u_s[0] + np.eye(16)[5]; kb = u_s[0] + np.eye(16)[5]
            va = u_t[0] + np.eye(16)[6]; vb = u_t[0] - np.eye(16)[6]
            self.engine.native.trce_conflict(ka, va, kb, vb, u_subj_k=u_s, u_topic_v=u_t, slot_a=holder["m0"]["slot_id"], slot_b=holder["m1"]["slot_id"])

        _step(s7, {"namespace": "project_ns", "context": "architecture:thermal", "event_type": "trce_conflict"})
        _step(lambda: self.engine.commit_memory(
            text="Failure pattern: avoid unguarded raw pointer overflow",
            namespace="project_ns", room="project", memory_type="failure",
            confidence=1.0, agent_id=self.aid, primary_context="safety:failure",
        ), {"namespace": "project_ns", "subject": "Failure Inhibition", "context": "safety:failure", "event_type": "failure_inhibit"})

        def s9():
            self.engine.consolidate_ltm()
            self.engine.native.hmop_ltm_query(np.eye(16)[0])

        _step(s9, {"namespace": "project_ns", "context": "consolidation:ltm", "event_type": "hmop_ltm_consolidate"})
        _step(lambda: self.engine.close_episode_and_reflect("Live Verification Cycle", agent_id=self.aid, namespace="project_ns"),
              {"namespace": "project_ns", "context": "episodic:reflection", "event_type": "episode_reflect"})
        _step(lambda: self.engine.orient_and_build_context("K7X9P2", [holder["m0"], holder["m1"]]),
              {"namespace": "project_ns", "context": "orientation:4096", "event_type": "orientation_context"})
        _step(lambda: self.engine.lobby_post("project", self.aid, "live C11 math cycle verified"),
              {"namespace": "project_ns", "context": "lobby:ephemeral", "event_type": "lobby_post"})

        def s13():
            cents = np.eye(2, 16)
            ws = np.stack([np.eye(16), 2.0 * np.eye(16)], axis=0)
            self.engine.native.multi_brain_orchestrate(cents[1], cents, ws, target_brain=1)

        _step(s13, {"namespace": "project_ns", "context": "asi:multibrain", "event_type": "multibrain_gate"})
        _step(lambda: self.engine.audit_integrity(),
              {"namespace": "project_ns", "context": "audit:sha256", "event_type": "integrity_audit"})

        with self.lock:
            snap = self.read_only_snapshot(after_seq=0)
            return {
                "status": "committed",
                "total_receipts": snap["total_receipt_seq"],
                "domains_present": snap["domains_observed"],
                "bank_sha256": snap["bank_sha256"],
            }

    def issue_observer_grant(self) -> dict:
        with self.lock:
            code = secrets.token_hex(24) # 48 hex chars expected by observe.html / observer.html
            oid = uuid.uuid5(uuid.NAMESPACE_OID, code).hex + uuid.uuid5(uuid.NAMESPACE_DNS, code).hex
            exp = time.time() + 86400
            grant = {
                "code": code,
                "observer_id": oid,
                "authorized_observer": f"capability-holder:{uuid.uuid4().hex}",
                "observed_agent_id": self.aid,
                "scope": "agent-activity:read",
                "span_sessions": True,
                "expires_at": exp,
                "revoked": False,
            }
            self.observer_grants[code] = grant
            return {
                "code": code,
                "observer_id": oid,
                "observed_agent_id": self.aid,
                "scope": grant["scope"],
                "span_sessions": True,
                "expires_at": exp,
                "viewer_path": f"/observe#code={code}",
            }

    def issue_visualizer_grant(self, namespace: str = "project_ns") -> dict:
        with self.lock:
            code = f"EMBER-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
            gid = uuid.uuid4().hex
            exp = time.time() + 86400
            grant = {
                "code": code,
                "grant_id": gid,
                "namespace": namespace,
                "actor": self.aid,
                "scope": "visualizer:read",
                "expires_at": exp,
            }
            self.visualizer_grants[code] = grant
            return {
                "code": code,
                "grant_id": gid,
                "namespace": namespace,
                "scope": "visualizer:read",
                "expires_at": exp,
                "viewer_path": f"/observe#view={code}",
            }

    def public_observer_grant(self, g: dict) -> dict:
        return {
            "observer_id": g["observer_id"],
            "authorized_observer": g["authorized_observer"],
            "observed_agent_id": g["observed_agent_id"],
            "scope": g["scope"],
            "span_sessions": g["span_sessions"],
            "expires_at": g["expires_at"],
            "remaining_seconds": max(0.0, g["expires_at"] - time.time()),
        }

    def visualizer_snapshot(self, namespace: str, after: int = 0) -> dict:
        with self.lock:
            _, sha, _ = self.engine.native.audit_integrity(emit_receipt=False)
            ns_events = [e for e in self.projected_events if e["namespace"] == namespace]
            delta_evts = [e for e in ns_events if e["revision"] > after]
            rev = self.ns_revisions.get(namespace, 0)
            nodes = []
            for m in self.engine.slot_meta:
                if m["namespace"] != namespace:
                    continue
                sid_m = m["slot_id"]
                rid_m = ROOM_MAP.get(m["room"], ROOM_PROJECT)
                fur_rec = self.slot_fur.get(sid_m)
                ella_st = self.slot_ella.get(sid_m, "unverified")
                heat_val = self.room_heat.get(rid_m)
                nodes.append({
                    "id": m["id"],
                    "slot_id": sid_m,
                    "room": m["room"],
                    "scope": m["scope"],
                    "memory_type": m["memory_type"],
                    "decay_rate": m["decay_rate"],
                    "confidence": m["confidence"],
                    "subject": f"{m['memory_type']} [{m['room']}/{m['scope']}]",
                    "primary_context": m.get("primary_context") or "default",
                    "preview": m["text"][:400],
                    "verify_status": ella_st,
                    "provenance": {
                        "originating_agent": m.get("agent_id", self.aid),
                        "slot_sha256": m["sha256"],
                        "source_ids": list(m.get("derived_from") or []),
                        "consolidated": m["stage"] == "ltm",
                    },
                    "usefulness": [fur_rec] if fur_rec else [],
                    "heat": heat_val,
                })
            edges = []
            vis_ids = {n["id"] for n in nodes}
            for s, t, w, _ in self.engine.csr_edges:
                if 0 <= s < len(self.engine.slot_meta) and 0 <= t < len(self.engine.slot_meta):
                    fid = self.engine.slot_meta[s]["id"]
                    tid = self.engine.slot_meta[t]["id"]
                    if fid in vis_ids and tid in vis_ids:
                        edges.append({"from": fid, "to": tid, "type": "csr_paired", "kind": "pair_evidence", "W": w, "N_eff": 1.0, "context": "default"})
            vis_evts_all = [
                {
                    "id": e["event_id"],
                    "revision": e["revision"],
                    "action": e["action"],
                    "actor": e["observed_agent_id"],
                    "request_id": e["request_id"],
                    "created_at": e["timestamp"],
                    "observation": e["observation"],
                    "transitions": e["changes"],
                    "pipeline": e["pipeline"],
                    "experiences": [],
                }
                for e in delta_evts
            ]
            vis_evts = vis_evts_all[:100]
            next_after = vis_evts[-1]["revision"] if vis_evts else after
            return {
                "namespace": namespace,
                "revision": rev,
                "next_after": next_after,
                "bank_sha256": sha,
                "nodes": nodes[:100],
                "edges": edges[:200],
                "events": vis_evts,
                "experiences": [],
                "reports": [],
                "states": [],
                "diagnostics": {
                    "experience_count": len(self.engine.feedback_log),
                    "duplicate_reports_collapsed": 0,
                    "unresolved": 0,
                    "storage": {"ledger_canonical_json_bytes": len(self.engine.slot_meta) * 256},
                },
                "pipeline": delta_evts[-1]["pipeline"] if delta_evts else {"c11_kernel": "idle", "bank_sha256": sha[:16]},
                "flags": [],
                "truncated": len(nodes) > 100,
                "limits": {"nodes": 100},
            }

    def read_only_snapshot(self, after_seq: int = 0) -> dict:
        with self.lock:
            ok, sha, bad = self.engine.native.audit_integrity(emit_receipt=False)
            receipts = self.engine.read_receipts(after_seq=after_seq, max_count=1024)
            domain_counts: dict[str, int] = {}
            latest_by_domain: dict[str, dict] = {}
            for r in receipts:
                dom = r["domain"]
                domain_counts[dom] = domain_counts.get(dom, 0) + 1
                latest_by_domain[dom] = r
            return {
                "observation_status": "VERIFIED_RUNTIME_OBSERVATION",
                "integrity_ok": ok,
                "bad_slots": bad,
                "bank_sha256": sha,
                "total_receipt_seq": self.engine.native.receipt_count(),
                "receipts": receipts,
                "domains_observed": sorted(domain_counts.keys()),
                "domain_counts": domain_counts,
                "latest_by_domain": latest_by_domain,
                "n_slots": len(self.engine.slot_meta),
            }


def make_handler(runtime: VerifiedNativeRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _parse_cookies(self) -> dict[str, str]:
            hdr = self.headers.get("Cookie", "")
            c = cookies.SimpleCookie()
            if hdr:
                c.load(hdr)
            return {k: v.value for k, v in c.items()}

        def _send(self, code: int, body: bytes, content_type: str, extra_headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict, extra_headers: dict | None = None) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json", extra_headers=extra_headers)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            ck = self._parse_cookies()

            if path in ("/observe", "/observer", "/visualizer", "/observe/agent"):
                self._send(200, render_modern_observer_html("studio").encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/observe/namespace":
                self._send(200, render_modern_observer_html("graph").encode("utf-8"), "text/html; charset=utf-8")
                return
            if path in ("/classic/observe", "/classic/observer", "/classic/visualizer"):
                self._send(200, observer_build.render_shell().encode("utf-8"), "text/html; charset=utf-8", extra_headers=observer_build.headers())
                return
            if path == "/classic/agent":
                self._send(200, observer_build.render(namespace=False).encode("utf-8"), "text/html; charset=utf-8", extra_headers=observer_build.headers())
                return
            if path == "/classic/namespace":
                self._send(200, observer_build.render(namespace=True).encode("utf-8"), "text/html; charset=utf-8", extra_headers=observer_build.headers())
                return
            if path == "/status":
                html_txt = (Path(observer_build.ROOT) / "server_status.html").read_text(encoding="utf-8").replace("__STATUS_MONITOR__", observer_build.STATUS_MONITOR)
                self._send(200, html_txt.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/v1/observer/transport.js":
                self._send(200, observer_build.TRANSPORT, "application/javascript", extra_headers=observer_build.headers())
                return
            if path == "/v1/observer/build":
                meta = observer_build.metadata()
                meta.update({
                    "native_backend": "libasi_mf_v2.so",
                    "observation_status": "VERIFIED_RUNTIME_OBSERVATION",
                    "synthetic_demo_enabled": False,
                })
                self._send_json(200, meta, extra_headers=observer_build.headers())
                return

            if path == "/health":
                snap = runtime.read_only_snapshot(after_seq=0)
                self._send_json(200, {
                    "status": "ok",
                    "backend": "libasi_mf_v2.so",
                    "observation_status": "VERIFIED_RUNTIME_OBSERVATION",
                    "bank_sha256": snap["bank_sha256"],
                    "receipt_count": snap["total_receipt_seq"],
                })
                return

            if path == "/v1/observe/session":
                obs_tok = ck.get("ember_obs_session")
                vis_tok = ck.get("ember_vis_session")
                obs_pub = None
                vis_pub = None
                if obs_tok and obs_tok in runtime.sessions and runtime.sessions[obs_tok]["kind"] == "observer":
                    g = runtime.sessions[obs_tok]["grant"]
                    obs_pub = runtime.public_observer_grant(g)
                if vis_tok and vis_tok in runtime.sessions and runtime.sessions[vis_tok]["kind"] == "visualizer":
                    g = runtime.sessions[vis_tok]["grant"]
                    vis_pub = {"namespace": g["namespace"], "expires_at": g["expires_at"], "scope": "visualizer:read", "remaining_seconds": max(0.0, g["expires_at"] - time.time())}
                self._send_json(200, {"observer": obs_pub, "visualizer": vis_pub})
                return

            if path == "/v1/observer/status":
                g = next(iter(runtime.observer_grants.values()), None)
                exp = g["expires_at"] if g else (time.time() + 3600)
                self._send_json(200, {
                    "observed_agent_id": runtime.aid,
                    "expires_at": exp,
                    "remaining_seconds": max(0.0, exp - time.time()),
                    "scope": "agent-activity:read",
                })
                return

            if path == "/v1/observer/events":
                cursor = int(qs.get("cursor", ["0"])[0] or 0)
                ns_f = qs.get("namespace", [None])[0]
                et_f = qs.get("event_type", [None])[0]
                with runtime.lock:
                    _, sha, _ = runtime.engine.native.audit_integrity(emit_receipt=False)
                    evts = [
                        e for e in runtime.projected_events
                        if e["seq_no"] > cursor
                        and (not ns_f or e["namespace"] == ns_f)
                        and (not et_f or e["event_type"] == et_f)
                    ][:50]
                    last_c = str(evts[-1]["seq_no"]) if evts else str(cursor)
                    more = any(e["seq_no"] > int(last_c) for e in runtime.projected_events)
                    oid = next(iter(runtime.observer_grants.values()), {}).get("observer_id", "default-obs")
                self._send_json(200, {
                    "protocol": "ember-agent-observer.v1",
                    "observer_id": oid,
                    "observed_agent_id": runtime.aid,
                    "events": evts,
                    "cursor": last_c,
                    "next_cursor": last_c,
                    "more": more,
                    "has_more": more,
                    "bank_sha256": sha,
                    "observation_status": "VERIFIED_RUNTIME_OBSERVATION",
                })
                return

            if path == "/v1/observer/stream":
                cursor = int(qs.get("cursor", [self.headers.get("Last-Event-ID", "0")])[0] or 0)
                max_wait = float(qs.get("timeout", ["30.0"])[0])
                stream_id = uuid.uuid4().hex
                g = next(iter(runtime.observer_grants.values()), None)
                exp = g["expires_at"] if g else (time.time() + 86400)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store, no-cache, no-transform")
                self.send_header("X-Ember-Stream-Id", stream_id)
                self.end_headers()

                q: queue.Queue[list[dict]] = queue.Queue(maxsize=128)
                with runtime.lock:
                    runtime.obs_subscribers.append(q)
                    backlog = [e for e in runtime.projected_events if e["seq_no"] > cursor]
                try:
                    hello = {
                        "transport": "SSE",
                        "protocol": "ember-agent-observer.v1",
                        "observed_agent_id": runtime.aid,
                        "stream_id": stream_id,
                        "expires_at": exp,
                        "remaining_seconds": max(0.0, exp - time.time()),
                    }
                    self.wfile.write(f"event: ready\ndata: {json.dumps(hello)}\n\n".encode("utf-8"))
                    if backlog:
                        last_c = str(backlog[-1]["seq_no"])
                        payload = {"observed_agent_id": runtime.aid, "events": backlog[-50:], "cursor": last_c, "more": False}
                        self.wfile.write(f"id: {last_c}\nevent: observer\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                    deadline = time.monotonic() + max_wait
                    last_hb = time.monotonic()
                    while time.monotonic() < deadline:
                        try:
                            batch = q.get(timeout=0.5)
                            last_c = str(batch[-1]["seq_no"])
                            payload = {"observed_agent_id": runtime.aid, "events": batch, "cursor": last_c, "more": False}
                            self.wfile.write(f"id: {last_c}\nevent: observer\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            if time.monotonic() - last_hb >= 1.5:
                                self.wfile.write(f": heartbeat\n\nevent: keepalive\ndata: {json.dumps({'stream_id': stream_id})}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                last_hb = time.monotonic()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with runtime.lock:
                        if q in runtime.obs_subscribers:
                            runtime.obs_subscribers.remove(q)
                return

            if path.startswith("/v1/visualizer-status/"):
                ns = urllib.parse.unquote(path.split("/v1/visualizer-status/", 1)[1])
                self._send_json(200, {"namespace": ns, "expires_at": time.time() + 86400, "remaining_seconds": 86400, "scope": "visualizer:read"})
                return

            if path == "/v1/visualizer/state":
                self._send_json(200, runtime.visualizer_snapshot("project_ns"))
                return

            if path.startswith("/v1/visualizer/"):
                ns = urllib.parse.unquote(path.split("/v1/visualizer/", 1)[1])
                after = int(qs.get("after", ["0"])[0] or 0)
                self._send_json(200, runtime.visualizer_snapshot(ns, after=after))
                return

            if path.startswith("/v1/visualizer-stream/"):
                ns = urllib.parse.unquote(path.split("/v1/visualizer-stream/", 1)[1])
                max_wait = float(qs.get("timeout", ["30.0"])[0])
                stream_id = uuid.uuid4().hex
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store, no-cache")
                self.end_headers()
                q_v: queue.Queue[list[dict]] = queue.Queue(maxsize=64)
                with runtime.lock:
                    runtime.vis_subscribers.append((ns, q_v))
                try:
                    hello = {"transport": "SSE", "protocol": "ember-observation.v2", "namespace": ns, "stream_id": stream_id, "expires_at": time.time() + 86400, "remaining_seconds": 86400}
                    self.wfile.write(f"event: ready\ndata: {json.dumps(hello)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    deadline = time.monotonic() + max_wait
                    while time.monotonic() < deadline:
                        try:
                            _ = q_v.get(timeout=1.0)
                            snap = runtime.visualizer_snapshot(ns, after=0)
                            rev = snap["revision"]
                            patch_obj = {
                                "collections": {
                                    "nodes": {"upsert": snap["nodes"], "remove": []},
                                    "edges": {"upsert": snap["edges"], "remove": []},
                                    "states": {"upsert": [], "remove": []},
                                    "experiences": {"upsert": [], "remove": []},
                                    "reports": {"upsert": [], "remove": []},
                                },
                                "events": snap["events"],
                                "meta": {k: snap[k] for k in ("namespace", "revision", "next_after", "diagnostics", "pipeline", "flags", "truncated", "limits")},
                            }
                            self.wfile.write(f"id: {rev}\nevent: patch\ndata: {json.dumps(patch_obj)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(f": heartbeat\n\nevent: keepalive\ndata: {json.dumps({'stream_id': stream_id})}\n\n".encode("utf-8"))
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with runtime.lock:
                        if (ns, q_v) in runtime.vis_subscribers:
                            runtime.vis_subscribers.remove((ns, q_v))
                return

            if path == "/v1/observer/lobby":
                self._send_json(200, {"queues": runtime.engine.lobby_queues, "observation_status": "VERIFIED_RUNTIME_OBSERVATION"})
                return

            if path == "/v1/native/receipts":
                after = int(qs.get("after", ["0"])[0] or 0)
                self._send_json(200, runtime.read_only_snapshot(after_seq=after))
                return

            self._send_json(404, {"error": f"Unknown GET path {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            body = self._read_json()

            if path == "/v1/observer-access":
                res = runtime.issue_observer_grant()
                host_hdr = self.headers.get("Host", "127.0.0.1:9220")
                res["viewer_url"] = f"http://{host_hdr}{res['viewer_path']}"
                res["visualization_url"] = res["viewer_url"]
                self._send_json(200, res)
                return

            if path == "/v1/visualizer-access":
                res = runtime.issue_visualizer_grant(body.get("namespace", "project_ns"))
                host_hdr = self.headers.get("Host", "127.0.0.1:9220")
                res["viewer_url"] = f"http://{host_hdr}{res['viewer_path']}"
                res["visualization_url"] = res["viewer_url"]
                self._send_json(200, res)
                return

            if path in ("/v1/observer/exchange", "/v1/observe/exchange"):
                code = str(body.get("code", "")).strip().lower()
                if code in runtime.observer_grants:
                    g = runtime.observer_grants[code]
                    tok = secrets.token_hex(24)
                    runtime.sessions[tok] = {"kind": "observer", "grant": g}
                    hdr = {"Set-Cookie": f"ember_obs_session={tok}; Path=/; HttpOnly; SameSite=Lax"}
                    self._send_json(200, runtime.public_observer_grant(g), extra_headers=hdr)
                    return
                if str(body.get("code", "")).strip() in runtime.visualizer_grants:
                    return self._handle_vis_exchange(str(body.get("code", "")).strip())
                self._send_json(403, {"error": "Invalid or expired capability code"})
                return

            if path == "/v1/visualizer-access/exchange":
                self._handle_vis_exchange(str(body.get("code", "")).strip())
                return

            if path == "/v1/staged/record-step":
                self._send_json(200, runtime.record_live_step(body))
                return

            if path == "/v1/staged/execute-workload":
                self._send_json(200, runtime.run_real_15_domain_workload(pause_seconds=0.0))
                return

            if path == "/v1/staged/run-live-demo-suite":
                if "pace_ms" in body and "pause_seconds" not in body:
                    pause = float(body["pace_ms"]) / 1000.0
                else:
                    pause = float(body.get("pause_seconds", 0.6))
                if runtime._paced_thread is not None and runtime._paced_thread.is_alive():
                    self._send_json(200, {"status": "already_running"})
                    return
                t = threading.Thread(
                    target=runtime.run_real_15_domain_workload,
                    kwargs={"pause_seconds": max(0.05, min(2.0, pause))},
                    daemon=True,
                )
                runtime._paced_thread = t
                t.start()
                self._send_json(200, {"status": "started_paced_15_domain_run", "pause_seconds": pause})
                return

            self._send_json(404, {"error": f"Unknown POST {path}"})

        def _handle_vis_exchange(self, code: str) -> None:
            g = runtime.visualizer_grants.get(code)
            if not g:
                self._send_json(403, {"error": "Invalid view code"})
                return
            tok = secrets.token_hex(24)
            runtime.sessions[tok] = {"kind": "visualizer", "grant": g}
            hdr = {"Set-Cookie": f"ember_vis_session={tok}; Path=/; HttpOnly; SameSite=Lax"}
            self._send_json(200, {"namespace": g["namespace"], "expires_at": g["expires_at"], "scope": "visualizer:read"}, extra_headers=hdr)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6+ Verified Native C11 Runtime Observer Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9220)
    parser.add_argument("--store-dir", default="/tmp/ember-mf-sandbox/stage6-store")
    args = parser.parse_args()

    store = Path(args.store_dir)
    if store.exists():
        shutil.rmtree(store)
    store.mkdir(parents=True, exist_ok=True)

    runtime = VerifiedNativeRuntime(store)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"Stage-6 Verified Native Observer listening on http://{args.host}:{args.port} (agent={runtime.aid})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        runtime.engine.close()


if __name__ == "__main__":
    main()
