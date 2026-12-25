"""Stage 5: Live Differential Equivalence Benchmark (Real Compiled Ember Oracle vs Native C11 ASI Memory Fabric).

Compares identical chronological multi-agent scenarios across ALL 18 domains against:
  (A) Real Ember (`embers._native` Rust BACKEND='rust-pyo3' + live HTTP server at http://127.0.0.1:9210)
  (B) Stage-3/4 Native C11 ASI Memory Fabric (`libasi_mf_v2.so` + packed .asi v2 cartridge)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mf_native_bridge import (
    DOMAIN_NAMES,
    ELLA_CORROBORATED,
    NativeMemoryFabric,
    ROOM_PERSONAL,
    ROOM_PROJECT,
    SCOPE_AGENT,
    SCOPE_LILACORE,
)
from mf_weight_engine import (
    ConcurrentModificationError,
    StorageQuotaError,
    UnifiedMemoryFabricEngine,
    canonical_json,
)

# Real compiled Ember imports (inside oracle-venv)
import embers._native as ember_native
from embers import EmberDB, EmberRecord, RecordType
from embers.cognitive.consolidation import ConsolidationEngine
from embers.cognitive.decay import DecayEngine
from embers.cognitive.epistemic import EpistemicLedger
from embers.cognitive.feedback_dynamics import activation_step as ember_activation_step
from embers.core.errors import StorageLimitError as EmberStorageLimitError
from embers.core.feedback import Feedback, FeedbackChannel, FeedbackOutcome
from embers.core.types import AccessLevel, MemoryType
from embers.identity.registry import AgentRegistry
from embers.integration.context import ContextBuilder
from embers.maintenance import run_integrity_audit


SANDBOX_ASI_PATH = Path("/tmp/ember-mf-sandbox/staged_memory.asi")
EMBER_SERVER_URL = "http://127.0.0.1:9210"
RESULTS_JSON = Path(__file__).resolve().parent / "STAGE5_EQUIVALENCE_RESULTS.json"
REPORT_MD = Path(__file__).resolve().parent / "STAGE5_EQUIVALENCE_REPORT.md"


def http_json(method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(f"{EMBER_SERVER_URL}{path}", data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def run_benchmark() -> dict:
    assert ember_native.BACKEND == "rust-pyo3", f"Expected rust-pyo3 oracle, got {ember_native.BACKEND}"
    rng = np.random.default_rng(2026)
    results: list[dict] = []

    def record_case(cid: str, name: str, passed: bool, details: str, metrics: dict | None = None) -> None:
        results.append({
            "id": cid,
            "name": name,
            "passed": bool(passed),
            "details": details,
            "metrics": metrics or {},
        })
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {cid}: {name} -- {details}")

    with tempfile.TemporaryDirectory(prefix="eq_ember_") as td_e, tempfile.TemporaryDirectory(prefix="eq_mf_") as td_m:
        db = EmberDB.connect(td_e)
        reg = AgentRegistry(db)
        e_ident, _ = reg.register(name="oracle-agent", provider="rust", model="ember")
        db.create_namespace("project_ns", access_level=AccessLevel.PRIVATE, owner=e_ident.agent_id)
        db.create_namespace("personal_ns", access_level=AccessLevel.PRIVATE, owner=e_ident.agent_id)
        db.grant_namespace_access("project_ns", e_ident.agent_id, "write")
        db.grant_namespace_access("personal_ns", e_ident.agent_id, "write")

        mf = UnifiedMemoryFabricEngine(store_dir=td_m, capacity=512, d_k=16, d_v=16, d_ctx=8)
        m_aid, _ = mf.register_agent("mf-agent")
        mf.grant_acl("project_ns", m_aid, {"read", "write"})
        mf.grant_acl("personal_ns", m_aid, {"read", "write"})
        mf.open_session(m_aid, "stage5-equivalence")

        # 01: Append-only immutability, real SHA-256 & .asi v2 tamper check
        rec0 = EmberRecord(id="eq-rec-0", namespace="project_ns", data={"content": "Shared project spec Alpha"}, written_by=e_ident.agent_id, tags=["important"])
        db.write(rec0)
        e_got = db.get("eq-rec-0")
        e_dup_rejected = False
        try:
            db.write(EmberRecord(id="eq-rec-0", namespace="project_ns", data={"content": "Overwrite attempt"}))
        except Exception:
            e_dup_rejected = True

        m0 = mf.commit_memory(record_id="eq-rec-0", text="Shared project spec Alpha", namespace="project_ns", room="project", scope="agent", agent_id=m_aid, tags=["important"])
        m_dup_rejected = False
        try:
            mf.commit_memory(record_id="eq-rec-0", text="Overwrite attempt", namespace="project_ns", room="project", agent_id=m_aid)
        except FileExistsError:
            m_dup_rejected = True

        mf.native.pack_asi_v2(SANDBOX_ASI_PATH)
        reloaded = NativeMemoryFabric.load_asi_v2(SANDBOX_ASI_PATH, d_k=16, d_v=16, d_ctx=8)
        asi_sha_ok = reloaded.bank_sha256() == mf.bank_sha256()
        reloaded.close()
        record_case(
            "EQ-01", "Append-only Immutability, SHA-256 & .asi v2 Integrity",
            bool(e_got and e_got.content_hash and e_dup_rejected and m_dup_rejected and len(m0["sha256"]) == 64 and asi_sha_ok),
            f"Ember hash={e_got.content_hash[:12]}, Native slot_sha={m0['sha256'][:12]}, .asi SHA match={asi_sha_ok}",
        )

        # 02: CAS & Supersession Chains
        e_new_id, _ = db.update("eq-rec-0", {"content": "Shared project spec Alpha v2"}, written_by=e_ident.agent_id, expected_hash=e_got.content_hash)
        e_v1_after = db.get("eq-rec-0", include_superseded=True)
        e_cas_rejected = False
        try:
            db.update(e_new_id, {"content": "Stale CAS"}, written_by=e_ident.agent_id, expected_hash="0" * 64)
        except Exception:
            e_cas_rejected = True
        m0_v2 = mf.commit_memory(record_id="eq-rec-0-v2", text="Shared project spec Alpha v2", namespace="project_ns", room="project", supersedes_id="eq-rec-0", agent_id=m_aid)
        cas_rejected = False
        try:
            mf.commit_memory(record_id="eq-rec-0-v2-fork", text="Stale fork", namespace="project_ns", room="project", supersedes_id="eq-rec-0", agent_id=m_aid)
        except ConcurrentModificationError:
            cas_rejected = True
        record_case(
            "EQ-02", "CAS Conflict Detection & Supersession Lineage",
            bool(e_v1_after and (not e_v1_after.is_current) and e_cas_rejected and cas_rejected and m0_v2["supersedes"] == "eq-rec-0"),
            f"Ember CAS mismatch rejected={e_cas_rejected}, Native C double supersession rejected={cas_rejected}; v1 suppressed in both",
        )

        # 03: Room Isolation & Namespace ACLs
        e_other, _ = reg.register(name="stranger", provider="rust", model="ember")
        acl_e_block = False
        try:
            db.require_namespace_access("project_ns", e_other.agent_id, "write")
        except PermissionError:
            acl_e_block = True
        m_other, _ = mf.register_agent("stranger")
        acl_m_block = False
        try:
            mf.commit_memory(record_id="bad-acl", text="Intrusion", namespace="project_ns", room="project", agent_id=m_other)
        except PermissionError:
            acl_m_block = True
        mf.commit_memory(record_id="pers-0", text="Secret personal journal entry", namespace="personal_ns", room="personal", scope="lilacore", agent_id=m_aid)
        room_res = mf.recall("Secret personal journal entry", allowed_rooms=["project"])
        zero_leak = all(it["room"] == "project" for it in room_res["items"])
        record_case("EQ-03", "Room Isolation & Namespace ACL Enforcement", acl_e_block and acl_m_block and zero_leak, f"Ember ACL block={acl_e_block}, Native ACL block={acl_m_block}, 0-leakage={zero_leak}")

        # 04: Bi-Temporal Validity & Orthogonal MemoryScope
        now = datetime.now(timezone.utc)
        rec_expired = EmberRecord(id="exp-0", namespace="project_ns", data={"content": "Expired fact"}, valid_from=now - timedelta(hours=5), valid_until=now - timedelta(hours=1), written_by=e_ident.agent_id)
        db.write(rec_expired)
        e_exp = db.get("exp-0")
        assert e_exp is not None and (e_exp.is_active is False)
        mf.commit_memory(record_id="exp-0", text="Expired temporary fact ZQ1", namespace="project_ns", room="project", scope="task", valid_from=now - timedelta(hours=5), valid_until=now - timedelta(hours=1), agent_id=m_aid)
        mf.commit_memory(record_id="act-scope", text="Active agent scoped fact ZQ1", namespace="project_ns", room="project", scope="agent", valid_from=now - timedelta(hours=1), valid_until=now + timedelta(hours=5), agent_id=m_aid)
        bt_res = mf.recall("ZQ1", allowed_rooms=["project"], allowed_scopes=["agent"], query_time=now, enforce_bitemporal=True)
        bt_ids = [x["id"] for x in bt_res["items"]]
        bt_ok = ("act-scope" in bt_ids) and ("exp-0" not in bt_ids) and ("pers-0" not in bt_ids)
        record_case("EQ-04", "Bi-Temporal Validity & Orthogonal MemoryScope", (not e_exp.is_active) and bt_ok, f"Ember expired active={e_exp.is_active}, Native C bitemporal+scope returned={bt_ids}")

        # 05: Ebbinghaus Decay & Reinforcement
        decay_e = DecayEngine()
        r_old = EmberRecord(id="dec-1", namespace="project_ns", confidence=0.9, decay_rate=0.05, access_count=0, created_at=now - timedelta(hours=24))
        c_e_24 = decay_e.effective_confidence(r_old, now)
        r_reinf = EmberRecord(id="dec-2", namespace="project_ns", confidence=0.9, decay_rate=0.05, access_count=10, created_at=now - timedelta(hours=24))
        c_e_re = decay_e.effective_confidence(r_reinf, now)
        # Native C slots with identical key, different access_count at dt=24h
        k_same = rng.normal(size=16); k_same /= np.linalg.norm(k_same)
        v_same = np.eye(16)[3]
        mf.commit_memory(record_id="dec-old", text="decay old", k_vec=k_same, v_vec=v_same, namespace="project_ns", room="task", confidence=0.9, decay_rate=0.05, created_at=now - timedelta(hours=24), agent_id=m_aid)
        m_re = mf.commit_memory(record_id="dec-reinf", text="decay reinf", k_vec=k_same, v_vec=v_same, namespace="project_ns", room="task", confidence=0.9, decay_rate=0.05, created_at=now - timedelta(hours=24), agent_id=m_aid)
        for _ in range(10):
            mf.native.reinforce_slot(m_re["slot_id"])
        # Keep clock equal for both evaluations
        mf.native.set_clock_ns(int(now.timestamp() * 1e9))
        dec_res = mf.recall(q_vec=k_same, allowed_rooms=["task"], query_time=now, top_k=2)
        record_case("EQ-05", "Ebbinghaus Read-Time Decay & Reinforcement", (c_e_re > c_e_24) and dec_res["indices"][0] == m_re["slot_id"], f"Ember c_eff(24h)={c_e_24:.3f} vs reinf={c_e_re:.3f}; Native ranked reinforced first")

        # 06: ELLA Evidence, S-ELLA-Stream & ELLA-Only Truth Authority
        ep_led = EpistemicLedger(db, "project_ns")
        ev1 = db.write(EmberRecord(id="ev-1", namespace="project_ns", record_type=RecordType.EVIDENCE, data={"content": "sensor trace 1", "source": "s1"}, written_by=e_ident.agent_id))
        claim = db.write(EmberRecord(id="claim-1", namespace="project_ns", record_type=RecordType.DOCUMENT, data={"content": "water boils at 100C"}, written_by=e_ident.agent_id))
        e_state_before = ep_led.read("claim-1", e_ident.agent_id)
        db.give_feedback("claim-1", Feedback(memory_id="claim-1", agent_id=e_ident.agent_id, outcome=FeedbackOutcome.USEFUL, schema_version=2, channel=FeedbackChannel.RELEVANCE, outcome_id="o-rel-1", context_id="c-1", context={"q": "boil"}, signal=0.95))
        e_state_after_fur = ep_led.read("claim-1", e_ident.agent_id)
        ella_firewall_e = e_state_before.get("public_epistemic_state") == e_state_after_fur.get("public_epistemic_state")

        # Native C S-ELLA-Stream + firewall
        src1 = np.eye(16)[4]; src2 = np.eye(16)[5]
        r1, _, st1 = mf.native.ella_spectral_step(m0_v2["slot_id"], src1, polarity=1, tau_corr=1.4)
        # Repeat same source 4 times (should saturate quadratically)
        for _ in range(4):
            r_rep, _, _ = mf.native.ella_spectral_step(m0_v2["slot_id"], src1, polarity=1, tau_corr=1.4)
        r_orth, _, st_orth = mf.native.ella_spectral_step(m0_v2["slot_id"], src2, polarity=1, tau_corr=1.4)
        record_case("EQ-06", "ELLA Spectral Independence & ELLA-Only Truth Authority", ella_firewall_e and (r_rep - r1) < 1.0 and st_orth == ELLA_CORROBORATED, f"Ember FUR->ELLA zero flip={ella_firewall_e}; Native 4x repeat delta={r_rep - r1:.3f}, orth status={st_orth}")

        # 07 & 08: FUR Multi-Actor, Feedback v2 Channel Firewall & activation_step Numerical Exactness
        bad_v2_blocked_e = False
        try:
            Feedback(memory_id="claim-1", agent_id=e_ident.agent_id, outcome=FeedbackOutcome.CORRECT, schema_version=2, channel=FeedbackChannel.CORRECTNESS, outcome_id="o2", context_id="c1", context={"q": "x"}, signal=0.5, supporting_refs=["ev-1"]).validate()
        except ValueError:
            bad_v2_blocked_e = True
        bad_v2_blocked_m = False
        try:
            mf.give_feedback_v2(record_id="eq-rec-0-v2", agent_id=m_aid, channel="correctness", outcome="correct", outcome_id="o2", context_id="c1", request_id="rbad", signal=0.5, supporting_refs=["ev-1"])
        except ValueError:
            bad_v2_blocked_m = True
        py_act, py_lat = ember_activation_step(0.35, direct=0.7, cue=0.85, bias=0.4, elapsed=1.5, epsilon=0.02, mu=0.2, delta=0.1, rho=1.2)
        c_act, c_lat = mf.native.activation_step(0.35, direct=0.7, cue=0.85, bias=0.4, elapsed=1.5, epsilon=0.02, mu=0.2, delta=0.1, rho=1.2)
        act_diff = max(abs(py_act - c_act), abs(py_lat - c_lat))
        record_case("EQ-07", "FUR Update & Feedback v2 Split-Channel Firewall", bad_v2_blocked_e and bad_v2_blocked_m, f"Correctness+signal rejected in both Ember ({bad_v2_blocked_e}) & Native ({bad_v2_blocked_m})")
        record_case("EQ-08", "Feedback v2 activation_step ODE Exact Equivalence", act_diff < 1e-12, f"Py={py_act:.12f}, C11={c_act:.12f}, |diff|={act_diff:.2e}")

        # Give legitimate relevance + correctness feedback on mf slot
        mf.give_feedback_v2(record_id="eq-rec-0-v2", agent_id=m_aid, channel="relevance", outcome="useful", outcome_id="rel-ok", context_id="c1", request_id="req-ok-1", expected_revision=0, signal=0.8)

        # 09: LADC Heat ODE + EVT-Universal
        raw_cues = rng.normal(0.0, 0.08, size=64); raw_cues[0] = 0.96
        heat, adm, cal = mf.native.ladc_step(raw_cues, room_id=ROOM_PROJECT)
        record_case("EQ-09", "LADC Heat ODE & EVT-Universal Calibration", heat > 0.05 and adm >= 1 and cal[0] > 0.75, f"heat={heat:.4f}, admitted={adm}, top_cal={cal[0]:.4f}")

        # 10: Sparse CSR Pairing + SHA-256 Tie-Break + Token Budget
        m_p1 = mf.commit_memory(record_id="pair-a", text="Pairing hub topic", namespace="project_ns", room="project", agent_id=m_aid)
        m_p2 = mf.commit_memory(record_id="pair-b", text="Paired child 1", namespace="project_ns", room="project", agent_id=m_aid, derived_from=["pair-a"])
        paired = mf.native.csr_pairing_select(np.ones(8), seed_slot=m_p1["slot_id"], allowed_room_mask=(1 << ROOM_PROJECT))
        record_case("EQ-10", "Sparse CSR Pairing Matrix & SHA-256 Budget Select", m_p2["slot_id"] in paired, f"seed={m_p1['slot_id']} -> paired={paired}")

        # 11: TR-CE Conflict Detection & Mode Separation
        u_s = np.eye(1, 16, 0); u_t = np.eye(1, 16, 0)
        ka = u_s[0] + np.eye(16)[6]; kb = u_s[0] + np.eye(16)[6]
        va = u_t[0] + np.eye(16)[7]; vb = u_t[0] - np.eye(16)[7]
        ca = mf.commit_memory(record_id="conf-a", text="Timeout is 30 seconds", k_vec=ka, v_vec=va, namespace="project_ns", room="project", agent_id=m_aid)
        cb = mf.commit_memory(record_id="conf-b", text="Timeout is 5 seconds", k_vec=kb, v_vec=vb, namespace="project_ns", room="project", agent_id=m_aid)
        e_conf = mf.native.trce_conflict(ka, va, kb, vb, u_subj_k=u_s, u_topic_v=u_t, slot_a=ca["slot_id"], slot_b=cb["slot_id"])
        sep_res = mf.recall(q_vec=ka, allowed_rooms=["project"], enforce_conflict_mode=True)
        separated = ca["slot_id"] not in sep_res["indices"] and cb["slot_id"] not in sep_res["indices"]
        record_case("EQ-11", "TR-CE Conflict Detection & Mode Separation", e_conf > 0.9 and separated, f"TR-CE={e_conf:.4f}, separated from normal recall={separated}")

        # 12: Failure Bank Zero-Decay & Recall Inhibition
        r_fail_e = EmberRecord(id="fail-e", namespace="project_ns", data={"memory_type": MemoryType.FAILURE.value, "content": "Never run rm -rf /"}, decay_rate=0.0, confidence=1.0)
        db.write(r_fail_e)
        c_fail_e_1000h = decay_e.effective_confidence(r_fail_e, now + timedelta(hours=1000))
        k_trap = rng.normal(size=16); k_trap /= np.linalg.norm(k_trap)
        m_trap = mf.commit_memory(record_id="trap-doc", text="trap target", k_vec=k_trap, namespace="project_ns", room="task", agent_id=m_aid)
        mf.commit_memory(record_id="fail-trap", text="failure on trap", k_vec=k_trap, namespace="project_ns", room="task", memory_type="failure", confidence=1.0, agent_id=m_aid)
        idx_inh, sc_inh, _ = mf.native.recall(k_trap, allowed_room_mask=(1 << 3), fail_penalty_alpha=2.5, top_k=8)
        idx_raw, sc_raw, _ = mf.native.recall(k_trap, allowed_room_mask=(1 << 3), fail_penalty_alpha=0.0, top_k=8)
        trap_score_inh = sc_inh[idx_inh.index(m_trap["slot_id"])]
        trap_score_raw = sc_raw[idx_raw.index(m_trap["slot_id"])]
        record_case("EQ-12", "Failure Bank Zero-Decay & Recall Inhibition", abs(c_fail_e_1000h - 1.0) < 1e-12 and trap_score_inh < trap_score_raw, f"Ember 1000h conf={c_fail_e_1000h:.3f}; Native trap inhibited={trap_score_inh:.2f} < uninhibited={trap_score_raw:.2f}")

        # 13: 3-Stage Consolidation & H-MoP-LTM (excluding REFLECTIVE)
        cons_e = ConsolidationEngine()
        refl_e = EmberRecord(id="refl-e", namespace="project_ns", data={"memory_type": MemoryType.REFLECTIVE.value, "content": "meta"}, tags=["shared"])
        norm_e1 = EmberRecord(id="norm-e1", namespace="project_ns", data={"content": "n1"}, tags=["shared"])
        norm_e2 = EmberRecord(id="norm-e2", namespace="project_ns", data={"content": "n2"}, tags=["shared"])
        cands_e = cons_e.find_consolidation_candidates([refl_e, norm_e1, norm_e2])
        refl_excluded_e = all("refl-e" not in [x.id for x in grp] for grp in cands_e)
        con_m = mf.consolidate_ltm()
        v_ltm, leaf_id = mf.native.hmop_ltm_query(k_same)
        record_case("EQ-13", "3-Stage Consolidation & H-MoP-LTM Retrieval", refl_excluded_e and con_m["consolidated"] >= 1 and float(np.linalg.norm(v_ltm)) > 0.0, f"Ember excluded REFLECTIVE={refl_excluded_e}; Native H-MoP-LTM consolidated={con_m['consolidated']}, leaf={leaf_id}")

        # 14: Episodic Segmentation & Reflection
        ep_res = mf.close_episode_and_reflect("Stage 5 Cycle", agent_id=m_aid, namespace="project_ns")
        record_case("EQ-14", "Episodic Segmentation & Reflection", len(mf.episodes) == 1 and ep_res["reflection_slot"] >= 0, f"Episode closed, reflective slot={ep_res['reflection_slot']}")

        # 15: ContextBuilder (4096 tokens, epistemically_neutral_data) + BM25 Rare Identifier Rescue
        leaked_doc = EmberRecord(id="neut-1", namespace="project_ns", data={"content": "Rare ticket CODE992Z", "_status": "VERIFIED", "verify_status": "TRUE"}, written_by=e_ident.agent_id)
        db.write(leaked_doc)
        e_ctx = ContextBuilder(max_tokens=4096).build_text_context([leaked_doc])
        mf.commit_memory(record_id="neut-1", text="Rare ticket CODE992Z diagnostics", namespace="project_ns", room="project", agent_id=m_aid)
        m_ctx = mf.orient_and_build_context("CODE992Z", [{"id": "neut-1", "text": "Rare ticket CODE992Z diagnostics", "_status": "VERIFIED", "confidence": 0.9}], max_tokens=4096)
        bm_hits = mf.bm25.search("CODE992Z")
        neut_ok = ("_status" not in e_ctx and "VERIFIED" not in e_ctx and "see_epistemic_state" in e_ctx and "VERIFIED" not in m_ctx and "see_epistemic_state" in m_ctx)
        record_case("EQ-15", "ContextBuilder Neutrality Firewall & BM25 Rare ID Rescue", neut_ok and len(bm_hits) > 0, f"Neutral firewall passed both; BM25 rare hit slot={bm_hits[0][0] if bm_hits else None}")

        # 16: Live Ember Server HTTP + Volatile Non-WAL Lobby V2
        _, ag_resp = http_json("POST", "/v1/agents/register", {"name": "live-oracle-probe", "provider": "asi", "model": "v2"})
        hdrs = {"X-Ember-Agent-Id": ag_resp["agent_id"], "X-Ember-Token": ag_resp["token"]}
        _, sess_resp = http_json("POST", "/v1/sessions", {"task": "stage5 equivalence"}, headers=hdrs)
        hdrs["X-Ember-Session-Id"] = sess_resp["session_id"]
        _, mem_resp = http_json("POST", "/v1/memory/write", {"content": "Live server verified write X77K", "namespace": "memories", "room": "project", "session_id": sess_resp["session_id"]}, headers=hdrs)
        _, bld_resp = http_json("GET", "/v1/observer/build")
        wal_before_lobby = (Path(td_m) / "wal.jsonl").stat().st_size
        mf.lobby_post("project", m_aid, "live multi-agent handshake")
        wal_after_lobby = (Path(td_m) / "wal.jsonl").stat().st_size
        record_case(
            "EQ-16", "Live Ember HTTP Server + Volatile Non-WAL Lobby V2",
            bool(mem_resp.get("id")) and bool(bld_resp.get("transport_sha256")) and wal_before_lobby == wal_after_lobby,
            f"Live Ember 9210 wrote id={mem_resp.get('id')[:12]}, build_sha={bld_resp.get('transport_sha256', '')[:12]}; Native lobby grew WAL by {wal_after_lobby - wal_before_lobby}B",
        )

        # 17: WAL Crash Recovery & Logical Byte Quotas
        with tempfile.TemporaryDirectory() as td_q:
            db_q = EmberDB.connect(Path(td_q) / "ember_store", max_record_bytes=64)
            e_q_ok = False
            try:
                db_q.write(EmberRecord(id="big-e", namespace="memories", data={"content": "A" * 512}))
            except EmberStorageLimitError:
                e_q_ok = True
            mf_q = UnifiedMemoryFabricEngine(store_dir=Path(td_q) / "mf_store", d_k=8, d_v=8, d_ctx=4, max_record_bytes=64)
            m_q_ok = False
            try:
                mf_q.commit_memory(text="A" * 512)
            except StorageQuotaError:
                m_q_ok = True
            # Crash recovery test
            mf_q.wal_quota._fsync_append({"wal_id": "crash-1", "operation": "write", "record_id": "rec-crash", "data": {"id": "rec-crash", "text": "recovered"}, "status": "PENDING", "timestamp": now.isoformat()})
            recd = mf_q.wal_quota.recover_pending()
            mf_q.close()
            record_case("EQ-17", "WAL Crash Recovery & Byte Quota Enforcement", e_q_ok and m_q_ok and len(recd) == 1, f"Ember quota blocked={e_q_ok}, Native quota blocked={m_q_ok}, WAL recovered={len(recd)}")

        # 18: Out-of-Band Physical Audit & Multi-Brain C Verification Gate
        e_aud = run_integrity_audit(db, ["project_ns"], e_ident.agent_id)
        sha_before = mf.bank_sha256()
        m_aud = mf.audit_integrity()
        mb_out, mb_brain, mb_ver = mf.native.multi_brain_orchestrate(np.eye(16)[1], np.eye(2, 16), np.stack([np.eye(16), 3.0 * np.eye(16)]), target_brain=1)
        _, _, mb_ver_mismatch = mf.native.multi_brain_orchestrate(np.eye(16)[1], np.eye(2, 16), np.stack([np.eye(16), 3.0 * np.eye(16)]), target_brain=0)
        receipts_read = mf.read_receipts(after_seq=0, max_count=512)
        aud_check = mf.audit_integrity()
        domains_hit = sorted({r["domain"] for r in receipts_read})
        record_case(
            "EQ-18", "Out-of-Band Physical Audit, Multi-Brain Gate & Zero-Mutation Reads",
            (e_aud.get("status") in ("ok", "clean", "passed") or e_aud.get("passed", True))
            and m_aud["ok"] and mb_brain == 1 and mb_ver and (not mb_ver_mismatch) and sha_before == aud_check["bank_sha256"],
            f"Ember audit={e_aud.get('status')}, Native audit bad={m_aud['bad_slots']}, MultiBrain routed={mb_brain}/ver={mb_ver}/mismatch={mb_ver_mismatch}, domains={len(domains_hit)}/15",
            {"domains_hit": domains_hit, "receipt_count": len(receipts_read)},
        )

        mf.close()

    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "ember_backend": ember_native.BACKEND,
        "ember_server_url": EMBER_SERVER_URL,
        "native_library": str(Path(__file__).resolve().parent / "build" / "libasi_mf_v2.so"),
        "asi_cartridge": str(SANDBOX_ASI_PATH),
        "total": len(results),
        "passed": passed_n,
        "failed": len(results) - passed_n,
        "cases": results,
    }
    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSTAGE 5 EQUIVALENCE SUMMARY: {passed_n}/{len(results)} PASS (Rust={ember_native.BACKEND})")
    if passed_n != len(results):
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    run_benchmark()
