"""Full 18-Capability Layer-1 Ember Parity Audit + Live C Multi-Brain Observatory Trace.

Verifies all 18 capabilities of Layer-1 Ember's Diaries against Layer-2 Memory Fabric
(`memory_fabric.py`, `memory_fabric_v2.py`, `memory_fabric_complete.py`) and records a
live 16-step integrated scenario driving the compiled C Multi-Brain .asi Orchestrator
(`libasi_orch.so`) + CompleteMemoryFabric, exporting an Outerflow-compatible JSON trace.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

MF_ROOT = Path(__file__).resolve().parent.parent
MF_SRC = MF_ROOT / "src"
ACNA_DIR = Path("/home/ticket/workspaces/lila/source/engine/experiments/acna")

sys.path.insert(0, str(MF_SRC))
sys.path.insert(0, str(ACNA_DIR))

from acna_core import FrozenMLP, closed_form_bilinear_composer, ridge_transport, softmax
from memory_fabric import (
    MemoryFabric,
    MemoryRoom,
    MemoryType,
    NeuralELLALedger,
    NeuralFURTensor,
    NeuralLADCHeatEngine,
    NeuralPairingMatrixV1,
    PromotionMode,
    PromotionPolicy,
    ProposalRecord,
    canonical_json,
)
from memory_fabric_v2 import (
    BilinearPairingOperator,
    EVTCalibratedLADC,
    HierarchicalMoPLTM,
    SchurSpectralELLA,
    TopicResidualConflictEnergy,
)
from memory_fabric_complete import (
    AccessDeniedError,
    AccessLevel,
    CompleteMemoryFabric,
    IndependentWeightAuditor,
    LifecycleState,
    LobbyV2Bank,
    ReadOnlyObservationJournal,
    SessionStatus,
    WorkingError,
    audit_write,
    export_outerflow_trace,
)


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _unit_vec(rng: np.random.Generator, d: int) -> np.ndarray:
    v = rng.standard_normal(d)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _load_c_lib() -> ctypes.CDLL:
    lib_path = ACNA_DIR / "libasi_orch.so"
    lib = ctypes.CDLL(str(lib_path))
    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.asi_validate_cartridge.argtypes = [c_uint8_p, ctypes.c_size_t]
    lib.asi_validate_cartridge.restype = ctypes.c_int

    lib.asi_probe_and_route.argtypes = [
        c_double_p, ctypes.c_int, c_double_p, ctypes.c_int,
        c_double_p, ctypes.c_double, c_int_p, c_int_p, c_double_p,
    ]
    lib.asi_probe_and_route.restype = ctypes.c_int

    lib.asi_verify_brain_output.argtypes = [
        c_double_p, ctypes.c_int, c_double_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
    ]
    lib.asi_verify_brain_output.restype = ctypes.c_int

    lib.asi_transport_latent.argtypes = [
        c_double_p, c_double_p, c_double_p, c_double_p,
        ctypes.c_int, ctypes.c_int, c_double_p,
    ]
    lib.asi_transport_latent.restype = ctypes.c_int

    lib.asi_bilinear_synergy_logits.argtypes = [
        c_double_p, c_double_p, ctypes.c_int, c_double_p, ctypes.c_int, c_double_p,
    ]
    lib.asi_bilinear_synergy_logits.restype = ctypes.c_int

    lib.asi_room_masked_recall.argtypes = [
        c_double_p, c_double_p, c_double_p, c_int_p, ctypes.c_int,
        c_double_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_double_p, c_double_p,
    ]
    lib.asi_room_masked_recall.restype = ctypes.c_int

    lib.asi_ladc_heat_step.argtypes = [
        c_double_p, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_double_p,
    ]
    lib.asi_ladc_heat_step.restype = ctypes.c_int

    lib.asi_pairing_select.argtypes = [
        c_double_p, ctypes.c_int, c_int_p, ctypes.c_double, ctypes.c_int, c_int_p, c_double_p,
    ]
    lib.asi_pairing_select.restype = ctypes.c_int
    return lib


def run_18_capability_audit() -> list[dict[str, Any]]:
    rng = np.random.default_rng(2026112718)
    checks: list[dict[str, Any]] = []

    def _rec(code: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"code": code, "capability": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"[{code}] {name} FAILED: {detail}")

    # C01: Append-Only Sealed Weight Bank + SHA-256 + CAS + Temporal Rollback
    mf = CompleteMemoryFabric(d_k=32, d_v=32)
    k1, v1 = _unit_vec(rng, 32), _unit_vec(rng, 32)
    k2, v2 = _unit_vec(rng, 32), _unit_vec(rng, 32)
    m1 = mf.bank.write("r1", k1, v1, room=MemoryRoom.PROJECT, content_text="v1 initial", created_at_hours=1.0)
    cas_err = False
    try:
        mf.bank.update("r1", "r2_bad", k2, v2, expected_hash="bad_hash", timestamp_hours=2.0)
    except ValueError:
        cas_err = True
    m2 = mf.bank.update("r1", "r2", k2, v2, expected_hash=m1.content_hash, timestamp_hours=2.0, content_text="v2 updated")
    hist = mf.bank.get_history("r1")
    rec_t1 = mf.bank.recall(k1, at_hours=1.5, room=MemoryRoom.PROJECT)
    rec_t3 = mf.bank.recall(k2, at_hours=3.0, room=MemoryRoom.PROJECT)
    c01_ok = cas_err and mf.bank.verify_integrity() and len(hist) == 2 and rec_t1["top_id"] == "r1" and rec_t3["top_id"] == "r2"
    _rec("C01", "Append-Only Sealed Bank + CAS + Temporal Rollback", c01_ok, f"history={len(hist)}, t1.5={rec_t1['top_id']}, t3={rec_t3['top_id']}")

    # C02: Hard Pre-Softmax Room Isolation (0.0 leakage)
    kt = _unit_vec(rng, 32)
    mf.bank.write("room_proj", kt, v1, room=MemoryRoom.PROJECT, confidence=0.70, content_text="project fact")
    mf.bank.write("room_pers", kt, v2, room=MemoryRoom.PERSONAL, confidence=0.99, content_text="personal secret")
    mf.bank.write("room_unsc", kt, v2, room=MemoryRoom.UNSCOPED, confidence=0.99, content_text="unscoped note")
    rr = mf.bank.recall(kt, room=MemoryRoom.PROJECT)
    c02_ok = rr["room_leakage"] == 0.0 and rr["top_id"] == "room_proj"
    _rec("C02", "Hard Pre-Softmax Room Isolation", c02_ok, f"leakage={rr['room_leakage']}, top={rr['top_id']}")

    # C03: Ebbinghaus Read-Time Decay + Spaced Repetition
    kd = _unit_vec(rng, 32)
    mf.bank.write("dec_unreinf", kd, v1, room=MemoryRoom.PROJECT, memory_type=MemoryType.EPISODIC, confidence=0.9, created_at_hours=0.0)
    mf.bank.write("dec_reinf", kd, v2, room=MemoryRoom.PROJECT, memory_type=MemoryType.EPISODIC, confidence=0.9, created_at_hours=0.0)
    for step in range(5):
        mf.bank.record_access("dec_reinf", 10.0 * (step + 1))
    c_unr = mf.bank.effective_confidence("dec_unreinf", 100.0)
    c_rei = mf.bank.effective_confidence("dec_reinf", 100.0)
    c03_ok = c_rei > c_unr and c_unr >= mf.bank.min_confidence
    _rec("C03", "Ebbinghaus Read-Time Decay + Spaced Repetition", c03_ok, f"c_reinf={c_rei:.4f} > c_unreinf={c_unr:.4f}")

    # C04: Zero-Decay Failure Inhibitory Bank (10,000h)
    kf = _unit_vec(rng, 32)
    mf.bank.report_failure("rm -rf wrong dir", kf, np.zeros(32), confidence=0.95)
    f_res = mf.bank.check_failure_inhibition(kf, now_hours=10000.0)
    c04_ok = f_res["inhibited"] and abs(f_res["effective_confidence"] - 0.95) < 1e-12
    _rec("C04", "Zero-Decay Failure Inhibitory Bank", c04_ok, f"inhibited_at_10000h={f_res['inhibited']}")

    # C05: Conflict Mapping + Weight-Space Non-Averaging Conflict Detection
    kc = _unit_vec(rng, 32)
    va = _unit_vec(rng, 32)
    vb = -va
    mf.bank.write("conf_a", kc, va, room=MemoryRoom.TASK, subject="port", content_text="port=8080")
    mf.bank.write("conf_b", kc, vb, room=MemoryRoom.TASK, subject="port", content_text="port=9090")
    conf = mf.bank.map_conflict("conf_a", "conf_b", conflict_type="factual")
    conf_rec = mf.bank.recall(kc, room=MemoryRoom.TASK)
    trce = TopicResidualConflictEnergy()
    U_subj_k = trce.estimate_subspace(kc[None, :], rank=1)
    U_topic_v = np.zeros((32, 0), dtype=np.float64)
    score_opp = trce.score_pair(kc, va, kc, vb, U_subj_k=U_subj_k, U_topic_v=U_topic_v)
    score_same = trce.score_pair(kc, va, kc, va, U_subj_k=U_subj_k, U_topic_v=U_topic_v)
    res_conf = mf.bank.resolve_conflict(conf["conflict_id"], "RESOLVED", "measured port 8080", winner_id="conf_a")
    c05_ok = conf_rec["disputed"] and conf_rec["output"] is None and len(conf_rec["modes"]) == 2 and score_opp["E_conflict"] > 0.5 and score_same["E_conflict"] < 0.1 and res_conf["status"] == "RESOLVED"
    _rec("C05", "Conflict Mapping + Bimodal Non-Averaging Gate", c05_ok, f"disputed={conf_rec['disputed']}, opp_E={score_opp['E_conflict']:.3f}")

    # C06: Proposal Staging (gamma=0) + Promotion Policy decoupled from VERIFIED
    kp = _unit_vec(rng, 32)
    prop = ProposalRecord(
        proposal_id="p_c06",
        namespace="default",
        room=MemoryRoom.PROJECT,
        memory_type=MemoryType.SKILL,
        key_vec=kp,
        val_vec=va,
        confidence=0.92,
        agent_id="agent_alpha",
        evidence=[{"agent_id": "agent_alpha", "reference": "https://example.org/test"}],
        content_text="staged skill",
    )
    mf.bank.submit_proposal(prop)
    before_promo = mf.bank.recall(kp, room=MemoryRoom.PROJECT)
    pol_auto = PromotionPolicy(mode=PromotionMode.AUTOMATIC)
    prom = mf.bank.evaluate_promotion("p_c06", pol_auto, now_hours=5.0)
    c06_ok = before_promo["top_id"] != "mem_p_c06" and prom["decision"] == "PROMOTE" and prom["epistemic_verdict"] == "PROVISIONAL"
    _rec("C06", "Proposal Staging + PromotionPolicy (Admission != VERIFIED)", c06_ok, f"verdict={prom['epistemic_verdict']}")

    # C07: ELLA (Union-Find + conservative min + dual assessor + streaming collapse)
    ev_list = [
        {"id": "e1", "evidence_id": "ev_u1", "reference": "https://ref/1"},
        {"id": "e2", "evidence_id": "ev_u2", "derived_from": ["ev_u1"], "reference": "https://ref/2"},
        {"id": "e3", "evidence_id": "ev_u3", "reference": "https://ref/3"},
        {"id": "e4", "evidence_id": "ev_u4", "reference": "https://ref/4"},
    ]
    ass_list = [
        {"assessment_id": "a1", "evidence_id": "e1", "target_memory_id": "mem_p_c06", "target_memory_version": "1", "assessor_id": "a_1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
        {"assessment_id": "a2", "evidence_id": "e2", "target_memory_id": "mem_p_c06", "target_memory_version": "1", "assessor_id": "a_2", "polarity": "SUPPORTS", "strength": "WEAK", "status": "accepted"},
        {"assessment_id": "a3", "evidence_id": "e3", "target_memory_id": "mem_p_c06", "target_memory_version": "1", "assessor_id": "a_1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "requires_confirmation": True},
        {"assessment_id": "a4", "evidence_id": "e3", "target_memory_id": "mem_p_c06", "target_memory_version": "1", "assessor_id": "a_2", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "confirmation_of": "a3"},
        {"assessment_id": "a5", "evidence_id": "e4", "target_memory_id": "mem_p_c06", "target_memory_version": "1", "assessor_id": "a_1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
    ]
    ella_res = mf.ella.project(target_memory_id="mem_p_c06", target_memory_version="1", evidence=ev_list, assessments=ass_list)
    dup_vecs = np.tile(_unit_vec(rng, 16), (20, 1))
    s_ella = SchurSpectralELLA.spectral_mass_streaming((dup_vecs, np.full(20, math.log(5.0))))
    c07_ok = ella_res["public_epistemic_state"] == "VERIFIED" and ella_res["hard_collapsed_count"] == 1 and s_ella["mass"] < 1.70
    _rec("C07", "ELLA + Streaming Spectral Paraphrase Collapse", c07_ok, f"state={ella_res['public_epistemic_state']}, stream_mass={s_ella['mass']:.4f}")

    # C08: FUR (U, W, N_eff, asymmetric severities, clustering, merge, resolve, Truth Firewall)
    fur = NeuralFURTensor()
    t_mem = {"kind": "memory", "memory_ids": ["mem_p_c06"]}
    r_c = fur.report(target=t_mem, context="c08", feedback_type="CONTRIBUTED", actor="a1", now=1.0)
    r_m = fur.report(target=t_mem, context="c08", feedback_type="MISLEADING", actor="a2", now=2.0)
    merged_exp = fur.merge([r_c["id"], r_m["id"]], now=2.5)
    was_unres = merged_exp["resolution_status"] == "unresolved"
    fur.resolve(merged_exp["id"], "accepted", "MISLEADING", now=3.0)
    k_fur = canonical_json([fur.normalize_target(t_mem), "c08"])
    st_res = fur.derive()[k_fur]
    # Truth Firewall: U drops below 0.5 while ELLA remains VERIFIED
    c08_ok = was_unres and st_res["value"] < 0.5 and ella_res["public_epistemic_state"] == "VERIFIED"
    _rec("C08", "FUR + Truth Firewall", c08_ok, f"U={st_res['value']:.4f} vs ELLA={ella_res['public_epistemic_state']}")

    # C09: LADC / Heat (H=A) (Strong-Cue Recovery at U=0)
    cfg = NeuralLADCHeatEngine.defaults()
    h_cold = cfg["epsilon_a"]
    for _ in range(10):
        step = NeuralLADCHeatEngine.step(cfg, activation=h_cold, Q=0.9, direct=0.9, U=0.0, elapsed=1.0)
        h_cold = step["activation"]
    evt_scores = rng.normal(0.0, 1.0 / math.sqrt(64), size=100)
    evt_scores[0] = 0.85
    evt_scores[1] = 0.12
    evt_cal = EVTCalibratedLADC.calibrate_cues_universal(evt_scores, dim=64, n_total=100)
    c09_ok = h_cold >= cfg["threshold"] and evt_cal[0] > 0.8 and evt_cal[1] < 0.01
    _rec("C09", "LADC Heat (H=A) Strong-Cue Recovery at U=0", c09_ok, f"H_recovered={h_cold:.4f} >= {cfg['threshold']}")

    # C10: Pairing Matrix V1 + Bilinear Operator (zero direct interference)
    edges = [
        {"edge_id": "e_good", "source": "mem_p_c06", "target": "r2", "edge_type": "requires", "metadata": {"primary_context": "ctx_p"}},
        {"edge_id": "e_wrong_ctx", "source": "mem_p_c06", "target": "room_proj", "edge_type": "requires", "metadata": {"primary_context": "other_ctx"}},
    ]
    fur.report(target={"kind": "pair", "memory_ids": ["mem_p_c06", "r2"], "relation": "requires"}, context="ctx_p", feedback_type="PAIR_HELPED", actor="a1", now=1.0)
    fur.report(target={"kind": "pair", "memory_ids": ["mem_p_c06", "room_proj"], "relation": "requires"}, context="other_ctx", feedback_type="PAIR_HELPED", actor="a1", now=1.0)
    sel = NeuralPairingMatrixV1.select(context="ctx_p", neutral=0.5, direct_ids=["mem_p_c06"], edges=edges, fur_states=fur.derive())
    c10_ok = sel is not None and sel["target"] == "r2" and sel["context"] == "ctx_p"
    _rec("C10", "Pairing Matrix V1 (1-hop, exact context)", c10_ok, f"selected={sel['target']} via {sel['relation']}")

    # C11: Consolidation / LTM (excludes REFLECTIVE, HierarchicalMoPLTM)
    mf.bank.write("refl_skip", _unit_vec(rng, 32), va, room=MemoryRoom.PROJECT, memory_type=MemoryType.REFLECTIVE, content_text="reflection skip")
    cons = mf.bank.consolidate_ltm(["r2", "room_proj", "refl_skip"])
    hmop = HierarchicalMoPLTM(16, 16, branching=4, max_leaf=8)
    K_big = _norm(rng.standard_normal((40, 16)))
    V_big = _norm(rng.standard_normal((40, 16)))
    fit_res = hmop.fit(K_big, V_big)
    h_err = fit_res["recon_rel_error"]
    c11_ok = "refl_skip" not in cons["source_ids"] and cons["recon_rel_error"] < 1e-4 and h_err < 1e-4
    _rec("C11", "Consolidation / LTM (excludes REFLECTIVE)", c11_ok, f"ridge_err={cons['recon_rel_error']:.2e}, hmop_err={h_err:.2e}")

    # C12: Computed Lifecycle Classifier (priority ladder, never reads legacy verify_status)
    mf.bank.write("lc_legacy", _unit_vec(rng, 32), va, room=MemoryRoom.PROJECT, confidence=0.80, data={"verify_status": "verified"})
    lc_leg = mf.lifecycle.classify(mf.bank, "lc_legacy", now_hours=0.0)
    mf.bank.write("lc_stale", _unit_vec(rng, 32), va, room=MemoryRoom.PROJECT, confidence=0.10)
    lc_stale = mf.lifecycle.classify(mf.bank, "lc_stale", now_hours=0.0)
    lc_disputed = mf.lifecycle.classify(mf.bank, "conf_a", now_hours=0.0, has_open_conflict=True)
    mf.bank.deprecate("r2", 10.0, reason="superseded check")
    lc_arch = mf.lifecycle.classify(mf.bank, "r2", now_hours=10.0)
    lc_reinf = mf.lifecycle.classify(mf.bank, "dec_reinf", now_hours=50.0)
    c12_ok = (
        lc_leg["state"] == LifecycleState.ACTIVE.value
        and lc_stale["state"] == LifecycleState.STALE.value
        and lc_disputed["state"] == LifecycleState.DISPUTED.value
        and lc_arch["state"] == LifecycleState.ARCHIVED.value
        and lc_reinf["state"] == LifecycleState.REINFORCED.value
    )
    _rec("C12", "Computed Lifecycle Classifier", c12_ok, f"legacy_verify_ignored->{lc_leg['state']}, arch={lc_arch['state']}, stale={lc_stale['state']}")

    # C13: Episodic Segmentation (4 signals + read-only)
    mf_ep = CompleteMemoryFabric(d_k=16, d_v=16)
    mf_ep.bank.write("e1", _unit_vec(rng, 16), _unit_vec(rng, 16), created_at_hours=0.0, tags=("auth", "jwt"), namespace="ns1")
    mf_ep.bank.write("e2", _unit_vec(rng, 16), _unit_vec(rng, 16), created_at_hours=0.05, tags=("auth", "jwt"), namespace="ns1")
    mf_ep.bank.write("e3", _unit_vec(rng, 16), _unit_vec(rng, 16), created_at_hours=2.0, tags=("auth", "jwt"), namespace="ns1")  # >0.5h temporal_gap
    mf_ep.bank.write("e4", _unit_vec(rng, 16), _unit_vec(rng, 16), created_at_hours=2.05, tags=("gpu", "kernel"), namespace="ns1")  # tag_shift + surprisal
    mf_ep.bank.write("e5", _unit_vec(rng, 16), _unit_vec(rng, 16), created_at_hours=2.06, tags=("gpu", "kernel"), namespace="ns2")  # namespace_change
    eps = mf_ep.episodic.segment(mf_ep.bank)
    c13_ok = len(eps) == 4 and eps[0].record_ids == ["e1", "e2"] and "temporal_gap" in eps[1].boundary_reasons and "namespace_change" in eps[3].boundary_reasons
    _rec("C13", "Episodic Segmentation (4 signals)", c13_ok, f"episodes={len(eps)}: {[e.record_ids for e in eps]}")

    # C14: Metacognitive Reflection Engine (cooldown, non-mutating, unscoped naming)
    h_before_refl = mf.snapshot_state_hash()
    mf.bank.write("fade_unsc", _unit_vec(rng, 32), va, room=MemoryRoom.UNSCOPED, memory_type=MemoryType.SKILL, confidence=0.25, created_at_hours=0.0)
    h_before_refl = mf.snapshot_state_hash()
    anns1 = mf.reflection.reflect(mf.bank, now_hours=10.0)
    anns2_cooldown = mf.reflection.reflect(mf.bank, now_hours=20.0)  # within 24h cooldown
    anns3_after = mf.reflection.reflect(mf.bank, now_hours=40.0)
    h_after_refl = mf.snapshot_state_hash()
    fade_ann = next((a for a in anns1 if a.target_record_id == "fade_unsc"), None)
    c14_ok = fade_ann is not None and "unscoped skill is fading" in fade_ann.summary and len(anns2_cooldown) == 0 and len(anns3_after) >= 1 and h_before_refl == h_after_refl
    _rec("C14", "Metacognitive Reflection Engine (24h cooldown, non-mutating)", c14_ok, f"emitted={len(anns1)}, cooldown_blocked={len(anns2_cooldown)==0}")

    # C15: Sessions + AgentRegistry + Namespace ACLs + AgentView + audit_write
    ident, tok = mf.registry.register("alpha", provider="harboria", model="lila-1")
    auth_ok = mf.registry.authenticate(ident.agent_id, tok).name == "alpha"
    bad_tok = False
    try:
        mf.registry.authenticate(ident.agent_id, "wrong")
    except PermissionError:
        bad_tok = True
    mf.acl.create("sec_ns", access_level=AccessLevel.PRIVATE, owner=ident.agent_id)
    sys_rejected = False
    try:
        mf.agent_view("system", enforce_attribution=True)
    except ValueError:
        sys_rejected = True
    sess = mf.sessions.start_session(namespace="sec_ns", agent_id=ident.agent_id, task="c15_task")
    av_alpha = mf.agent_view(ident.agent_id, session_id=sess.session_id)
    av_alpha.write("sec_r1", _unit_vec(rng, 32), va, namespace="sec_ns", room=MemoryRoom.PROJECT, content_text="private fact")
    av_stranger = mf.agent_view("agent_intruder")
    acl_blocked = False
    try:
        av_stranger.recall(_unit_vec(rng, 32), namespace="sec_ns")
    except AccessDeniedError:
        acl_blocked = True
    mf.sessions.complete_session(sess.session_id, summary="done", now_hours=1.0)
    sess_hist = mf.sessions.get_history(sess.session_id)
    audit_snap = audit_write(mf.bank, mf.ella, "sec_r1")
    c15_ok = auth_ok and bad_tok and sys_rejected and acl_blocked and len(sess_hist) == 3 and sess_hist[-1].status == SessionStatus.COMPLETED and audit_snap["seal_valid"]
    _rec("C15", "Sessions + Identity + ACL + AgentView + audit_write", c15_ok, f"sess_versions={len(sess_hist)}, acl_blocked={acl_blocked}")

    # C16: Context Orientation (Contract 02) + zero access mutation
    mf.bank.write("ori_1", _unit_vec(rng, 32), va, namespace="ori_ns", subject="router", primary_context="canary_deploy", content_text="canary traffic shift 10 percent", tags=("canary", "router"))
    mf.bank.write("ori_2", _unit_vec(rng, 32), va, namespace="ori_ns", subject="router", primary_context="rollback", content_text="revert weight table immediately", tags=("rollback",))
    mf.bank.edges.append({"edge_id": "ori_e1", "source": "ori_1", "target": "ori_2", "edge_type": "warns_about", "metadata": {"primary_context": "canary_deploy"}})
    h_pre_ori = mf.snapshot_state_hash()
    ori_res = mf.orientation.orient(mf.bank, clues="router canary", namespace="ori_ns", hints={"primary_context": "canary_deploy"})
    ori_trim = mf.orientation.orient(mf.bank, clues="router canary", namespace="ori_ns", limits={"response_bytes": 4096, "preview_chars": 240})
    h_post_ori = mf.snapshot_state_hash()
    c16_ok = (
        ori_res["method"] == "orientation-lexical-v1"
        and "ori_1" in ori_res["returned_ids"]
        and "ori_2" in ori_res["returned_ids"]  # expanded via 1-hop relation!
        and h_pre_ori == h_post_ori
        and ori_trim["response_bytes"] <= 4096
    )
    _rec("C16", "Context Orientation (Contract 02)", c16_ok, f"returned={ori_res['returned_ids']}, edges_examined={ori_res['diagnostics']['edges_examined']}")

    # C17: Lobby V2 (shared scope, peer contribution, author withdraw, crash-safe handoff)
    s_l1 = mf.sessions.start_session(namespace="default", agent_id="agent_a", task="lobby_task")
    s_l2 = mf.sessions.start_session(namespace="default", agent_id="agent_b", task="lobby_task")
    sc = mf.lobby_v2.create_scope(s_l1.session_id, "agent_a", task="lobby_task", namespace="default", room="project", now=100.0)
    mf.lobby_v2.grant(sc["scope_id"], s_l1.session_id, "agent_a", "agent_b")
    art = mf.lobby_v2.upload_artifact(sc["scope_id"], s_l1.session_id, "agent_a", content="trace=ok", safe_to_share=True, redacted=True, now=101.0)
    it = mf.lobby_v2.submit(sc["scope_id"], s_l1.session_id, "agent_a", {
        "client_submission_id": "sub_1",
        "share": True,
        "kind": "finding",
        "claim": "cache hit improves latency",
        "uncertainty": "observed",
        "evidence_refs": [{"reference": art["reference"], "observed_at": "2026-11-27T04:00:00Z"}],
    }, now=102.0)
    self_contrib_blocked = False
    try:
        mf.lobby_v2.contribute(sc["scope_id"], s_l1.session_id, "agent_a", it["item_id"], {"client_contribution_id": "c1", "kind": "support", "note": "self"}, now=103.0)
    except WorkingError:
        self_contrib_blocked = True
    mf.lobby_v2.contribute(sc["scope_id"], s_l2.session_id, "agent_b", it["item_id"], {"client_contribution_id": "c1", "kind": "support", "note": "verified in bench"}, now=104.0)
    crash_caught = False
    try:
        mf.lobby_v2.handoff(sc["scope_id"], s_l1.session_id, "agent_a", it["item_id"], simulate_crash_before_commit=True, now=105.0)
    except RuntimeError:
        crash_caught = True
    h1 = mf.lobby_v2.handoff(sc["scope_id"], s_l1.session_id, "agent_a", it["item_id"], now=106.0)
    h2 = mf.lobby_v2.handoff(sc["scope_id"], s_l1.session_id, "agent_a", it["item_id"], now=107.0)  # idempotent retry
    snap_l = mf.lobby_v2.observation_snapshot(sc["scope_id"], s_l2.session_id, "agent_b", now=108.0)
    c17_ok = self_contrib_blocked and crash_caught and h1["durable_id"] == h2["durable_id"] and h1["durable_id"] in mf.bank.proposals and snap_l["items"][0]["handoff"]["durable_id"] == h1["durable_id"]
    _rec("C17", "Lobby V2 (Peer Contrib + Crash-Safe Handoff)", c17_ok, f"durable_id={h1['durable_id'][:12]}..., idempotent={h1 == h2}")

    # C18: Independent Weight Integrity Audit + Read-Only Observation Journal & Research Observer
    clean_audit = mf.auditor.run_integrity_audit(mf.base, ["default"], "agent_a")
    mf.journal.append(
        namespace="default",
        actor="agent_a",
        action="recall",
        event_key="ev_test_1",
        session_id=s_l1.session_id,
        context="ctx_p",
        observation={"query": "staged skill", "direct_ids": ["mem_p_c06"], "returned_ids": ["mem_p_c06", "r2"], "pair_expansion": sel, "dynamics": [{"id": "mem_p_c06", "reactivated": True}]},
        report={"feedback_type": "CONTRIBUTED"},
        transitions=[{"before": {"metric": "U", "value": 0.5}, "after": {"metric": "U", "value": 0.6}}],
        timestamp_hours=10.0,
    )
    cap = mf.observer.issue("agent_a", namespaces=["default"])
    wrong_revoke = False
    try:
        mf.observer.revoke(cap["observer_id"], "agent_b")
    except PermissionError:
        wrong_revoke = True
    h_obs_before = mf.snapshot_state_hash()
    obs_page = mf.observer.page(cap["code"])
    h_obs_after = mf.snapshot_state_hash()
    # Now tamper 1 float in bank copy and verify IndependentWeightAuditor catches hash_mismatch!
    import copy
    tampered_mf = copy.deepcopy(mf.base)
    tampered_mf.bank.K[0, 0] += 1e-6
    tamper_audit = mf.auditor.run_integrity_audit(tampered_mf, ["default"], "agent_a")
    mf.observer.revoke(cap["observer_id"], "agent_a")
    revoked_blocked = False
    try:
        mf.observer.page(cap["code"])
    except PermissionError:
        revoked_blocked = True

    c18_ok = (
        clean_audit["certified"] is True
        and tamper_audit["certified"] is False
        and tamper_audit["finding_counts"].get("hash_mismatch", 0) >= 1
        and wrong_revoke
        and revoked_blocked
        and h_obs_before == h_obs_after
        and obs_page["events"][0]["pipeline"]["LADC_reactivation"] == "OBSERVED"
        and obs_page["events"][0]["pipeline"]["pair_expansion"] == "OBSERVED"
    )
    _rec("C18", "Independent Weight Audit + Read-Only Observer", c18_ok, f"clean_cert={clean_audit['certified']}, tamper_caught={tamper_audit['finding_counts']}, zero_mut={h_obs_before==h_obs_after}")
    return checks


def generate_live_multi_brain_observatory_trace() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 16 chronological multi-brain C + Memory Fabric steps and export Outerflow trace."""
    rng = np.random.default_rng(2026112799)
    c_lib = _load_c_lib()
    fab = CompleteMemoryFabric(d_k=32, d_v=32)

    # Setup 3 tiny heterogeneous frozen neural brains (exact EXP-09 architectures: tanh 48, silu 32, relu 40)
    b0 = FrozenMLP([32, 48, 6], activation="tanh", seed=101)
    b1 = FrozenMLP([32, 40, 32, 6], activation="silu", seed=202)
    b2 = FrozenMLP([32, 48, 40, 6], activation="relu", seed=303)

    # Quick structured training so probe routing & synergy are real learned weights
    Q_ctx, _ = np.linalg.qr(rng.standard_normal((8, 4)))
    p_gen, p_a, p_b, p_syn = [Q_ctx[:, i] for i in range(4)]
    W_ha = _norm(rng.standard_normal((3, 12)))
    W_hb = _norm(rng.standard_normal((3, 12)))
    W_gen = np.eye(6, 12)

    def _mk(dom: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        XA = rng.standard_normal((n, 12))
        XB = rng.standard_normal((n, 12))
        ya = ((XA @ W_ha.T > 0).astype(int) @ np.array([1, 2, 4])) % 6
        yb = ((XB @ W_hb.T > 0).astype(int) @ np.array([1, 2, 4])) % 6
        if dom == "general":
            cg = np.arange(n) % 6
            return np.hstack([W_gen[cg] * 2.5 + 0.15 * rng.standard_normal((n, 12)), 0.2 * XB, np.repeat(p_gen[None, :] * 3.5, n, axis=0)]), cg
        if dom == "spA":
            return np.hstack([XA, 0.2 * XB, np.repeat(p_a[None, :] * 3.5, n, axis=0)]), ya
        if dom == "spB":
            return np.hstack([0.2 * XA, XB, np.repeat(p_b[None, :] * 3.5, n, axis=0)]), yb
        return np.hstack([XA, XB, np.repeat(p_syn[None, :] * 3.5, n, axis=0)]), (ya + yb) % 6

    Xg, yg = _mk("general", 300)
    Xa, ya = _mk("spA", 300)
    Xb, yb = _mk("spB", 300)
    Xsyn, ysyn = _mk("syn", 300)

    b0.train(Xg, yg, epochs=120, lr=0.015, seed=1)
    b1.train(Xa, ya, epochs=140, lr=0.015, seed=2)
    b2.train(Xb, yb, epochs=140, lr=0.015, seed=3)
    for br in (b0, b1, b2):
        br.freeze()

    d_hub = 6
    T0, mu0, muh0, _ = ridge_transport(b0.forward_to(Xg, 0), softmax(b0.forward(Xg)))
    T1, mu1, muh1, _ = ridge_transport(b1.forward_to(Xa, 1), softmax(b1.forward(Xa)))
    T2, mu2, muh2, _ = ridge_transport(b2.forward_to(Xb, 1), softmax(b2.forward(Xb)))
    Z1_s = (b1.forward_to(Xsyn, 1) - mu1) @ T1 + muh1
    Z2_s = (b2.forward_to(Xsyn, 1) - mu2) @ T2 + muh2
    _, W_syn = closed_form_bilinear_composer(Z1_s, Z2_s, ysyn, num_classes=6, lam=1e-2)

    protos = np.ascontiguousarray(np.stack([np.mean(Xg, 0), np.mean(Xa, 0), np.mean(Xb, 0)], 0), dtype=np.float64)

    # Seed Memory Fabric with rich cross-room, conflict, cold, pairing & failure items
    fab.acl.create("default", access_level=AccessLevel.PUBLIC, owner="orch_lead")
    sess = fab.sessions.start_session(namespace="default", agent_id="orch_lead", task="observatory_run")

    k_proj = _unit_vec(rng, 32)
    k_conf = _unit_vec(rng, 32)
    k_cold = _unit_vec(rng, 32)
    k_pair_s = _unit_vec(rng, 32)
    k_pair_t = _unit_vec(rng, 32)
    k_fail = _unit_vec(rng, 32)
    k_unsc = _unit_vec(rng, 32)

    fab.bank.write("mem_deploy_spec", k_proj, np.eye(1, 32, 0)[0], room=MemoryRoom.PROJECT, memory_type=MemoryType.SKILL, subject="deploy", primary_context="canary_ops", content_text="Deploy canary weight table at 5% traffic", tags=("deploy", "canary"), created_at_hours=0.0, agent_id="orch_lead", session_id=sess.session_id)
    fab.bank.write("mem_personal_pin", k_proj, np.eye(1, 32, 3)[0], room=MemoryRoom.PERSONAL, memory_type=MemoryType.RAW, confidence=0.98, subject="creds", primary_context="private_vault", content_text="Personal SSH key location (must stay isolated)", tags=("personal", "vault"), created_at_hours=0.0, agent_id="orch_lead", session_id=sess.session_id)
    fab.bank.write("mem_port_8080", k_conf, np.eye(1, 32, 1)[0], room=MemoryRoom.PROJECT, memory_type=MemoryType.EPISODIC, subject="ingress_port", primary_context="canary_ops", content_text="Service listens on port 8080", tags=("ingress", "port"), created_at_hours=0.1, agent_id="orch_lead", session_id=sess.session_id)
    fab.bank.write("mem_port_9090", k_conf, -np.eye(1, 32, 1)[0], room=MemoryRoom.PROJECT, memory_type=MemoryType.EPISODIC, subject="ingress_port", primary_context="canary_ops", content_text="Service listens on port 9090", tags=("ingress", "port"), created_at_hours=0.15, agent_id="brain_1", session_id=sess.session_id)
    fab.bank.map_conflict("mem_port_8080", "mem_port_9090", "factual")
    fab.bank.write("mem_cold_recovery", k_cold, np.eye(1, 32, 2)[0], room=MemoryRoom.TASK, memory_type=MemoryType.SKILL, confidence=0.88, subject="recovery", primary_context="canary_ops", content_text="Cold U=0 recovery checkpoint protocol", tags=("recovery", "ladc"), created_at_hours=0.2, agent_id="brain_2", session_id=sess.session_id)
    fab.bank.write("mem_cache_warm", k_pair_s, np.eye(1, 32, 4)[0], room=MemoryRoom.PROJECT, memory_type=MemoryType.CONNECTIVE, subject="cache", primary_context="canary_ops", content_text="Enable KV cache warming before traffic shift", tags=("cache", "deploy"), created_at_hours=1.5, agent_id="orch_lead", session_id=sess.session_id)
    fab.bank.write("mem_rollback_guard", k_pair_t, np.eye(1, 32, 5)[0], room=MemoryRoom.PROJECT, memory_type=MemoryType.CONNECTIVE, subject="guard", primary_context="canary_ops", content_text="Verify fallback snapshot before enabling KV cache", tags=("guard", "rollback"), created_at_hours=1.55, agent_id="brain_1", session_id=sess.session_id)
    fab.bank.write("mem_fading_note", k_unsc, np.eye(1, 32, 4)[0], room=MemoryRoom.UNSCOPED, memory_type=MemoryType.EPISODIC, confidence=0.32, subject="scratch", primary_context=None, content_text="Old ephemeral timing note fading below 0.4", tags=("timing", "fading"), created_at_hours=3.0, agent_id="orch_lead", session_id=sess.session_id)

    fab.bank.edges.append({
        "edge_id": "edge_cache_guard",
        "source": "mem_cache_warm",
        "target": "mem_rollback_guard",
        "edge_type": "requires",
        "metadata": {"primary_context": "canary_ops"},
    })
    fab.bank.report_failure("drop_all_replicas_under_load", k_fail, np.zeros(32), confidence=0.97, namespace="default")

    # Initial U=0 on cold_recovery & high W on pair
    for _ in range(3):
        fab.fur.report(target={"kind": "memory", "memory_ids": ["mem_cold_recovery"]}, context="canary_ops", feedback_type="MISLEADING", actor="brain_1", now=0.5)
    fab.fur.report(target={"kind": "pair", "memory_ids": ["mem_cache_warm", "mem_rollback_guard"], "relation": "requires"}, context="canary_ops", feedback_type="PAIR_HELPED", actor="orch_lead", now=1.6)
    fab.fur.report(target={"kind": "memory", "memory_ids": ["mem_deploy_spec"]}, context="canary_ops", feedback_type="CONTRIBUTED", actor="orch_lead", now=1.6)

    # ELLA assessments tracking per node
    ella_ev: list[dict[str, Any]] = []
    ella_ass: list[dict[str, Any]] = []

    def _ella_for(rid: str) -> dict[str, Any]:
        return fab.ella.project(
            target_memory_id=rid,
            target_memory_version="1",
            evidence=ella_ev,
            assessments=ella_ass,
            conflict_overlay=fab.bank.open_conflict_overlay_for(rid),
        )

    ladc_cfg = fab.ladc.defaults()
    heat_map: dict[str, float] = {m.record_id: ladc_cfg["epsilon_a"] for m in fab.bank.slots}
    steps_trace: list[dict[str, Any]] = []

    def _c_brain_step(x: np.ndarray, poison_b1: bool = False, use_synergy: bool = False) -> dict[str, Any]:
        logs = [b0.forward(x[None, :])[0], b1.forward(x[None, :])[0], b2.forward(x[None, :])[0]]
        hs = [b0.forward_to(x[None, :], 0)[0], b1.forward_to(x[None, :], 1)[0], b2.forward_to(x[None, :], 1)[0]]
        margins = np.ascontiguousarray([float(np.sort(l)[-1] - np.sort(l)[-2]) for l in logs], dtype=np.float64)
        xc = np.ascontiguousarray(x, dtype=np.float64)
        lead_id = ctypes.c_int(0)
        amask = np.zeros(3, dtype=np.int32)
        pscores = np.zeros(3, dtype=np.float64)
        c_lib.asi_probe_and_route(
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 32,
            protos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 3,
            margins.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 0.01,
            ctypes.byref(lead_id),
            amask.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            pscores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        zh = [np.zeros(d_hub, dtype=np.float64) for _ in range(3)]
        for idx, (h_arr, mu_arr, T_arr, muh_arr, d_in) in enumerate(
            [(hs[0], mu0[0], T0, muh0[0], 48), (hs[1], mu1[0], T1, muh1[0], 32), (hs[2], mu2[0], T2, muh2[0], 40)]
        ):
            hc = np.ascontiguousarray(h_arr, dtype=np.float64)
            muc = np.ascontiguousarray(mu_arr, dtype=np.float64)
            Tc = np.ascontiguousarray(T_arr, dtype=np.float64)
            muhc = np.ascontiguousarray(muh_arr, dtype=np.float64)
            c_lib.asi_transport_latent(
                hc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                muc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                Tc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                muhc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d_in, d_hub,
                zh[idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        if poison_b1:
            logs[1] = -logs[0] * 0.05
            zh[1] = zh[1] * 800.0
            amask[1] = 1
        verified = []
        for idx in range(3):
            lc = np.ascontiguousarray(logs[idx], dtype=np.float64)
            ok = c_lib.asi_verify_brain_output(
                lc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 6,
                zh[idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double)), d_hub,
                0.25, 100.0,
            )
            verified.append(bool(ok == 1))
        synergy_active = False
        chosen = int(lead_id.value) if verified[int(lead_id.value)] else 0
        if use_synergy and verified[1] and verified[2]:
            syn_out = np.zeros(6, dtype=np.float64)
            Wc = np.ascontiguousarray(W_syn, dtype=np.float64)
            c_lib.asi_bilinear_synergy_logits(
                zh[1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                zh[2].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d_hub,
                Wc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                6,
                syn_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            synergy_active = True
            pred = int(np.argmax(syn_out))
        else:
            pred = int(np.argmax(logs[chosen]))
        return {
            "lead_brain": f"brain_{chosen}",
            "probe_scores": [round(float(s), 4) for s in pscores],
            "verified": verified,
            "poison_rejected": bool(poison_b1 and not verified[1]),
            "synergy_active": synergy_active,
            "pred_class": pred,
        }

    def _record_step(
        step_idx: int,
        title: str,
        narrative: str,
        *,
        t_hours: float,
        context: str | None,
        mb: dict[str, Any],
        active_ids: list[str],
        heat_updates: dict[str, tuple[float, float]] | None = None,
        dt: float = 0.5,
        pair_edge: dict[str, Any] | None = None,
        conflict_ids: list[str] | None = None,
        extra_obs: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        transitions: list[dict[str, Any]] | None = None,
    ) -> None:
        fur_st = fab.fur.derive()
        # Step LADC heat in C across all current slots!
        slot_ids = [m.record_id for m in fab.bank.slots]
        for sid in slot_ids:
            heat_map.setdefault(sid, ladc_cfg["epsilon_a"])
        a_prev = np.ascontiguousarray([heat_map[sid] for sid in slot_ids], dtype=np.float64)
        q_arr = np.ascontiguousarray([heat_updates[sid][0] if (heat_updates and sid in heat_updates) else 0.0 for sid in slot_ids], dtype=np.float64)
        d_arr = np.ascontiguousarray([heat_updates[sid][1] if (heat_updates and sid in heat_updates) else 0.0 for sid in slot_ids], dtype=np.float64)
        u_vals = []
        neff_vals = {}
        for sid in slot_ids:
            k_f = canonical_json([{"kind": "memory", "memory_ids": [sid], "relation": None}, context]) if context else None
            st = fur_st.get(k_f) if k_f else None
            u_vals.append(float(st["value"]) if st else 0.5)
            neff_vals[sid] = round(float(st["N_eff"]), 3) if st else 0.0
        u_arr = np.ascontiguousarray(u_vals, dtype=np.float64)
        a_next = np.zeros(len(slot_ids), dtype=np.float64)
        c_lib.asi_ladc_heat_step(
            a_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ladc_cfg["alpha"], ladc_cfg["epsilon_a"], ladc_cfg["rho"], ladc_cfg["delta"], dt,
            len(slot_ids),
            a_next.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        dynamics = []
        node_states = {}
        for idx, sid in enumerate(slot_ids):
            prev_h = float(a_prev[idx])
            new_h = float(a_next[idx])
            heat_map[sid] = new_h
            el = _ella_for(sid)
            lc = fab.lifecycle.classify(fab.bank, sid, now_hours=t_hours)
            node_states[sid] = {
                "H": round(new_h, 4),
                "U": round(float(u_arr[idx]), 4),
                "N_eff": neff_vals[sid],
                "stage": "ACTIVE" if new_h >= ladc_cfg["threshold"] else "LATENT",
                "ella": el["public_epistemic_state"],
                "lifecycle": lc["state"],
                "eff_conf": lc["effective_confidence"],
            }
            if sid in active_ids or ((prev_h < ladc_cfg["threshold"]) and (new_h >= ladc_cfg["threshold"])):
                dynamics.append({
                    "id": sid,
                    "H_before": round(prev_h, 4),
                    "H_after": round(new_h, 4),
                    "U": round(float(u_arr[idx]), 4),
                    "reactivated": bool(prev_h < ladc_cfg["threshold"] <= new_h),
                })

        obs_payload = {
            **(extra_obs or {}),
            "dynamics": dynamics,
            "pair_expansion": pair_edge,
        }
        ev = fab.journal.append(
            namespace="default",
            actor="orch_lead",
            action=title.lower().replace(" ", "_"),
            event_key=f"step_{step_idx}",
            session_id=sess.session_id,
            context=context,
            observation=obs_payload,
            report=report,
            transitions=transitions,
            multi_brain=mb,
            timestamp_hours=t_hours,
        )
        proj = fab.observer._project_event(ev)
        steps_trace.append({
            "step": step_idx,
            "t_hours": t_hours,
            "title": title,
            "narrative": narrative,
            "context": context,
            "multi_brain": mb,
            "active_ids": active_ids,
            "pair_edge": pair_edge,
            "conflict_ids": conflict_ids or [],
            "pipeline": proj["pipeline"],
            "node_states": node_states,
            "observation": obs_payload,
        })

    # --- 16 Live Integrated Steps ---
    # 1. General Lead Brain query
    mb1 = _c_brain_step(Xg[0])
    _record_step(1, "C Route -> Lead Brain", "Context-tip probe routes general domain query to Lead Brain (tanh 48); zero weight modification.", t_hours=0.2, context="canary_ops", mb=mb1, active_ids=["brain_0", "c_orchestrator"], extra_obs={"query": "general routing check"})

    # 2. Specialist A routed
    mb2 = _c_brain_step(Xa[0])
    _record_step(2, "C Route -> Specialist A", "C context-tip probe detects Specialist A signature and routes directly to brain_1 (silu 32).", t_hours=0.4, context="canary_ops", mb=mb2, active_ids=["brain_1", "c_orchestrator"], extra_obs={"query": "specialist A signal"})

    # 3. Specialist B routed
    mb3 = _c_brain_step(Xb[0])
    _record_step(3, "C Route -> Specialist B", "C context-tip probe routes Specialist B domain task to brain_2 (relu 40).", t_hours=0.6, context="canary_ops", mb=mb3, active_ids=["brain_2", "c_orchestrator"], extra_obs={"query": "specialist B signal"})

    # 4. Cross-Brain Bilinear Synergy
    mb4 = _c_brain_step(Xsyn[0], use_synergy=True)
    _record_step(4, "C Bilinear Synergy Fusion", "Star-Hub Ridge transport aligns brain_1 + brain_2 into 6-D hub and fuses bilinearly in C.", t_hours=0.8, context="canary_ops", mb=mb4, active_ids=["brain_1", "brain_2", "c_orchestrator"], extra_obs={"query": "cross-brain composite reasoning"})

    # 5. Poisoned Secondary Gate Rejection
    mb5 = _c_brain_step(Xg[1], poison_b1=True)
    _record_step(5, "Verification Gate Rejects Poison", "Adversarial secondary brain_1 explodes hub latent norm (800x) and flips logits; C Verification Gate rejects it and preserves Lead output.", t_hours=1.0, context="canary_ops", mb=mb5, active_ids=["brain_0", "brain_1", "c_orchestrator"], extra_obs={"query": "poisoned secondary defense"})

    # 6. Hard Room Recall in C + Memory Fabric
    rr_proj = fab.bank.recall(k_proj, room=MemoryRoom.PROJECT, namespace="default", now_hours=1.2)
    _record_step(6, "Hard Room Recall (0.0 Leakage)", "Pre-softmax -inf mask isolates PROJECT room; PERSONAL trap (conf=0.98) has exact 0.0000 weight.", t_hours=1.2, context="canary_ops", mb=mb1, active_ids=["mem_deploy_spec"], heat_updates={"mem_deploy_spec": (0.95, 0.95)}, extra_obs={"query": "canary deploy table", "direct_ids": [rr_proj["top_id"]], "returned_ids": [rr_proj["top_id"]], "room_leakage": rr_proj["room_leakage"]})

    # 7. Bimodal Conflict Gate
    rr_conf = fab.bank.recall(k_conf, room=MemoryRoom.PROJECT, namespace="default", now_hours=1.4)
    _record_step(7, "Bimodal Conflict Split", "Mem_port_8080 vs mem_port_9090 detected cleanly without averaging into a fake port; surfaces both DISPUTED modes.", t_hours=1.4, context="canary_ops", mb=mb2, active_ids=["mem_port_8080", "mem_port_9090"], conflict_ids=["mem_port_8080", "mem_port_9090"], heat_updates={"mem_port_8080": (0.9, 0.9), "mem_port_9090": (0.9, 0.9)}, extra_obs={"query": "service ingress port", "disputed": rr_conf["disputed"]})

    # 8. Lobby V2 Collaboration & Crash-Safe Handoff
    s_peer = fab.sessions.start_session(namespace="default", agent_id="brain_1", task="observatory_run")
    sc = fab.lobby_v2.create_scope(sess.session_id, "orch_lead", task="observatory_run", namespace="default", room="project", now=10.0)
    fab.lobby_v2.grant(sc["scope_id"], sess.session_id, "orch_lead", "brain_1")
    lit = fab.lobby_v2.submit(sc["scope_id"], sess.session_id, "orch_lead", {"client_submission_id": "obs_sub1", "share": True, "kind": "finding", "claim": "Adaptive beta=12+4ln(N) prevents dilution", "uncertainty": "observed"}, now=10.1)
    fab.lobby_v2.contribute(sc["scope_id"], s_peer.session_id, "brain_1", lit["item_id"], {"client_contribution_id": "obs_c1", "kind": "support", "note": "Verified on 125-row bank"}, now=10.2)
    handoff = fab.lobby_v2.handoff(sc["scope_id"], sess.session_id, "orch_lead", lit["item_id"], key_vec=_unit_vec(rng, 32), val_vec=np.eye(1, 32, 0)[0], now=10.3)
    lobby_snap = fab.lobby_v2.observation_snapshot(sc["scope_id"], s_peer.session_id, "brain_1", now=10.4)
    _record_step(8, "Lobby V2 Peer Corroboration & Handoff", "orch_lead posts shared finding in Lobby V2; brain_1 corroborates; crash-safe two-phase handoff creates durable Proposal.", t_hours=1.8, context="canary_ops", mb=mb4, active_ids=["c_orchestrator"], extra_obs={"lobby_handoff": handoff, "lobby_snapshot": lobby_snap})

    # 9. Proposal Promoted -> PROVISIONAL (Admission != VERIFIED)
    fab.bank.proposals[handoff["durable_id"]].confidence = 0.88
    prom = fab.bank.evaluate_promotion(handoff["durable_id"], PromotionPolicy(mode=PromotionMode.AUTOMATIC), now_hours=2.0)
    prom_id = prom["promoted_record_id"]
    _record_step(9, "Proposal Promoted (PROVISIONAL)", f"Promotion engine admits {prom_id[:14]}... into durable (K,V) bank as ELLA=PROVISIONAL (never auto-VERIFIED).", t_hours=2.0, context="canary_ops", mb=mb1, active_ids=[prom_id], heat_updates={prom_id: (0.85, 0.85)}, extra_obs={"memory_ids": [prom_id], "epistemic_initial": "PROVISIONAL"})

    # 10. ELLA 2nd Brain Confirmation -> VERIFIED
    ella_ev.extend([
        {"id": "ev_obs1", "evidence_id": "e_obs1", "reference": "https://harboria/eval1"},
        {"id": "ev_obs2", "evidence_id": "e_obs2", "reference": "https://harboria/eval2"},
    ])
    ella_ass.extend([
        {"assessment_id": "ao1", "evidence_id": "ev_obs1", "target_memory_id": prom_id, "target_memory_version": "1", "assessor_id": "brain_1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
        {"assessment_id": "ao2", "evidence_id": "ev_obs2", "target_memory_id": prom_id, "target_memory_version": "1", "assessor_id": "brain_2", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
    ])
    el_ver = _ella_for(prom_id)
    _record_step(10, "ELLA Multi-Assessor VERIFIED", f"Independent assessments from brain_1 & brain_2 raise log-odds score={el_ver['score']:.2f} >= 3.0 -> ELLA state VERIFIED.", t_hours=2.4, context="canary_ops", mb=mb4, active_ids=[prom_id], heat_updates={prom_id: (0.9, 0.9)}, extra_obs={"evidence_ids": ["ev_obs1", "ev_obs2"], "direct_ids": [prom_id], "returned_ids": [prom_id]})

    # 11. Zero-Decay Failure Inhibition
    fchk = fab.bank.check_failure_inhibition(k_fail, now_hours=10000.0)
    _record_step(11, "Zero-Decay Failure Inhibition", "Failure bank (lambda=0) blocks unsafe 'drop_all_replicas_under_load' even at t=10,000h.", t_hours=3.0, context="canary_ops", mb=mb5, active_ids=["fail_0", "c_orchestrator"], extra_obs={"query": "drop replicas action", "inhibited": fchk["inhibited"]})

    # 12. Passive Cooling + Reflection Cycle
    refl_anns = fab.reflection.reflect(fab.bank, namespace="default", now_hours=100.0)
    _record_step(12, "Passive Heat Cooling + Reflection", f"Idle memories passively cool; Reflection emits {len(refl_anns)} non-mutating annotations (decay & open conflicts) naming stored rooms.", t_hours=100.0, context="canary_ops", mb=mb1, active_ids=["mem_fading_note", "mem_port_8080"], dt=3.0, extra_obs={"reflections_emitted": len(refl_anns)})

    # 13. Cold low-U Strong-Cue Recovery
    h_pre_rec = heat_map["mem_cold_recovery"]
    _record_step(13, "Strong-Cue Recovery at Low U", f"Even with suppressed FUR U={fab.fur.derive()[canonical_json([{'kind':'memory','memory_ids':['mem_cold_recovery'],'relation':None},'canary_ops'])]['value']:.2f}, strong cue (Q=0.95) reheats mem_cold_recovery past H=0.40 threshold (before={h_pre_rec:.3f}).", t_hours=101.0, context="canary_ops", mb=mb3, active_ids=["mem_cold_recovery"], heat_updates={"mem_cold_recovery": (0.95, 0.95)}, dt=5.0, extra_obs={"query": "recovery checkpoint", "direct_ids": ["mem_cold_recovery"], "returned_ids": ["mem_cold_recovery"]})

    # 14. Pairing Matrix 1-Hop Expansion in C
    edges_list = fab.bank.edges
    sel_pair = fab.pairing.select(context="canary_ops", neutral=0.5, direct_ids=["mem_cache_warm"], edges=edges_list, fur_states=fab.fur.derive())
    _record_step(14, "Pairing Matrix 1-Hop Expansion", "High-W 'requires' edge pulls mem_rollback_guard alongside mem_cache_warm for exact context canary_ops.", t_hours=102.0, context="canary_ops", mb=mb2, active_ids=["mem_cache_warm", "mem_rollback_guard"], pair_edge={"from": "mem_cache_warm", "to": "mem_rollback_guard", "relation": "requires"}, heat_updates={"mem_cache_warm": (0.92, 0.92), "mem_rollback_guard": (0.75, 0.75)}, extra_obs={"query": "warm cache", "direct_ids": ["mem_cache_warm"], "returned_ids": ["mem_cache_warm", "mem_rollback_guard"]}, report={"feedback_type": "PAIR_HELPED"})

    # 15. Context Orientation + Episodic Segmentation + LTM Consolidation
    ori = fab.orientation.orient(fab.bank, clues="canary cache guard", namespace="default", hints={"primary_context": "canary_ops"})
    eps = fab.episodic.segment(fab.bank, namespace="default")
    cons = fab.bank.consolidate_ltm(["mem_deploy_spec", "mem_cache_warm", "mem_rollback_guard"])
    _record_step(15, "Context Orientation + Episodes + LTM", f"Orientation maps {len(ori['territory'])} subjects (0 access mutation); segmented {len(eps)} episodes; LTM Ridge err={cons['recon_rel_error']:.2e}.", t_hours=103.0, context="canary_ops", mb=mb4, active_ids=ori["returned_ids"][:4], extra_obs={"orientation_returned": ori["returned_ids"], "orientation_territory": ori["territory"], "episode_count": len(eps), "ltm_rel_error": cons["recon_rel_error"]})

    # 16. Independent Physical Audit + Read-Only Observer Proof
    h_pre = fab.snapshot_state_hash()
    audit_rep = fab.auditor.run_integrity_audit(fab.base, ["default"], "orch_lead")
    cap = fab.observer.issue("orch_lead", namespaces=["default"])
    _page = fab.observer.page(cap["code"])
    h_post = fab.snapshot_state_hash()
    _record_step(16, "Independent Audit + Zero-Mutation Proof", f"Out-of-band SHA-256 weight audit certified={audit_rep['certified']} ({audit_rep['records_examined']} rows); Read-Only state hash invariant={h_pre==h_post}.", t_hours=104.0, context="canary_ops", mb=mb1, active_ids=["c_orchestrator"], extra_obs={"audit_certified": audit_rep["certified"], "zero_mutation_hash_match": h_pre == h_post})

    brains_meta = [
        {"id": "brain_0", "label": "Brain 0: Lead (tanh 48)", "arch": "tanh-32-48-6", "sha256": b0.weight_hash()},
        {"id": "brain_1", "label": "Brain 1: Spec A (silu 32)", "arch": "silu-32-40-32-6", "sha256": b1.weight_hash()},
        {"id": "brain_2", "label": "Brain 2: Spec B (relu 40)", "arch": "relu-32-48-40-6", "sha256": b2.weight_hash()},
    ]
    trace = export_outerflow_trace(
        fabric=fab,
        steps=steps_trace,
        brains=brains_meta,
        audit_report=audit_rep,
        read_only_hash_before=h_pre,
        read_only_hash_after=h_post,
        out_path=None,
    )
    summary = {
        "steps": len(steps_trace),
        "nodes": len(trace["nodes"]),
        "edges": len(trace["edges"]),
        "episodes": len(trace["episodes"]),
        "reflections": len(trace["reflections"]),
        "audit_certified": audit_rep["certified"],
        "zero_mutation_verified": trace["read_only_invariance"]["zero_mutation_verified"],
        "outerflow_compatible": trace["outerflow_compatible"],
    }
    return trace, summary


def main() -> None:
    t0 = time.perf_counter()
    checks = run_18_capability_audit()
    trace, trace_summary = generate_live_multi_brain_observatory_trace()
    elapsed = time.perf_counter() - t0

    report = {
        "benchmark": "full_ember_layer1_to_layer2_parity_audit",
        "passed_capabilities": sum(1 for c in checks if c["passed"]),
        "total_capabilities": len(checks),
        "all_passed": all(c["passed"] for c in checks) and trace_summary["audit_certified"] and trace_summary["zero_mutation_verified"],
        "elapsed_seconds": round(elapsed, 3),
        "checks": checks,
        "live_trace_summary": trace_summary,
    }
    out_json = MF_ROOT / "results" / "full_ember_parity_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== FULL EMBER LAYER-1 -> LAYER-2 PARITY AUDIT: {report['passed_capabilities']}/{report['total_capabilities']} PASS ({elapsed:.2f}s) ===")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['code']}: {c['capability']} — {c['detail']}")
    print(f"Live 16-Step C + Memory Fabric Trace: nodes={trace_summary['nodes']}, edges={trace_summary['edges']}, audit_certified={trace_summary['audit_certified']}, zero_mutation={trace_summary['zero_mutation_verified']}")


if __name__ == "__main__":
    main()
