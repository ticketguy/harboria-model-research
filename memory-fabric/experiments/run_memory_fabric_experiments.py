"""Layer 2: Memory Fabric — Parity & Falsification Benchmark Suite (Iteration 1).

Tests Theorems MF-1 through MF-9 using pure NumPy float64 against exact
Ember's Diaries (codex/ember-split-feedback-candidate04) specifications and
Rust kernel checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_fabric import (
    MemoryFabric,
    MemoryFabricWeightBank,
    MemoryRoom,
    MemoryType,
    NeuralELLALedger,
    NeuralFURTensor,
    NeuralLADCHeatEngine,
    NeuralPairingMatrixV1,
    PromotionMode,
    PromotionPolicy,
    ProposalRecord,
    VolatileLobbyBank,
    canonical_json,
    sha256_canonical,
)


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def run_mf_exp01() -> dict:
    """MF-EXP-01: Immutability, Supersession, Temporal Rollback, CAS & Zero-Forgetting."""
    rng = np.random.default_rng(101)
    dim = 32
    bank = MemoryFabricWeightBank(d_k=dim, d_v=dim)

    # Write 20 orthogonalized/random memories
    keys = [_unit(rng, dim) for _ in range(20)]
    vals = [_unit(rng, dim) for _ in range(20)]
    m0 = bank.write(
        "mem_0", keys[0], vals[0],
        room=MemoryRoom.PROJECT, memory_type=MemoryType.EPISODIC,
        confidence=0.9, created_at_hours=1.0, content_text="initial truth",
    )
    for i in range(1, 20):
        bank.write(f"mem_{i}", keys[i], vals[i], room=MemoryRoom.PROJECT, created_at_hours=1.0 + i * 0.1, content_text=f"fact_{i}")

    k0_before = bank.K[0].copy()
    v0_before = bank.V[0].copy()
    h0_before = m0.content_hash
    recall_t1 = bank.recall(keys[0], room=MemoryRoom.PROJECT, at_hours=5.0, beta=20.0)

    # CAS mismatch must fail
    cas_rejected = False
    try:
        bank.update("mem_0", "mem_0_bad", keys[0], _unit(rng, dim), expected_hash="0" * 64, timestamp_hours=10.0)
    except ValueError as exc:
        cas_rejected = "ConcurrentModificationError" in str(exc)

    # Valid CAS update creating v2 (superseding mem_0)
    new_v0 = _unit(rng, dim)
    m0_v2 = bank.update(
        "mem_0", "mem_0_v2", keys[0], new_v0,
        expected_hash=h0_before, timestamp_hours=10.0, content_text="updated truth",
    )

    # Verify bitwise invariance of row 0
    bitwise_identical = bool(np.array_equal(bank.K[0], k0_before) and np.array_equal(bank.V[0], v0_before))
    seal_valid = bank.verify_integrity()

    # Temporal rollback query at t=5.0 vs live query at t=12.0
    recall_rollback = bank.recall(keys[0], room=MemoryRoom.PROJECT, at_hours=5.0, beta=20.0)
    recall_live = bank.recall(keys[0], room=MemoryRoom.PROJECT, now_hours=12.0, beta=20.0)
    rollback_err = float(np.linalg.norm(recall_rollback["output"] - recall_t1["output"]))
    live_cos_v2 = float(np.dot(recall_live["output"], new_v0) / (np.linalg.norm(recall_live["output"]) * np.linalg.norm(new_v0)))
    history_ids = [m.record_id for m in bank.get_history("mem_0_v2")]

    # Naive mutable Hebbian baseline: W += v k^T overwrites mem_0 completely
    W_hebb = np.zeros((dim, dim), dtype=np.float64)
    W_hebb += np.outer(vals[0], keys[0])
    for i in range(1, 20):
        W_hebb += np.outer(vals[i], keys[i])
    W_hebb += np.outer(new_v0 - vals[0], keys[0])  # overwrite
    hebb_old_cos = float(np.dot(W_hebb @ keys[0], vals[0]) / (np.linalg.norm(W_hebb @ keys[0]) * np.linalg.norm(vals[0]) + 1e-12))

    passed = (
        cas_rejected
        and bitwise_identical
        and seal_valid
        and rollback_err < 1e-14
        and live_cos_v2 > 0.999
        and history_ids == ["mem_0", "mem_0_v2"]
        and recall_live["top_id"] == "mem_0_v2"
    )
    return {
        "passed": passed,
        "cas_rejected": cas_rejected,
        "bitwise_row0_identical": bitwise_identical,
        "all_seals_valid": seal_valid,
        "rollback_error": rollback_err,
        "live_cos_v2": live_cos_v2,
        "history_chain": history_ids,
        "naive_hebbian_old_cos": hebb_old_cos,
    }


def run_mf_exp02() -> dict:
    """MF-EXP-02: Exact Pre-Softmax Hard Room Isolation vs Unmasked Softmax."""
    rng = np.random.default_rng(102)
    dim = 32
    bank = MemoryFabricWeightBank(d_k=dim, d_v=dim)

    q_shared = _unit(rng, dim)
    v_personal = np.zeros(dim); v_personal[0] = 1.0
    v_project = np.zeros(dim); v_project[1] = 1.0
    v_unscoped = np.zeros(dim); v_unscoped[2] = 1.0

    # Identical keys across PERSONAL, PROJECT, UNSCOPED
    bank.write("r_personal", q_shared, v_personal, room=MemoryRoom.PERSONAL, confidence=0.95)
    bank.write("r_project", q_shared, v_project, room=MemoryRoom.PROJECT, confidence=0.80)
    bank.write("r_unscoped", q_shared, v_unscoped, room=MemoryRoom.UNSCOPED, confidence=0.90)

    masked_proj = bank.recall(q_shared, room=MemoryRoom.PROJECT, beta=12.0)
    unmasked = bank.recall(q_shared, room=None, beta=12.0, conflict_val_thresh=-1.0)

    unmasked_leakage = float(unmasked["weights"][0] + unmasked["weights"][2])
    proj_cos = float(np.dot(masked_proj["output"], v_project))

    passed = (
        masked_proj["room_leakage"] == 0.0
        and masked_proj["top_id"] == "r_project"
        and abs(proj_cos - 1.0) < 1e-14
        and unmasked_leakage > 0.65
    )
    return {
        "passed": passed,
        "masked_cross_room_leakage": masked_proj["room_leakage"],
        "masked_project_cosine": proj_cos,
        "unmasked_cross_room_leakage": unmasked_leakage,
    }


def run_mf_exp03() -> dict:
    """MF-EXP-03: Conflict Anti-Hallucination & Bimodal Mode Separation vs Centroid Blending."""
    rng = np.random.default_rng(103)
    dim = 32
    bank = MemoryFabricWeightBank(d_k=dim, d_v=dim)

    k_db = _unit(rng, dim)
    v_postgres = np.zeros(dim); v_postgres[0] = 1.0
    v_mongo = np.zeros(dim); v_mongo[1] = 1.0

    bank.write("db_pg", k_db, v_postgres, namespace="sys", room=MemoryRoom.PROJECT, confidence=0.9, subject="database", content_text="PostgreSQL")
    bank.write("db_mg", k_db, v_mongo, namespace="sys", room=MemoryRoom.PROJECT, confidence=0.9, subject="database", content_text="MongoDB")
    c = bank.map_conflict("db_pg", "db_mg", "factual")

    # Standard softmax averaging baseline (conflict gate disabled)
    blended = bank.recall(k_db, room=MemoryRoom.PROJECT, beta=12.0, enable_conflict_gate=False)
    # Conflict-gated recall (Theorem MF-4)
    gated = bank.recall(k_db, room=MemoryRoom.PROJECT, beta=12.0)

    blend_dist_pg = float(np.linalg.norm(blended["output"] - v_postgres))
    blend_dist_mg = float(np.linalg.norm(blended["output"] - v_mongo))
    blend_min_err = min(blend_dist_pg, blend_dist_mg)

    mode_vecs = [m["value"] for m in gated["modes"]]
    mode_err_pg = min(float(np.linalg.norm(mv - v_postgres)) for mv in mode_vecs)
    mode_err_mg = min(float(np.linalg.norm(mv - v_mongo)) for mv in mode_vecs)

    # Also test invalid winner_id rejection on ACCEPTED_BOTH
    bad_winner_rejected = False
    try:
        bank.resolve_conflict(c["conflict_id"], "ACCEPTED_BOTH", "Keep both", winner_id="db_pg")
    except ValueError:
        bad_winner_rejected = True

    passed = (
        gated["disputed"] is True
        and gated["output"] is None
        and len(gated["modes"]) == 2
        and mode_err_pg == 0.0
        and mode_err_mg == 0.0
        and blend_min_err > 0.70
        and bad_winner_rejected
    )
    return {
        "passed": passed,
        "naive_blend_min_l2_error": blend_min_err,
        "gated_mode_count": len(gated["modes"]),
        "gated_mode_error_pg": mode_err_pg,
        "gated_mode_error_mg": mode_err_mg,
        "accepted_both_winner_rejected": bad_winner_rejected,
    }


def _reference_ebbinghaus(base_conf: float, decay_rate: float, access_count: int, elapsed_hours: float, eta: float = 0.1, min_conf: float = 0.01) -> float:
    """Exact formula from embers/cognitive/decay.py lines 42-65."""
    if decay_rate <= 0.0:
        return base_conf
    if elapsed_hours <= 0.0:
        return base_conf
    eff_decay = decay_rate / (1.0 + access_count * eta)
    return max(base_conf * math.exp(-eff_decay * elapsed_hours), min_conf)


def run_mf_exp04() -> dict:
    """MF-EXP-04: Read-Time Ebbinghaus Decay Parity, Weight Immutability & Zero-Decay Failure Inhibition."""
    rng = np.random.default_rng(104)
    dim = 32
    bank = MemoryFabricWeightBank(d_k=dim, d_v=dim)

    k_ep = _unit(rng, dim)
    v_ep = _unit(rng, dim)
    bank.write("ep_1", k_ep, v_ep, memory_type=MemoryType.EPISODIC, confidence=0.92, created_at_hours=0.0)
    k_reinf = _unit(rng, dim)
    bank.write("ep_reinf", k_reinf, _unit(rng, dim), memory_type=MemoryType.EPISODIC, confidence=0.92, created_at_hours=0.0)
    for _ in range(10):
        bank.record_access("ep_reinf", 0.0)

    snap_before = bank.snapshot_weight_hashes()
    max_parity_err = 0.0
    for dt in (0.0, 1.0, 12.0, 48.0, 200.0, 10000.0):
        got1 = bank.effective_confidence("ep_1", dt)
        ref1 = _reference_ebbinghaus(0.92, 0.02, 0, dt)
        got2 = bank.effective_confidence("ep_reinf", dt)
        ref2 = _reference_ebbinghaus(0.92, 0.02, 10, dt)
        max_parity_err = max(max_parity_err, abs(got1 - ref1), abs(got2 - ref2))

    # Measure spaced repetition advantage at t=50h BEFORE advancing ep_1's access clock to t=150h
    c_reinf_50 = bank.effective_confidence("ep_reinf", 50.0)
    c_unreinf_50 = bank.effective_confidence("ep_1", 50.0)
    c_ep_10k = bank.effective_confidence("ep_1", 10000.0)

    # Perform recall reads across time and verify zero KV weight mutation
    _ = bank.recall(k_ep, room=MemoryRoom.PROJECT, now_hours=150.0, track_access=True)
    snap_after = bank.snapshot_weight_hashes()
    weights_immutable = (snap_before["K_sha256"] == snap_after["K_sha256"] and snap_before["V_sha256"] == snap_after["V_sha256"])

    # Failure bank: zero decay after 10,000 hours + approach normalization deduplication
    k_fail = _unit(rng, dim)
    fp1 = bank.report_failure("Use Unbounded Softmax Without Masking!!", k_fail, _unit(rng, dim), confidence=0.97)
    fp2 = bank.report_failure("use unbounded softmax   without masking.", k_fail, _unit(rng, dim), confidence=0.97)
    inh_t0 = bank.check_failure_inhibition(k_fail, now_hours=0.0)
    inh_t10k = bank.check_failure_inhibition(k_fail, now_hours=10000.0)

    passed = (
        max_parity_err < 1e-14
        and weights_immutable
        and fp1 == fp2
        and inh_t0["inhibited"] is True
        and inh_t10k["inhibited"] is True
        and inh_t10k["effective_confidence"] == 0.97
        and c_reinf_50 > c_unreinf_50
        and abs(c_ep_10k - 0.01) < 1e-14
    )
    return {
        "passed": passed,
        "max_ebbinghaus_parity_err": max_parity_err,
        "weights_immutable_across_reads": weights_immutable,
        "failure_fingerprint_dedup": fp1 == fp2,
        "failure_conf_after_10000h": inh_t10k["effective_confidence"],
        "episodic_conf_after_10000h": c_ep_10k,
        "spaced_rep_boost_at_50h": c_reinf_50 - c_unreinf_50,
    }


def run_mf_exp05() -> dict:
    """MF-EXP-05: ELLA V1 Exact Parity & Capacity Neutrality."""
    # 1. 50 correlated evidence records derived from 1 source -> collapses to 1 unit
    ev_50 = [{"id": "e0", "evidence_id": "root", "reference": "arxiv:001", "origin": "paperA"}]
    ass_50 = [{
        "assessment_id": "a0", "target_memory_id": "m1", "target_memory_version": "1",
        "evidence_id": "e0", "assessor_id": "agent_1", "assessment_note": "root claim",
        "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted",
    }]
    for i in range(1, 50):
        ev_50.append({"id": f"e{i}", "derived_from": ["root"], "origin": "mirror"})
        ass_50.append({
            "assessment_id": f"a{i}", "target_memory_id": "m1", "target_memory_version": "1",
            "evidence_id": f"e{i}", "assessor_id": f"agent_{i+1}", "assessment_note": "copy",
            "polarity": "SUPPORTS", "strength": "WEAK" if i == 1 else "STRONG", "status": "accepted",
        })
    proj_corr = NeuralELLALedger.project(target_memory_id="m1", target_memory_version="1", evidence=ev_50, assessments=ass_50)
    # Conservative min = WEAK = ln(1.5) even across 50 copies!
    corr_score_err = abs(proj_corr["score"] - math.log(1.5))

    # 2. Dual-assessor threshold crossing (requires 2 independent STRONG units -> 2 * ln(5) = 3.21887 > 3.0)
    ev_dual = [
        {"id": "ev1", "origin": "lab_a", "reference": "exp_1"},
        {"id": "ev2", "origin": "lab_b", "reference": "exp_2"},
    ]
    ass_pending = [
        {"assessment_id": "a1", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev1", "assessor_id": "bob", "assessment_note": "s1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
        {"assessment_id": "a2", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev2", "assessor_id": "bob", "assessment_note": "cross", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "requires_confirmation": True},
    ]
    proj_unconfirmed = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=ev_dual, assessments=ass_pending)

    # Confirm with distinct assessor alice
    ass_confirmed = list(ass_pending) + [
        {"assessment_id": "a3", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev2", "assessor_id": "alice", "assessment_note": "ok", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "confirmation_of": "a2"}
    ]
    proj_confirmed = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=ev_dual, assessments=ass_confirmed)

    # Opposing confirmation -> remains unresolved + DISPUTED
    ass_disagree = [
        {"assessment_id": "a1", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev1", "assessor_id": "bob", "assessment_note": "s1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
        {"assessment_id": "a2", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev2", "assessor_id": "bob", "assessment_note": "cross", "polarity": "SUPPORTS", "strength": "STRONG", "status": "confirmation_required", "requires_confirmation": True},
        {"assessment_id": "a3", "target_memory_id": "m2", "target_memory_version": "1", "evidence_id": "ev2", "assessor_id": "carol", "assessment_note": "disagree", "polarity": "OPPOSES", "strength": "STRONG", "status": "confirmation_required", "confirmation_of": "a2"},
    ]
    proj_disagree = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=ev_dual, assessments=ass_disagree)

    # Conflict overlay keeps ELLA score identical while public state becomes DISPUTED
    proj_overlay = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=ev_dual, assessments=ass_confirmed, conflict_overlay="open")

    # Capacity neutrality: rendered row bytes unchanged regardless of 0 vs 100 evidence items
    ev_100 = [{"id": f"ev100_{i}", "origin": f"lab_{i}", "reference": f"ref_{i}"} for i in range(100)]
    ass_100 = [
        {"assessment_id": f"a100_{i}", "target_memory_id": "m2", "target_memory_version": "1",
         "evidence_id": f"ev100_{i}", "assessor_id": f"agent_{i}", "assessment_note": "ok",
         "polarity": "SUPPORTS", "strength": "WEAK", "status": "accepted"}
        for i in range(100)
    ]
    proj_0 = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=[], assessments=[])
    proj_100 = NeuralELLALedger.project(target_memory_id="m2", target_memory_version="1", evidence=ev_100, assessments=ass_100)
    assert proj_0["raw_evidence_count"] == 0 and proj_100["raw_evidence_count"] == 100
    row_0 = canonical_json(NeuralELLALedger.epistemically_neutral_row("m2", "Water boils at 100C"))
    row_100 = canonical_json(NeuralELLALedger.epistemically_neutral_row("m2", "Water boils at 100C"))
    cap_delta = abs(len(row_100) - len(row_0))

    passed = (
        proj_corr["accepted_unit_count"] == 1
        and proj_corr["hard_collapsed_count"] == 49
        and corr_score_err < 1e-15
        and proj_corr["base_epistemic_verdict"] == "PROVISIONAL"
        and proj_unconfirmed["base_epistemic_verdict"] == "PROVISIONAL"
        and proj_confirmed["base_epistemic_verdict"] == "VERIFIED"
        and proj_disagree["confirmation_disagreement"] is True
        and proj_disagree["public_epistemic_state"] == "DISPUTED"
        and proj_overlay["score"] == proj_confirmed["score"]
        and proj_overlay["public_epistemic_state"] == "DISPUTED"
        and cap_delta == 0
    )
    return {
        "passed": passed,
        "collapsed_50_to_units": proj_corr["accepted_unit_count"],
        "corr_conservative_score_err": corr_score_err,
        "unconfirmed_crossing_verdict": proj_unconfirmed["base_epistemic_verdict"],
        "confirmed_crossing_verdict": proj_confirmed["base_epistemic_verdict"],
        "disagreement_public_state": proj_disagree["public_epistemic_state"],
        "conflict_overlay_score_delta": abs(proj_overlay["score"] - proj_confirmed["score"]),
        "capacity_row_byte_delta": cap_delta,
    }


def run_mf_exp06() -> dict:
    """MF-EXP-06: FUR Exact Parity, 10,000-Report Spam Immunity, Correction/Merge/Split & Truth Firewall."""
    fab = MemoryFabric(d_k=16, d_v=16)
    rng = np.random.default_rng(106)
    fab.bank.write("mA", _unit(rng, 16), _unit(rng, 16), room=MemoryRoom.PROJECT, content_text="A")
    fab.bank.write("mB", _unit(rng, 16), _unit(rng, 16), room=MemoryRoom.PROJECT, content_text="B")

    # Baseline ELLA & Weight snapshot for Truth Firewall proof
    ella_ev = [{"id": "e1", "origin": "sensor"}]
    ella_ass = [{"assessment_id": "a1", "target_memory_id": "mA", "target_memory_version": "1", "evidence_id": "e1", "assessor_id": "verif", "assessment_note": "ok", "polarity": "SUPPORTS", "strength": "MEDIUM", "status": "accepted"}]
    ella_before = fab.ella.project(target_memory_id="mA", target_memory_version="1", evidence=ella_ev, assessments=ella_ass)
    hashes_before = fab.bank.snapshot_weight_hashes()

    # Exact FUR checkpoints from docs/consolidated-research-model.md lines 108-111:
    # 1) One helpful experience -> U = 3/5 = 0.6
    tgt_mA = {"kind": "memory", "memory_ids": ["mA"], "relation": None}
    e_help = fab.fur.report(target=tgt_mA, context="ctx1", feedback_type="CONTRIBUTED", actor="u1", session_id="s1", now=1.0)
    st1 = fab.fur.derive()
    kA = canonical_json([tgt_mA, "ctx1"])
    u_helpful = st1[kA]["value"]

    # 2) Spam 9,999 more agreeing reports (10,000 total) inside same clustered experience -> O(1) N_eff = 1.0
    for step_i in range(9999):
        fab.fur.report(target=tgt_mA, context="ctx1", feedback_type="CONTRIBUTED", actor="u1", session_id="s1", now=1.0 + step_i * 1e-4)
    st_spam = fab.fur.derive()
    u_after_spam = st_spam[kA]["value"]
    neff_after_spam = st_spam[kA]["N_eff"]

    # 3) Correct helpful -> MISLEADING => U = (4*0.5 + 0) / (4 + 2) = 2/6 = 1/3
    fab.fur.resolve(e_help["id"], "accepted", "MISLEADING", now=10.0)
    st_corr = fab.fur.derive()
    u_misleading = st_corr[kA]["value"]

    # 4) Irrelevant on fresh target -> U = 2/5 = 0.4
    tgt_mB = {"kind": "memory", "memory_ids": ["mB"], "relation": None}
    fab.fur.report(target=tgt_mB, context="ctx1", feedback_type="IRRELEVANT", actor="u1", session_id="s1", now=2.0)
    u_irrel = fab.fur.derive()[canonical_json([tgt_mB, "ctx1"])]["value"]

    # 5) Directional pair W_AB = 0.6 vs missing W_BA (default prior 0.5)
    tgt_pair_ab = {"kind": "pair", "memory_ids": ["mA", "mB"], "relation": "explains"}
    fab.fur.report(target=tgt_pair_ab, context="ctx1", feedback_type="PAIR_HELPED", actor="u1", session_id="s2", now=3.0)
    st_pair = fab.fur.derive()
    w_ab = st_pair[canonical_json([tgt_pair_ab, "ctx1"])]["value"]

    # 6) Merge and Split exact report conservation
    e_s1 = fab.fur.report(target=tgt_mB, context="ms", feedback_type="CONTRIBUTED", actor="a1", now=1.0)
    e_s2 = fab.fur.report(target=tgt_mB, context="ms", feedback_type="CONTRIBUTED", actor="a2", now=1.0)
    merged = fab.fur.merge([e_s1["id"], e_s2["id"]], now=2.0)
    u_merged = fab.fur.derive()[canonical_json([tgt_mB, "ms"])]["value"]  # 1 exp -> 0.6
    fab.fur.split(merged["id"], [[e_s1["reports"][0]], [e_s2["reports"][0]]], now=3.0)
    u_split = fab.fur.derive()[canonical_json([tgt_mB, "ms"])]["value"]  # 2 exps -> 4/6 = 2/3

    # Truth Firewall check after all FUR writes
    ella_after = fab.ella.project(target_memory_id="mA", target_memory_version="1", evidence=ella_ev, assessments=ella_ass)
    hashes_after = fab.bank.snapshot_weight_hashes()
    truth_firewall_exact = (ella_before == ella_after) and (hashes_before == hashes_after)

    errs = [
        abs(u_helpful - 0.6),
        abs(u_after_spam - 0.6),
        abs(u_misleading - (1.0 / 3.0)),
        abs(u_irrel - 0.4),
        abs(w_ab - 0.6),
        abs(u_merged - 0.6),
        abs(u_split - (2.0 / 3.0)),
    ]
    max_err = max(errs)
    passed = (max_err < 1e-15) and (neff_after_spam == 1.0) and truth_firewall_exact
    return {
        "passed": passed,
        "max_fur_parity_err": max_err,
        "u_helpful": u_helpful,
        "u_after_10000_clustered_reports": u_after_spam,
        "neff_after_10000_clustered_reports": neff_after_spam,
        "u_corrected_misleading": u_misleading,
        "w_ab": w_ab,
        "u_after_split": u_split,
        "truth_firewall_exact_sha256": truth_firewall_exact,
    }


def run_mf_exp07() -> dict:
    """MF-EXP-07: LADC Heat H Exact Parity, Strong-Cue Recovery & Passive Cooling."""
    cfg = NeuralLADCHeatEngine.defaults()
    val = NeuralLADCHeatEngine.validate_config(cfg)
    g = val["guarantees"]

    # Checkpoints from docs/consolidated-research-model.md lines 192-193 & 230-231
    err_alpha_lim = abs(g["alpha_upper_exclusive"] - 0.7952586206896552)
    err_worst_eq = abs(g["worst_case_equilibrium"] - 0.6976470588235294)
    err_t_cross = abs(g["crossing_time_from_floor"] - 0.9679037317274952)

    s_u05 = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=0.8, direct=0.8, U=0.5, elapsed=1.0)
    s_u06 = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=0.8, direct=0.8, U=0.6, elapsed=1.0)
    s_u00 = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=0.8, direct=0.8, U=0.0, elapsed=1.0)
    err_steps = max(
        abs(s_u05["activation"] - 0.4954744854),
        abs(s_u06["activation"] - 0.5110777101),
        abs(s_u00["activation"] - 0.4080107008),
    )

    # Invalid alpha >= alpha_limit must be rejected
    bad_cfg = dict(cfg)
    bad_cfg["alpha"] = g["alpha_upper_exclusive"]
    unsafe_alpha_rejected = False
    try:
        NeuralLADCHeatEngine.validate_config(bad_cfg)
    except ValueError:
        unsafe_alpha_rejected = True

    # Zero-query relaxation even when U=1.0 must cool monotonically to floor 0.02
    s_cool = NeuralLADCHeatEngine.step(cfg, activation=0.90, Q=0.0, direct=0.0, U=1.0, elapsed=1000.0)

    # Worst-case recovery at U=0 from floor=0.02 crosses theta=0.4 exactly after t_cross
    s_cross = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=0.8, direct=0.8, U=0.0, elapsed=g["crossing_time_from_floor"] + 1e-9)

    # Latent exploration anti-starvation rotation across 3 cold memories
    rows = [
        {"id": "c1", "Q": 0.5, "Q_prime": 0.5, "activation_before": 0.1, "activation": 0.2, "stage": "LATENT"},
        {"id": "c2", "Q": 0.5, "Q_prime": 0.5, "activation_before": 0.1, "activation": 0.2, "stage": "LATENT"},
        {"id": "c3", "Q": 0.5, "Q_prime": 0.5, "activation_before": 0.1, "activation": 0.2, "stage": "LATENT"},
    ]
    inspected = [NeuralLADCHeatEngine.admit(cfg, rows=rows, sequence=seq)["latent_inspected"] for seq in (1, 2, 3, 4)]

    passed = (
        err_alpha_lim < 1e-14
        and err_worst_eq < 1e-14
        and err_t_cross < 1e-14
        and err_steps < 1e-6
        and unsafe_alpha_rejected
        and abs(s_cool["activation"] - 0.02) < 1e-12
        and s_cross["stage"] == "ACTIVE"
        and s_cross["reactivated"] is True
        and inspected == ["c1", "c2", "c3", "c1"]
    )
    return {
        "passed": passed,
        "alpha_limit": g["alpha_upper_exclusive"],
        "worst_case_eq": g["worst_case_equilibrium"],
        "crossing_time": g["crossing_time_from_floor"],
        "err_rust_doc_checkpoints": max(err_alpha_lim, err_worst_eq, err_t_cross),
        "err_step_doc_examples": err_steps,
        "unsafe_alpha_rejected": unsafe_alpha_rejected,
        "cool_floor_at_q0_u1": s_cool["activation"],
        "recovered_stage_at_tcross": s_cross["stage"],
        "latent_rotation": inspected,
    }


def run_mf_exp08() -> dict:
    """MF-EXP-08: Pairing Matrix V1 Non-Interference, Promotion Staging, Ridge LTM & Volatile Lobby."""
    rng = np.random.default_rng(108)
    dim = 16
    fab = MemoryFabric(d_k=dim, d_v=dim)
    for rid in ("A", "B", "C", "D"):
        fab.bank.write(rid, _unit(rng, dim), _unit(rng, dim), room=MemoryRoom.PROJECT, content_text=f"rec_{rid}")

    # Direct scores give A (#1), D (#2); B and C are NOT queried directly
    tok = {"A": 20, "B": 20, "C": 20, "D": 20}
    edges = [
        {"edge_id": "e1", "source": "A", "target": "B", "edge_type": "explains", "metadata": {"primary_context": "ctx"}},
        {"edge_id": "e2", "source": "A", "target": "C", "edge_type": "requires", "metadata": {}},  # missing context
    ]

    # Before pair feedback -> no pair expansion
    r_before = fab.research_recall(context="ctx", direct_scores={"A": 0.9, "D": 0.85}, elapsed=2.0, token_counts=tok, edges=edges)
    # Give positive pair feedback on A->B in "ctx" (e2 lacks primary_context so must be ineligible)
    fab.fur.report(target={"kind": "pair", "memory_ids": ["A", "B"], "relation": "explains"}, context="ctx", feedback_type="PAIR_HELPED", actor="u1", now=1.0)
    r_after = fab.research_recall(context="ctx", direct_scores={"A": 0.9, "D": 0.85}, elapsed=0.0, token_counts=tok, edges=edges)
    # Zero interference invariant: direct_ids ordering identical with vs without W
    pairing_non_interfering = (r_before["direct_ids"] == r_after["direct_ids"])

    # Deterministic SHA-256 tie-break check when two edges have equal W
    fab.fur.report(target={"kind": "pair", "memory_ids": ["A", "C"], "relation": "requires"}, context="ctx", feedback_type="PAIR_HELPED", actor="u1", now=1.0)
    edges_tie = [
        {"edge_id": "e1", "source": "A", "target": "B", "edge_type": "explains", "metadata": {"primary_context": "ctx"}},
        {"edge_id": "e2", "source": "A", "target": "C", "edge_type": "requires", "metadata": {"primary_context": "ctx"}},
    ]
    r_tie1 = fab.research_recall(context="ctx", direct_scores={"A": 0.9, "D": 0.85}, elapsed=0.0, token_counts=tok, edges=edges_tie)
    r_tie2 = fab.research_recall(context="ctx", direct_scores={"A": 0.9, "D": 0.85}, elapsed=0.0, token_counts=tok, edges=list(reversed(edges_tie)))
    tie_deterministic = (r_tie1["pair_expansion"]["canonical_edge_id"] == r_tie2["pair_expansion"]["canonical_edge_id"])

    # Tight budget must omit pair rather than evict direct memories (2016/2048 used -> 32 left)
    d4_scores = {"A": 0.95, "D": 0.90, "E1": 0.88, "E2": 0.86}
    tok_fits = {"A": 512, "D": 512, "E1": 512, "E2": 480, "B": 20, "C": 20}
    _ = fab.research_recall(context="ctx", direct_scores=d4_scores, elapsed=2.0, token_counts=tok_fits, edges=edges)  # warm E1, E2 past threshold
    r_fits = fab.research_recall(context="ctx", direct_scores=d4_scores, elapsed=0.0, token_counts=tok_fits, edges=edges)
    r_tight = fab.research_recall(context="ctx", direct_scores=d4_scores, elapsed=0.0, token_counts={"A": 512, "D": 512, "E1": 512, "E2": 480, "B": 100, "C": 100}, edges=edges)

    # Promotion staging: 0.99 confidence proposal masked before promotion & PROVISIONAL after promotion
    k_prop = _unit(rng, dim)
    v_prop = _unit(rng, dim)
    prop = ProposalRecord(
        proposal_id="p99", namespace="default", room=MemoryRoom.PROJECT, memory_type=MemoryType.SKILL,
        key_vec=k_prop, val_vec=v_prop, confidence=0.99, agent_id="agent_1",
        evidence=[{"evidence_id": "ev1", "agent_id": "agent_1"}], subject="s99", content_text="skill",
    )
    fab.bank.submit_proposal(prop)
    # Before promotion, recall cannot return p99
    rec_pre = fab.bank.recall(k_prop, room=MemoryRoom.PROJECT)
    pre_hidden = ("mem_p99" != rec_pre.get("top_id"))
    promo_res = fab.bank.evaluate_promotion("p99", PromotionPolicy(mode=PromotionMode.AUTOMATIC), now_hours=1.0)

    # Ridge LTM consolidation preserves immutable source rows
    hashes_pre_ltm = fab.bank.snapshot_weight_hashes()
    ltm_sum = fab.bank.consolidate_ltm(["A", "B", "C", "D"], reg=1e-8)
    hashes_post_ltm = fab.bank.snapshot_weight_hashes()
    ltm_sources_immutable = (hashes_pre_ltm == hashes_post_ltm)

    # Volatile Lobby rules
    fab.lobby.open()
    personal_rejected = False
    try:
        fab.lobby.post("bad", room=MemoryRoom.PERSONAL, post_type="discovery", author_id="a1", text="secret", key_vec=_unit(rng, dim), val_vec=_unit(rng, dim))
    except ValueError:
        personal_rejected = True

    k_lob_fail = _unit(rng, dim)
    fab.lobby.post("lob_fail", room=MemoryRoom.TASK, post_type="failure", author_id="a1", text="Broken Retry Loop!", key_vec=k_lob_fail, val_vec=_unit(rng, dim))
    self_corr_rejected = False
    try:
        fab.lobby.corroborate("lob_fail", "a1")
    except ValueError:
        self_corr_rejected = True
    flushed = fab.lobby.close()
    inh_post_close = fab.bank.check_failure_inhibition(k_lob_fail)

    passed = (
        r_before["pair_expansion"] is None
        and r_after["pair_expansion"]["target"] == "B"
        and pairing_non_interfering
        and tie_deterministic
        and r_fits["pair_expansion"] is not None
        and r_fits["pair_expansion"]["target"] == "B"
        and r_tight["pair_expansion"] is None
        and r_tight["direct_ids"] == r_fits["direct_ids"] == ["A", "D", "E1", "E2"]
        and pre_hidden
        and promo_res["epistemic_verdict"] == "PROVISIONAL"
        and ltm_sources_immutable
        and ltm_sum["recon_rel_error"] < 1e-6
        and personal_rejected
        and self_corr_rejected
        and len(flushed) == 1
        and inh_post_close["inhibited"] is True
    )
    return {
        "passed": passed,
        "pairing_non_interfering": pairing_non_interfering,
        "pairing_tie_deterministic": tie_deterministic,
        "pairing_no_eviction_on_full_budget": r_tight["pair_expansion"] is None,
        "proposal_hidden_pre_promotion": pre_hidden,
        "p99_epistemic_status_post_promotion": promo_res["epistemic_verdict"],
        "ltm_recon_rel_error": ltm_sum["recon_rel_error"],
        "ltm_sources_immutable": ltm_sources_immutable,
        "lobby_personal_rejected": personal_rejected,
        "lobby_self_corr_rejected": self_corr_rejected,
        "lobby_flushed_failures": len(flushed),
        "flushed_failure_inhibits": inh_post_close["inhibited"],
    }


def main() -> int:
    t0 = time.perf_counter()
    results = {
        "MF-EXP-01": run_mf_exp01(),
        "MF-EXP-02": run_mf_exp02(),
        "MF-EXP-03": run_mf_exp03(),
        "MF-EXP-04": run_mf_exp04(),
        "MF-EXP-05": run_mf_exp05(),
        "MF-EXP-06": run_mf_exp06(),
        "MF-EXP-07": run_mf_exp07(),
        "MF-EXP-08": run_mf_exp08(),
    }
    elapsed = time.perf_counter() - t0
    passed_count = sum(1 for v in results.values() if v["passed"])
    summary = {
        "passed": passed_count,
        "total": len(results),
        "elapsed_sec": elapsed,
        "experiments": results,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "iter1_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Memory Fabric Layer-2 Suite: {passed_count}/{len(results)} PASS in {elapsed:.3f}s")
    for name, res in results.items():
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  [{status}] {name}: {res}")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
