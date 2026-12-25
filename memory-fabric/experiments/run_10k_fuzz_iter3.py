"""Layer 2: Memory Fabric — Iteration 3 (10,000-Test Adversarial Break-and-Fix Suite).

Runs 10,000 randomized adversarial stress tests (2,500 per Suite A/B/C/D) across
S-ELLA, TR-CE, EVT Z-LADC / LADC / Heat-Gated, and MoP-LTM / FUR / Pairing / Rooms
in either `--mode v2` (exposing real mathematical flaws) or `--mode v3` (hardened fixes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_fabric import (
    MemoryFabricWeightBank,
    MemoryRoom,
    NeuralFURTensor,
    NeuralLADCHeatEngine,
    NeuralPairingMatrixV1,
    canonical_json,
)
from memory_fabric_v2 import (
    BilinearPairingOperator,
    EVTCalibratedLADC,
    MixtureOfProjectorsLTM,
    SchurSpectralELLA,
    TopicResidualConflictEnergy,
)


def _norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


# ---------------------------------------------------------------------------
# Suite A: 2,500 Adversarial S-ELLA Tests
# ---------------------------------------------------------------------------

def run_suite_a(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    total = 2500
    subadd_fail = 0
    rumor_fail = 0
    dup_fail = 0
    indep_fail = 0
    nan_fail = 0
    counterexamples: list[dict[str, Any]] = []

    use_v3 = (mode == "v3")
    fn = SchurSpectralELLA.spectral_mass_harmonic if use_v3 and hasattr(SchurSpectralELLA, "spectral_mass_harmonic") else SchurSpectralELLA.spectral_mass

    for idx in range(total):
        kind = idx % 5
        d = int(rng.integers(12, 96))

        if kind == 0:
            # Extreme heterogeneous strengths + borderline correlation c ~ 0.45-0.49 (right below theta_c=0.5!)
            # This specifically attacks unconstrained s^T (G^4 + gamma I)^-1 s!
            m = int(rng.integers(4, 24))
            base = _norm(rng.standard_normal(d))
            # Construct vectors with positive overlap ~ 0.80 so G^4 ~ 0.41 < 0.5!
            noise = _norm(rng.standard_normal((m, d)))
            noise = _norm(noise - (noise @ base)[:, None] * base[None, :])
            rho = float(rng.uniform(0.75, 0.85))
            E = _norm(math.sqrt(rho) * base[None, :] + math.sqrt(1.0 - rho) * noise)
            strengths = rng.uniform(0.1, 0.5, size=m)
            strengths[0] = float(rng.uniform(1.5, 5.0))  # strong-weak ratio up to 50x!
            strengths[1] = float(rng.uniform(1.5, 5.0))
            res = fn(E, strengths, k=2)
            mass = res["mass"]
            if not math.isfinite(mass):
                nan_fail += 1
            elif mass < -1e-9 or mass > float(np.sum(strengths)) + 1e-7:
                subadd_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "hetero_subadd", "mass": mass, "sum_s": float(np.sum(strengths))})

        elif kind == 1:
            # Random correlation / antipodal (-u) + positive strengths
            m = int(rng.integers(2, 30))
            E = _norm(rng.standard_normal((m, d)))
            if m >= 4:
                E[1] = -E[0]
                E[2] = _norm(0.95 * E[0] + 0.31 * E[3])
            strengths = rng.choice([math.log(1.5), math.log(3.0), math.log(5.0)], size=m)
            res = fn(E, strengths, k=2)
            mass = res["mass"]
            if not math.isfinite(mass):
                nan_fail += 1
            elif mass < -1e-9 or mass > float(np.sum(strengths)) + 1e-7:
                subadd_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "antipodal_subadd", "mass": mass, "sum_s": float(np.sum(strengths))})

        elif kind == 2:
            # Unlinked paraphrased rumor flood: 20-40 copies with cos ~ 0.93-0.98 -> MUST stay < 3.0!
            m = int(rng.integers(20, 40))
            d_r = int(rng.integers(48, 128))
            center = _norm(rng.standard_normal(d_r))
            rel_noise = float(rng.uniform(0.16, 0.25))
            eps = rng.standard_normal((m, d_r)) / math.sqrt(d_r)
            E = _norm(center[None, :] + rel_noise * eps)
            strengths = np.full(m, math.log(5.0))
            res = fn(E, strengths, k=2)
            mass = res["mass"]
            if not math.isfinite(mass):
                nan_fail += 1
            elif mass >= 3.0 or mass > float(np.sum(strengths)) + 1e-7:
                rumor_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "rumor_leak", "mass": mass, "m": m})

        elif kind == 3:
            # Exact duplicates: 1 WEAK + (m-1) STRONG -> conservative min = ln(1.5)
            m = int(rng.integers(2, 35))
            v = _norm(rng.standard_normal(d))
            E = np.repeat(v[None, :], m, axis=0)
            strengths = np.full(m, math.log(5.0))
            strengths[int(rng.integers(0, m))] = math.log(1.5)
            res = fn(E, strengths, k=2)
            if abs(res["mass"] - math.log(1.5)) > 1e-3:
                dup_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "dup_min", "mass": res["mass"], "expected": math.log(1.5)})

        else:
            # 3 orthogonal independent STRONG sources -> MUST reach >= 3.0
            d_orth = max(d, 32)
            Q, _ = np.linalg.qr(rng.standard_normal((d_orth, 3)))
            E = Q.T
            strengths = np.full(3, math.log(5.0))
            res = fn(E, strengths, k=2)
            if res["mass"] < 3.0:
                indep_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "indep_under", "mass": res["mass"]})

    passed = total - (subadd_fail + rumor_fail + dup_fail + indep_fail + nan_fail)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "subadd_fail": subadd_fail,
        "rumor_fail": rumor_fail,
        "dup_fail": dup_fail,
        "indep_fail": indep_fail,
        "nan_fail": nan_fail,
        "counterexamples": counterexamples,
    }


# ---------------------------------------------------------------------------
# Suite B: 2,500 Adversarial TR-CE Conflict Tests
# ---------------------------------------------------------------------------

def run_suite_b(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    del mode
    total = 2500
    tp = fp = fn = tn = nan_fail = 0
    tau = 0.14
    counterexamples: list[dict[str, Any]] = []

    for idx in range(total):
        d = int(rng.integers(32, 96))
        n_attr = int(rng.integers(3, 8))
        # Orthogonal subject/attribute/value prototype basis per trial
        basis, _ = np.linalg.qr(rng.standard_normal((d, 1 + n_attr + 4)))
        u_subj = basis[:, 0]
        u_attrs = basis[:, 1 : 1 + n_attr].T
        u_vals = basis[:, 1 + n_attr :].T

        w_s = float(rng.uniform(0.65, 0.88))
        rem = math.sqrt(1.0 - w_s * w_s)
        w_a = rem * 0.72
        w_v = rem * math.sqrt(1.0 - 0.72 * 0.72)

        def mk_kv(a_i: int, v_i: int, noise_scale: float) -> tuple[np.ndarray, np.ndarray]:
            nk = rng.standard_normal(d) / math.sqrt(d)
            nv = rng.standard_normal(d) / math.sqrt(d)
            k = _norm(w_s * u_subj + rem * u_attrs[a_i] + noise_scale * nk)
            v = _norm(w_s * u_subj + w_a * u_attrs[a_i] + w_v * u_vals[v_i] + noise_scale * nv)
            return k, v

        # Neighborhood pool across all attributes for unsupervised SVD
        pool_k, pool_v = [], []
        for ai in range(n_attr):
            vi = int(rng.integers(0, 4))
            kk, vv = mk_kv(ai, vi, 0.04)
            pool_k.append(kk); pool_v.append(vv)

        cls = idx % 3
        noise_s = float(rng.uniform(0.02, 0.11))
        if cls == 0:
            # Contradiction (including identical keys every 5th case!)
            a_i = int(rng.integers(0, n_attr))
            v1, v2 = rng.choice(4, size=2, replace=False)
            ka, va = mk_kv(a_i, int(v1), noise_s)
            if idx % 15 == 0:
                kb = ka.copy()
                _, vb = mk_kv(a_i, int(v2), noise_s)
            else:
                kb, vb = mk_kv(a_i, int(v2), noise_s)
            true_conflict = 1
        elif cls == 1:
            # Compatible elaboration (same subject, different attributes)
            a1, a2 = rng.choice(n_attr, size=2, replace=False)
            ka, va = mk_kv(int(a1), int(rng.integers(0, 4)), noise_s)
            kb, vb = mk_kv(int(a2), int(rng.integers(0, 4)), noise_s)
            true_conflict = 0
        else:
            # Paraphrase agreement
            a_i = int(rng.integers(0, n_attr))
            v_i = int(rng.integers(0, 4))
            ka, va = mk_kv(a_i, v_i, noise_s)
            kb, vb = mk_kv(a_i, v_i, noise_s)
            true_conflict = 0

        U_k = TopicResidualConflictEnergy.estimate_subspace(np.asarray(pool_k), rank=1)
        U_v = TopicResidualConflictEnergy.estimate_subspace(np.asarray(pool_v), rank=1)
        res = TopicResidualConflictEnergy.score_pair(ka, va, kb, vb, U_subj_k=U_k, U_topic_v=U_v)
        e_conf = res["E_conflict"]
        if not math.isfinite(e_conf):
            nan_fail += 1
            continue
        pred = 1 if e_conf >= tau else 0
        if pred == 1 and true_conflict == 1:
            tp += 1
        elif pred == 0 and true_conflict == 0:
            tn += 1
        elif pred == 1 and true_conflict == 0:
            fp += 1
            if len(counterexamples) < 5:
                counterexamples.append({"case": idx, "type": "FP", "cls": cls, "E": e_conf, "P_slot": res["P_slot"], "D_val": res["D_val"]})
        else:
            fn += 1
            if len(counterexamples) < 5:
                counterexamples.append({"case": idx, "type": "FN", "cls": cls, "E": e_conf, "P_slot": res["P_slot"], "D_val": res["D_val"]})

    passed = tp + tn
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "nan_fail": nan_fail,
        "counterexamples": counterexamples,
    }


# ---------------------------------------------------------------------------
# Suite C: 2,500 Adversarial EVT Z-LADC + Noise-Rejection Tests
# ---------------------------------------------------------------------------

def _evt_step_for_mode(
    mode: str, cfg: dict[str, Any], H_prev: np.ndarray, raw_scores: np.ndarray, dim: int, U: np.ndarray, elapsed: float
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "v3" and hasattr(EVTCalibratedLADC, "calibrate_cues_dual"):
        Q = EVTCalibratedLADC.calibrate_cues_dual(raw_scores, dim=dim)
    else:
        Q = EVTCalibratedLADC.calibrate_cues(raw_scores, dim=dim)
    d = Q
    e = float(cfg["epsilon_a"])
    alpha = float(cfg["alpha"])
    rho = float(cfg["rho"])
    delta = float(cfg["delta"])
    B = 2.0 * U - 1.0
    Q_prime = Q * (1.0 + alpha * B)
    u = rho * Q_prime
    v = rho * ((1.0 - d) + delta)
    total = u + v
    H_eq = e + (1.0 - 2.0 * e) * (u / total)
    H_next = np.clip(H_prev + (H_eq - H_prev) * (-np.expm1(-total * elapsed)), e, 1.0 - e)
    return H_next, Q


def run_suite_c(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    total = 2500
    cfg = NeuralLADCHeatEngine.defaults()
    t_cross = NeuralLADCHeatEngine.validate_config(cfg)["guarantees"]["crossing_time_from_floor"]
    dt = t_cross + 0.15

    cold_pass = cold_fail = 0
    multi_pass = multi_fail = 0
    noise_pass = noise_fail = 0
    bounds_fail = 0
    counterexamples: list[dict[str, Any]] = []

    for idx in range(total):
        n = int(rng.integers(64, 513))
        d = int(rng.integers(48, 129))
        K = _norm(rng.standard_normal((n, d)))
        H_prev = np.full(n, 0.02)
        U = np.zeros(n)  # worst-case poisoned U = 0

        if idx < 1000:
            # 1,000 Poisoned U=0 Cold Recovery cases
            tgt = int(rng.integers(0, n))
            sig = float(rng.uniform(0.54, 0.72))
            orth = _norm(rng.standard_normal(d))
            orth = _norm(orth - np.dot(orth, K[tgt]) * K[tgt])
            q = sig * K[tgt] + math.sqrt(1.0 - sig * sig) * orth
            s_raw = np.clip(K @ q, 0.0, 1.0)
            H_next, Q_cal = _evt_step_for_mode(mode, cfg, H_prev, s_raw, d, U, dt)
            if np.any(H_next < 0.02 - 1e-12) or np.any(H_next > 0.98 + 1e-12):
                bounds_fail += 1
            if H_next[tgt] >= cfg["threshold"]:
                cold_pass += 1
            else:
                cold_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "cold_miss", "sig": sig, "d": d, "n": n, "Q": float(Q_cal[tgt]), "H": float(H_next[tgt])})

        elif idx < 1500:
            # 500 Multi-target cases (2-3 simultaneous targets)
            k_tgt = int(rng.integers(2, 4))
            tgts = rng.choice(n, size=k_tgt, replace=False)
            w_each = 1.0 / math.sqrt(k_tgt)
            # Combine normalized components ~ 0.56-0.68 cosine per target
            q = _norm(np.sum(K[tgts], axis=0))
            # Check raw cosine >= 0.54 by mixing if needed
            s_raw = np.clip(K @ q, 0.0, 1.0)
            H_next, _ = _evt_step_for_mode(mode, cfg, H_prev, s_raw, d, U, dt)
            if np.all(H_next[tgts] >= cfg["threshold"]):
                multi_pass += 1
            else:
                multi_fail += 1
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "multi_miss", "min_H": float(np.min(H_next[tgts])), "min_raw": float(np.min(s_raw[tgts]))})

        else:
            # 1,000 Pure-Noise Zero-Match queries -> ZERO distractors may falsely activate!
            q = _norm(rng.standard_normal(d))
            # Project out any accidental lucky high cosine > 0.45 so it is strictly a zero-match query
            s_raw = np.clip(K @ q, 0.0, 1.0)
            mask_lucky = s_raw > 0.40
            if np.any(mask_lucky):
                K[mask_lucky] = _norm(K[mask_lucky] - (K[mask_lucky] @ q)[:, None] * q[None, :])
                s_raw = np.clip(K @ q, 0.0, 1.0)
            H_next, Q_cal = _evt_step_for_mode(mode, cfg, H_prev, s_raw, d, U, dt)
            if np.max(H_next) < cfg["threshold"]:
                noise_pass += 1
            else:
                noise_fail += 1
                worst = int(np.argmax(H_next))
                if len(counterexamples) < 5:
                    counterexamples.append({"case": idx, "kind": "noise_false_active", "n": n, "d": d, "max_s": float(np.max(s_raw)), "max_Q": float(Q_cal[worst]), "max_H": float(H_next[worst])})

    passed = cold_pass + multi_pass + noise_pass - bounds_fail
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "cold_recovery": f"{cold_pass}/1000",
        "multi_target": f"{multi_pass}/500",
        "zero_match_noise_rejected": f"{noise_pass}/1000",
        "noise_false_active_cases": noise_fail,
        "bounds_fail": bounds_fail,
        "counterexamples": counterexamples,
    }


# ---------------------------------------------------------------------------
# Suite D: 2,500 Adversarial MoP-LTM + FUR + Pairing + Room Tests
# ---------------------------------------------------------------------------

def run_suite_d(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    use_cap = (mode == "v3")
    counterexamples: list[dict[str, Any]] = []

    # 1) 500 MoP-LTM Skewed-Cone Capacity Tests (70% packed in 1 tight cone!)
    mop_pass = mop_fail = 0
    for idx in range(500):
        d = int(rng.integers(16, 33))
        n = int(rng.integers(64, 193))
        n_cone = int(0.7 * n)
        cone_dir = _norm(rng.standard_normal(d))
        eps = rng.standard_normal((n_cone, d)) / math.sqrt(d)
        K_cone = _norm(cone_dir[None, :] + 0.35 * eps)
        K_iso = _norm(rng.standard_normal((n - n_cone, d)))
        K = np.vstack([K_cone, K_iso])
        V = _norm(rng.standard_normal((n, d)))
        sha_before = hashlib.sha256(V.tobytes()).hexdigest()

        if use_cap:
            mop = MixtureOfProjectorsLTM(d, d, slots_per_cluster=max(2, d // 2), reg=1e-8, seed=idx, cap_cluster_size=True)
        else:
            mop = MixtureOfProjectorsLTM(d, d, slots_per_cluster=max(2, d // 2), reg=1e-8, seed=idx)
        res = mop.fit(K, V)
        sha_ok = (sha_before == hashlib.sha256(V.tobytes()).hexdigest())
        if res["recon_rel_error"] < 1e-3 and sha_ok:
            mop_pass += 1
        else:
            mop_fail += 1
            if len(counterexamples) < 5:
                counterexamples.append({"case": idx, "kind": "mop_cone", "n": n, "d": d, "rel_err": res["recon_rel_error"], "clusters": res["num_clusters"]})

    # 2) 1,000 Random FUR Sequences (report, duplicate, resolve, merge, split)
    fur_pass = fur_fail = 0
    for idx in range(1000):
        fur = NeuralFURTensor()
        tgt = {"kind": "memory", "memory_ids": ["m0"], "relation": None}
        exps = []
        ok = True
        for step_j in range(6):
            ft = str(rng.choice(["CONTRIBUTED", "IRRELEVANT", "MISLEADING", "UNUSED"]))
            e = fur.report(target=tgt, context="ctx", feedback_type=ft, actor=f"a{step_j % 3}", session_id=f"s{step_j % 2}", now=float(step_j))
            if e not in exps:
                exps.append(e)
        if len(exps) >= 2:
            m_exp = fur.merge([e["id"] for e in exps[:2]], now=10.0)
            if len(m_exp["reports"]) >= 2:
                half = len(m_exp["reports"]) // 2
                fur.split(m_exp["id"], [m_exp["reports"][:half], m_exp["reports"][half:]], now=11.0)
        st = fur.derive()
        for row in st.values():
            if not (0.0 <= row["value"] <= 1.0 and 0.0 <= row["positive_mass"] <= row["N_eff"] + 1e-12):
                ok = False
        if ok:
            fur_pass += 1
        else:
            fur_fail += 1

    # 3) 500 Random BilinearPairingOperator vs NeuralPairingMatrixV1 Exact Parity
    pair_pass = pair_fail = 0
    for idx in range(500):
        n_nodes = int(rng.integers(5, 25))
        rids = [f"n{i}" for i in range(n_nodes)]
        fur = NeuralFURTensor()
        edges = []
        for ei in range(int(rng.integers(8, 35))):
            s = rids[int(rng.integers(0, n_nodes))]
            t = rids[int(rng.integers(0, n_nodes))]
            rel = str(rng.choice(["explains", "requires", "warns_about", "alternative"]))
            has_ctx = bool(rng.integers(0, 3) > 0)
            ctx_val = "cA" if bool(rng.integers(0, 4) > 0) else None
            md = {"primary_context": ctx_val} if has_ctx else {}
            edges.append({"edge_id": f"e{ei}", "source": s, "target": t, "edge_type": rel, "metadata": md})
            if has_ctx and ctx_val == "cA":
                ft = str(rng.choice(["PAIR_HELPED", "PAIR_IRRELEVANT"]))
                fur.report(target={"kind": "pair", "memory_ids": [s, t], "relation": rel}, context="cA", feedback_type=ft, actor=f"a{ei}", now=float(ei))
        st = fur.derive()
        direct = list(rng.choice(rids, size=int(rng.integers(1, min(4, n_nodes))), replace=False))
        ref = NeuralPairingMatrixV1.select(context="cA", neutral=0.5, direct_ids=direct, edges=edges, fur_states=st)
        bpo = BilinearPairingOperator(rids, w0=0.5)
        bpo.compile_context("cA", edges, st)
        got = bpo.select_matrix("cA", direct)
        if ref == got:
            pair_pass += 1
        else:
            pair_fail += 1
            if len(counterexamples) < 5:
                counterexamples.append({"case": idx, "kind": "pair_mismatch", "ref": ref, "got": got})

    # 4) 500 Random Room Isolation & Append-Only Prefix Hash Checks
    room_pass = room_fail = 0
    rooms = [MemoryRoom.PERSONAL, MemoryRoom.PROJECT, MemoryRoom.TASK, MemoryRoom.UNSCOPED]
    for idx in range(500):
        dim_r = 16
        bank = MemoryFabricWeightBank(d_k=dim_r, d_v=dim_r)
        q = _norm(rng.standard_normal(dim_r))
        for j in range(6):
            rm = rooms[int(rng.integers(0, 4))]
            bank.write(f"r{j}", q, _norm(rng.standard_normal(dim_r)), room=rm, confidence=float(rng.uniform(0.3, 0.99)))
        k0 = bank.K[0].copy(); v0 = bank.V[0].copy()
        bank.update("r0", "r0_v2", q, _norm(rng.standard_normal(dim_r)), expected_hash=bank.slots[0].content_hash, timestamp_hours=5.0)
        q_room = rooms[int(rng.integers(0, 4))]
        rec = bank.recall(q, room=q_room, now_hours=10.0)
        if rec["room_leakage"] == 0.0 and np.array_equal(bank.K[0], k0) and np.array_equal(bank.V[0], v0) and bank.verify_integrity():
            room_pass += 1
        else:
            room_fail += 1

    total = 2500
    passed = mop_pass + fur_pass + pair_pass + room_pass
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "mop_ltm_skewed_cones": f"{mop_pass}/500",
        "fur_random_sequences": f"{fur_pass}/1000",
        "pairing_matrix_exact_parity": f"{pair_pass}/500",
        "room_immutability": f"{room_pass}/500",
        "counterexamples": counterexamples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["v2", "v3"], required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261127)
    res = {
        "SuiteA_SELLA": run_suite_a(args.mode, rng),
        "SuiteB_TRCE": run_suite_b(args.mode, rng),
        "SuiteC_EVT_LADC": run_suite_c(args.mode, rng),
        "SuiteD_MoP_FUR_Pair_Room": run_suite_d(args.mode, rng),
    }
    elapsed = time.perf_counter() - t0
    tot_cases = sum(r["total"] for r in res.values())
    tot_pass = sum(r["passed"] for r in res.values())
    out = {
        "mode": args.mode,
        "total_cases": tot_cases,
        "total_passed": tot_pass,
        "total_failed": tot_cases - tot_pass,
        "elapsed_sec": elapsed,
        "suites": res,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"iter3_10k_{args.mode}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"=== 10,000-Test Adversarial Fuzz [{args.mode.upper()}]: {tot_pass}/{tot_cases} PASS ({100*tot_pass/tot_cases:.2f}%) in {elapsed:.2f}s ===")
    for k, v in res.items():
        print(f"  {k}: {v['passed']}/{v['total']} (failed={v['failed']}) | { {kk: vv for kk, vv in v.items() if kk not in ('total','passed','failed','counterexamples')} }")
        if v["counterexamples"]:
            print(f"    sample counterexamples: {v['counterexamples'][:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
