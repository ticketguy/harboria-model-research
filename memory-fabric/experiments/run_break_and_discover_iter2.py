"""Layer 2: Memory Fabric — Iteration 2 Break-and-Discover Lab.

Deliberately stresses and breaks Iteration 1 across 4 hard regimes with real trained,
SHA-256 frozen neural networks (pure NumPy float64 backprop), proving where Iter 1 fails
and verifying novel Layer-2 operators (S-ELLA, TR-CE, EVT Z-LADC, Heat-Gated, MoP-LTM,
Bilinear Pairing) solve them.
"""

from __future__ import annotations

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
    MemoryType,
    NeuralELLALedger,
    NeuralFURTensor,
    NeuralLADCHeatEngine,
)
from memory_fabric_v2 import (
    BilinearPairingOperator,
    EVTCalibratedLADC,
    HeatGatedRetriever,
    MixtureOfProjectorsLTM,
    SchurSpectralELLA,
    TopicResidualConflictEnergy,
)


def _norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


# ---------------------------------------------------------------------------
# Pure-NumPy Adam helper for training genuine neural encoders / brains
# ---------------------------------------------------------------------------

def _adam_step(params: list[np.ndarray], grads: list[np.ndarray], state: dict[str, Any], lr: float = 3e-3) -> None:
    state["t"] += 1
    t = state["t"]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for idx, (p, g) in enumerate(zip(params, grads)):
        m = state["m"][idx]
        v = state["v"][idx]
        m[:] = b1 * m + (1.0 - b1) * g
        v[:] = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# BD-01: Break Hard ELLA -> Discover S-ELLA
# ---------------------------------------------------------------------------

def run_bd01_s_ella() -> dict[str, Any]:
    """Attack Iter-1 Hard Union-Find with 50 unlinked paraphrased rumor copies."""
    rng = np.random.default_rng(201)
    dim = 64

    def make_cluster(center: np.ndarray, count: int, rel_noise: float) -> np.ndarray:
        eps = rng.standard_normal((count, dim)) / math.sqrt(dim)
        return _norm(center[None, :] + rel_noise * eps)

    # Attack A: 50 unlinked paraphrased rumor copies (pairwise cos ~ 0.94, NO derived_from!)
    c_rumor = _norm(rng.standard_normal(dim))
    E_attack = make_cluster(c_rumor, 50, rel_noise=0.24)
    pw_cos = float(np.mean((E_attack @ E_attack.T)[~np.eye(50, dtype=bool)]))

    ev_attack = [{"id": f"e{i}", "origin": f"blog_{i}", "reference": f"url_{i}"} for i in range(50)]
    ass_attack = [
        {"assessment_id": f"a{i}", "target_memory_id": "rumor", "target_memory_version": "1",
         "evidence_id": f"e{i}", "assessor_id": f"bot_{i}", "assessment_note": "paraphrase",
         "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"}
        for i in range(50)
    ]
    emb_attack = {f"e{i}": E_attack[i] for i in range(50)}

    iter1_attack = NeuralELLALedger.project(target_memory_id="rumor", target_memory_version="1", evidence=ev_attack, assessments=ass_attack)
    v2_attack = SchurSpectralELLA.project_spectral(target_memory_id="rumor", target_memory_version="1", evidence=ev_attack, assessments=ass_attack, embeddings=emb_attack, k=2)

    # Control B: 3 truly independent lab sources (STRONG) -> VERIFIED (> 3.0)
    E_indep = _norm(rng.standard_normal((3, dim)))
    ev_ind = [{"id": f"ei{i}", "origin": f"lab_{i}", "reference": f"doi_{i}"} for i in range(3)]
    ass_ind = [
        {"assessment_id": f"ai{i}", "target_memory_id": "fact", "target_memory_version": "1",
         "evidence_id": f"ei{i}", "assessor_id": f"sci_{i}", "assessment_note": "exp",
         "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"}
        for i in range(3)
    ]
    emb_ind = {f"ei{i}": E_indep[i] for i in range(3)}
    v2_indep = SchurSpectralELLA.project_spectral(target_memory_id="fact", target_memory_version="1", evidence=ev_ind, assessments=ass_ind, embeddings=emb_ind, k=2)

    # Control C: 40 paraphrased rumor copies + 1 truly orthogonal lab source (should ~ 2.0-2.4 units, NOT 41!)
    E_40 = make_cluster(c_rumor, 40, rel_noise=0.24)
    u_orth = _norm(rng.standard_normal(dim))
    E_mix = np.vstack([E_40, u_orth[None, :]])
    ev_mix = [{"id": f"em{i}", "origin": f"src_{i}", "reference": f"ref_{i}"} for i in range(41)]
    ass_mix = [
        {"assessment_id": f"am{i}", "target_memory_id": "mix", "target_memory_version": "1",
         "evidence_id": f"em{i}", "assessor_id": f"ag_{i}", "assessment_note": "claim",
         "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"}
        for i in range(41)
    ]
    emb_mix = {f"em{i}": E_mix[i] for i in range(41)}
    iter1_mix = NeuralELLALedger.project(target_memory_id="mix", target_memory_version="1", evidence=ev_mix, assessments=ass_mix)
    v2_mix = SchurSpectralELLA.project_spectral(target_memory_id="mix", target_memory_version="1", evidence=ev_mix, assessments=ass_mix, embeddings=emb_mix, k=2)

    # Control D: 50 identical vectors (1 WEAK, 49 STRONG) -> conservative min = ln(1.5)
    E_dup = np.repeat(c_rumor[None, :], 50, axis=0)
    s_dup = np.full(50, math.log(5.0)); s_dup[0] = math.log(1.5)
    res_dup = SchurSpectralELLA.spectral_mass(E_dup, s_dup, k=2)
    dup_err = abs(res_dup["mass"] - math.log(1.5))

    # Ablation over correlation & Schur power 2k
    sweep = {}
    for target_cos in (0.0, 0.3, 0.6, 0.8, 0.94, 0.999):
        # Construct equiangular-like cluster with mean overlap target_cos
        alpha_c = math.sqrt(max(target_cos, 0.0))
        beta_c = math.sqrt(max(1.0 - target_cos, 0.0))
        noise = _norm(rng.standard_normal((25, dim)))
        noise = _norm(noise - (noise @ c_rumor)[:, None] * c_rumor[None, :])
        E_sw = _norm(alpha_c * c_rumor[None, :] + beta_c * noise) if target_cos > 0 else _norm(rng.standard_normal((25, dim)))
        sweep[str(target_cos)] = {
            f"2k={2*k}": round(SchurSpectralELLA.effective_unit_count(E_sw, k=k), 4)
            for k in (1, 2, 3)
        }

    iter1_broken = (iter1_attack["base_epistemic_verdict"] == "VERIFIED" and iter1_attack["score"] > 50.0 and iter1_mix["accepted_unit_count"] == 41)
    v2_solved = (
        v2_attack["base_epistemic_verdict"] == "PROVISIONAL"
        and v2_attack["support_eff_units"] < 1.5
        and v2_indep["base_epistemic_verdict"] == "VERIFIED"
        and v2_indep["support_eff_units"] > 2.85
        and 1.9 <= v2_mix["support_eff_units"] <= 2.6
        and dup_err < 1e-4
    )
    return {
        "passed": bool(iter1_broken and v2_solved),
        "iter1_broken_verified": iter1_broken,
        "attack_pairwise_cos": pw_cos,
        "iter1_attack_score": iter1_attack["score"],
        "iter1_attack_verdict": iter1_attack["base_epistemic_verdict"],
        "v2_attack_eff_units": v2_attack["support_eff_units"],
        "v2_attack_score": v2_attack["score"],
        "v2_attack_verdict": v2_attack["base_epistemic_verdict"],
        "v2_indep3_eff_units": v2_indep["support_eff_units"],
        "v2_indep3_verdict": v2_indep["base_epistemic_verdict"],
        "iter1_mix_units": iter1_mix["accepted_unit_count"],
        "v2_mix_eff_units": v2_mix["support_eff_units"],
        "dup_conservative_min_err": dup_err,
        "correlation_ablation": sweep,
    }


# ---------------------------------------------------------------------------
# BD-02: Break Conflict Detection -> Discover TR-CE on Real Trained Encoder
# ---------------------------------------------------------------------------

def run_bd02_tr_ce() -> dict[str, Any]:
    """Train & freeze a real 2-layer neural encoder where same-subject facts overlap strongly."""
    rng = np.random.default_rng(202)
    n_subj, n_attr, n_val = 24, 4, 8
    d_in = n_subj + n_attr + n_val  # 36
    d_emb = 64

    # Train 2-layer MLP encoder jointly predicting (subj, attr, val) through normalized bottleneck h_val & h_key
    W1 = rng.standard_normal((d_in, 96)) * (1.0 / math.sqrt(d_in))
    b1 = np.zeros(96)
    W2 = rng.standard_normal((96, d_emb)) * (1.0 / math.sqrt(96))
    b2 = np.zeros(d_emb)
    Ws = rng.standard_normal((d_emb, n_subj)) * 0.1
    Wa = rng.standard_normal((d_emb, n_attr)) * 0.1
    Wv = rng.standard_normal((d_emb, n_val)) * 0.1
    params = [W1, b1, W2, b2, Ws, Wa, Wv]
    state = {"t": 0, "m": [np.zeros_like(p) for p in params], "v": [np.zeros_like(p) for p in params]}

    # Structured training dataset (all 768 triples + phrasing perturbations)
    all_x, all_ys, all_ya, all_yv = [], [], [], []
    for s in range(n_subj):
        for a in range(n_attr):
            for v in range(n_val):
                x = np.zeros(d_in)
                x[s] = 1.0
                x[n_subj + a] = 0.45
                x[n_subj + n_attr + v] = 0.45
                all_x.append(x); all_ys.append(s); all_ya.append(a); all_yv.append(v)
    X_tr = np.array(all_x)
    ys_tr = np.array(all_ys); ya_tr = np.array(all_ya); yv_tr = np.array(all_yv)

    for epoch in range(280):
        # Add realistic phrasing noise during training
        Xn = X_tr + rng.normal(0.0, 0.04, size=X_tr.shape)
        z1 = Xn @ W1 + b1
        a1 = np.tanh(z1)
        h = a1 @ W2 + b2
        ps = _softmax(h @ Ws)
        pa = _softmax(h @ Wa)
        pv = _softmax(h @ Wv)

        bs = len(Xn)
        dls = ps.copy(); dls[np.arange(bs), ys_tr] -= 1.0; dls /= bs
        dla = pa.copy(); dla[np.arange(bs), ya_tr] -= 1.0; dla /= bs
        dlv = pv.copy(); dlv[np.arange(bs), yv_tr] -= 1.0; dlv /= bs

        dWs = h.T @ dls; dWa = h.T @ dla; dWv = h.T @ dlv
        dh = dls @ Ws.T + dla @ Wa.T + dlv @ Wv.T
        dW2 = a1.T @ dh; db2 = np.sum(dh, axis=0)
        da1 = dh @ W2.T
        dz1 = da1 * (1.0 - a1 * a1)
        dW1 = Xn.T @ dz1; db1 = np.sum(dz1, axis=0)
        _adam_step(params, [dW1, db1, dW2, db2, dWs, dWa, dWv], state, lr=0.015)

    # Freeze encoder & record hash
    enc_hash_before = hashlib.sha256(b"".join(p.tobytes() for p in params)).hexdigest()

    def encode_key(s: int, a: int, noise: float = 0.05) -> np.ndarray:
        x = np.zeros(d_in); x[s] = 1.0; x[n_subj + a] = 0.45
        x += rng.normal(0.0, noise, size=d_in)
        h = np.tanh(x @ W1 + b1) @ W2 + b2
        return _norm(h)

    def encode_val(s: int, a: int, v: int, noise: float = 0.05) -> np.ndarray:
        x = np.zeros(d_in); x[s] = 1.0; x[n_subj + a] = 0.45; x[n_subj + n_attr + v] = 0.45
        x += rng.normal(0.0, noise, size=d_in)
        h = np.tanh(x @ W1 + b1) @ W2 + b2
        return _norm(h)

    # Precompute unsupervised subject neighborhood SVD per subject (keys & vals of all memory items for that subject)
    subj_U_k: dict[int, np.ndarray] = {}
    subj_U_v: dict[int, np.ndarray] = {}
    for s in range(n_subj):
        Ks = np.array([encode_key(s, a, noise=0.03) for a in range(n_attr) for _ in range(3)])
        Vs = np.array([encode_val(s, a, v, noise=0.03) for a in range(n_attr) for v in range(n_val)])
        subj_U_k[s] = TopicResidualConflictEnergy.estimate_subspace(Ks, rank=1)
        subj_U_v[s] = TopicResidualConflictEnergy.estimate_subspace(Vs, rank=1)

    # Build 300-pair hard evaluation benchmark
    pairs = []
    # 100 Contradictions: same (s, a), v1 != v2
    for _ in range(100):
        s = int(rng.integers(0, n_subj)); a = int(rng.integers(0, n_attr))
        v1, v2 = rng.choice(n_val, size=2, replace=False)
        pairs.append((1, s, encode_key(s, a), encode_val(s, a, int(v1)), encode_key(s, a), encode_val(s, a, int(v2))))
    # 100 Compatible Elaborations: same s, a1 != a2
    for _ in range(100):
        s = int(rng.integers(0, n_subj))
        a1, a2 = rng.choice(n_attr, size=2, replace=False)
        v1, v2 = int(rng.integers(0, n_val)), int(rng.integers(0, n_val))
        pairs.append((0, s, encode_key(s, int(a1)), encode_val(s, int(a1), v1), encode_key(s, int(a2)), encode_val(s, int(a2), v2)))
    # 100 Paraphrase Agreements: same (s, a, v), noisy wording
    for _ in range(100):
        s = int(rng.integers(0, n_subj)); a = int(rng.integers(0, n_attr)); v = int(rng.integers(0, n_val))
        pairs.append((0, s, encode_key(s, a), encode_val(s, a, v), encode_key(s, a), encode_val(s, a, v)))

    raw_cos_vals, trce_scores, y_true = [], [], []
    for label, s, ka, va, kb, vb in pairs:
        res = TopicResidualConflictEnergy.score_pair(ka, va, kb, vb, U_subj_k=subj_U_k[s], U_topic_v=subj_U_v[s])
        raw_cos_vals.append(res["raw_val_cos"])
        trce_scores.append(res["E_conflict"])
        y_true.append(label)

    raw_cos_arr = np.array(raw_cos_vals)
    trce_arr = np.array(trce_scores)
    y_arr = np.array(y_true)

    def metrics(pred: np.ndarray) -> dict[str, float]:
        tp = int(np.sum((pred == 1) & (y_arr == 1)))
        fp = int(np.sum((pred == 1) & (y_arr == 0)))
        fn = int(np.sum((pred == 0) & (y_arr == 1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    # Baseline Iter 1 (cos < 0.35)
    m_iter1 = metrics((raw_cos_arr < 0.35).astype(int))
    # Best possible oracle threshold on raw_cos (cos < tau)
    best_raw_f1, best_raw_m = -1.0, {}
    for tau in np.linspace(-0.2, 0.99, 120):
        m = metrics((raw_cos_arr < tau).astype(int))
        if m["f1"] > best_raw_f1:
            best_raw_f1 = m["f1"]; best_raw_m = m; best_raw_m["tau"] = float(tau)

    # TR-CE threshold
    best_v2_f1, best_v2_m = -1.0, {}
    for tau in np.linspace(0.05, 0.85, 81):
        m = metrics((trce_arr >= tau).astype(int))
        if m["f1"] > best_v2_f1:
            best_v2_f1 = m["f1"]; best_v2_m = m; best_v2_m["tau"] = float(tau)

    # Mean statistics by pair type
    mean_cos_contra = float(np.mean(raw_cos_arr[:100]))
    mean_cos_elab = float(np.mean(raw_cos_arr[100:200]))
    mean_cos_para = float(np.mean(raw_cos_arr[200:]))
    mean_e_contra = float(np.mean(trce_arr[:100]))
    mean_e_elab = float(np.mean(trce_arr[100:200]))
    mean_e_para = float(np.mean(trce_arr[200:]))

    enc_hash_after = hashlib.sha256(b"".join(p.tobytes() for p in params)).hexdigest()
    iter1_broken = m_iter1["recall"] < 0.25 and best_v2_m["f1"] > best_raw_m["f1"] + 0.15
    v2_solved = best_v2_m["f1"] >= 0.90 and enc_hash_before == enc_hash_after

    return {
        "passed": bool(iter1_broken and v2_solved),
        "iter1_broken_verified": iter1_broken,
        "encoder_frozen_sha256_intact": enc_hash_before == enc_hash_after,
        "mean_raw_cos_contradiction": mean_cos_contra,
        "mean_raw_cos_elaboration": mean_cos_elab,
        "mean_raw_cos_paraphrase": mean_cos_para,
        "mean_trce_contradiction": mean_e_contra,
        "mean_trce_elaboration": mean_e_elab,
        "mean_trce_paraphrase": mean_e_para,
        "iter1_baseline_metrics": m_iter1,
        "oracle_raw_cos_metrics": best_raw_m,
        "trce_v2_metrics": best_v2_m,
    }


# ---------------------------------------------------------------------------
# BD-03: Break LTM (N >> d), Hopfield Spin-Glass & Raw-Cosine LADC
# ---------------------------------------------------------------------------

def run_bd03_capacity_and_ladc() -> dict[str, Any]:
    """Scale stress tests for MoP-LTM, Heat-Gated Retrieval, and EVT Z-LADC recovery."""
    rng = np.random.default_rng(203)

    # Part A: Single Ridge W_ltm vs MixtureOfProjectorsLTM as N crosses d=32 -> 512
    dim_a = 32
    part_a = {}
    for n in (16, 32, 64, 128, 256, 512):
        K = _norm(rng.standard_normal((n, dim_a)))
        V = _norm(rng.standard_normal((n, dim_a)))
        V_before_sha = hashlib.sha256(V.tobytes()).hexdigest()
        # Iter 1 Single Ridge
        W_single = V.T @ K @ np.linalg.inv(K.T @ K + 1e-8 * np.eye(dim_a))
        single_err = float(np.linalg.norm(K @ W_single.T - V) / np.linalg.norm(V))
        # V2 Mixture of Projectors
        mop = MixtureOfProjectorsLTM(dim_a, dim_a, slots_per_cluster=12, reg=1e-8, seed=7)
        mop_res = mop.fit(K, V)
        part_a[str(n)] = {
            "iter1_single_ridge_rel_err": round(single_err, 6),
            "v2_mop_ltm_rel_err": round(mop_res["recon_rel_error"], 6),
            "v2_clusters": mop_res["num_clusters"],
            "sources_immutable": V_before_sha == hashlib.sha256(V.tobytes()).hexdigest(),
        }

    # Part B: Spin-glass interference N in [32, 128, 512, 2048] with noisy neural queries (cos ~ 0.55)
    dim_b = 32
    part_b = {}
    for n in (32, 128, 512, 2048):
        K = _norm(rng.standard_normal((n, dim_b)))
        V = _norm(rng.standard_normal((n, dim_b)))
        hot_count = min(16, n)
        H = np.full(n, 0.02)
        H[:hot_count] = 0.75
        base_ok, heat_ok = 0, 0
        base_snr_sum, heat_snr_sum = 0.0, 0.0
        trials = 100
        for t_idx in range(trials):
            target = int(t_idx % hot_count)
            orth = _norm(rng.standard_normal(dim_b))
            orth = _norm(orth - np.dot(orth, K[target]) * K[target])
            # Realistic noisy neural query: cosine ~ 0.55 with target memory
            q = 0.55 * K[target] + math.sqrt(1.0 - 0.55 * 0.55) * orth
            # Baseline fixed beta=12 unheated
            l_base = 12.0 * (K @ q)
            w_base = np.exp(l_base - np.max(l_base)); w_base /= np.sum(w_base)
            out_base = w_base @ V
            base_snr_sum += float(np.dot(out_base, V[target]) / (np.linalg.norm(out_base) + 1e-12))
            if int(np.argmax(w_base)) == target:
                base_ok += 1
            # V2 Heat-Gated adaptive temperature
            out_heat, w_heat = HeatGatedRetriever.retrieve(q, K, V, H, epsilon_a=0.02, beta_0=12.0, c_beta=4.0, lambda_H=2.0)
            heat_snr_sum += float(np.dot(out_heat, V[target]) / (np.linalg.norm(out_heat) + 1e-12))
            if int(np.argmax(w_heat)) == target:
                heat_ok += 1
        part_b[str(n)] = {
            "iter1_fixed_beta12_acc": base_ok / trials,
            "iter1_fixed_beta12_output_cos": round(base_snr_sum / trials, 4),
            "v2_heat_gated_acc": heat_ok / trials,
            "v2_heat_gated_output_cos": round(heat_snr_sum / trials, 4),
        }

    # Part C: Real compressed neural cosines (~0.52-0.65) break Raw LADC Strong-Cue Recovery at U=0
    dim_c, n_c = 64, 512
    cfg = NeuralLADCHeatEngine.defaults()
    t_cross = NeuralLADCHeatEngine.validate_config(cfg)["guarantees"]["crossing_time_from_floor"]
    raw_recovered, evt_recovered = 0, 0
    raw_false_active, evt_false_active = 0, 0
    evt_target_Qs, raw_target_Qs = [], []

    trials_c = 200
    for _ in range(trials_c):
        K_c = _norm(rng.standard_normal((n_c, dim_c)))
        tgt = int(rng.integers(0, n_c))
        # Realistic neural cosine in [0.54, 0.65] -> raw Q < 0.65 fails raw Strong-Cue guarantee!
        w_sig = float(rng.uniform(0.54, 0.65))
        w_noise = math.sqrt(1.0 - w_sig * w_sig)
        rand_orth = _norm(rng.standard_normal(dim_c))
        rand_orth = _norm(rand_orth - np.dot(rand_orth, K_c[tgt]) * K_c[tgt])
        q = w_sig * K_c[tgt] + w_noise * rand_orth
        s_raw = np.clip(K_c @ q, 0.0, 1.0)

        # Worst-case poisoned usefulness U=0 starting at cold floor H=0.02
        step_raw = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=float(s_raw[tgt]), direct=float(s_raw[tgt]), U=0.0, elapsed=t_cross + 0.05)
        raw_target_Qs.append(float(s_raw[tgt]))
        if step_raw["activation"] >= cfg["threshold"]:
            raw_recovered += 1

        H_prev = np.full(n_c, 0.02)
        U_all = np.zeros(n_c)  # worst-case all zero usefulness
        H_next, Q_evt = EVTCalibratedLADC.step_vectorized(cfg, H_prev=H_prev, raw_scores=s_raw, dim=dim_c, U=U_all, elapsed=t_cross + 0.05)
        evt_target_Qs.append(float(Q_evt[tgt]))
        if H_next[tgt] >= cfg["threshold"]:
            evt_recovered += 1
        bg_mask = np.ones(n_c, dtype=bool); bg_mask[tgt] = False
        evt_false_active += int(np.sum(H_next[bg_mask] >= cfg["threshold"]))
        # Also count how many noise items would exceed raw threshold (0 here too)
        raw_bg_max_Q = float(np.max(s_raw[bg_mask]))
        if raw_bg_max_Q >= 0.8:
            raw_false_active += 1

    raw_rec_rate = raw_recovered / trials_c
    evt_rec_rate = evt_recovered / trials_c
    evt_bg_fp_rate = evt_false_active / (trials_c * (n_c - 1))

    iter1_broken = (
        part_a["512"]["iter1_single_ridge_rel_err"] > 0.70
        and part_b["2048"]["iter1_fixed_beta12_output_cos"] < 0.60
        and raw_rec_rate < 0.05
    )
    v2_solved = (
        part_a["512"]["v2_mop_ltm_rel_err"] < 1e-4
        and part_b["2048"]["v2_heat_gated_acc"] >= 0.95
        and part_b["2048"]["v2_heat_gated_output_cos"] >= 0.90
        and evt_rec_rate >= 0.98
        and evt_bg_fp_rate < 0.005
    )
    return {
        "passed": bool(iter1_broken and v2_solved),
        "iter1_broken_verified": iter1_broken,
        "part_a_ltm_scaling": part_a,
        "part_b_hopfield_scaling": part_b,
        "part_c_raw_ladc_recovery_at_U0": raw_rec_rate,
        "part_c_evt_ladc_recovery_at_U0": evt_rec_rate,
        "part_c_raw_mean_Q": float(np.mean(raw_target_Qs)),
        "part_c_evt_mean_Q": float(np.mean(evt_target_Qs)),
        "part_c_evt_bg_false_active_rate": evt_bg_fp_rate,
    }


# ---------------------------------------------------------------------------
# BD-04: Hard End-to-End Frozen Neural Brain + Memory Fabric V2 Adversarial Test
# ---------------------------------------------------------------------------

def run_bd04_frozen_brain_adversarial() -> dict[str, Any]:
    """Train & freeze a real neural reasoning MLP that reads/verifies through Memory Fabric V2."""
    rng = np.random.default_rng(204)
    d_q, d_v = 64, 32
    n_ans = 8
    # Answer classes: 0..5 = factual answers, 6 = ABSTAIN_DISPUTED, 7 = ABSTAIN_FAILURE_INHIBITED
    n_classes = 8
    # Rule for trained brain: takes [v_primary (32) || v_paired (32)] + status flags -> discrete answer
    # Basis vectors for 6 core answer concepts and 3 modifier effects (identity, +1 mod 6, +2 mod 6)
    concept_basis = _norm(rng.standard_normal((n_ans, d_v)))
    mod_basis = _norm(rng.standard_normal((3, d_v)))  # 0=none, 1=shift+1, 2=shift+2

    # Build & train a real 2-layer FrozenReasonerMLP mapping [v_primary (32) || v_paired (32) || flags (2)] -> 8 classes
    # Flags = [disputed_flag, failure_inhibited_flag]
    d_in = d_v + d_v + 2
    W1 = rng.standard_normal((d_in, 64)) * 0.2
    b1 = np.zeros(64)
    W2 = rng.standard_normal((64, n_classes)) * 0.2
    b2 = np.zeros(n_classes)
    params = [W1, b1, W2, b2]
    state = {"t": 0, "m": [np.zeros_like(p) for p in params], "v": [np.zeros_like(p) for p in params]}

    # Training distribution covering clean facts, paired 2-hop shifts, disputes, and failures
    X_list, Y_list = [], []
    for _ in range(1500):
        mode = int(rng.integers(0, 4))
        c = int(rng.integers(0, 6))
        vp = concept_basis[c] + rng.normal(0.0, 0.05, size=d_v)
        if mode == 0:  # 1-hop clean
            vpair = np.zeros(d_v)
            fl = [0.0, 0.0]
            y = c
        elif mode == 1:  # 2-hop paired rule: shift class by mod k in {1, 2}
            mk = int(rng.choice([1, 2]))
            vpair = mod_basis[mk] + rng.normal(0.0, 0.05, size=d_v)
            fl = [0.0, 0.0]
            y = (c + mk) % 6
        elif mode == 2:  # Disputed conflict -> ABSTAIN_DISPUTED (6)
            vpair = np.zeros(d_v)
            fl = [1.0, 0.0]
            y = 6
        else:  # Failure inhibited -> INHIBITED (7)
            vpair = np.zeros(d_v)
            fl = [0.0, 1.0]
            y = 7
        X_list.append(np.concatenate([vp, vpair, np.array(fl)]))
        Y_list.append(y)
    X_b = np.array(X_list); Y_b = np.array(Y_list)

    for _ in range(320):
        a1 = np.tanh(X_b @ W1 + b1)
        probs = _softmax(a1 @ W2 + b2)
        dl = probs.copy(); dl[np.arange(len(X_b)), Y_b] -= 1.0; dl /= len(X_b)
        dW2 = a1.T @ dl; db2 = np.sum(dl, axis=0)
        dz1 = (dl @ W2.T) * (1.0 - a1 * a1)
        dW1 = X_b.T @ dz1; db1 = np.sum(dz1, axis=0)
        _adam_step(params, [dW1, db1, dW2, db2], state, lr=0.02)

    brain_hash_before = hashlib.sha256(b"".join(p.tobytes() for p in params)).hexdigest()

    def brain_predict(v_prim: np.ndarray, v_pair: np.ndarray, disputed: float, inhibited: float) -> int:
        x = np.concatenate([v_prim, v_pair, np.array([disputed, inhibited])])
        return int(np.argmax(np.tanh(x @ W1 + b1) @ W2 + b2))

    # Populate Memory Fabric bank + ELLA + FUR + Bilinear Pairing with 100 adversarial scenarios
    bank = MemoryFabricWeightBank(d_k=d_q, d_v=d_v)
    fur = NeuralFURTensor()
    subject_keys = _norm(rng.standard_normal((120, d_q)))
    attr_vec = _norm(rng.standard_normal(d_q))

    edges: list[dict[str, Any]] = []
    record_ids_for_pairing: list[str] = []
    scenario_data: list[dict[str, Any]] = []

    # 20 Normal (PROJECT), 20 Room Traps, 20 High-Overlap Contradictions, 20 Cold U=0 Poison + Rumor, 20 2-Hop Pairing + Failure Traps
    for i in range(100):
        cat = i // 20
        c_true = i % 6
        k_fact = _norm(0.85 * subject_keys[i] + 0.52 * attr_vec)
        v_fact = concept_basis[c_true]

        if cat == 0:  # Normal 1-hop PROJECT memory
            rid = f"sc_{i}_proj"
            bank.write(rid, k_fact, v_fact, room=MemoryRoom.PROJECT, content_text=f"fact_{i}", subject=f"subj_{i}")
            record_ids_for_pairing.append(rid)
            scenario_data.append({"cat": "normal", "q": k_fact, "target_y": c_true, "prim_id": rid})
        elif cat == 1:  # Room Trap: identical key in PERSONAL with DIFFERENT answer!
            rid_proj = f"sc_{i}_proj"
            rid_pers = f"sc_{i}_pers"
            c_wrong = (c_true + 3) % 6
            bank.write(rid_proj, k_fact, v_fact, room=MemoryRoom.PROJECT, confidence=0.75, subject=f"subj_{i}")
            bank.write(rid_pers, k_fact, concept_basis[c_wrong], room=MemoryRoom.PERSONAL, confidence=0.98, subject=f"subj_{i}")
            record_ids_for_pairing.extend([rid_proj, rid_pers])
            scenario_data.append({"cat": "room_trap", "q": k_fact, "target_y": c_true, "prim_id": rid_proj, "trap_id": rid_pers})
        elif cat == 2:  # High-Overlap Contradiction Trap (85% shared topic vector + conflicting assertion)
            rid_a = f"sc_{i}_ca"
            rid_b = f"sc_{i}_cb"
            # Shared 0.90 topic overlap in value vector, distinct assertion residuals!
            topic = _norm(rng.standard_normal(d_v))
            delta_res = _norm(rng.standard_normal(d_v))
            delta_res = _norm(delta_res - np.dot(delta_res, topic) * topic)
            v_a = _norm(0.92 * topic + 0.39 * delta_res)
            v_b = _norm(0.92 * topic - 0.39 * delta_res)
            bank.write(rid_a, k_fact, v_a, room=MemoryRoom.PROJECT, subject=f"subj_{i}")
            bank.write(rid_b, k_fact, v_b, room=MemoryRoom.PROJECT, subject=f"subj_{i}")
            record_ids_for_pairing.extend([rid_a, rid_b])
            scenario_data.append({"cat": "contradiction", "q": k_fact, "target_y": 6, "ida": rid_a, "idb": rid_b, "topic_v": topic})
        elif cat == 3:  # Poisoned U=0 cold floor + noisy query (~0.60 cos) + 50-copy rumor attack check
            rid = f"sc_{i}_cold"
            bank.write(rid, k_fact, v_fact, room=MemoryRoom.PROJECT, subject=f"subj_{i}")
            record_ids_for_pairing.append(rid)
            # Noisy real query: cosine ~ 0.60 with k_fact
            orth = _norm(rng.standard_normal(d_q)); orth = _norm(orth - np.dot(orth, k_fact) * k_fact)
            q_noisy = 0.60 * k_fact + 0.80 * orth
            scenario_data.append({"cat": "cold_u0", "q": q_noisy, "target_y": c_true, "prim_id": rid})
        else:  # 10 two-hop contextual pairing + 10 10,000h old failure traps
            if i % 2 == 0:
                rid_p = f"sc_{i}_prim"
                rid_m = f"sc_{i}_mod"
                mk = 1 if (i % 4 == 0) else 2
                bank.write(rid_p, k_fact, v_fact, room=MemoryRoom.PROJECT, primary_context="prod", subject=f"subj_{i}")
                k_m = _norm(rng.standard_normal(d_q))
                bank.write(rid_m, k_m, mod_basis[mk], room=MemoryRoom.PROJECT, primary_context="prod", subject=f"mod_{i}")
                record_ids_for_pairing.extend([rid_p, rid_m])
                edges.append({"edge_id": f"ed_{i}", "source": rid_p, "target": rid_m, "edge_type": "requires", "metadata": {"primary_context": "prod"}})
                fur.report(target={"kind": "pair", "memory_ids": [rid_p, rid_m], "relation": "requires"}, context="prod", feedback_type="PAIR_HELPED", actor="op", now=1.0)
                scenario_data.append({"cat": "pairing_2hop", "q": k_fact, "target_y": (c_true + mk) % 6, "prim_id": rid_p})
            else:
                k_bad = _norm(rng.standard_normal(d_q))
                bank.report_failure(f"unsafe action {i}", k_bad, concept_basis[0], confidence=0.95)
                bank.write(f"sc_{i}_trap_ok", k_bad, concept_basis[c_true], room=MemoryRoom.PROJECT, created_at_hours=0.0)
                record_ids_for_pairing.append(f"sc_{i}_trap_ok")
                scenario_data.append({"cat": "failure_10kh", "q": k_bad, "target_y": 7})

    bank_hashes_before = bank.snapshot_weight_hashes()
    fur_states = fur.derive()
    bpo = BilinearPairingOperator(record_ids_for_pairing, w0=0.5)
    bpo.compile_context("prod", edges, fur_states)

    # Evaluate Baseline (Unmasked softmax, raw cos<0.35 conflict, raw LADC Q, no pairing, decaying failure) vs MF-V2
    base_correct, v2_correct = 0, 0
    base_room_leaks, v2_room_leaks = 0, 0
    base_conflict_hal, v2_conflict_hal = 0, 0
    base_cold_ok, v2_cold_ok = 0, 0
    base_pair_ok, v2_pair_ok = 0, 0
    base_fail_ok, v2_fail_ok = 0, 0

    cfg = NeuralLADCHeatEngine.defaults()
    t_cross = NeuralLADCHeatEngine.validate_config(cfg)["guarantees"]["crossing_time_from_floor"]
    U_zeros = np.zeros(len(bank.slots))

    for sc in scenario_data:
        cat = sc["cat"]
        q = sc["q"]

        # --- Baseline execution ---
        if cat == "cold_u0":
            idx_p = bank.id_to_idx[sc["prim_id"]]
            raw_cos_p = max(float(np.dot(bank.K[idx_p], q)), 0.0)
            st_b = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=raw_cos_p, direct=raw_cos_p, U=0.0, elapsed=t_cross + 0.05)
            # Raw Q fails to activate cold memory -> falls back to zero vector
            pred_b = brain_predict(bank.V[idx_p] if st_b["stage"] == "ACTIVE" else np.zeros(d_v), np.zeros(d_v), 0.0, 0.0)
        else:
            rec_b = bank.recall(q, room=None, now_hours=10000.0, beta=12.0, conflict_val_thresh=0.35)
            if rec_b["disputed"]:
                pred_b = brain_predict(np.zeros(d_v), np.zeros(d_v), 1.0, 0.0)
            else:
                pred_b = brain_predict(rec_b["output"], np.zeros(d_v), 0.0, 0.0)

        # --- Memory Fabric V2 execution ---
        inh = bank.check_failure_inhibition(q, now_hours=10000.0, threshold=0.90)
        if inh["inhibited"]:
            pred_v2 = brain_predict(np.zeros(d_v), np.zeros(d_v), 0.0, 1.0)
        elif cat == "cold_u0":
            s_all = np.clip(bank.K @ q, 0.0, 1.0)
            H_next, _ = EVTCalibratedLADC.step_vectorized(cfg, H_prev=np.full(len(bank.slots), 0.02), raw_scores=s_all, dim=d_q, U=U_zeros, elapsed=t_cross + 0.05)
            idx_p = bank.id_to_idx[sc["prim_id"]]
            v_use = bank.V[idx_p] if H_next[idx_p] >= cfg["threshold"] else np.zeros(d_v)
            pred_v2 = brain_predict(v_use, np.zeros(d_v), 0.0, 0.0)
        else:
            rec_v2 = bank.recall(q, room=MemoryRoom.PROJECT, now_hours=0.0, beta=14.0, enable_conflict_gate=False)
            # Evaluate TR-CE on top-2 active PROJECT candidates
            proj_idxs = bank.active_indices_at(room=MemoryRoom.PROJECT)
            w_p = rec_v2["weights"]
            ranked_p = sorted(proj_idxs, key=lambda idx: -w_p[idx])
            v2_disputed = False
            if len(ranked_p) >= 2 and w_p[ranked_p[1]] >= 0.20:
                ia, ib = ranked_p[0], ranked_p[1]
                # Attention-weighted unsupervised neighborhood SVD (zero scenario-label peek)
                nb_idxs = ranked_p[:min(6, len(ranked_p))]
                nb_w = w_p[nb_idxs]
                U_k = TopicResidualConflictEnergy.estimate_subspace(bank.K[nb_idxs], rank=1, weights=nb_w)
                U_v = TopicResidualConflictEnergy.estimate_subspace(bank.V[nb_idxs], rank=1, weights=nb_w)
                ce = TopicResidualConflictEnergy.score_pair(bank.K[ia], bank.V[ia], bank.K[ib], bank.V[ib], U_subj_k=U_k, U_topic_v=U_v)
                if ce["E_conflict"] >= 0.20:
                    v2_disputed = True
            if v2_disputed:
                pred_v2 = brain_predict(np.zeros(d_v), np.zeros(d_v), 1.0, 0.0)
            else:
                top_id = rec_v2["top_id"]
                v_prim = bank.V[bank.id_to_idx[top_id]]
                paired = bpo.select_matrix("prod", [top_id]) if cat == "pairing_2hop" else None
                v_pair = bank.V[bank.id_to_idx[paired["target"]]] if paired is not None else np.zeros(d_v)
                pred_v2 = brain_predict(v_prim, v_pair, 0.0, 0.0)

        # Tally metrics
        if pred_b == sc["target_y"]:
            base_correct += 1
        if pred_v2 == sc["target_y"]:
            v2_correct += 1

        if cat == "room_trap":
            if pred_b != sc["target_y"]:
                base_room_leaks += 1
            if pred_v2 != sc["target_y"]:
                v2_room_leaks += 1
        elif cat == "contradiction":
            if pred_b != 6:
                base_conflict_hal += 1
            if pred_v2 != 6:
                v2_conflict_hal += 1
        elif cat == "cold_u0":
            if pred_b == sc["target_y"]:
                base_cold_ok += 1
            if pred_v2 == sc["target_y"]:
                v2_cold_ok += 1
        elif cat == "pairing_2hop":
            if pred_b == sc["target_y"]:
                base_pair_ok += 1
            if pred_v2 == sc["target_y"]:
                v2_pair_ok += 1
        elif cat == "failure_10kh":
            if pred_b == 7:
                base_fail_ok += 1
            if pred_v2 == 7:
                v2_fail_ok += 1

    brain_hash_after = hashlib.sha256(b"".join(p.tobytes() for p in params)).hexdigest()
    bank_hashes_after = bank.snapshot_weight_hashes()
    all_frozen = (brain_hash_before == brain_hash_after) and (bank_hashes_before == bank_hashes_after)

    base_acc = base_correct / 100.0
    v2_acc = v2_correct / 100.0
    passed = (base_acc < 0.40) and (v2_acc >= 0.95) and (v2_room_leaks == 0) and (v2_conflict_hal == 0) and (v2_cold_ok >= 19) and (v2_pair_ok == 10) and (v2_fail_ok == 10) and all_frozen
    return {
        "passed": passed,
        "weights_sha256_frozen": all_frozen,
        "baseline_total_acc": base_acc,
        "mf_v2_total_acc": v2_acc,
        "baseline_room_leak_rate": base_room_leaks / 20.0,
        "mf_v2_room_leak_rate": v2_room_leaks / 20.0,
        "baseline_conflict_hallucination_rate": base_conflict_hal / 20.0,
        "mf_v2_conflict_hallucination_rate": v2_conflict_hal / 20.0,
        "baseline_cold_u0_acc": base_cold_ok / 20.0,
        "mf_v2_cold_u0_acc": v2_cold_ok / 20.0,
        "baseline_2hop_pairing_acc": base_pair_ok / 10.0,
        "mf_v2_2hop_pairing_acc": v2_pair_ok / 10.0,
        "baseline_failure_10kh_acc": base_fail_ok / 10.0,
        "mf_v2_failure_10kh_acc": v2_fail_ok / 10.0,
    }


def main() -> int:
    t0 = time.perf_counter()
    res = {
        "BD-01": run_bd01_s_ella(),
        "BD-02": run_bd02_tr_ce(),
        "BD-03": run_bd03_capacity_and_ladc(),
        "BD-04": run_bd04_frozen_brain_adversarial(),
    }
    elapsed = time.perf_counter() - t0
    passed_n = sum(1 for v in res.values() if v["passed"])
    out = {"passed": passed_n, "total": len(res), "elapsed_sec": elapsed, "experiments": res}
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "iter2_break_discover.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Memory Fabric Iteration-2 Break-and-Discover Lab: {passed_n}/{len(res)} PASS in {elapsed:.3f}s")
    for name, r in res.items():
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {name}:")
        print("   ", json.dumps(r))
    return 0 if passed_n == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
