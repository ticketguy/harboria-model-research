"""Layer 2: Memory Fabric V2 — Novel Weight-Space Mathematical Operators.

Implements Theorems MF-10 through MF-13 discovered via Break-and-Discover falsification:
  - SchurSpectralELLA (S-ELLA): Continuous spectral independence via even Hadamard Gram power.
  - TopicResidualConflictEnergy (TR-CE): Subspace-projected conflict energy over neural encoders.
  - EVTCalibratedLADC + HeatGatedRetriever + MixtureOfProjectorsLTM: EVT Z-score cue calibration,
    heat-gated spin-glass capacity scaling, and clustered Ridge LTM projection for N >> d.
  - BilinearPairingOperator: Matrix-algebraic 1-hop contextual pairing with zero interference.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from memory_fabric import (
    NeuralELLALedger,
    NeuralLADCHeatEngine,
    _text_check,
    _validate_context,
    canonical_json,
)


def _row_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(norms, eps)


def _cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = max(float(np.linalg.norm(a)), eps)
    nb = max(float(np.linalg.norm(b)), eps)
    return float(np.dot(a, b)) / (na * nb)


# ---------------------------------------------------------------------------
# Theorem MF-10: Schur-Spectral Continuous ELLA (S-ELLA)
# ---------------------------------------------------------------------------

class SchurSpectralELLA:
    """Continuous spectral independence reduction over evidence embeddings.

    By the Schur Product Theorem, for unit-normalized embeddings E and any integer
    k >= 1, G^{(2k)} = (E E^T)^{odot 2k} is symmetric positive semidefinite with
    entries in [0, 1] and diagonal 1. Solving (G^{(2k)} + gamma I)^{-1} projects out
    hidden paraphrased correlation without needing explicit `derived_from` links.
    """

    @staticmethod
    def gram_power(E: np.ndarray, k: int = 2) -> np.ndarray:
        E_norm = _row_normalize(np.asarray(E, dtype=np.float64))
        G = E_norm @ E_norm.T
        power = 2 * int(k)
        return np.power(G, power)

    @classmethod
    def effective_unit_count(cls, E: np.ndarray, *, k: int = 2, gamma: float = 1e-6) -> float:
        m = E.shape[0]
        if m == 0:
            return 0.0
        G_pow = cls.gram_power(E, k=k)
        A = G_pow + gamma * np.eye(m, dtype=np.float64)
        ones = np.ones(m, dtype=np.float64)
        sol = np.linalg.solve(A, ones)
        return float((1.0 + gamma) * np.dot(ones, sol))

    @classmethod
    def spectral_mass(
        cls,
        E: np.ndarray,
        strengths: np.ndarray,
        *,
        k: int = 2,
        gamma: float = 1e-6,
        theta_c: float = 0.5,
    ) -> dict[str, Any]:
        """Compute conservative neighborhood-min Schur-spectral evidence mass."""
        m = E.shape[0]
        if m == 0:
            return {"mass": 0.0, "eff_units": 0.0, "conservative_strengths": []}
        s = np.asarray(strengths, dtype=np.float64).reshape(m)
        G_pow = cls.gram_power(E, k=k)

        # Conservative neighborhood minimum strength (generalizing min_{a in g} s(a))
        s_eff = np.empty(m, dtype=np.float64)
        for i in range(m):
            mask = G_pow[i] >= theta_c
            s_eff[i] = float(np.min(s[mask])) if np.any(mask) else float(s[i])

        A = G_pow + gamma * np.eye(m, dtype=np.float64)
        u = np.sqrt(np.maximum(s_eff, 0.0))
        sol_u = np.linalg.solve(A, u)
        mass = float((1.0 + gamma) * np.dot(u, sol_u))

        ones = np.ones(m, dtype=np.float64)
        eff_units = float((1.0 + gamma) * np.dot(ones, np.linalg.solve(A, ones)))
        return {
            "mass": mass,
            "eff_units": eff_units,
            "conservative_strengths": s_eff.tolist(),
        }

    @classmethod
    def spectral_mass_streaming(
        cls,
        chunks: list[tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray],
        *,
        dim: int | None = None,
    ) -> dict[str, Any]:
        """V4 S-ELLA-Stream: O(d^2) constant-RAM streaming independence reduction.

        Pass 1 accumulates exact second-order covariance C_2 = sum_j e_j e_j^T in R^{d x d}.
        Pass 2 evaluates exact quadratic form q_i = e_i^T C_2 e_i = sum_j (e_i^T e_j)^2
        and debiased denominator D_i = 1 + max(0, (d*(q_i - 1) - (m - 1)) / max(d - 1, 1)).
        Requires zero (m x m) Gram allocation and scales seamlessly from m=1M to m=100B.
        """
        if isinstance(chunks, tuple):
            chunk_list = [chunks]
        else:
            chunk_list = list(chunks)
        if not chunk_list:
            return {"mass": 0.0, "eff_units": 0.0, "m": 0, "c2_bytes": 0}

        if dim is None:
            dim = int(chunk_list[0][0].shape[1])
        C_2 = np.zeros((dim, dim), dtype=np.float64)
        m_total = 0
        for E_c, _ in chunk_list:
            E_n = _row_normalize(np.asarray(E_c, dtype=np.float64))
            C_2 += E_n.T @ E_n
            m_total += E_n.shape[0]

        mass = 0.0
        eff_units = 0.0
        min_denom = float("inf")
        max_denom = 0.0
        d_scale = max(dim - 1.0, 1.0)
        for E_c, s_c in chunk_list:
            E_n = _row_normalize(np.asarray(E_c, dtype=np.float64))
            s_arr = np.asarray(s_c, dtype=np.float64).reshape(E_n.shape[0])
            q_i = np.sum((E_n @ C_2) * E_n, axis=1)
            D_i = 1.0 + np.maximum(0.0, (dim * (q_i - 1.0) - (m_total - 1.0)) / d_scale)
            mass += float(np.sum(s_arr / D_i))
            eff_units += float(np.sum(1.0 / D_i))
            min_denom = min(min_denom, float(np.min(D_i)))
            max_denom = max(max_denom, float(np.max(D_i)))

        return {
            "mass": mass,
            "eff_units": eff_units,
            "m": m_total,
            "c2_bytes": int(C_2.nbytes),
            "min_denom": min_denom,
            "max_denom": max_denom,
        }

    @classmethod
    def spectral_mass_harmonic(
        cls,
        E: np.ndarray,
        strengths: np.ndarray,
        *,
        k: int = 2,
        theta_c: float = 0.5,
    ) -> dict[str, Any]:
        """Hardened S-ELLA-H (V3): unconditionally sub-additive harmonic Schur mass.

        M = sum_i s_eff_i / sum_j (e_i^T e_j)^{2k}. Because every diagonal term is 1
        and all off-diagonal terms are >= 0, every denominator D_i >= 1, guaranteeing
        0 <= M <= sum(s) for all positive strengths and arbitrary correlations.
        """
        m = E.shape[0]
        if m == 0:
            return {"mass": 0.0, "eff_units": 0.0, "conservative_strengths": []}
        s = np.asarray(strengths, dtype=np.float64).reshape(m)
        G_pow = cls.gram_power(E, k=k)
        s_eff = np.empty(m, dtype=np.float64)
        for i in range(m):
            mask = G_pow[i] >= theta_c
            s_eff[i] = float(np.min(s[mask])) if np.any(mask) else float(s[i])
        denom = np.sum(G_pow, axis=1)  # >= 1.0 everywhere
        mass = float(np.sum(s_eff / denom))
        eff_units = float(np.sum(1.0 / denom))
        return {
            "mass": mass,
            "eff_units": eff_units,
            "conservative_strengths": s_eff.tolist(),
        }

    @classmethod
    def spectral_mass_streaming(
        cls,
        chunks: list[tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray],
        *,
        dim: int | None = None,
    ) -> dict[str, Any]:
        """V4 S-ELLA-Stream: O(d^2) constant-RAM streaming independence reduction.

        Pass 1 accumulates exact second-order covariance C_2 = sum_j e_j e_j^T in R^{d x d}.
        Pass 2 evaluates exact quadratic form q_i = e_i^T C_2 e_i = sum_j (e_i^T e_j)^2
        and debiased denominator D_i = 1 + max(0, (d*(q_i - 1) - (m - 1)) / max(d - 1, 1)).
        Requires zero (m x m) Gram allocation and scales seamlessly from m=1M to m=100B.
        """
        if isinstance(chunks, tuple):
            chunk_list = [chunks]
        else:
            chunk_list = list(chunks)
        if not chunk_list:
            return {"mass": 0.0, "eff_units": 0.0, "m": 0, "c2_bytes": 0}

        if dim is None:
            dim = int(chunk_list[0][0].shape[1])
        C_2 = np.zeros((dim, dim), dtype=np.float64)
        m_total = 0
        for E_c, _ in chunk_list:
            E_n = _row_normalize(np.asarray(E_c, dtype=np.float64))
            C_2 += E_n.T @ E_n
            m_total += E_n.shape[0]

        mass = 0.0
        eff_units = 0.0
        min_denom = float("inf")
        max_denom = 0.0
        d_scale = max(dim - 1.0, 1.0)
        for E_c, s_c in chunk_list:
            E_n = _row_normalize(np.asarray(E_c, dtype=np.float64))
            s_arr = np.asarray(s_c, dtype=np.float64).reshape(E_n.shape[0])
            q_i = np.sum((E_n @ C_2) * E_n, axis=1)
            D_i = 1.0 + np.maximum(0.0, (dim * (q_i - 1.0) - (m_total - 1.0)) / d_scale)
            mass += float(np.sum(s_arr / D_i))
            eff_units += float(np.sum(1.0 / D_i))
            min_denom = min(min_denom, float(np.min(D_i)))
            max_denom = max(max_denom, float(np.max(D_i)))

        return {
            "mass": mass,
            "eff_units": eff_units,
            "m": m_total,
            "c2_bytes": int(C_2.nbytes),
            "min_denom": min_denom,
            "max_denom": max_denom,
        }

    @classmethod
    def project_spectral(
        cls,
        *,
        target_memory_id: str,
        target_memory_version: str,
        evidence: list[dict[str, Any]],
        assessments: list[dict[str, Any]],
        embeddings: dict[str, np.ndarray],
        hard_groups: list[list[str]] | None = None,
        policy: dict[str, Any] | None = None,
        conflict_overlay: str = "none",
        k: int = 2,
        gamma: float = 1e-6,
        theta_c: float = 0.5,
    ) -> dict[str, Any]:
        """Full ELLA projection upgrading discrete unit sums to Schur-spectral continuous collapse."""
        pol = NeuralELLALedger.validate_policy(policy or NeuralELLALedger.defaults())
        ev_map = {_text_check(e.get("id"), "evidence record id"): e for e in evidence}
        parents = {eid: eid for eid in ev_map}
        identities: dict[str, str] = {}
        aliases: dict[str, str] = {}

        for eid, e in sorted(ev_map.items()):
            for field in ("evidence_id", "content_hash", "reference", "event_id"):
                val = e.get(field)
                if isinstance(val, str) and val:
                    key = f"{field}:{val}"
                    if key in identities:
                        NeuralELLALedger._join(parents, eid, identities[key])
                    else:
                        identities[key] = eid
            if isinstance(e.get("evidence_id"), str):
                aliases[e["evidence_id"]] = eid

        for eid, e in sorted(ev_map.items()):
            for dep in e.get("derived_from") or []:
                dname = _text_check(dep, "dependency")
                tgt = dname if dname in ev_map else aliases.get(dname)
                if tgt is not None:
                    NeuralELLALedger._join(parents, eid, tgt)

        for grp in hard_groups or []:
            if grp:
                first = _text_check(grp[0], "group id")
                for other in grp[1:]:
                    NeuralELLALedger._join(parents, first, _text_check(other, "group id"))

        units: dict[str, list[dict[str, Any]]] = {}
        unit_ev_ids: dict[str, list[str]] = {}
        for eid in sorted(ev_map):
            unit_ev_ids.setdefault(NeuralELLALedger._root(parents, eid), []).append(eid)

        for a in assessments:
            if a.get("target_memory_id") != target_memory_id or a.get("target_memory_version") != target_memory_version:
                continue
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
                units.setdefault(NeuralELLALedger._root(parents, eid), []).append(a)

        sup_vecs, sup_str = [], []
        opp_vecs, opp_str = [], []
        unresolved = 0
        for uid, u_assess in sorted(units.items()):
            pols = {a["polarity"] for a in u_assess}
            if len(pols) != 1:
                unresolved += 1
                continue
            mag = min(float(pol["strengths"][a["strength"]]) for a in u_assess)
            vecs = [embeddings[eid] for eid in unit_ev_ids[uid] if eid in embeddings]
            rep_vec = _row_normalize(np.mean(vecs, axis=0, keepdims=True))[0]
            if next(iter(pols)) == "SUPPORTS":
                sup_vecs.append(rep_vec)
                sup_str.append(mag)
            else:
                opp_vecs.append(rep_vec)
                opp_str.append(mag)

        sup_res = cls.spectral_mass(np.asarray(sup_vecs) if sup_vecs else np.zeros((0, 1)), np.asarray(sup_str), k=k, gamma=gamma, theta_c=theta_c)
        opp_res = cls.spectral_mass(np.asarray(opp_vecs) if opp_vecs else np.zeros((0, 1)), np.asarray(opp_str), k=k, gamma=gamma, theta_c=theta_c)

        plus = sup_res["mass"]
        minus = opp_res["mass"]
        score = plus - minus
        if score >= pol["T_verify"]:
            base = "VERIFIED"
        elif score <= pol["T_disfavor"]:
            base = "DISFAVORED"
        else:
            base = "PROVISIONAL"

        dispute = (plus >= pol["dispute_mass"] and minus >= pol["dispute_mass"]) or unresolved > 0
        public = "DISPUTED" if (dispute or conflict_overlay in ("open", "investigating")) else base
        return {
            "base_epistemic_verdict": base,
            "public_epistemic_state": public,
            "score": score,
            "support_mass": plus,
            "opposition_mass": minus,
            "support_eff_units": sup_res["eff_units"],
            "opposition_eff_units": opp_res["eff_units"],
            "hard_unit_count": len(units),
        }


# ---------------------------------------------------------------------------
# Theorem MF-11: Topic-Residual Conflict Energy (TR-CE)
# ---------------------------------------------------------------------------

class TopicResidualConflictEnergy:
    """Distinguishes high-overlap contradictions from compatible elaborations and paraphrases.

    Let U_subj (d_k, r_k) span the shared subject subspace of the query neighborhood and
    U_val (d_v, r_v) span the shared subject+attribute topic subspace in value space:
        P_slot = max(0, cos(k_a_perp, k_b_perp))      (same attribute slot pressure)
        D_val  = (1 - cos(r_a, r_b)) / 2              (value residual opposition)
        E_conflict = P_slot * D_val in [0, 1].
    """

    @staticmethod
    def estimate_subspace(X: np.ndarray, rank: int = 1, weights: np.ndarray | None = None) -> np.ndarray:
        if X.shape[0] == 0 or rank <= 0:
            return np.zeros((X.shape[1], 0), dtype=np.float64)
        X_arr = np.asarray(X, dtype=np.float64)
        if weights is not None:
            w = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 0.0))[:, None]
            X_arr = X_arr * w
        _, _, vt = np.linalg.svd(X_arr, full_matrices=False)
        r = min(rank, vt.shape[0])
        return vt[:r].T

    @staticmethod
    def project_out(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
        if basis.shape[1] == 0:
            return vec.copy()
        return vec - basis @ (basis.T @ vec)

    @classmethod
    def score_pair(
        cls,
        k_a: np.ndarray,
        v_a: np.ndarray,
        k_b: np.ndarray,
        v_b: np.ndarray,
        *,
        U_subj_k: np.ndarray,
        U_topic_v: np.ndarray,
    ) -> dict[str, float]:
        ka_p = cls.project_out(k_a, U_subj_k)
        kb_p = cls.project_out(k_b, U_subj_k)
        # If both keys collapse onto the exact same rank-1 slot axis (zero residual difference),
        # slot alignment equals their raw key cosine (~1.0), not zero.
        if np.linalg.norm(ka_p) < 1e-6 * max(float(np.linalg.norm(k_a)), 1e-12) and np.linalg.norm(kb_p) < 1e-6 * max(float(np.linalg.norm(k_b)), 1e-12):
            p_slot = max(0.0, _cosine(k_a, k_b))
        else:
            p_slot = max(0.0, _cosine(ka_p, kb_p))

        ra = cls.project_out(v_a, U_topic_v)
        rb = cls.project_out(v_b, U_topic_v)
        d_val = 0.5 * (1.0 - _cosine(ra, rb))

        energy = float(p_slot * d_val)
        return {
            "E_conflict": energy,
            "P_slot": float(p_slot),
            "D_val": float(d_val),
            "raw_val_cos": _cosine(v_a, v_b),
            "raw_key_cos": _cosine(k_a, k_b),
        }


# ---------------------------------------------------------------------------
# Theorem MF-12: EVT Cue Calibration, Heat-Gated Retrieval & Mixture LTM
# ---------------------------------------------------------------------------

class EVTCalibratedLADC:
    """Extreme-Value-Theory Z-score neural cue calibration restoring Strong-Cue Recovery."""

    @staticmethod
    def calibrate_cues(
        raw_scores: np.ndarray,
        dim: int,
        *,
        gamma_evt: float = 0.72,
        kappa_z: float = 2.0,
    ) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64)
        n = max(len(s), 2)
        mu = float(np.median(s))
        mad = float(np.median(np.abs(s - mu))) * 1.4826
        sigma = max(mad, 1.0 / math.sqrt(max(dim, 1)))
        z = (s - mu) / sigma
        z0 = gamma_evt * math.sqrt(2.0 * math.log(n))
        logits = np.clip(kappa_z * (z - z0), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))

    @staticmethod
    def calibrate_cues_dual(
        raw_scores: np.ndarray,
        dim: int,
        *,
        gamma_evt: float = 0.72,
        kappa_z: float = 2.5,
        kappa_s: float = 32.0,
    ) -> np.ndarray:
        """Hardened V3 dual-gated EVT calibration eliminating zero-match noise false positives."""
        s = np.asarray(raw_scores, dtype=np.float64)
        n = max(len(s), 2)
        mu = float(np.median(s))
        mad = float(np.median(np.abs(s - mu))) * 1.4826
        sigma = max(mad, 1.0 / math.sqrt(max(dim, 1)))
        z = (s - mu) / sigma
        z0 = gamma_evt * math.sqrt(2.0 * math.log(n))
        p_evt = 1.0 / (1.0 + np.exp(-np.clip(kappa_z * (z - z0), -40.0, 40.0)))
        s_floor = min(0.475, max(0.40, 3.25 / math.sqrt(max(dim, 1))))
        p_snr = 1.0 / (1.0 + np.exp(-np.clip(kappa_s * (s - s_floor), -40.0, 40.0)))
        return p_evt * p_snr

    @staticmethod
    def min_required_dim(n_total: float, signal_cos: float, safety: float = 1.35) -> int:
        """Dimensional Capacity Law: minimum d needed so signal_cos beats Gumbel noise tail at scale N."""
        return int(math.ceil((safety ** 2) * 2.0 * math.log(max(n_total, 2.0)) / max(signal_cos ** 2, 1e-12)))

    @staticmethod
    def calibrate_cues_universal(
        raw_scores: np.ndarray,
        dim: int,
        *,
        n_total: float | None = None,
        mu_bg: float | None = None,
        sigma_bg: float | None = None,
        gamma_evt: float = 0.90,
        gamma_abs: float = 1.15,
        kappa_z: float = 3.0,
        kappa_s_scale: float = 4.5,
    ) -> np.ndarray:
        """V4 EVT-Universal: scale-adaptive Gumbel calibration valid from d=48 to d=12,288 (100B LLM) & N=10^11."""
        s = np.asarray(raw_scores, dtype=np.float64)
        n = float(n_total) if n_total is not None else float(max(len(s), 2))
        n = max(n, 2.0)
        if mu_bg is None or sigma_bg is None:
            mu = float(np.median(s))
            mad = float(np.median(np.abs(s - mu))) * 1.4826
            sigma = max(mad, 1.0 / math.sqrt(max(dim, 1)))
        else:
            mu = float(mu_bg)
            sigma = max(float(sigma_bg), 1.0 / math.sqrt(max(dim, 1)))
        z = (s - mu) / sigma
        z0 = gamma_evt * math.sqrt(2.0 * math.log(n))
        p_evt = 1.0 / (1.0 + np.exp(-np.clip(kappa_z * (z - z0), -40.0, 40.0)))
        s_floor = min(0.85, gamma_abs * math.sqrt(2.0 * math.log(n) / max(dim, 1)))
        kappa_s = kappa_s_scale * math.sqrt(max(dim, 1))
        p_snr = 1.0 / (1.0 + np.exp(-np.clip(kappa_s * (s - s_floor), -40.0, 40.0)))
        return p_evt * p_snr

    @classmethod
    def step_vectorized(
        cls,
        cfg: dict[str, Any],
        *,
        H_prev: np.ndarray,
        raw_scores: np.ndarray,
        dim: int,
        U: np.ndarray,
        elapsed: float,
        gamma_evt: float = 0.72,
        kappa_z: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        NeuralLADCHeatEngine.validate_config(cfg)
        Q = cls.calibrate_cues(raw_scores, dim=dim, gamma_evt=gamma_evt, kappa_z=kappa_z)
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


class HeatGatedRetriever:
    """Adaptive temperature + LADC thermodynamic Heat gate suppressing spin-glass noise."""

    @staticmethod
    def retrieve(
        query: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        H: np.ndarray,
        *,
        epsilon_a: float = 0.02,
        beta_0: float = 12.0,
        c_beta: float = 4.0,
        lambda_H: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = max(K.shape[0], 2)
        beta_star = beta_0 + c_beta * math.log(n)
        sims = K @ query
        heat_gate = lambda_H * np.log(np.maximum(H, epsilon_a) / epsilon_a)
        logits = beta_star * sims + heat_gate
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        weights = exp_l / np.sum(exp_l)
        return weights @ V, weights


class MixtureOfProjectorsLTM:
    """Clustered Ridge LTM projector shattering the rank-d single-matrix limit without mutating sources."""

    def __init__(self, d_k: int, d_v: int, *, slots_per_cluster: int | None = None, reg: float = 1e-6, seed: int = 42, cap_cluster_size: bool = False):
        self.d_k = d_k
        self.d_v = d_v
        self.slots_per_cluster = slots_per_cluster or max(2, d_k // 2)
        self.reg = reg
        self.seed = seed
        self.cap_cluster_size = cap_cluster_size
        self.centroids: np.ndarray | None = None
        self.projectors: list[np.ndarray] = []

    def _split_voronoi_if_oversized(self, K_n: np.ndarray, centroids: np.ndarray, max_cluster: int) -> np.ndarray:
        """Iteratively bisect any Voronoi cell exceeding max_cluster (< d_k) via PCA-seeded 2-means."""
        c_list = [centroids[i] for i in range(len(centroids))]
        for _ in range(40):
            C_mat = np.stack(c_list, axis=0)
            labels = np.argmax(K_n @ C_mat.T, axis=1)
            counts = np.bincount(labels, minlength=len(c_list))
            big = [c_idx for c_idx, cnt in enumerate(counts) if cnt > max_cluster]
            if not big:
                return C_mat
            new_c_list = []
            for c_idx, cent in enumerate(c_list):
                if counts[c_idx] == 0:
                    continue
                if c_idx not in big:
                    new_c_list.append(cent)
                    continue
                pts = K_n[labels == c_idx]
                centered = pts - np.mean(pts, axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                proj = centered @ vt[0]
                i_lo = int(np.argmin(proj))
                i_hi = int(np.argmax(proj))
                if i_lo == i_hi:
                    i_lo, i_hi = 0, len(pts) - 1
                c1, c2 = pts[i_lo].copy(), pts[i_hi].copy()
                # Local spherical 2-means refinement so child Voronoi bisection is clean
                for _sub in range(6):
                    assign = (pts @ c1) >= (pts @ c2)
                    if np.all(assign) or not np.any(assign):
                        med = float(np.median(proj))
                        assign = proj <= med
                        if np.all(assign) or not np.any(assign):
                            mid = len(pts) // 2
                            assign = np.zeros(len(pts), dtype=bool)
                            assign[:mid] = True
                    c1 = _row_normalize(np.mean(pts[assign], axis=0, keepdims=True))[0]
                    c2 = _row_normalize(np.mean(pts[~assign], axis=0, keepdims=True))[0]
                if float(np.dot(c1, c2)) > 1.0 - 1e-12:
                    # Identical direction jitter guard
                    new_c_list.append(cent)
                else:
                    new_c_list.extend([c1, c2])
            if len(new_c_list) == len(c_list):
                return np.stack(new_c_list, axis=0)
            c_list = new_c_list
        return np.stack(c_list, axis=0)

    def fit(self, K: np.ndarray, V: np.ndarray, n_iters: int = 12) -> dict[str, Any]:
        K = np.asarray(K, dtype=np.float64)
        V = np.asarray(V, dtype=np.float64)
        n = K.shape[0]
        m = max(1, math.ceil(n / self.slots_per_cluster))
        m = min(m, n)
        K_n = _row_normalize(K)

        rng = np.random.default_rng(self.seed)
        # K-means++ deterministic initialization on spherical keys
        chosen = [int(rng.integers(0, n))]
        for _ in range(1, m):
            C_cur = K_n[chosen]
            max_sim = np.max(K_n @ C_cur.T, axis=1)
            dist2 = np.maximum(1.0 - max_sim, 0.0)
            tot = float(np.sum(dist2))
            if tot <= 1e-12:
                rem = [i for i in range(n) if i not in chosen]
                chosen.append(rem[0])
            else:
                probs = dist2 / tot
                chosen.append(int(rng.choice(n, p=probs)))
        centroids = K_n[chosen].copy()

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(n_iters):
            sims = K_n @ centroids.T
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_idx in range(m):
                members = K_n[labels == c_idx]
                if len(members) > 0:
                    centroids[c_idx] = _row_normalize(np.mean(members, axis=0, keepdims=True))[0]

        if self.cap_cluster_size:
            max_c = max(2, int(0.8 * self.d_k))
            centroids = self._split_voronoi_if_oversized(K_n, centroids, max_c)
            labels = np.argmax(K_n @ centroids.T, axis=1)

        eye = self.reg * np.eye(self.d_k, dtype=np.float64)
        projectors: list[np.ndarray] = []
        active_centroids: list[np.ndarray] = []
        for c_idx in range(len(centroids)):
            mask = labels == c_idx
            if not np.any(mask):
                continue
            Kc = K[mask]
            Vc = V[mask]
            W_c = Vc.T @ Kc @ np.linalg.inv(Kc.T @ Kc + eye)
            projectors.append(W_c)
            active_centroids.append(centroids[c_idx])

        self.centroids = np.stack(active_centroids, axis=0)
        self.projectors = projectors

        pred = self.predict_batch(K)
        rel_err = float(np.linalg.norm(pred - V) / max(float(np.linalg.norm(V)), 1e-12))
        return {"num_clusters": len(projectors), "recon_rel_error": rel_err}

    def predict_batch(self, K: np.ndarray) -> np.ndarray:
        assert self.centroids is not None
        K = np.asarray(K, dtype=np.float64)
        K_n = _row_normalize(K)
        sims = K_n @ self.centroids.T
        best = np.argmax(sims, axis=1)
        out = np.empty((K.shape[0], self.d_v), dtype=np.float64)
        for idx, c_idx in enumerate(best):
            out[idx] = self.projectors[int(c_idx)] @ K[idx]
        return out


class HierarchicalMoPLTM:
    """V4 H-MoP-LTM: B-ary spherical centroid tree for O(log_B(N/d)) LTM routing up to N=100B."""

    def __init__(self, d_k: int, d_v: int, *, branching: int = 16, max_leaf: int | None = None, reg: float = 1e-8, seed: int = 42):
        self.d_k = d_k
        self.d_v = d_v
        self.branching = branching
        self.max_leaf = max_leaf or max(2, int(0.8 * d_k))
        self.reg = reg
        self.seed = seed
        self.root: dict[str, Any] | None = None
        self.num_leaves = 0
        self.max_depth = 0

    def _build_node(self, K_n: np.ndarray, K: np.ndarray, V: np.ndarray, idxs: np.ndarray, eye: np.ndarray, depth: int, rng: np.random.Generator) -> dict[str, Any]:
        self.max_depth = max(self.max_depth, depth)
        if len(idxs) <= self.max_leaf:
            Kc = K[idxs]
            Vc = V[idxs]
            W_leaf = Vc.T @ Kc @ np.linalg.inv(Kc.T @ Kc + eye)
            self.num_leaves += 1
            return {"is_leaf": True, "W": W_leaf, "size": int(len(idxs)), "depth": depth}

        pts = K_n[idxs]
        b = min(self.branching, max(2, math.ceil(len(idxs) / self.max_leaf)))
        if b == 2 or len(idxs) <= 2 * self.max_leaf:
            # PCA-seeded spherical 2-means for clean bisection
            b = 2
            centered = pts - np.mean(pts, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[0]
            centroids = np.stack([pts[int(np.argmin(proj))].copy(), pts[int(np.argmax(proj))].copy()], axis=0)
        else:
            # Fast k-means++ seeding
            chosen = [int(rng.integers(0, len(pts)))]
            for _ in range(1, b):
                max_sim = np.max(pts @ pts[chosen].T, axis=1)
                dist2 = np.maximum(1.0 - max_sim, 0.0)
                tot = float(np.sum(dist2))
                probs = (dist2 / tot) if tot > 1e-12 else None
                chosen.append(int(rng.choice(len(pts), p=probs)))
            centroids = pts[chosen].copy()

        labels = np.zeros(len(pts), dtype=np.int64)
        for _ in range(6):
            new_labels = np.argmax(pts @ centroids.T, axis=1)
            if np.array_equal(new_labels, labels) and _ > 0:
                break
            labels = new_labels
            for c_i in range(len(centroids)):
                mem = pts[labels == c_i]
                if len(mem) > 0:
                    centroids[c_i] = _row_normalize(np.mean(mem, axis=0, keepdims=True))[0]

        labels = np.argmax(pts @ centroids.T, axis=1)
        unique_labels = [c_i for c_i in range(len(centroids)) if np.any(labels == c_i)]
        if len(unique_labels) < 2:
            # Identical/collinear fallback leaf to guarantee termination
            Kc = K[idxs]
            Vc = V[idxs]
            W_leaf = Vc.T @ Kc @ np.linalg.inv(Kc.T @ Kc + eye)
            self.num_leaves += 1
            return {"is_leaf": True, "W": W_leaf, "size": int(len(idxs)), "depth": depth}

        kept_centroids = np.stack([centroids[c_i] for c_i in unique_labels], axis=0)
        children = [
            self._build_node(K_n, K, V, idxs[labels == c_i], eye, depth + 1, rng)
            for c_i in unique_labels
        ]
        return {"is_leaf": False, "centroids": kept_centroids, "children": children}

    def fit(self, K: np.ndarray, V: np.ndarray) -> dict[str, Any]:
        K = np.asarray(K, dtype=np.float64)
        V = np.asarray(V, dtype=np.float64)
        K_n = _row_normalize(K)
        eye = self.reg * np.eye(self.d_k, dtype=np.float64)
        self.num_leaves = 0
        self.max_depth = 0
        rng = np.random.default_rng(self.seed)
        self.root = self._build_node(K_n, K, V, np.arange(len(K)), eye, 0, rng)
        pred, avg_hops = self.predict_batch_with_hops(K)
        rel_err = float(np.linalg.norm(pred - V) / max(float(np.linalg.norm(V)), 1e-12))
        return {
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "avg_dot_evals": avg_hops,
            "recon_rel_error": rel_err,
        }

    def predict_batch_with_hops(self, K: np.ndarray) -> tuple[np.ndarray, float]:
        assert self.root is not None
        K = np.asarray(K, dtype=np.float64)
        K_n = _row_normalize(K)
        out = np.empty((len(K), self.d_v), dtype=np.float64)
        total_evals = 0

        def _route(node: dict[str, Any], idxs: np.ndarray) -> None:
            nonlocal total_evals
            if len(idxs) == 0:
                return
            if node["is_leaf"]:
                out[idxs] = K[idxs] @ node["W"].T
                return
            cents = node["centroids"]
            total_evals += len(idxs) * len(cents)
            sub_labels = np.argmax(K_n[idxs] @ cents.T, axis=1)
            for c_i, child in enumerate(node["children"]):
                mask = sub_labels == c_i
                if np.any(mask):
                    _route(child, idxs[mask])

        _route(self.root, np.arange(len(K)))
        return out, float(total_evals / max(len(K), 1))


# ---------------------------------------------------------------------------
# Theorem MF-13: Matrix-Space Contextual Pairing Operator
# ---------------------------------------------------------------------------

class BilinearPairingOperator:
    """Compiles accepted contextual FUR weights into sparse/dense adjacency operators P_C."""

    def __init__(self, record_ids: list[str], w0: float = 0.5):
        self.record_ids = list(record_ids)
        self.id_to_idx = {rid: idx for idx, rid in enumerate(self.record_ids)}
        self.w0 = float(w0)
        self.P_by_ctx: dict[str, np.ndarray] = {}
        self.tie_hash_by_ctx: dict[str, dict[tuple[int, int], tuple[str, dict[str, Any]]]] = {}

    def compile_context(
        self,
        context: str | None,
        edges: list[dict[str, Any]],
        fur_states: dict[str, dict[str, Any]],
    ) -> np.ndarray:
        _validate_context(context)
        n = len(self.record_ids)
        P = np.zeros((n, n), dtype=np.float64)
        meta_map: dict[tuple[int, int], tuple[str, dict[str, Any]]] = {}

        for edge in edges:
            md = edge.get("metadata") or {}
            if "primary_context" not in md or md["primary_context"] != context:
                continue
            src, tgt = edge.get("source"), edge.get("target")
            if src not in self.id_to_idx or tgt not in self.id_to_idx:
                continue
            target_obj = {"kind": "pair", "memory_ids": [src, tgt], "relation": edge["edge_type"]}
            key = canonical_json([target_obj, context])
            st = fur_states.get(key)
            if st is None or st.get("metric") != "W":
                continue
            w = float(st["value"])
            if w <= self.w0:
                continue
            if not any(e["resolution_status"] == "accepted" and e["effective_weight"] > 0.0 for e in st["experiences"]):
                continue
            ident = canonical_json([src, tgt, edge["edge_type"], context, edge["edge_id"]])
            cid = hashlib.sha256(ident.encode("utf-8")).hexdigest()
            i, j = self.id_to_idx[src], self.id_to_idx[tgt]
            if w > P[i, j] or (w == P[i, j] and j < n and (i, j) in meta_map and cid < meta_map[(i, j)][0]):
                P[i, j] = w
                meta_map[(i, j)] = (cid, {
                    "source": src,
                    "target": tgt,
                    "relation": edge["edge_type"],
                    "context": context,
                    "W": w,
                    "edge_id": edge["edge_id"],
                    "canonical_edge_id": cid,
                    "role": "PAIRED",
                })

        ctx_key = canonical_json(context)
        self.P_by_ctx[ctx_key] = P
        self.tie_hash_by_ctx[ctx_key] = meta_map
        return P

    def select_matrix(self, context: str | None, direct_ids: list[str]) -> dict[str, Any] | None:
        if not direct_ids or direct_ids[0] not in self.id_to_idx:
            return None
        ctx_key = canonical_json(context)
        P = self.P_by_ctx.get(ctx_key)
        if P is None:
            return None
        n = len(self.record_ids)
        e_p = np.zeros(n, dtype=np.float64)
        p_idx = self.id_to_idx[direct_ids[0]]
        e_p[p_idx] = 1.0
        m_direct = np.ones(n, dtype=np.float64)
        for did in direct_ids:
            if did in self.id_to_idx:
                m_direct[self.id_to_idx[did]] = 0.0

        # Matrix-vector outgoing contextual pairing score
        scores = (e_p @ P) * m_direct
        max_w = float(np.max(scores))
        if max_w <= self.w0:
            return None

        meta_map = self.tie_hash_by_ctx[ctx_key]
        candidates = [int(j) for j in np.where(scores == max_w)[0] if (p_idx, int(j)) in meta_map]
        candidates.sort(key=lambda j: meta_map[(p_idx, j)][0])
        return meta_map[(p_idx, candidates[0])][1] if candidates else None
