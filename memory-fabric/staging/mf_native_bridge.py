"""Strict ctypes bindings for Stage-4 Native C11 ASI Memory Fabric (`libasi_mf_v2.so`)."""

from __future__ import annotations

import ctypes
import os
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_int,
    c_int8,
    c_int32,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path
import numpy as np


DEFAULT_LIB_PATH = Path(__file__).resolve().parent / "build" / "libasi_mf_v2.so"

# Constants matching asi_memory_fabric.h
ROOM_UNSCOPED = 0
ROOM_PERSONAL = 1
ROOM_PROJECT = 2
ROOM_TASK = 3

SCOPE_TASK = 0
SCOPE_AGENT = 1
SCOPE_LILACORE = 2

STAGE_SENSORY = 0
STAGE_STM = 1
STAGE_LTM = 2

TYPE_UNSCOPED = 0
TYPE_RAW = 1
TYPE_SKILL = 2
TYPE_FAILURE = 3
TYPE_EPISODIC = 4
TYPE_CONNECTIVE = 5
TYPE_REFLECTIVE = 6

ELLA_UNVERIFIED = 0
ELLA_CORROBORATED = 1
ELLA_CONTESTED = 2
ELLA_REFUTED = 3

DOMAIN_NAMES = {
    1: "WEIGHT_COMMIT",
    2: "RECALL_UPDATE",
    3: "ELLA",
    4: "FUR",
    5: "LADC",
    6: "PAIRING",
    7: "CONFLICT",
    8: "ROOMS_ACL",
    9: "FAILURE",
    10: "CONSOLIDATION_LTM",
    11: "EPISODIC_REFLECT",
    12: "ORIENTATION",
    13: "LOBBY",
    14: "MULTIBRAIN_GATE",
    15: "INTEGRITY_AUDIT",
}

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1


class AsiMfReceipt(ctypes.Structure):
    _fields_ = [
        ("seq_no", c_uint64),
        ("timestamp_ns", c_uint64),
        ("domain_id", c_uint32),
        ("op_code", c_uint32),
        ("slot_id", c_int32),
        ("room_id", c_uint32),
        ("scope_id", c_uint32),
        ("flags", c_uint32),
        ("metric_a", c_double),
        ("metric_b", c_double),
        ("metric_c", c_double),
        ("target_sha256", c_uint8 * 32),
        ("bank_sha256", c_uint8 * 32),
    ]

    def to_dict(self) -> dict:
        return {
            "seq_no": int(self.seq_no),
            "timestamp_ns": int(self.timestamp_ns),
            "domain_id": int(self.domain_id),
            "domain": DOMAIN_NAMES.get(int(self.domain_id), f"UNKNOWN_{self.domain_id}"),
            "op_code": int(self.op_code),
            "slot_id": int(self.slot_id),
            "room_id": int(self.room_id),
            "scope_id": int(self.scope_id),
            "flags": int(self.flags),
            "metric_a": float(self.metric_a),
            "metric_b": float(self.metric_b),
            "metric_c": float(self.metric_c),
            "target_sha256": bytes(self.target_sha256).hex(),
            "bank_sha256": bytes(self.bank_sha256).hex(),
        }


assert ctypes.sizeof(AsiMfReceipt) == 128


def _load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    path = Path(lib_path or os.environ.get("ASI_MF_LIB", DEFAULT_LIB_PATH))
    lib = ctypes.CDLL(str(path))

    lib.asi_mf_create.argtypes = [c_uint32, c_uint32, c_uint32, c_uint32, c_uint32]
    lib.asi_mf_create.restype = c_void_p

    lib.asi_mf_destroy.argtypes = [c_void_p]
    lib.asi_mf_destroy.restype = None

    lib.asi_mf_set_clock_ns.argtypes = [c_void_p, c_int64]
    lib.asi_mf_set_clock_ns.restype = None

    lib.asi_mf_bank_sha256.argtypes = [c_void_p, POINTER(c_uint8)]
    lib.asi_mf_bank_sha256.restype = c_int

    lib.asi_mf_commit_slot.argtypes = [
        c_void_p, POINTER(c_double), POINTER(c_double),
        c_uint32, c_uint32, c_uint32, c_uint32,
        c_double, c_double, c_double,
        c_int64, c_int64, c_int64,
        c_int32, c_uint64, POINTER(c_uint8),
    ]
    lib.asi_mf_commit_slot.restype = c_int32

    lib.asi_mf_promote_proposal.argtypes = [c_void_p, c_int32, c_uint64]
    lib.asi_mf_promote_proposal.restype = c_int

    lib.asi_mf_deprecate_slot.argtypes = [c_void_p, c_int32, c_uint64]
    lib.asi_mf_deprecate_slot.restype = c_int

    lib.asi_mf_reinforce_slot.argtypes = [c_void_p, c_int32]
    lib.asi_mf_reinforce_slot.restype = c_int

    lib.asi_mf_recall.argtypes = [
        c_void_p, POINTER(c_double),
        c_uint32, c_uint32, c_int64, c_int, c_int,
        c_double, c_double, c_double, c_uint32,
        POINTER(c_int32), POINTER(c_double), POINTER(c_double), POINTER(c_uint32),
    ]
    lib.asi_mf_recall.restype = c_int

    lib.asi_mf_commit_failure.argtypes = [
        c_void_p, POINTER(c_double), POINTER(c_double), c_uint32, c_uint32, c_double
    ]
    lib.asi_mf_commit_failure.restype = c_int32

    lib.asi_mf_ladc_step.argtypes = [
        c_void_p, POINTER(c_double), c_uint32, c_uint32,
        c_double, c_double, c_double, c_double,
        POINTER(c_double), POINTER(c_uint32), POINTER(c_double),
    ]
    lib.asi_mf_ladc_step.restype = c_int

    lib.asi_mf_activation_step.argtypes = [
        c_double, c_double, c_double, c_double, c_double,
        c_double, c_double, c_double, c_double, POINTER(c_double),
    ]
    lib.asi_mf_activation_step.restype = c_double

    lib.asi_mf_fur_update.argtypes = [
        c_void_p, c_int32, c_uint32, c_double, c_int,
        c_double, c_double, c_double, POINTER(c_double), POINTER(c_double),
    ]
    lib.asi_mf_fur_update.restype = c_int

    lib.asi_mf_ella_spectral_step.argtypes = [
        c_void_p, c_int32, POINTER(c_double), c_uint32, c_int8,
        c_uint32, c_double, POINTER(c_double), POINTER(c_double), POINTER(c_uint32),
    ]
    lib.asi_mf_ella_spectral_step.restype = c_int

    lib.asi_mf_trce_conflict.argtypes = [
        c_void_p,
        POINTER(c_double), POINTER(c_double),
        POINTER(c_double), POINTER(c_double),
        POINTER(c_double), c_uint32,
        POINTER(c_double), c_uint32,
        c_int32, c_int32,
    ]
    lib.asi_mf_trce_conflict.restype = c_double

    lib.asi_mf_set_csr_graph.argtypes = [
        c_void_p, POINTER(c_int32), POINTER(c_int32), POINTER(c_double),
        POINTER(c_uint8), c_uint32, c_uint32,
    ]
    lib.asi_mf_set_csr_graph.restype = c_int

    lib.asi_mf_csr_pairing_select.argtypes = [
        c_void_p, POINTER(c_double), c_int32, c_uint32,
        POINTER(c_double), POINTER(c_uint32), c_uint32,
        c_double, c_double, c_double, c_double,
        POINTER(c_int32), POINTER(c_uint32),
    ]
    lib.asi_mf_csr_pairing_select.restype = c_int

    lib.asi_mf_hmop_fit.argtypes = [
        c_void_p, c_uint32, POINTER(c_double), POINTER(c_double), c_uint32
    ]
    lib.asi_mf_hmop_fit.restype = c_int

    lib.asi_mf_hmop_ltm_query.argtypes = [
        c_void_p, POINTER(c_double), POINTER(c_double), POINTER(c_uint32)
    ]
    lib.asi_mf_hmop_ltm_query.restype = c_int

    lib.asi_mf_emit_domain_receipt.argtypes = [
        c_void_p, c_uint32, c_uint32, c_int32, c_uint32, c_uint32,
        c_double, c_double, c_double, POINTER(c_uint8),
    ]
    lib.asi_mf_emit_domain_receipt.restype = None

    lib.asi_mf_multi_brain_orchestrate.argtypes = [
        c_void_p, POINTER(c_double), c_uint32,
        POINTER(c_double), POINTER(c_double), c_uint32, c_uint32,
        POINTER(c_double), POINTER(c_uint32), POINTER(c_int),
    ]
    lib.asi_mf_multi_brain_orchestrate.restype = c_int

    lib.asi_mf_audit_integrity.argtypes = [
        c_void_p, c_int, POINTER(c_uint8), POINTER(c_uint32)
    ]
    lib.asi_mf_audit_integrity.restype = c_int

    lib.asi_mf_pack_asi_v2.argtypes = [c_void_p, c_char_p, c_int]
    lib.asi_mf_pack_asi_v2.restype = c_int

    lib.asi_mf_load_asi_v2.argtypes = [c_char_p, POINTER(c_void_p), c_char_p, c_size_t]
    lib.asi_mf_load_asi_v2.restype = c_int

    lib.asi_mf_receipt_count.argtypes = [c_void_p]
    lib.asi_mf_receipt_count.restype = c_uint64

    lib.asi_mf_read_receipts.argtypes = [c_void_p, c_uint64, POINTER(AsiMfReceipt), c_uint32]
    lib.asi_mf_read_receipts.restype = c_uint32

    return lib


class NativeMemoryFabric:
    """Thin zero-copy Python bridge over the C11 AsiMfContext handle."""

    def __init__(
        self,
        capacity: int = 4096,
        d_k: int = 32,
        d_v: int = 32,
        d_ctx: int = 16,
        receipt_cap: int = 8192,
        *,
        _handle: c_void_p | None = None,
        lib_path: str | Path | None = None,
    ):
        self.lib = _load_lib(lib_path)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.d_ctx = int(d_ctx)
        if _handle is not None:
            self.ctx = _handle
        else:
            self.ctx = self.lib.asi_mf_create(capacity, d_k, d_v, d_ctx, receipt_cap)
            if not self.ctx:
                raise MemoryError("asi_mf_create returned NULL")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.asi_mf_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def set_clock_ns(self, now_ns: int) -> None:
        self.lib.asi_mf_set_clock_ns(self.ctx, int(now_ns))

    def bank_sha256(self) -> str:
        buf = (c_uint8 * 32)()
        rc = self.lib.asi_mf_bank_sha256(self.ctx, buf)
        if rc != 0:
            raise RuntimeError(f"asi_mf_bank_sha256 failed: {rc}")
        return bytes(buf).hex()

    def commit_slot(
        self,
        k_vec: np.ndarray,
        v_vec: np.ndarray,
        *,
        room_id: int = ROOM_UNSCOPED,
        scope_id: int = SCOPE_AGENT,
        mem_type: int = TYPE_UNSCOPED,
        stage_id: int = STAGE_SENSORY,
        gamma_gate: float = 1.0,
        confidence: float = 1.0,
        decay_rate: float = 0.01,
        created_at_ns: int = 0,
        valid_from_ns: int = INT64_MIN,
        valid_until_ns: int = INT64_MAX,
        supersedes_slot: int = -1,
        expected_cas_epoch: int = UINT64_MAX,
    ) -> tuple[int, str]:
        ka = np.ascontiguousarray(k_vec, dtype=np.float64).reshape(self.d_k)
        va = np.ascontiguousarray(v_vec, dtype=np.float64).reshape(self.d_v)
        sha = (c_uint8 * 32)()
        sid = self.lib.asi_mf_commit_slot(
            self.ctx,
            ka.ctypes.data_as(POINTER(c_double)),
            va.ctypes.data_as(POINTER(c_double)),
            int(room_id), int(scope_id), int(mem_type), int(stage_id),
            float(gamma_gate), float(confidence), float(decay_rate),
            int(created_at_ns), int(valid_from_ns), int(valid_until_ns),
            int(supersedes_slot), int(expected_cas_epoch), sha,
        )
        if sid < 0:
            raise RuntimeError(f"asi_mf_commit_slot error code {sid}")
        return int(sid), bytes(sha).hex()

    def promote_proposal(self, slot_id: int, expected_cas_epoch: int = UINT64_MAX) -> None:
        rc = self.lib.asi_mf_promote_proposal(self.ctx, int(slot_id), int(expected_cas_epoch))
        if rc != 0:
            raise RuntimeError(f"asi_mf_promote_proposal error {rc}")

    def deprecate_slot(self, slot_id: int, expected_cas_epoch: int = UINT64_MAX) -> None:
        rc = self.lib.asi_mf_deprecate_slot(self.ctx, int(slot_id), int(expected_cas_epoch))
        if rc != 0:
            raise RuntimeError(f"asi_mf_deprecate_slot error {rc}")

    def reinforce_slot(self, slot_id: int) -> None:
        rc = self.lib.asi_mf_reinforce_slot(self.ctx, int(slot_id))
        if rc != 0:
            raise RuntimeError(f"asi_mf_reinforce_slot error {rc}")

    def recall(
        self,
        q_vec: np.ndarray,
        *,
        allowed_room_mask: int = 0xFF,
        allowed_scope_mask: int = 0xFF,
        query_time_ns: int = 0,
        enforce_bitemporal: bool = True,
        enforce_conflict_mode: bool = False,
        fail_penalty_alpha: float = 2.0,
        min_confidence: float = 0.01,
        reinforce_eta: float = 0.1,
        top_k: int = 8,
    ) -> tuple[list[int], list[float], np.ndarray]:
        qa = np.ascontiguousarray(q_vec, dtype=np.float64).reshape(self.d_k)
        idx = (c_int32 * top_k)()
        sc = (c_double * top_k)()
        vb = np.zeros(self.d_v, dtype=np.float64)
        cnt = c_uint32(0)
        rc = self.lib.asi_mf_recall(
            self.ctx,
            qa.ctypes.data_as(POINTER(c_double)),
            int(allowed_room_mask), int(allowed_scope_mask), int(query_time_ns),
            1 if enforce_bitemporal else 0,
            1 if enforce_conflict_mode else 0,
            float(fail_penalty_alpha), float(min_confidence), float(reinforce_eta),
            int(top_k), idx, sc, vb.ctypes.data_as(POINTER(c_double)), ctypes.byref(cnt),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_recall error {rc}")
        k = int(cnt.value)
        return [int(idx[i]) for i in range(k)], [float(sc[i]) for i in range(k)], vb

    def commit_failure(
        self, k_vec: np.ndarray, v_vec: np.ndarray,
        *, room_id: int = ROOM_UNSCOPED, scope_id: int = SCOPE_AGENT, severity: float = 1.0,
    ) -> int:
        ka = np.ascontiguousarray(k_vec, dtype=np.float64).reshape(self.d_k)
        va = np.ascontiguousarray(v_vec, dtype=np.float64).reshape(self.d_v)
        fid = self.lib.asi_mf_commit_failure(
            self.ctx,
            ka.ctypes.data_as(POINTER(c_double)),
            va.ctypes.data_as(POINTER(c_double)),
            int(room_id), int(scope_id), float(severity),
        )
        if fid < 0:
            raise RuntimeError(f"asi_mf_commit_failure error {fid}")
        return int(fid)

    def ladc_step(
        self, raw_scores: np.ndarray, *, room_id: int = ROOM_UNSCOPED,
        theta_admit: float = 0.5, lambda_cool: float = 0.1, gamma_heat: float = 0.8, dt: float = 1.0,
    ) -> tuple[float, int, np.ndarray]:
        ra = np.ascontiguousarray(raw_scores, dtype=np.float64).ravel()
        heat = c_double(0.0)
        admitted = c_uint32(0)
        cal = np.zeros(len(ra), dtype=np.float64)
        rc = self.lib.asi_mf_ladc_step(
            self.ctx, ra.ctypes.data_as(POINTER(c_double)), len(ra), int(room_id),
            float(theta_admit), float(lambda_cool), float(gamma_heat), float(dt),
            ctypes.byref(heat), ctypes.byref(admitted), cal.ctypes.data_as(POINTER(c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_ladc_step error {rc}")
        return float(heat.value), int(admitted.value), cal

    def activation_step(
        self, active: float, *, direct: float, cue: float, bias: float,
        elapsed: float, epsilon: float, mu: float, delta: float, rho: float,
    ) -> tuple[float, float]:
        lat = c_double(0.0)
        act = self.lib.asi_mf_activation_step(
            float(active), float(direct), float(cue), float(bias), float(elapsed),
            float(epsilon), float(mu), float(delta), float(rho), ctypes.byref(lat),
        )
        return float(act), float(lat.value)

    def fur_update(
        self, slot_id: int, *, actor_hash: int, signal: float,
        is_correctness_channel: bool = False, decay_gamma: float = 0.05, dt_hours: float = 1.0, rate: float = 0.25,
    ) -> tuple[float, float]:
        u = c_double(0.0)
        b = c_double(0.0)
        rc = self.lib.asi_mf_fur_update(
            self.ctx, int(slot_id), int(actor_hash), float(signal),
            1 if is_correctness_channel else 0,
            float(decay_gamma), float(dt_hours), float(rate),
            ctypes.byref(u), ctypes.byref(b),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_fur_update error {rc}")
        return float(u.value), float(b.value)

    def ella_spectral_step(
        self, slot_id: int, src_vec: np.ndarray, *, polarity: int = 1, n_iters: int = 10, tau_corr: float = 1.5,
    ) -> tuple[float, float, int]:
        sv = np.ascontiguousarray(src_vec, dtype=np.float64).ravel()
        r_eff = c_double(0.0)
        lam = c_double(0.0)
        st = c_uint32(0)
        rc = self.lib.asi_mf_ella_spectral_step(
            self.ctx, int(slot_id), sv.ctypes.data_as(POINTER(c_double)), len(sv),
            int(polarity), int(n_iters), float(tau_corr),
            ctypes.byref(r_eff), ctypes.byref(lam), ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_ella_spectral_step error {rc}")
        return float(r_eff.value), float(lam.value), int(st.value)

    def trce_conflict(
        self, k_a: np.ndarray, v_a: np.ndarray, k_b: np.ndarray, v_b: np.ndarray,
        *, u_subj_k: np.ndarray | None = None, u_topic_v: np.ndarray | None = None,
        slot_a: int = -1, slot_b: int = -1,
    ) -> float:
        ka = np.ascontiguousarray(k_a, dtype=np.float64).reshape(self.d_k)
        va = np.ascontiguousarray(v_a, dtype=np.float64).reshape(self.d_v)
        kb = np.ascontiguousarray(k_b, dtype=np.float64).reshape(self.d_k)
        vb = np.ascontiguousarray(v_b, dtype=np.float64).reshape(self.d_v)
        uk_ptr = None
        rk = 0
        if u_subj_k is not None and u_subj_k.size > 0:
            # Passed as [r_s x d_k] row basis
            uk = np.ascontiguousarray(u_subj_k, dtype=np.float64)
            rk = int(uk.shape[0])
            uk_ptr = uk.ctypes.data_as(POINTER(c_double))
        uv_ptr = None
        rt = 0
        if u_topic_v is not None and u_topic_v.size > 0:
            uv = np.ascontiguousarray(u_topic_v, dtype=np.float64)
            rt = int(uv.shape[0])
            uv_ptr = uv.ctypes.data_as(POINTER(c_double))
        return float(self.lib.asi_mf_trce_conflict(
            self.ctx,
            ka.ctypes.data_as(POINTER(c_double)), va.ctypes.data_as(POINTER(c_double)),
            kb.ctypes.data_as(POINTER(c_double)), vb.ctypes.data_as(POINTER(c_double)),
            uk_ptr, rk, uv_ptr, rt, int(slot_a), int(slot_b),
        ))

    def set_csr_graph(
        self, row_ptr: np.ndarray, col_idx: np.ndarray, vals: np.ndarray, edge_types: np.ndarray | None = None,
    ) -> None:
        rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
        ci = np.ascontiguousarray(col_idx, dtype=np.int32)
        va = np.ascontiguousarray(vals, dtype=np.float64)
        et = np.ascontiguousarray(edge_types, dtype=np.uint8) if edge_types is not None else np.zeros(len(ci), dtype=np.uint8)
        rc = self.lib.asi_mf_set_csr_graph(
            self.ctx,
            rp.ctypes.data_as(POINTER(c_int32)),
            ci.ctypes.data_as(POINTER(c_int32)) if len(ci) else None,
            va.ctypes.data_as(POINTER(c_double)) if len(va) else None,
            et.ctypes.data_as(POINTER(c_uint8)) if len(et) else None,
            len(rp) - 1, len(ci),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_set_csr_graph error {rc}")

    def csr_pairing_select(
        self, q_ctx: np.ndarray, seed_slot: int, *,
        allowed_room_mask: int = 0xFF, B_pair: np.ndarray | None = None,
        token_costs: np.ndarray | None = None, token_budget: int = 4096,
        w_adj: float = 1.0, w_bilin: float = 0.5, w_fur: float = 0.5, w_heat: float = 0.25,
    ) -> list[int]:
        qc = np.ascontiguousarray(q_ctx, dtype=np.float64).reshape(self.d_ctx)
        bp = np.ascontiguousarray(B_pair, dtype=np.float64).reshape(self.d_ctx, self.d_k) if B_pair is not None else None
        tc = np.ascontiguousarray(token_costs, dtype=np.uint32) if token_costs is not None else None
        max_out = 256
        out_sel = (c_int32 * max_out)()
        cnt = c_uint32(0)
        rc = self.lib.asi_mf_csr_pairing_select(
            self.ctx,
            qc.ctypes.data_as(POINTER(c_double)),
            int(seed_slot), int(allowed_room_mask),
            bp.ctypes.data_as(POINTER(c_double)) if bp is not None else None,
            tc.ctypes.data_as(POINTER(c_uint32)) if tc is not None else None,
            int(token_budget), float(w_adj), float(w_bilin), float(w_fur), float(w_heat),
            out_sel, ctypes.byref(cnt),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_csr_pairing_select error {rc}")
        return [int(out_sel[i]) for i in range(int(cnt.value))]

    def hmop_fit(self, centroids: np.ndarray, W_leaves: np.ndarray, leaf_cap: int = 16) -> None:
        c = np.ascontiguousarray(centroids, dtype=np.float64)
        w = np.ascontiguousarray(W_leaves, dtype=np.float64).reshape(len(c), self.d_v, self.d_k)
        rc = self.lib.asi_mf_hmop_fit(
            self.ctx, len(c),
            c.ctypes.data_as(POINTER(c_double)),
            w.ctypes.data_as(POINTER(c_double)),
            int(leaf_cap),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_hmop_fit error {rc}")

    def hmop_ltm_query(self, q_vec: np.ndarray) -> tuple[np.ndarray, int]:
        q = np.ascontiguousarray(q_vec, dtype=np.float64).reshape(self.d_k)
        out = np.zeros(self.d_v, dtype=np.float64)
        leaf = c_uint32(0)
        rc = self.lib.asi_mf_hmop_ltm_query(
            self.ctx, q.ctypes.data_as(POINTER(c_double)),
            out.ctypes.data_as(POINTER(c_double)), ctypes.byref(leaf),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_hmop_ltm_query error {rc}")
        return out, int(leaf.value)

    def emit_domain_receipt(
        self, domain_id: int, op_code: int = 1, slot_id: int = -1,
        room_id: int = 0, scope_id: int = 0,
        metric_a: float = 0.0, metric_b: float = 0.0, metric_c: float = 0.0,
        target_sha256_bytes: bytes | None = None,
    ) -> None:
        ptr = None
        if target_sha256_bytes is not None:
            buf = (c_uint8 * 32)(*target_sha256_bytes[:32])
            ptr = buf
        self.lib.asi_mf_emit_domain_receipt(
            self.ctx, int(domain_id), int(op_code), int(slot_id),
            int(room_id), int(scope_id), float(metric_a), float(metric_b), float(metric_c), ptr,
        )

    def multi_brain_orchestrate(
        self, latent_in: np.ndarray, brain_protos: np.ndarray, brain_W: np.ndarray, target_brain: int = 0
    ) -> tuple[np.ndarray, int, bool]:
        lin = np.ascontiguousarray(latent_in, dtype=np.float64).ravel()
        dim = len(lin)
        bp = np.ascontiguousarray(brain_protos, dtype=np.float64)
        bw = np.ascontiguousarray(brain_W, dtype=np.float64)
        out = np.zeros(dim, dtype=np.float64)
        rb = c_uint32(0)
        ver = c_int(0)
        rc = self.lib.asi_mf_multi_brain_orchestrate(
            self.ctx,
            lin.ctypes.data_as(POINTER(c_double)), dim,
            bp.ctypes.data_as(POINTER(c_double)),
            bw.ctypes.data_as(POINTER(c_double)),
            len(bp), int(target_brain),
            out.ctypes.data_as(POINTER(c_double)), ctypes.byref(rb), ctypes.byref(ver),
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_multi_brain_orchestrate error {rc}")
        return out, int(rb.value), bool(ver.value)

    def audit_integrity(self, *, emit_receipt: bool = True) -> tuple[bool, str, int]:
        sha = (c_uint8 * 32)()
        bad = c_uint32(0)
        rc = self.lib.asi_mf_audit_integrity(self.ctx, 1 if emit_receipt else 0, sha, ctypes.byref(bad))
        return (rc == 0 and bad.value == 0), bytes(sha).hex(), int(bad.value)

    def pack_asi_v2(self, out_path: str | Path, *, inject_legacy_bytecode_test: bool = False) -> None:
        rc = self.lib.asi_mf_pack_asi_v2(
            self.ctx, str(out_path).encode("utf-8"), 1 if inject_legacy_bytecode_test else 0
        )
        if rc != 0:
            raise RuntimeError(f"asi_mf_pack_asi_v2 failed: {rc}")

    @classmethod
    def load_asi_v2(
        cls, in_path: str | Path, *, d_k: int = 32, d_v: int = 32, d_ctx: int = 16, lib_path: str | Path | None = None
    ) -> "NativeMemoryFabric":
        lib = _load_lib(lib_path)
        handle = c_void_p()
        err = ctypes.create_string_buffer(256)
        rc = lib.asi_mf_load_asi_v2(str(in_path).encode("utf-8"), ctypes.byref(handle), err, 256)
        if rc != 0:
            raise ValueError(f"ASI v2 load rejected (rc={rc}): {err.value.decode('utf-8', errors='replace')}")
        return cls(d_k=d_k, d_v=d_v, d_ctx=d_ctx, _handle=handle, lib_path=lib_path)

    def receipt_count(self) -> int:
        return int(self.lib.asi_mf_receipt_count(self.ctx))

    def read_receipts(self, after_seq: int = 0, max_count: int = 512) -> list[dict]:
        buf = (AsiMfReceipt * max_count)()
        n = self.lib.asi_mf_read_receipts(self.ctx, int(after_seq), buf, int(max_count))
        return [buf[i].to_dict() for i in range(int(n))]
