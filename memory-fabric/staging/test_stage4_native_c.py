"""Stage 4 Native C11 Unit & Tamper Verification Suite (`test_stage4_native_c.py`)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mf_native_bridge import (
    DOMAIN_NAMES,
    ELLA_CONTESTED,
    ELLA_CORROBORATED,
    ELLA_REFUTED,
    ROOM_PERSONAL,
    ROOM_PROJECT,
    SCOPE_AGENT,
    SCOPE_LILACORE,
    TYPE_FAILURE,
    TYPE_RAW,
    NativeMemoryFabric,
)


def main() -> None:
    rng = np.random.default_rng(7)
    mf = NativeMemoryFabric(capacity=256, d_k=16, d_v=16, d_ctx=8, receipt_cap=2048)
    t0 = 1_700_000_000_000_000_000
    mf.set_clock_ns(t0)

    # 1. Commit + Proposal + CAS + Room/Scope Isolation + Ebbinghaus Decay
    k_proj = rng.normal(size=16); k_proj /= np.linalg.norm(k_proj)
    v_proj = rng.normal(size=16)
    k_pers = -k_proj.copy()
    v_pers = rng.normal(size=16)

    s0, sha0 = mf.commit_slot(k_proj, v_proj, room_id=ROOM_PROJECT, scope_id=SCOPE_AGENT, mem_type=TYPE_RAW, gamma_gate=1.0)
    s1, _ = mf.commit_slot(k_pers, v_pers, room_id=ROOM_PERSONAL, scope_id=SCOPE_LILACORE, mem_type=TYPE_RAW, gamma_gate=1.0)
    s2, _ = mf.commit_slot(k_proj, v_proj * 2.0, room_id=ROOM_PROJECT, scope_id=SCOPE_AGENT, gamma_gate=0.0) # proposal

    # CAS mismatch must fail (-2)
    try:
        mf.commit_slot(k_proj, v_proj, expected_cas_epoch=0)
        raise AssertionError("CAS mismatch should fail")
    except RuntimeError:
        pass

    # Room isolation & gamma=0 proposal exclusion
    idxs, _, _ = mf.recall(k_proj, allowed_room_mask=(1 << ROOM_PROJECT))
    assert idxs == [s0], f"Expected only [s0], got {idxs}"

    # Promote proposal -> s2 becomes visible
    mf.promote_proposal(s2)
    idxs2, _, _ = mf.recall(k_proj, allowed_room_mask=(1 << ROOM_PROJECT))
    assert set(idxs2) == {s0, s2}

    # 2. Failure zero-decay inhibition
    f0 = mf.commit_failure(k_proj, np.zeros(16), room_id=ROOM_PROJECT, severity=2.0)
    assert f0 == 0
    _, sc_pen, _ = mf.recall(k_proj, allowed_room_mask=(1 << ROOM_PROJECT), fail_penalty_alpha=2.0)
    _, sc_nopen, _ = mf.recall(k_proj, allowed_room_mask=(1 << ROOM_PROJECT), fail_penalty_alpha=0.0)
    assert sc_pen[0] < sc_nopen[0], "Failure bank must inhibit matching query score"

    # 3. LADC + EVT-Universal + activation_step
    raw = rng.normal(0.0, 0.1, size=64)
    raw[0] = 0.95
    heat, admitted, cal = mf.ladc_step(raw, room_id=ROOM_PROJECT)
    assert heat > 0.05 and admitted >= 1 and cal[0] > 0.7, f"got heat={heat}, adm={admitted}, cal0={cal[0]}"
    act, lat = mf.activation_step(0.5, direct=0.8, cue=0.9, bias=0.4, elapsed=1.0, epsilon=0.02, mu=0.25, delta=0.1, rho=1.0)
    assert abs((act + lat) - 1.0) < 1e-12

    # 4. FUR + Feedback v2 correctness firewall
    u0, b0 = mf.fur_update(s0, actor_hash=111, signal=0.8, is_correctness_channel=False)
    u1, b1 = mf.fur_update(s0, actor_hash=111, signal=0.5, is_correctness_channel=True)
    assert u1 == u0 and b1 == b0, "Correctness channel MUST NOT mutate FUR bias"

    # 5. S-ELLA-Stream spectral independence (identical/correlated spam dampened vs orthogonal independent sources)
    src_same = np.zeros(16); src_same[0] = 1.0
    m1, _, _ = mf.ella_spectral_step(s0, src_same, polarity=1, tau_corr=1.5)
    m2, _, st2 = mf.ella_spectral_step(s0, src_same, polarity=1, tau_corr=1.5) # correlated repeat gives <= 0.5 mass!
    assert (m2 - m1) <= 0.501, f"Correlated echo was not dampened: {m2 - m1}"
    src_orth = np.zeros(16); src_orth[1] = 1.0
    m3, _, st3 = mf.ella_spectral_step(s0, src_orth, polarity=1, tau_corr=1.4)
    assert (m3 - m2) > 0.9 and st3 == ELLA_CORROBORATED, f"Orthogonal source failed: {m3}, st={st3}"
    assert st2 != ELLA_CONTESTED and st3 != ELLA_REFUTED

    # 6. TR-CE conflict energy
    u_subj = np.zeros((1, 16)); u_subj[0, 0] = 1.0
    u_top = np.zeros((1, 16)); u_top[0, 0] = 1.0
    ka = u_subj[0] + np.eye(16)[1]
    kb = u_subj[0] + np.eye(16)[1]
    va = u_top[0] + np.eye(16)[2]
    vb = u_top[0] - np.eye(16)[2]
    e_conf = mf.trce_conflict(ka, va, kb, vb, u_subj_k=u_subj, u_topic_v=u_top, slot_a=s0, slot_b=s2)
    assert e_conf > 0.9, f"Expected high conflict energy, got {e_conf}"

    # 7. Sparse CSR Pairing + SHA-256 tie-break + token budget
    mf.set_csr_graph(
        np.array([0, 0, 1, 1], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([0.9], dtype=np.float64),
    )
    paired = mf.csr_pairing_select(np.ones(8), seed_slot=1, allowed_room_mask=0xFF)
    # slot 1 is PERSONAL, slot 2 is PROJECT -> since mask=0xFF, allowed and selected
    assert paired == [2]

    # 8. H-MoP-LTM + Multi-Brain C Gate
    cents = np.eye(2, 16)
    W_leaves = np.stack([np.eye(16), 2.0 * np.eye(16)], axis=0)
    mf.hmop_fit(cents, W_leaves, leaf_cap=8)
    out_ltm, leaf = mf.hmop_ltm_query(cents[1])
    assert leaf == 1 and np.allclose(out_ltm, 2.0 * cents[1])

    mb_out, rb, ver = mf.multi_brain_orchestrate(cents[1], cents, W_leaves, target_brain=1)
    assert rb == 1 and ver and np.allclose(mb_out, 2.0 * cents[1])

    # 9. .asi v2 binary round-trip + tamper CRC rejection + BYTECODE 0x05 rejection
    with tempfile.TemporaryDirectory() as td:
        asi_path = Path(td) / "staged_memory.asi"
        mf.pack_asi_v2(asi_path)
        sha_orig = mf.bank_sha256()
        mf_loaded = NativeMemoryFabric.load_asi_v2(asi_path, d_k=16, d_v=16, d_ctx=8)
        assert mf_loaded.bank_sha256() == sha_orig, "Loaded .asi SHA-256 mismatch!"
        mf_loaded.close()

        # Inject legacy BYTECODE section 0x05 -> must reject!
        bad_bc_path = Path(td) / "bad_bytecode.asi"
        mf.pack_asi_v2(bad_bc_path, inject_legacy_bytecode_test=True)
        try:
            NativeMemoryFabric.load_asi_v2(bad_bc_path, d_k=16, d_v=16, d_ctx=8)
            raise AssertionError("Legacy BYTECODE section 0x05 should be rejected")
        except ValueError as e:
            assert "BYTECODE" in str(e)

        # Flip 1 byte in payload -> CRC/SHA check must reject!
        data = bytearray(asi_path.read_bytes())
        data[8192 + 64] ^= 0xFF
        tampered_path = Path(td) / "tampered.asi"
        tampered_path.write_bytes(data)
        try:
            NativeMemoryFabric.load_asi_v2(tampered_path, d_k=16, d_v=16, d_ctx=8)
            raise AssertionError("Tampered cartridge must be rejected")
        except ValueError:
            pass

    # 10. Read-only receipt & audit zero-mutation invariant
    sha_before = mf.bank_sha256()
    ok, sha_aud, bad = mf.audit_integrity(emit_receipt=True)
    receipts = mf.read_receipts(after_seq=0, max_count=500)
    sha_after = mf.bank_sha256()
    assert ok and bad == 0 and sha_before == sha_aud == sha_after
    assert len(receipts) >= 10
    mf.close()
    print(f"STAGE4_NATIVE_C_UNIT_PASS: {len(receipts)} native receipts, .asi pack/load/tamper/0x05 rejection verified")


if __name__ == "__main__":
    main()
