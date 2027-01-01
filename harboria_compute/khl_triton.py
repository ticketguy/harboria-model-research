"""Shared KHL-v3 H*P*H^T recurrence with checkpointed Triton backward.

The equations and FP32 update order are shared with the 10M reference model.
CUDA supports head dimensions 8, 16 and 32; other devices/shapes use the exact
PyTorch reference scan.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

USE_TRITON_KHL = True


def khl_v3_hph_scan_ref(
    q: torch.Tensor,    # [T, BH, d]
    k: torch.Tensor,    # [T, BH, d]
    v: torch.Tensor,    # [T, BH, d]
    lam: torch.Tensor,  # [T, BH, 1]
    wg: torch.Tensor,   # [T, BH, 1]
    gam: torch.Tensor,  # [T, BH, 1]
    tau: torch.Tensor,  # [T, BH, 1]
    s0: torch.Tensor,   # [BH]
    return_state: bool = False,
):
    """Exact PyTorch reference for KHL-v3 coupled (S, P) Kalman + Householder (H*P*H^T) recurrence.
    Stacks [S; P] into [BH, 2d, d] to fuse S@k and P@k (and rank-1 updates) into single
    batched BMM calls with bit-exact FP32 math.
    When return_state=True, also returns live [T, BH, 3] summary [tr(P)/d, ||S||_F/sqrt(d), ||o||_2/sqrt(d)].
    """
    t_len, bh, d = q.shape
    eye = torch.eye(d, device=q.device, dtype=torch.float32).unsqueeze(0)  # [1, d, d]
    S0 = eye * s0.float().view(bh, 1, 1)
    P0 = eye.expand(bh, d, d).clone()
    SP = torch.cat([S0, P0], dim=1)  # [BH, 2d, d]
    outs: List[torch.Tensor] = []
    states: List[torch.Tensor] = []

    qf, kf, vf = q.float(), k.float(), v.float()
    lf, wf, gf, tf = lam.float(), wg.float(), gam.float(), tau.float()
    inv_d = 1.0 / float(d)

    for t in range(t_len):
        qt = qf[t].unsqueeze(2)  # [BH, d, 1]
        kt = kf[t].unsqueeze(2)  # [BH, d, 1]
        vt = vf[t].unsqueeze(2)  # [BH, d, 1]
        lt = lf[t].unsqueeze(2)  # [BH, 1, 1]
        wt = wf[t].unsqueeze(2)
        gt = gf[t].unsqueeze(2)
        tt = tf[t].unsqueeze(2)

        # 1. Single BMM computes p = S@k and pk = P@k; u = lam*(P@k) + (1-lam)*k
        p_pk = torch.bmm(SP, kt)                                # [BH, 2d, 1]
        p = p_pk[:, :d, :]
        u = lt * p_pk[:, d:, :] + (1.0 - lt) * kt
        alpha = (kt * u).sum(dim=1, keepdim=True)               # [BH, 1, 1]
        eta = wt / (1.0 + wt * alpha)

        # 2. Combined rank-1 Kalman update for [S_mid; P_mid] in a single BMM
        S_prev = SP[:, :d, :]
        Pt = lt * SP[:, d:, :] + (1.0 - lt) * eye
        SP_base = torch.cat([gt * S_prev, Pt], dim=1)
        rhs_u = torch.cat([(vt - gt * p) * eta, -u * eta], dim=1)  # [BH, 2d, 1]
        SP_mid = SP_base + torch.bmm(rhs_u, u.transpose(1, 2))

        # 3. Single BMM computes qS = S_mid@k and z = P_mid@k
        qS_z = torch.bmm(SP_mid, kt)                            # [BH, 2d, 1]
        qS = qS_z[:, :d, :]
        z = qS_z[:, d:, :]
        zeta = (kt * z).sum(dim=1, keepdim=True)
        kt_t = kt.transpose(1, 2)

        # 4. Exact Householder update: S_new = Sm - tt*qS*k^T, P_new = Pm - tt*(z*k^T + k*z^T) + tt^2*zeta*k*k^T
        S_new = SP_mid[:, :d, :] - tt * torch.bmm(qS, kt_t)
        P_new = (
            SP_mid[:, d:, :]
            - tt * (torch.bmm(z, kt_t) + torch.bmm(kt, z.transpose(1, 2)))
            + (tt * tt * zeta) * torch.bmm(kt, kt_t)
        )
        SP = torch.cat([S_new, P_new], dim=1)
        ot = torch.bmm(S_new, qt).squeeze(2)
        outs.append(ot)
        if return_state:
            tr_p = P_new.diagonal(dim1=1, dim2=2).sum(dim=1) * inv_d
            n_s = torch.sqrt((S_new * S_new).sum(dim=(1, 2)) * inv_d + 1e-6)
            n_o = torch.sqrt((ot * ot).sum(dim=1) * inv_d + 1e-6)
            states.append(torch.stack([tr_p, n_s, n_o], dim=-1))

    o_stack = torch.stack(outs, dim=0).to(q.dtype)
    if return_state:
        return o_stack, torch.stack(states, dim=0).to(q.dtype)
    return o_stack

if HAS_TRITON:
    if HAS_TRITON:
        @triton.jit
        def _khl_v3_fwd_kernel(
            q_ptr, k_ptr, v_ptr,
            lam_ptr, wg_ptr, gam_ptr, tau_ptr, s0_ptr,
            out_ptr, st_ptr,
            S_ckpt_ptr, P_ckpt_ptr,
            T, BH, N_CHUNKS,
            D: tl.constexpr,
            CHUNK_SIZE: tl.constexpr,
            RETURN_STATE: tl.constexpr,
            SAVE_CKPT: tl.constexpr,
        ):
            bh = tl.program_id(0)
            if bh >= BH:
                return
    
            offs = tl.arange(0, D)
            mat_offs = offs[:, None] * D + offs[None, :]
            eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
    
            s0_val = tl.load(s0_ptr + bh).to(tl.float32)
            S = eye * s0_val
            P = eye + 0.0
    
            inv_d = 1.0 / D
            stride_vec_t = BH * D
            base_vec = bh * D + offs
            dd = D * D
    
            for t in range(0, T):
                if SAVE_CKPT:
                    if (t % CHUNK_SIZE) == 0:
                        c = t // CHUNK_SIZE
                        ckpt_base = (bh * N_CHUNKS + c) * dd + mat_offs
                        tl.store(S_ckpt_ptr + ckpt_base, S)
                        tl.store(P_ckpt_ptr + ckpt_base, P)
    
                v_off = t * stride_vec_t + base_vec
                s_off = t * BH + bh
    
                qt = tl.load(q_ptr + v_off).to(tl.float32)
                kt = tl.load(k_ptr + v_off).to(tl.float32)
                vt = tl.load(v_ptr + v_off).to(tl.float32)
                lt = tl.load(lam_ptr + s_off).to(tl.float32)
                wt = tl.load(wg_ptr + s_off).to(tl.float32)
                gt = tl.load(gam_ptr + s_off).to(tl.float32)
                tt = tl.load(tau_ptr + s_off).to(tl.float32)
    
                p = tl.sum(S * kt[None, :], axis=1)
                pk = tl.sum(P * kt[None, :], axis=1)
                u = lt * pk + (1.0 - lt) * kt
                alpha = tl.sum(kt * u, axis=0)
                eta = wt / (1.0 + wt * alpha)
    
                Pt = lt * P + (1.0 - lt) * eye
                err = vt - gt * p
                Sm = gt * S + (eta * err)[:, None] * u[None, :]
                Pm = Pt - (eta * u)[:, None] * u[None, :]
    
                qS = tl.sum(Sm * kt[None, :], axis=1)
                z = tl.sum(Pm * kt[None, :], axis=1)
                zeta = tl.sum(kt * z, axis=0)
    
                S = Sm - (tt * qS)[:, None] * kt[None, :]
                P = (
                    Pm
                    - tt * (z[:, None] * kt[None, :] + kt[:, None] * z[None, :])
                    + (tt * tt * zeta) * (kt[:, None] * kt[None, :])
                )
    
                ot = tl.sum(S * qt[None, :], axis=1)
                tl.store(out_ptr + v_off, ot)
    
                if RETURN_STATE:
                    tr_p = tl.sum(tl.sum(P * eye, axis=1), axis=0) * inv_d
                    n_s = tl.sqrt(tl.sum(tl.sum(S * S, axis=1), axis=0) * inv_d + 1e-6)
                    n_o = tl.sqrt(tl.sum(ot * ot, axis=0) * inv_d + 1e-6)
                    st_base = (t * BH + bh) * 3
                    tl.store(st_ptr + st_base + 0, tr_p)
                    tl.store(st_ptr + st_base + 1, n_s)
                    tl.store(st_ptr + st_base + 2, n_o)
    
        @triton.jit
        def _khl_v3_bwd_kernel(
            q_ptr, k_ptr, v_ptr,
            lam_ptr, wg_ptr, gam_ptr, tau_ptr,
            S_ckpt_ptr, P_ckpt_ptr,
            S_buf_ptr, P_buf_ptr,
            do_ptr, dst_ptr,
            dq_ptr, dk_ptr, dv_ptr,
            dlam_ptr, dwg_ptr, dgam_ptr, dtau_ptr, ds0_ptr,
            T, BH, N_CHUNKS,
            D: tl.constexpr,
            CHUNK_SIZE: tl.constexpr,
            RETURN_STATE: tl.constexpr,
        ):
            bh = tl.program_id(0)
            if bh >= BH:
                return
    
            offs = tl.arange(0, D)
            mat_offs = offs[:, None] * D + offs[None, :]
            eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
    
            dS = tl.zeros((D, D), dtype=tl.float32)
            dP = tl.zeros((D, D), dtype=tl.float32)
    
            inv_d = 1.0 / D
            stride_vec_t = BH * D
            base_vec = bh * D + offs
            dd = D * D
    
            for c_rev in range(0, N_CHUNKS):
                c = N_CHUNKS - 1 - c_rev
                t_start = c * CHUNK_SIZE
    
                ckpt_base = (bh * N_CHUNKS + c) * dd + mat_offs
                S = tl.load(S_ckpt_ptr + ckpt_base)
                P = tl.load(P_ckpt_ptr + ckpt_base)
    
                for j in range(0, CHUNK_SIZE):
                    t = t_start + j
                    if t < T:
                        buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                        tl.store(S_buf_ptr + buf_base, S)
                        tl.store(P_buf_ptr + buf_base, P)
    
                        v_off = t * stride_vec_t + base_vec
                        s_off = t * BH + bh
                        kt = tl.load(k_ptr + v_off).to(tl.float32)
                        vt = tl.load(v_ptr + v_off).to(tl.float32)
                        lt = tl.load(lam_ptr + s_off).to(tl.float32)
                        wt = tl.load(wg_ptr + s_off).to(tl.float32)
                        gt = tl.load(gam_ptr + s_off).to(tl.float32)
                        tt = tl.load(tau_ptr + s_off).to(tl.float32)
    
                        p = tl.sum(S * kt[None, :], axis=1)
                        pk = tl.sum(P * kt[None, :], axis=1)
                        u = lt * pk + (1.0 - lt) * kt
                        alpha = tl.sum(kt * u, axis=0)
                        eta = wt / (1.0 + wt * alpha)
    
                        Pt = lt * P + (1.0 - lt) * eye
                        err = vt - gt * p
                        Sm = gt * S + (eta * err)[:, None] * u[None, :]
                        Pm = Pt - (eta * u)[:, None] * u[None, :]
    
                        qS = tl.sum(Sm * kt[None, :], axis=1)
                        z = tl.sum(Pm * kt[None, :], axis=1)
                        zeta = tl.sum(kt * z, axis=0)
    
                        S = Sm - (tt * qS)[:, None] * kt[None, :]
                        P = (
                            Pm
                            - tt * (z[:, None] * kt[None, :] + kt[:, None] * z[None, :])
                            + (tt * tt * zeta) * (kt[:, None] * kt[None, :])
                        )
    
                for j_rev in range(0, CHUNK_SIZE):
                    j = CHUNK_SIZE - 1 - j_rev
                    t = t_start + j
                    if t < T:
                        buf_base = (bh * CHUNK_SIZE + j) * dd + mat_offs
                        S_in = tl.load(S_buf_ptr + buf_base)
                        P_in = tl.load(P_buf_ptr + buf_base)
    
                        v_off = t * stride_vec_t + base_vec
                        s_off = t * BH + bh
    
                        qt = tl.load(q_ptr + v_off).to(tl.float32)
                        kt = tl.load(k_ptr + v_off).to(tl.float32)
                        vt = tl.load(v_ptr + v_off).to(tl.float32)
                        lt = tl.load(lam_ptr + s_off).to(tl.float32)
                        wt = tl.load(wg_ptr + s_off).to(tl.float32)
                        gt = tl.load(gam_ptr + s_off).to(tl.float32)
                        tt = tl.load(tau_ptr + s_off).to(tl.float32)
                        do_t = tl.load(do_ptr + v_off).to(tl.float32)
    
                        p = tl.sum(S_in * kt[None, :], axis=1)
                        pk = tl.sum(P_in * kt[None, :], axis=1)
                        u = lt * pk + (1.0 - lt) * kt
                        alpha = tl.sum(kt * u, axis=0)
                        inv_den = 1.0 / (1.0 + wt * alpha)
                        eta = wt * inv_den
    
                        Pt = lt * P_in + (1.0 - lt) * eye
                        err = vt - gt * p
                        Sm = gt * S_in + (eta * err)[:, None] * u[None, :]
                        Pm = Pt - (eta * u)[:, None] * u[None, :]
    
                        qS = tl.sum(Sm * kt[None, :], axis=1)
                        z = tl.sum(Pm * kt[None, :], axis=1)
                        zeta = tl.sum(kt * z, axis=0)
    
                        S_new = Sm - (tt * qS)[:, None] * kt[None, :]
    
                        if RETURN_STATE:
                            ot = tl.sum(S_new * qt[None, :], axis=1)
                            n_s = tl.sqrt(tl.sum(tl.sum(S_new * S_new, axis=1), axis=0) * inv_d + 1e-6)
                            n_o = tl.sqrt(tl.sum(ot * ot, axis=0) * inv_d + 1e-6)
                            st_base = (t * BH + bh) * 3
                            g_trp = tl.load(dst_ptr + st_base + 0).to(tl.float32)
                            g_ns = tl.load(dst_ptr + st_base + 1).to(tl.float32)
                            g_no = tl.load(dst_ptr + st_base + 2).to(tl.float32)
                            do_tot = do_t + (g_no * inv_d / n_o) * ot
                            dS = dS + (g_ns * inv_d / n_s) * S_new
                            dP = dP + (g_trp * inv_d) * eye
                        else:
                            do_tot = do_t
    
                        dq_t = tl.sum(S_new * do_tot[:, None], axis=0)
                        dS = dS + do_tot[:, None] * qt[None, :]
    
                        dSk = tl.sum(dS * kt[None, :], axis=1)
                        dSTqS = tl.sum(dS * qS[:, None], axis=0)
                        ak = tl.sum(dP * kt[None, :], axis=1)
                        bk = tl.sum(dP * kt[:, None], axis=0)
                        ckk = tl.sum(kt * ak, axis=0)
                        az = tl.sum(dP * z[None, :], axis=1)
                        bz = tl.sum(dP * z[:, None], axis=0)
                        ak_bk = ak + bk
                        az_bz = az + bz
    
                        dqS = -tt * dSk
                        dz = -tt * ak_bk
                        dzeta = (tt * tt) * ckk
                        dtau_t = -tl.sum(qS * dSk, axis=0) - tl.sum(z * ak_bk, axis=0) + 2.0 * tt * zeta * ckk
                        dk_t = -tt * dSTqS - tt * az_bz + (tt * tt * zeta) * ak_bk
    
                        dz = dz + dzeta * kt
                        dk_t = dk_t + dzeta * z
                        dPm = dP + dz[:, None] * kt[None, :]
                        dk_t = dk_t + tl.sum(Pm * dz[:, None], axis=0)
                        dSm = dS + dqS[:, None] * kt[None, :]
                        dk_t = dk_t + tl.sum(Sm * dqS[:, None], axis=0)
    
                        mSu = tl.sum(dSm * u[None, :], axis=1)
                        mSe = tl.sum(dSm * err[:, None], axis=0)
                        dgam_t = tl.sum(tl.sum(dSm * S_in, axis=1), axis=0)
                        dS_prev = gt * dSm
                        derr = eta * mSu
                        dv_t = derr
                        dp = -gt * derr
                        dgam_t = dgam_t - tl.sum(p * derr, axis=0)
    
                        mPu = tl.sum(dPm * u[None, :], axis=1)
                        mPut = tl.sum(dPm * u[:, None], axis=0)
                        deta = tl.sum(err * mSu, axis=0) - tl.sum(u * mPu, axis=0)
                        du = eta * mSe - eta * (mPu + mPut)
    
                        dP_prev = lt * dPm
                        dlam_t = tl.sum(tl.sum(dPm * P_in, axis=1), axis=0) - tl.sum(tl.sum(dPm * eye, axis=1), axis=0)
    
                        dwg_t = deta * (inv_den * inv_den)
                        dalpha = -deta * (eta * eta)
                        du = du + dalpha * kt
                        dk_t = dk_t + dalpha * u
    
                        dlam_t = dlam_t + tl.sum(du * (pk - kt), axis=0)
                        dpk = lt * du
                        dk_t = dk_t + (1.0 - lt) * du
    
                        dP_prev = dP_prev + dpk[:, None] * kt[None, :]
                        dk_t = dk_t + tl.sum(P_in * dpk[:, None], axis=0)
    
                        dS_prev = dS_prev + dp[:, None] * kt[None, :]
                        dk_t = dk_t + tl.sum(S_in * dp[:, None], axis=0)
    
                        tl.store(dq_ptr + v_off, dq_t)
                        tl.store(dk_ptr + v_off, dk_t)
                        tl.store(dv_ptr + v_off, dv_t)
                        tl.store(dlam_ptr + s_off, dlam_t)
                        tl.store(dwg_ptr + s_off, dwg_t)
                        tl.store(dgam_ptr + s_off, dgam_t)
                        tl.store(dtau_ptr + s_off, dtau_t)
    
                        dS = dS_prev
                        dP = dP_prev
    
            ds0_val = tl.sum(tl.sum(dS * eye, axis=1), axis=0)
            tl.store(ds0_ptr + bh, ds0_val)
    
    
    class _KHLv3TritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, lam, wg, gam, tau, s0, return_state: bool):
            t_len, bh, d = q.shape
            chunk_size = 16
            n_chunks = (t_len + chunk_size - 1) // chunk_size
            save_ckpt = any(ctx.needs_input_grad[:8])
    
            qf = q.float().contiguous()
            kf = k.float().contiguous()
            vf = v.float().contiguous()
            lf = lam.float().squeeze(-1).contiguous()
            wf = wg.float().squeeze(-1).contiguous()
            gf = gam.float().squeeze(-1).contiguous()
            tf = tau.float().squeeze(-1).contiguous()
            s0f = s0.float().contiguous()
    
            out = torch.empty((t_len, bh, d), device=q.device, dtype=torch.float32)
            st = torch.empty((t_len, bh, 3), device=q.device, dtype=torch.float32) if return_state else torch.empty((1,), device=q.device, dtype=torch.float32)
            if save_ckpt:
                S_ckpt = torch.empty((bh, n_chunks, d, d), device=q.device, dtype=torch.float32)
                P_ckpt = torch.empty((bh, n_chunks, d, d), device=q.device, dtype=torch.float32)
            else:
                S_ckpt = torch.empty((1,), device=q.device, dtype=torch.float32)
                P_ckpt = torch.empty((1,), device=q.device, dtype=torch.float32)
    
            num_warps = 2 if d <= 8 else 4
            _khl_v3_fwd_kernel[(bh,)](
                qf, kf, vf, lf, wf, gf, tf, s0f,
                out, st, S_ckpt, P_ckpt,
                t_len, bh, n_chunks,
                D=d, CHUNK_SIZE=chunk_size, RETURN_STATE=return_state, SAVE_CKPT=save_ckpt,
                num_warps=num_warps,
            )
    
            ctx.return_state = return_state
            ctx.chunk_size = chunk_size
            ctx.orig_dtypes = (q.dtype, k.dtype, v.dtype, lam.dtype, wg.dtype, gam.dtype, tau.dtype, s0.dtype)
            if save_ckpt:
                ctx.save_for_backward(qf, kf, vf, lf, wf, gf, tf, S_ckpt, P_ckpt)
            return out.to(q.dtype), st.to(q.dtype)
    
        @staticmethod
        def backward(ctx, grad_o, grad_st):
            qf, kf, vf, lf, wf, gf, tf, S_ckpt, P_ckpt = ctx.saved_tensors
            t_len, bh, d = qf.shape
            chunk_size = ctx.chunk_size
            n_chunks = S_ckpt.shape[1]
            has_gst = ctx.return_state and (grad_st is not None)
    
            do_f = grad_o.float().contiguous() if grad_o is not None else torch.zeros_like(qf)
            dst_f = grad_st.float().contiguous() if has_gst else torch.empty((1,), device=qf.device, dtype=torch.float32)
    
            S_buf = torch.empty((bh, chunk_size, d, d), device=qf.device, dtype=torch.float32)
            P_buf = torch.empty((bh, chunk_size, d, d), device=qf.device, dtype=torch.float32)
    
            dq = torch.empty_like(qf)
            dk = torch.empty_like(kf)
            dv = torch.empty_like(vf)
            dlam = torch.empty_like(lf)
            dwg = torch.empty_like(wf)
            dgam = torch.empty_like(gf)
            dtau = torch.empty_like(tf)
            ds0 = torch.empty((bh,), device=qf.device, dtype=torch.float32)
    
            num_warps = 2 if d <= 8 else 4
            _khl_v3_bwd_kernel[(bh,)](
                qf, kf, vf, lf, wf, gf, tf,
                S_ckpt, P_ckpt, S_buf, P_buf,
                do_f, dst_f,
                dq, dk, dv, dlam, dwg, dgam, dtau, ds0,
                t_len, bh, n_chunks,
                D=d, CHUNK_SIZE=chunk_size, RETURN_STATE=has_gst,
                num_warps=num_warps,
            )
    
            dt_q, dt_k, dt_v, dt_l, dt_w, dt_g, dt_t, dt_s0 = ctx.orig_dtypes
            return (
                dq.to(dt_q), dk.to(dt_k), dv.to(dt_v),
                dlam.unsqueeze(-1).to(dt_l), dwg.unsqueeze(-1).to(dt_w),
                dgam.unsqueeze(-1).to(dt_g), dtau.unsqueeze(-1).to(dt_t),
                ds0.to(dt_s0), None,
            )
    
    
    def khl_v3_hph_scan(
        q: torch.Tensor,    # [T, BH, d]
        k: torch.Tensor,    # [T, BH, d]
        v: torch.Tensor,    # [T, BH, d]
        lam: torch.Tensor,  # [T, BH, 1]
        wg: torch.Tensor,   # [T, BH, 1]
        gam: torch.Tensor,  # [T, BH, 1]
        tau: torch.Tensor,  # [T, BH, 1]
        s0: torch.Tensor,   # [BH]
        return_state: bool = False,
    ):
        """Exact KHL-v3 coupled (S, P) Kalman + Householder (H*P*H^T) recurrence.
        Uses fused on-chip FP32 Triton forward + checkpointed backward kernels on CUDA (d in {8, 16, 32}),
        falling back seamlessly to bit-exact PyTorch reference on CPU or unsupported dims.
        """
        t_len, bh, d = q.shape
        if HAS_TRITON and USE_TRITON_KHL and q.is_cuda and d in (8, 16, 32) and t_len > 0:
            o_stack, st_stack = _KHLv3TritonFn.apply(q, k, v, lam, wg, gam, tau, s0, return_state)
            if return_state:
                return o_stack, st_stack
            return o_stack
        return khl_v3_hph_scan_ref(q, k, v, lam, wg, gam, tau, s0, return_state=return_state)
