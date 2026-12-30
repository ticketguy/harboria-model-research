#!/usr/bin/env python3
"""
Explicit Burden Budget & Functional Consolidation Calculator (Debby / Phase 7D & 8B)

Calculates exact configuration-specific compute/memory/bandwidth/energy-proxy budgets
without hiding computational debt:
  1. Scale-comparison FFN share audit (1M, 10M, 1B) correcting the blanket "60%+ FFN" claim.
  2. All Phase 7D FFN variants (swiglu, sloane_givens_crf, f1..f11) at 100%, 50%, 25%, 0%.
  3. All Phase 8B complete block architectures including lean consolidated single operators
     (b1_consolidated_lean, b4_consolidated_surp) vs param-matched b1_unified_noffn & baselines.
  4. Merges measured CSV results (tok/s, ffn_pct_time, latency, PPL, recall, S5) when present.

Energy Note: /sys/class/powercap (Intel/AMD RAPL) is NOT exposed in this remote VM.
Energy columns are labeled explicitly as analytical proxy models (pJ/FLOP + pJ/Byte).
"""

import csv
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
P7D_RES = REPO_ROOT / "debby" / "experiments" / "phase7d_ffn_research" / "results"
P8B_RES = REPO_ROOT / "debby" / "experiments" / "phase8_khl_native_blocks" / "results"

# Analytical energy-proxy coefficients (CPU/edge-accelerator order-of-magnitude):
# 0.5 pJ per FP32 FLOP (SIMD FMA), 5 pJ/byte L2/cache, 20 pJ/byte DRAM.
PJ_PER_FLOP = 0.5
PJ_PER_BYTE_L2 = 5.0
PJ_PER_BYTE_DRAM = 20.0

FFN_CONFIGS_1M = {
    "swiglu":                  dict(M=256, K=0,  aux1=0,  aux2=0, aux3=0,  group="Anchor-A"),
    "sloane_givens_crf":       dict(M=380, K=64, aux1=0,  aux2=0, aux3=0,  group="Anchor-B (Sloane)"),
    "f1_sparse_hopfield":      dict(M=382, K=32, aux1=0,  aux2=0, aux3=0,  group="Wave-1A"),
    "f2_state_gated_bilinear": dict(M=8,   K=32, aux1=0,  aux2=0, aux3=0,  group="Wave-1A"),
    "f3_lista_cleanup":        dict(M=378, K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1A"),
    "f4_product_key_hybrid":   dict(M=82,  K=22, aux1=16, aux2=6, aux3=16, group="Wave-1A"),
    "f5_polar_householder":    dict(M=4,   K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1A"),
    "f6_wavelet_shrink":       dict(M=384, K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1B"),
    "f7_pade_spectral":        dict(M=3,   K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1B"),
    "f8_potts_attractor":      dict(M=44,  K=8,  aux1=20, aux2=0, aux3=0,  group="Wave-1B"),
    "f9_ginzburg_landau":      dict(M=376, K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1B"),
    "f10_tropical_poly":       dict(M=256, K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1B"),
    "f11_clifford_cl3":        dict(M=32,  K=0,  aux1=0,  aux2=0, aux3=0,  group="Wave-1B"),
}


def scale_ffn_cfg(name, base, pct):
    """Exact mirror of planned p7d_ffn_scale_config() for 100%, 50%, 25%, 0%."""
    if pct == 0:
        return dict(M=0, K=0, aux1=0, aux2=0, aux3=0, group=base["group"])
    if pct >= 100:
        return dict(base)
    s = pct / 100.0
    c = dict(base)
    if name == "swiglu":
        c["M"] = max(8, int(round(base["M"] * s)))
    elif name == "sloane_givens_crf":
        c["M"] = max(16, int(round(base["M"] * s)))
        c["K"] = max(4, min(c["M"], int(round(base["K"] * s))))
    elif name == "f1_sparse_hopfield":
        c["M"] = max(16, int(round(base["M"] * s)))
        c["K"] = max(4, min(c["M"], int(round(base["K"] * s))))
    elif name == "f2_state_gated_bilinear":
        # Scale rank r (keep B experts so state routing stays intact)
        c["K"] = max(4, int(round(base["K"] * s)))
    elif name == "f3_lista_cleanup":
        c["M"] = max(16, int(round(base["M"] * s)))
    elif name == "f4_product_key_hybrid":
        c["M"] = max(8, int(round(base["M"] * s)))
        c["K"] = max(4, int(round(base["K"] * math.sqrt(s))))
        c["aux2"] = min(c["K"], base["aux2"])
        c["aux3"] = min(c["aux2"] * c["aux2"], max(4, int(round(base["aux3"] * math.sqrt(s)))))
    elif name == "f5_polar_householder":
        c["M"] = max(1, int(round(base["M"] * s)))
    elif name == "f6_wavelet_shrink":
        c["M"] = max(16, (int(round(base["M"] * s)) // 8) * 8)
    elif name == "f7_pade_spectral":
        c["M"] = max(1, int(round(base["M"] * s)))
    elif name == "f8_potts_attractor":
        c["M"] = max(4, int(round(base["M"] * s)))
        c["aux1"] = max(4, int(round(base["aux1"] * s)))
    elif name == "f9_ginzburg_landau":
        c["M"] = max(16, int(round(base["M"] * s)))
    elif name == "f10_tropical_poly":
        c["M"] = max(16, int(round(base["M"] * s)))
    elif name == "f11_clifford_cl3":
        c["M"] = max(2, int(round(base["M"] * s)))
    return c


def ffn_stats(name, c, D=128, H=8):
    """Return (params, fwd_flops_per_tok, active_decode_params, ws_floats_per_tok)."""
    M, K = c["M"], c["K"]
    S = 3 * H
    if M == 0:
        return 0, 0, 0, 0
    if name == "swiglu":
        p = 3 * M * D
        return p, 6 * M * D + 4 * M, p, 3 * M
    if name == "sloane_givens_crf":
        P = D // 2
        p = 6 * P + D + M * (2 * D + 1)
        # 2L Givens (~2*2*P*6) + U[M*D] + top-K V_sel[K*D]
        fl = 24 * P + 2 * M * D + 2 * K * D + 4 * K
        act_p = 6 * P + D + M * (D + 1) + K * D
        return p, fl, act_p, 2 * D + 6 * P + M + 2 * K
    if name == "f1_sparse_hopfield":
        p = M * (2 * D + 1) + D
        # K_s score GEMV [M*D] + top-K V_s read/accumulate [K*D] + RMS/scale
        fl = 2 * M * D + 2 * K * D + 4 * K + 3 * D
        act_p = M * (D + 1) + K * D + D
        return p, fl, act_p, M + 3 * K + 2 + D
    if name == "f2_state_gated_bilinear":
        B, r = M, K
        p = B * (D + S + 1) + 3 * B * r * D
        # Router + V[BR*D] + G[BR*D] + SiLU/mul + U[D*BR]
        fl = 2 * B * (D + S) + 6 * B * r * D + 5 * B * r
        return p, fl, p, 2 * B + 4 * B * r
    if name == "f3_lista_cleanup":
        p = M * (2 * D + 4) + D
        # enc + dec + enc + dec (2 unrolled steps)
        fl = 8 * M * D + 20 * M + 3 * D
        return p, fl, p, 5 * M + 2 * D
    if name == "f4_product_key_hybrid":
        Dc, m, dk, r_sub, tk = M, K, c["aux1"], c["aux2"], c["aux3"]
        p = 3 * Dc * D + 2 * dk * D + 2 * m * dk + m * m * D
        fl = 6 * Dc * D + 4 * Dc + 4 * dk * D + 4 * m * dk + 2 * tk * D + 4 * r_sub * r_sub
        act_p = 3 * Dc * D + 2 * dk * D + 2 * m * dk + tk * D
        return p, fl, act_p, 3 * Dc + 2 * dk + 3 * tk
    if name == "f5_polar_householder":
        R = M
        p = (R + 2) * D * D + (R + 1) * D
        fl = 2 * (R + 2) * D * D + 6 * R * D + 4 * D
        return p, fl, p, (2 * R + 3) * D + 2 * R
    if name == "f6_wavelet_shrink":
        Dw = M
        p = Dw * (2 * D + 2) + 18
        fl = 4 * Dw * D + 14 * Dw
        return p, fl, p, 7 * Dw
    if name == "f7_pade_spectral":
        wblk = K if K > 0 else D
        Ms = M * wblk
        p = Ms * (2 * D + 5)
        # 2 * WHT(wblk) per block + Pade[2/2] + W_in + W_out
        log2_b = max(1, int(round(math.log2(wblk))))
        fl = 4 * Ms * D + 2 * Ms * log2_b + 14 * Ms
        return p, fl, p, 2 * Ms
    if name == "f8_potts_attractor":
        G, Q, RJ = M, K, c["aux1"]
        N = G * Q
        p = N * (2 * D + RJ + 2) + G
        fl = 4 * N * D + 4 * RJ * N + 16 * N
        return p, fl, p, 4 * N + RJ
    if name == "f9_ginzburg_landau":
        p = M * (2 * D + 5)
        fl = 4 * M * D + 28 * M
        return p, fl, p, 3 * M
    if name == "f10_tropical_poly":
        p = 3 * M * D
        # LSE over M*D for both A and B + W_out (exp calls dominate wall-time!)
        fl = 10 * M * D + 2 * M * D
        return p, fl, p, 5 * M
    if name == "f11_clifford_cl3":
        G = M
        N = 8 * G
        p = N * (3 * D + 1)
        # 3 matmuls + G * 64 geometric product MACs
        fl = 6 * N * D + G * 128 + 16 * G
        return p, fl, p, 5 * N + G
    raise ValueError(f"Unknown FFN: {name}")


def seq_stats(arch, D, H, d_mem, L_ctx, is_surp=False, has_next_layer=True):
    """Return (seq_params_per_layer, fwd_flops_per_tok, state_bytes_per_layer_at_L, ws_floats_per_tok_train)."""
    Dm = H * d_mem
    C = D // 2
    if arch == "rope":
        p = 2 * D + 4 * D * D
        # QKV + O proj + causal attention avg L_ctx/2 keys * 2 (QK + PV) per head
        # For exact prompt-length L_ctx cost at last token during decode: 4*L_ctx*D
        fl_tok = 8 * D * D + 4 * D * L_ctx + 5 * H * L_ctx
        st_b = 2 * H * d_mem * L_ctx * 4
        ws_f = 5 * D + H * L_ctx
        return p, fl_tok, st_b, ws_f
    if arch == "khl_v3":
        p = 2 * D + 4 * D * D + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C)
        # W_bind*c + QKVO + 4 gates + Laplace + per-head (S[d^2], P[d^2]) rank-1+HH updates (~12 d^2 ops)
        fl_tok = 10 * D * D + 8 * H * D + 12 * H * d_mem * d_mem + 12 * C
        st_b = (2 * H * d_mem * d_mem + D) * 4
        ws_f = 15 * D + 9 * H + 5 * H * d_mem * d_mem + 2 * C
        return p, fl_tok, st_b, ws_f
    if arch in ("b1_unified_noffn", "b1_consolidated_lean", "b4_consolidated_surp"):
        # Single-sublayer dual-query, no gamma2, no FFN
        p = D + 5 * Dm * D + Dm + D * Dm + 12 * Dm + Dm + 4 * H * D + 4 * H + (1 + H + 3 * C)
        fl_tok = 12 * Dm * D + 8 * H * D + 24 * Dm + 14 * H * d_mem * d_mem + 12 * C
        if is_surp:
            p += H + (D * Dm if has_next_layer else 0)
            fl_tok += (2 * D * Dm if has_next_layer else 0) + 6 * Dm
        st_b = (2 * H * d_mem * d_mem + D) * 4
        ws_f = 24 * Dm + 4 * D + 14 * H + 5 * H * d_mem * d_mem + 2 * C
        return p, fl_tok, st_b, ws_f
    if arch in ("b2_native_v4", "b3_surprise_routed"):
        p = 2 * D + 4 * Dm * D + Dm + D * Dm + 8 * Dm + Dm + 4 * H * D + 4 * H + (1 + H + 3 * C)
        fl_tok = 10 * Dm * D + 8 * H * D + 16 * Dm + 12 * H * d_mem * d_mem + 12 * C
        if is_surp:
            p += H + (D * Dm if has_next_layer else 0)
            fl_tok += (2 * D * Dm if has_next_layer else 0) + 6 * Dm
        st_b = (2 * H * d_mem * d_mem + D) * 4
        ws_f = 24 * Dm + 4 * D + 14 * H + 5 * H * d_mem * d_mem + 2 * C
        return p, fl_tok, st_b, ws_f
    raise ValueError(f"Unknown seq arch: {arch}")


def energy_proxy_nj(flops, bytes_moved, per_byte_pj):
    return (flops * PJ_PER_FLOP + bytes_moved * per_byte_pj) / 1000.0


def load_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def stdev_or_zero(vals):
    vals = [v for v in vals if v is not None]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def scale_audit():
    specs = [
        ("1M (current bench)",   2048,  128,  8,  3, 256),
        ("10M (scale plan)",     8192,  384, 24,  6, 768),
        ("1B (LLM reference)",  32768, 2048, 32, 24, 5504),
    ]
    rows = []
    for label, V, D, H, nL, Dff in specs:
        d = D // H
        emb_head = 2 * V * D + D + V
        head_flops = 2 * V * D
        for arch in ("khl_v3", "rope"):
            sp, _, st_512, _ = seq_stats(arch, D, H, d, 512)
            fp, ffl, _, _ = ffn_stats("swiglu", dict(M=Dff, K=0), D, H)
            blk_p = nL * (sp + fp)
            tot_p = emb_head + blk_p
            ffn_p = nL * fp
            rec = dict(
                scale=label, arch=arch, V=V, D=D, H=H, d=d, L=nL, D_ff=Dff,
                total_params=tot_p, block_params=blk_p, ffn_params=ffn_p,
                ffn_pct_total=100.0 * ffn_p / tot_p,
                ffn_pct_block=100.0 * ffn_p / blk_p,
                state_kb_512=nL * st_512 / 1024.0,
            )
            for Lctx in (128, 512, 4096):
                _, sfl, _, _ = seq_stats(arch, D, H, d, Lctx)
                tot_fl = nL * (sfl + ffl) + head_flops
                blk_fl = nL * (sfl + ffl)
                rec[f"ffn_pct_flops_L{Lctx}"] = 100.0 * (nL * ffl) / tot_fl
                rec[f"ffn_pct_blk_flops_L{Lctx}"] = 100.0 * (nL * ffl) / blk_fl
                rec[f"tot_mflops_L{Lctx}"] = tot_fl / 1e6
            rows.append(rec)
    return rows


def main():
    V, D, H, d_base, nL = 2048, 128, 8, 16, 3
    emb_head = 2 * V * D + D + V
    head_flops = 2 * V * D

    # Load measured CSVs if available
    s0_books = load_csv(P7D_RES / "stage0_books_ablation.csv")
    s1_books = load_csv(P7D_RES / "stage1_books_shootout.csv")
    s1_pass  = load_csv(P7D_RES / "stage1_passcode_c3b.csv")
    s1c_books = load_csv(P7D_RES / "stage1_confirm_books.csv")
    s1c_pass  = load_csv(P7D_RES / "stage1_confirm_passcode_c3b.csv")
    p8b_books = load_csv(P8B_RES / "p8b_books.csv")
    p8b_mem   = load_csv(P8B_RES / "p8b_memory_c4b.csv")
    p8b_s5    = load_csv(P8B_RES / "p8b_s5_h4.csv")
    p8b_lat   = load_csv(P8B_RES / "p8b_latency.csv")

    s1c_books_m = defaultdict(list)
    for r in s1c_books:
        raw_ffn = r["ffn"]
        if "@" in raw_ffn:
            base, pct_s = raw_ffn.split("@", 1)
            pct = int(pct_s)
        else:
            base, pct = raw_ffn, 100
        s1c_books_m[(base, pct, r["mode"])].append((
            float(r["ppl_1x"]), float(r["ppl_4x"]), float(r["tok_s"]), float(r["ffn_pct_time"])
        ))

    s1c_pass_m = defaultdict(list)
    for r in s1c_pass:
        s1c_pass_m[(r["ffn"], int(r["width_pct"]))].append((
            float(r["acc_n32"]), float(r["acc_n64"]), float(r["acc_c3b"]),
            float(r["c3b_drop"]), float(r["secs"]), float(r["ffn_ms_per_step"])
        ))

    s1_sd = defaultdict(list)
    s1_st = defaultdict(list)
    for r in s1_books:
        if r["mode"] == "samedata":
            s1_sd[r["ffn"]].append((float(r["ppl_1x"]), float(r["tok_s"]), float(r["ffn_pct_time"])))
        elif r["mode"] == "sametime":
            s1_st[r["ffn"]].append((float(r["ppl_1x"]), float(r["tok_s"]), float(r["ffn_pct_time"])))
    s1_pc = defaultdict(list)
    for r in s1_pass:
        s1_pc[r["ffn"]].append((float(r["acc_n32"]), float(r["acc_n64"]), float(r["acc_c3b"])))

    s0_sd = defaultdict(list)
    s0_st = defaultdict(list)
    for r in s0_books:
        k = (r["arch"], int(r["width_pct"]))
        if r["mode"] == "samedata":
            s0_sd[k].append((float(r["ppl_1x"]), float(r["tok_s"]), float(r["ffn_pct_time"])))
        elif r["mode"] == "sametime":
            s0_st[k].append((float(r["ppl_1x"]), float(r["tok_s"]), float(r["ffn_pct_time"])))

    p7d_rows = []
    # Baseline KHL-v3 @ 100% SwiGLU
    khl_sp, khl_sfl_128, khl_stb, khl_sws = seq_stats("khl_v3", D, H, d_base, 128)
    _, khl_sfl_512, _, _ = seq_stats("khl_v3", D, H, d_base, 512)
    base_ffn_p, _, _, _ = ffn_stats("swiglu", FFN_CONFIGS_1M["swiglu"], D, H)
    base_tot_p = emb_head + nL * (khl_sp + base_ffn_p)

    # All 13 FFNs at 100%, plus SwiGLU/F1/F2/F4 at 50% and 25%, plus 0%
    pct_grid = [(name, 100) for name in FFN_CONFIGS_1M]
    for name in ("swiglu", "sloane_givens_crf", "f1_sparse_hopfield", "f2_state_gated_bilinear", "f4_product_key_hybrid", "f5_polar_householder"):
        pct_grid.append((name, 50))
        pct_grid.append((name, 25))
    pct_grid.append(("swiglu", 0))

    for name, pct in pct_grid:
        c = scale_ffn_cfg(name, FFN_CONFIGS_1M[name], pct)
        fp, ffl, act_fp, fws = ffn_stats(name, c, D, H)
        ffn_p_tot = nL * fp
        blk_p = nL * (khl_sp + fp)
        tot_p = emb_head + blk_p
        tot_fl_128 = nL * (khl_sfl_128 + ffl) + head_flops
        tot_fl_512 = nL * (khl_sfl_512 + ffl) + head_flops
        # Active weight bytes per token at decode (FP32 = 4B, BF16 = 2B)
        act_tot_p = emb_head + nL * (khl_sp + act_fp)
        bw_fp32_kb = act_tot_p * 4.0 / 1024.0
        bw_bf16_kb = act_tot_p * 2.0 / 1024.0
        # Peak working memory (L=128 train acts + persistent state, FP32)
        ws_train_kb = (nL * (khl_sws + fws) * 128 * 4.0 + nL * khl_stb) / 1024.0
        e_l2_nj = energy_proxy_nj(tot_fl_128, act_tot_p * 2.0, PJ_PER_BYTE_L2)
        e_dram_nj = energy_proxy_nj(tot_fl_128, act_tot_p * 2.0, PJ_PER_BYTE_DRAM)

        rec = dict(
            ffn=name, scale_pct=pct, group=c["group"],
            total_params=tot_p, param_delta_pct=100.0 * (tot_p - base_tot_p) / base_tot_p,
            block_params=blk_p, ffn_params_total=ffn_p_tot,
            ffn_pct_total_params=100.0 * ffn_p_tot / tot_p,
            ffn_pct_block_params=100.0 * ffn_p_tot / blk_p,
            ffn_flops_per_tok=nL * ffl,
            total_flops_L128=tot_fl_128, total_flops_L512=tot_fl_512,
            ffn_pct_total_flops_L128=100.0 * (nL * ffl) / tot_fl_128,
            state_kb_512=nL * khl_stb / 1024.0,
            peak_ws_train_L128_kb=ws_train_kb,
            active_bw_fp32_kb_tok=bw_fp32_kb,
            active_bw_bf16_kb_tok=bw_bf16_kb,
            energy_proxy_l2_nj_tok=e_l2_nj,
            energy_proxy_dram_nj_tok=e_dram_nj,
        )
        if pct == 100 and name in s1_sd:
            rec["sd_ppl"] = mean([x[0] for x in s1_sd[name]])
            rec["sd_tok_s"] = mean([x[1] for x in s1_sd[name]])
            rec["ffn_pct_time"] = mean([x[2] for x in s1_sd[name]])
        elif pct in (50, 25) and (name, pct, "samedata") in s1c_books_m:
            sd_vals = s1c_books_m[(name, pct, "samedata")]
            rec["sd_ppl"] = mean([x[0] for x in sd_vals])
            rec["sd_tok_s"] = mean([x[2] for x in sd_vals])
            rec["ffn_pct_time"] = mean([x[3] for x in sd_vals])
        elif name == "swiglu" and ("khl_v3", pct) in s0_sd:
            rec["sd_ppl"] = mean([x[0] for x in s0_sd[("khl_v3", pct)]])
            rec["sd_tok_s"] = mean([x[1] for x in s0_sd[("khl_v3", pct)]])
            rec["ffn_pct_time"] = mean([x[2] for x in s0_sd[("khl_v3", pct)]])
        if pct == 100 and name in s1_st:
            rec["st_ppl"] = mean([x[0] for x in s1_st[name]])
        elif pct in (50, 25) and (name, pct, "sametime") in s1c_books_m:
            rec["st_ppl"] = mean([x[0] for x in s1c_books_m[(name, pct, "sametime")]])
        elif name == "swiglu" and ("khl_v3", pct) in s0_st:
            rec["st_ppl"] = mean([x[0] for x in s0_st[("khl_v3", pct)]])
        if pct == 100 and name in s1_pc:
            rec["acc_n32"] = mean([x[0] for x in s1_pc[name]])
            rec["acc_n64"] = mean([x[1] for x in s1_pc[name]])
            rec["acc_c3b"] = mean([x[2] for x in s1_pc[name]])
        elif pct in (50, 25) and (name, pct) in s1c_pass_m:
            pc_vals = s1c_pass_m[(name, pct)]
            rec["acc_n32"] = mean([x[0] for x in pc_vals])
            rec["acc_n64"] = mean([x[1] for x in pc_vals])
            rec["acc_c3b"] = mean([x[2] for x in pc_vals])

        if (name, pct, "samedata") in s1c_books_m:
            c_sd = s1c_books_m[(name, pct, "samedata")]
            c_sdv = s1c_books_m.get((name, pct, "samedata_val13"), [])
            c_st = s1c_books_m.get((name, pct, "sametime"), [])
            c_stv = s1c_books_m.get((name, pct, "sametime_val13"), [])
            rec["confirm_sd_p3"] = mean([x[0] for x in c_sd])
            rec["confirm_sd_p3_sd"] = stdev_or_zero([x[0] for x in c_sd])
            if c_sdv:
                rec["confirm_sd_val13"] = mean([x[0] for x in c_sdv])
                rec["confirm_sd_val13_sd"] = stdev_or_zero([x[0] for x in c_sdv])
            if c_st:
                rec["confirm_st_p3"] = mean([x[0] for x in c_st])
                rec["confirm_st_p3_sd"] = stdev_or_zero([x[0] for x in c_st])
            if c_stv:
                rec["confirm_st_val13"] = mean([x[0] for x in c_stv])
                rec["confirm_st_val13_sd"] = stdev_or_zero([x[0] for x in c_stv])
            rec["confirm_tok_s"] = mean([x[2] for x in c_sd])
            rec["confirm_ffn_pct_time"] = mean([x[3] for x in c_sd])
            if (name, pct) in s1c_pass_m:
                c_pc = s1c_pass_m[(name, pct)]
                rec["confirm_n32"] = mean([x[0] for x in c_pc])
                rec["confirm_n32_sd"] = stdev_or_zero([x[0] for x in c_pc])
                rec["confirm_n64"] = mean([x[1] for x in c_pc])
                rec["confirm_n64_sd"] = stdev_or_zero([x[1] for x in c_pc])
                rec["confirm_c3b"] = mean([x[2] for x in c_pc])
                rec["confirm_c3b_sd"] = stdev_or_zero([x[2] for x in c_pc])
                rec["confirm_ffn_ms"] = mean([x[5] for x in c_pc])
        p7d_rows.append(rec)

    confirm_order = [
        ("swiglu", 100), ("swiglu", 50),
        ("sloane_givens_crf", 100),
        ("f2_state_gated_bilinear", 100), ("f2_state_gated_bilinear", 50), ("f2_state_gated_bilinear", 25),
        ("f1_sparse_hopfield", 100), ("f1_sparse_hopfield", 50),
    ]
    p7d_lookup = {(r["ffn"], r["scale_pct"]): r for r in p7d_rows}
    confirm_rows = [p7d_lookup[k] for k in confirm_order if k in p7d_lookup and "confirm_sd_p3" in p7d_lookup[k]]

    # Phase 8B complete block architectures (1M scale)
    p8b_specs = [
        ("rope_base",            "rope",                 16, "swiglu", 312, False, "Attention+SwiGLU (Baseline)"),
        ("khl_v3_base",          "khl_v3",               16, "swiglu", 256, False, "KHL-v3+SwiGLU (Frozen Ref)"),
        ("b1_consolidated_lean", "b1_consolidated_lean", 16, None,       0, False, "1 Operator (Mem+NL+Conv+Norm+Gate)"),
        ("b4_consolidated_surp", "b4_consolidated_surp", 16, None,       0, True,  "1 Operator (All 6 functions incl. Surp)"),
        ("b1_unified_noffn",     "b1_unified_noffn",     29, None,       0, False, "1 Operator Param-Matched (d_mem=29)"),
        ("b2_swiglu",            "b2_native_v4",         16, "swiglu", 256, False, "Holistic Block + SwiGLU"),
        ("b2_native",            "b2_native_v4",         16, "f2",     100, False, "Holistic Block + Native F2@100%"),
        ("b2_native_50",         "b2_native_v4",         16, "f2",      50, False, "Holistic Block + Native F2@50%"),
        ("b3_surprise_routed",   "b3_surprise_routed",   16, "swiglu", 228, True,  "B2 + Surprise Write & Routing"),
    ]
    p8b_sd_m = defaultdict(list)
    for r in p8b_books:
        if r["mode"] == "samedata":
            p8b_sd_m[r["variant"]].append((float(r["tok_s"]), float(r["p3_1x"]), float(r["val13_1x"])))
    p8b_lat_m = {r["variant"]: r for r in p8b_lat}
    p8b_mem_m = defaultdict(list)
    for r in p8b_mem:
        p8b_mem_m[r["variant"]].append((float(r["acc_n32"]), float(r["acc_n64"]), float(r["acc_c3b"]), float(r["acc_c4b"])))
    p8b_s5_m = defaultdict(list)
    for r in p8b_s5:
        p8b_s5_m[r["variant"]].append(float(r["acc_L12"]))

    p8b_rows = []
    for var, arch_k, dm, ffn_kind, ffn_arg, is_surp, desc in p8b_specs:
        blk_p = 0
        fl_128 = head_flops
        fl_512 = head_flops
        st_512 = 0
        st_8k = 0
        ws_f_tot = 0
        for l in range(nL):
            sp, sfl1, _, sws = seq_stats(arch_k, D, H, dm, 128, is_surp=is_surp, has_next_layer=(l + 1 < nL))
            _, sfl5, stb5, _ = seq_stats(arch_k, D, H, dm, 512, is_surp=is_surp, has_next_layer=(l + 1 < nL))
            _, _, stb8, _ = seq_stats(arch_k, D, H, dm, 8192, is_surp=is_surp, has_next_layer=(l + 1 < nL))
            if ffn_kind == "swiglu":
                fp, ffl, _, fws = ffn_stats("swiglu", dict(M=ffn_arg, K=0), D, H)
            elif ffn_kind == "f2":
                fc = scale_ffn_cfg("f2_state_gated_bilinear", FFN_CONFIGS_1M["f2_state_gated_bilinear"], ffn_arg)
                fp, ffl, _, fws = ffn_stats("f2_state_gated_bilinear", fc, D, H)
            else:
                fp, ffl, fws = 0, 0, 0
            blk_p += sp + fp
            fl_128 += sfl1 + ffl
            fl_512 += sfl5 + ffl
            st_512 += stb5
            st_8k += stb8
            ws_f_tot += sws + fws
        tot_p = emb_head + blk_p
        bw_bf16_kb = tot_p * 2.0 / 1024.0
        ws_kb = (ws_f_tot * 128 * 4.0 + st_512) / 1024.0
        row = dict(
            variant=var, description=desc, d_mem=dm,
            total_params=tot_p, param_delta_pct=100.0 * (tot_p - base_tot_p) / base_tot_p,
            block_params=blk_p, block_delta_pct=100.0 * (blk_p - (base_tot_p - emb_head)) / (base_tot_p - emb_head),
            total_flops_L128=fl_128, total_flops_L512=fl_512,
            flops_delta_L128_pct=100.0 * (fl_128 - (head_flops + nL * (khl_sfl_128 + ffn_stats("swiglu", FFN_CONFIGS_1M["swiglu"], D, H)[1]))) / (head_flops + nL * (khl_sfl_128 + ffn_stats("swiglu", FFN_CONFIGS_1M["swiglu"], D, H)[1])),
            state_kb_512=st_512 / 1024.0, state_kb_8k=st_8k / 1024.0,
            peak_ws_train_L128_kb=ws_kb,
            bw_bf16_kb_tok=bw_bf16_kb,
            energy_proxy_l2_nj_tok=energy_proxy_nj(fl_128, tot_p * 2.0, PJ_PER_BYTE_L2),
            energy_proxy_dram_nj_tok=energy_proxy_nj(fl_128, tot_p * 2.0, PJ_PER_BYTE_DRAM),
        )
        if var in p8b_sd_m:
            row["tok_s"] = mean([x[0] for x in p8b_sd_m[var]])
            row["p3_1x"] = mean([x[1] for x in p8b_sd_m[var]])
            row["val13_1x"] = mean([x[2] for x in p8b_sd_m[var]])
        if var in p8b_lat_m:
            row["us_tok_L128"] = float(p8b_lat_m[var]["us_per_tok_L128"])
            row["us_tok_L512"] = float(p8b_lat_m[var]["us_per_tok_L512"])
        if var in p8b_mem_m:
            row["acc_n32"] = mean([x[0] for x in p8b_mem_m[var]])
            row["acc_n64"] = mean([x[1] for x in p8b_mem_m[var]])
            row["acc_c3b"] = mean([x[2] for x in p8b_mem_m[var]])
            row["acc_c4b"] = mean([x[3] for x in p8b_mem_m[var]])
        if var in p8b_s5_m:
            row["s5_L12"] = mean(p8b_s5_m[var])
        p8b_rows.append(row)

    audit_rows = scale_audit()
    rapl_available = os.path.exists("/sys/class/powercap")

    out = dict(
        energy_telemetry=dict(
            rapl_sysfs_present=rapl_available,
            note="Analytical proxy only: 0.5 pJ/FLOP + 5 pJ/B (L2) or 20 pJ/B (DRAM), BF16 active weights. Not direct hardware telemetry.",
        ),
        scale_audit=audit_rows,
        phase7d_ffns=p7d_rows,
        phase7d_stage1b_confirm=confirm_rows,
        phase8b_blocks=p8b_rows,
    )
    P7D_RES.mkdir(parents=True, exist_ok=True)
    json_path = P7D_RES / "burden_budget_report.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n")

    # Write Markdown summary
    md = [
        "# Burden Budget & Functional Consolidation Audit (Auto-Generated)",
        "",
        f"> **Energy telemetry:** `/sys/class/powercap` RAPL present = `{rapl_available}`. "
        f"Energy numbers below are **analytical proxy models** (`{PJ_PER_FLOP} pJ/FLOP + {PJ_PER_BYTE_L2} pJ/B` L2 / `{PJ_PER_BYTE_DRAM} pJ/B` DRAM on BF16 active weights), NOT direct silicon measurements.",
        "",
        "## 1. Exact Scale-Dependent FFN Burden Audit (Correcting the Blanket \"60%+ FFN\" Claim)",
        "",
        "| Scale | Arch | Total Params | Block Params | FFN % Total Params | FFN % Block Params | FFN % Total FLOPs (`L=128`) | FFN % Total FLOPs (`L=512`) | FFN % Total FLOPs (`L=4096`) | State @512 (KB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in audit_rows:
        md.append(
            f"| {r['scale']} | `{r['arch']}` | {r['total_params']:,} | {r['block_params']:,} | "
            f"{r['ffn_pct_total']:.1f}% | {r['ffn_pct_block']:.1f}% | "
            f"{r['ffn_pct_flops_L128']:.1f}% | {r['ffn_pct_flops_L512']:.1f}% | {r['ffn_pct_flops_L4096']:.1f}% | "
            f"{r['state_kb_512']:,.1f} |"
        )
    md += [
        "",
        "## 2. Phase 7D FFN Burden Budget (`1M KHL-v3`, `D=128, H=8, L=3`)",
        "",
        "| FFN | Scale | Total Params | FFN % Total | MFLOPs/tok (`L=128`) | Active BW (KB/tok, BF16) | Peak WS (`L=128`, KB) | Proxy E L2/DRAM (nJ/tok) | SD PPL | ST PPL | tok/s | FFN % Time | N64 / C3b |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in p7d_rows:
        sd = f"{r['sd_ppl']:.2f}" if "sd_ppl" in r else "-"
        st = f"{r['st_ppl']:.2f}" if "st_ppl" in r else "-"
        tps = f"{r['sd_tok_s']:.0f}" if "sd_tok_s" in r else "-"
        fpt = f"{r['ffn_pct_time']:.1f}%" if "ffn_pct_time" in r else "-"
        pc = f"{r['acc_n64']:.1f}/{r['acc_c3b']:.1f}%" if "acc_n64" in r else "-"
        md.append(
            f"| `{r['ffn']}` | {r['scale_pct']}% | {r['total_params']:,} | {r['ffn_pct_total_params']:.1f}% | "
            f"{r['total_flops_L128']/1e6:.3f} | {r['active_bw_bf16_kb_tok']:,.1f} | {r['peak_ws_train_L128_kb']:,.0f} | "
            f"{r['energy_proxy_l2_nj_tok']:.0f} / {r['energy_proxy_dram_nj_tok']:.0f} | {sd} | {st} | {tps} | {fpt} | {pc} |"
        )
    if confirm_rows:
        md += [
            "",
            "## 2b. Stage 1B Anti-Luck & Sub-Budget Confirmation (3-Seed Mean ± SD, Fresh Seeds 4–6 + Unused `val13`)",
            "",
            "| FFN | Scale | Total Params (Δ%) | MFLOPs/tok (`L=128`) | Active BW (KB) | Proxy E L2/DRAM (nJ/tok) | SD `p3` / `val13` | ST `p3` / `val13` | tok/s | FFN % Time | Passcode `N32 / N64 / C3b` |",
            "|---|---|---:|---:|---:|---:|---|---|---:|---:|---|",
        ]
        for r in confirm_rows:
            sd_str = f"{r['confirm_sd_p3']:.2f}±{r['confirm_sd_p3_sd']:.2f} / {r['confirm_sd_val13']:.2f}±{r['confirm_sd_val13_sd']:.2f}" if "confirm_sd_val13" in r else f"{r['confirm_sd_p3']:.2f}±{r['confirm_sd_p3_sd']:.2f}"
            st_str = f"{r['confirm_st_p3']:.2f}±{r['confirm_st_p3_sd']:.2f} / {r['confirm_st_val13']:.2f}±{r['confirm_st_val13_sd']:.2f}" if "confirm_st_val13" in r else "-"
            pc_str = f"{r['confirm_n32']:.2f}±{r['confirm_n32_sd']:.2f} / {r['confirm_n64']:.2f}±{r['confirm_n64_sd']:.2f} / {r['confirm_c3b']:.2f}±{r['confirm_c3b_sd']:.2f}%" if "confirm_n32" in r else "-"
            md.append(
                f"| `{r['ffn']}` | {r['scale_pct']}% | {r['total_params']:,} ({r['param_delta_pct']:+.1f}%) | "
                f"{r['total_flops_L128']/1e6:.3f} | {r['active_bw_bf16_kb_tok']:,.1f} | "
                f"{r['energy_proxy_l2_nj_tok']:.0f} / {r['energy_proxy_dram_nj_tok']:.0f} | "
                f"{sd_str} | {st_str} | {r['confirm_tok_s']:.0f} | {r['confirm_ffn_pct_time']:.1f}% | {pc_str} |"
            )
    md += [
        "",
        "## 3. Phase 8B Complete Block & Functional Consolidation Burden Budget (`1M`)",
        "",
        "| Variant | d_mem | Total Params (Δ%) | Block Δ% | MFLOPs/tok (`L=128`, Δ%) | State @512 / @8K (KB) | Active BW (KB/tok, BF16) | Proxy E L2/DRAM (nJ/tok) | Decode µs/tok (`L=512`) | p3 / val13 | N64 / C4b | S5 L=12 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in p8b_rows:
        lat = f"{r['us_tok_L512']:.1f}" if "us_tok_L512" in r else "-"
        bks = f"{r['p3_1x']:.1f}/{r['val13_1x']:.1f}" if "p3_1x" in r else "-"
        mem = f"{r['acc_n64']:.1f}/{r['acc_c4b']:.1f}%" if "acc_n64" in r else "-"
        s5 = f"{r['s5_L12']:.1f}%" if "s5_L12" in r else "-"
        md.append(
            f"| `{r['variant']}` | {r['d_mem']} | {r['total_params']:,} ({r['param_delta_pct']:+.1f}%) | "
            f"{r['block_delta_pct']:+.1f}% | {r['total_flops_L128']/1e6:.3f} ({r['flops_delta_L128_pct']:+.1f}%) | "
            f"{r['state_kb_512']:.1f} / {r['state_kb_8k']:.1f} | {r['bw_bf16_kb_tok']:,.1f} | "
            f"{r['energy_proxy_l2_nj_tok']:.0f} / {r['energy_proxy_dram_nj_tok']:.0f} | {lat} | {bks} | {mem} | {s5} |"
        )
    md_path = P7D_RES / "burden_budget_summary.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {json_path} and {md_path}")
    print("\n".join(md[:25]))


if __name__ == "__main__":
    main()
