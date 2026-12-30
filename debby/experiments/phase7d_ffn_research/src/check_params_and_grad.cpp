#include "p7d_ffn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/* =========================================================================
 *  PHASE 7D: PARAMETER-MATCHING CALIBRATION & EXHAUSTIVE FP64 GRADCHECK
 *  - Verifies +/-1.5% parameter match across all 13 FFN variants (1M KHL-v3)
 *  - Verifies 100%-parameter FP64 central finite differences (eps=1e-6):
 *      (A) Standalone FFN kernel (dX, d_state_feat, d_params) — all 13 +
 *          exact zero-mul Tropical (tau=0) + 0%-width SwiGLU
 *      (B) Integrated inside full miniature KHL-v3 block (all 13) + RoPE
 * ========================================================================= */

struct GradCheckResult {
    size_t n_checked;
    double max_rel;
    double max_abs;
    int    n_fail;
};

static GradCheckResult check_standalone_ffn(P7dFfnConfig cfg, uint64_t seed) {
    const int L = 6;
    const int D = cfg.D;
    const int S = cfg.state_dim;
    const double eps = 1e-6;

    size_t n_p = p7d_ffn_param_count(cfg);
    std::vector<f32> params(n_p, 0.0), d_params(n_p, 0.0);
    std::vector<f32> X((size_t)L * D), dX((size_t)L * D, 0.0);
    std::vector<f32> st((size_t)L * (S > 0 ? S : 1), 0.0), d_st((size_t)L * (S > 0 ? S : 1), 0.0);
    std::vector<f32> Y((size_t)L * D, 0.0), dY((size_t)L * D, 0.0);
    std::vector<f32> ws(p7d_ffn_ws_floats(cfg, L), 0.0);
    std::vector<f32> gws(p7d_ffn_grad_ws_floats(cfg, L), 0.0);

    uint64_t rng = seed;
    if (n_p > 0) p7d_ffn_init(cfg, params.data(), &rng, 2);
    for (size_t i = 0; i < X.size(); ++i)  X[i]  = p7d_randn(&rng) * 0.7;
    for (size_t i = 0; i < st.size(); ++i) st[i] = std::fabs(p7d_randn(&rng)) * 0.5 + 0.2;
    for (size_t i = 0; i < dY.size(); ++i) dY[i] = p7d_randn(&rng) * 0.6;

    auto eval_loss = [&]() -> double {
        p7d_ffn_fwd(cfg, params.data(), X.data(), S > 0 ? st.data() : nullptr, Y.data(), L, ws.data());
        double s = 0.0;
        for (size_t i = 0; i < Y.size(); ++i) s += (double)Y[i] * (double)dY[i];
        return s;
    };

    eval_loss();
    p7d_ffn_bwd(cfg, params.data(), X.data(), S > 0 ? st.data() : nullptr,
                dY.data(), dX.data(), S > 0 ? d_st.data() : nullptr,
                d_params.data(), L, ws.data(), gws.data());

    GradCheckResult res = { 0, 0.0, 0.0, 0 };
    auto verify_vec = [&](std::vector<f32> &vec, const std::vector<f32> &grad) {
        for (size_t i = 0; i < vec.size(); ++i) {
            f32 orig = vec[i];
            vec[i] = orig + eps;
            double lp = eval_loss();
            vec[i] = orig - eps;
            double lm = eval_loss();
            vec[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double ag = (double)grad[i];
            double ad = std::fabs(fd - ag);
            double mag = std::max(std::fabs(fd), std::fabs(ag));
            if (ad > res.max_abs) res.max_abs = ad;
            if (mag >= 1e-4) {
                double rd = ad / mag;
                if (rd > res.max_rel) res.max_rel = rd;
            }
            if (ad > 1e-7 + 1e-5 * mag) res.n_fail++;
            res.n_checked++;
        }
    };

    verify_vec(X, dX);
    if (cfg.type == P7D_FFN_F2_STATE_GATED_BILINEAR && S > 0) verify_vec(st, d_st);
    verify_vec(params, d_params);
    return res;
}

static GradCheckResult check_integrated_model(P7dSeqArch seq_arch, P7dFfnConfig ffn_cfg, uint64_t seed) {
    const int V = 8, D = ffn_cfg.D, H = ffn_cfg.H, n_layers = 1, L = 6;
    const double eps = 1e-6;
    int toks[L], tgts[L];
    for (int t = 0; t < L; ++t) { toks[t] = (t * 3 + 1) % V; tgts[t] = ((t + 1) * 3 + 1) % V; }

    P7dModelConfig mcfg = { seq_arch, ffn_cfg, V, D, H, n_layers, 16 };
    P7dModel m;
    p7d_model_init(&m, mcfg, seed, 1);
    p7d_model_zero_grad(&m);
    p7d_forward_backward(&m, toks, tgts, L);

    GradCheckResult res = { 0, 0.0, 0.0, 0 };
    for (size_t idx = 0; idx < m.n_params; ++idx) {
        f32 orig = m.params[idx];
        m.params[idx] = orig + eps;
        double lp = p7d_forward(&m, toks, tgts, L, nullptr);
        m.params[idx] = orig - eps;
        double lm = p7d_forward(&m, toks, tgts, L, nullptr);
        m.params[idx] = orig;

        double fd = (lp - lm) / (2.0 * eps);
        double ag = (double)m.grads[idx];
        double ad = std::fabs(fd - ag);
        double mag = std::max(std::fabs(fd), std::fabs(ag));
        if (ad > res.max_abs) res.max_abs = ad;
        if (mag >= 1e-4) {
            double rd = ad / mag;
            if (rd > res.max_rel) res.max_rel = rd;
        }
        if (ad > 1e-7 + 1e-5 * mag) res.n_fail++;
        res.n_checked++;
    }
    p7d_model_free(&m);
    return res;
}

int main() {
    int all_ok = 1;

    /* =====================================================================
     *  PART 1: 1M KHL-v3 PARAMETER-MATCHING CALIBRATION TABLE (+/-1.5%)
     * ===================================================================== */
    const int V1M = 2048, D1M = 128, H1M = 8, NL1M = 3, MAXL = 528;
    P7dModelConfig anchor_cfg = { P7D_SEQ_KHL_V3, p7d_ffn_config_1m(P7D_FFN_SWIGLU, D1M, H1M), V1M, D1M, H1M, NL1M, MAXL };
    size_t anchor_total = p7d_count_params(anchor_cfg);
    size_t anchor_ffn   = p7d_ffn_param_count(anchor_cfg.ffn);

    std::printf("============================================================================================================\n");
    std::printf("  PHASE 7D PARAMETER-MATCHING CALIBRATION TABLE (1M KHL-v3: V=%d, D=%d, H=%d [d=%d], L=%d)\n",
                V1M, D1M, H1M, D1M / H1M, NL1M);
    std::printf("  Anchor A (SwiGLU D_ff=256): FFN/layer = %zu | Total Model = %zu | Criterion: +/-1.50%%\n",
                anchor_ffn, anchor_total);
    std::printf("============================================================================================================\n");
    std::printf("%-28s | %-17s | %10s | %11s | %8s | %s\n",
                "FFN Variant", "Group", "FFN/Layer", "TotalModel", "Delta%", "Status");
    std::printf("-----------------------------+-------------------+------------+-------------+----------+-------\n");

    for (int i = 0; i < P7D_FFN_COUNT; ++i) {
        P7dFfnType t = static_cast<P7dFfnType>(i);
        P7dFfnConfig fcfg = p7d_ffn_config_1m(t, D1M, H1M);
        P7dModelConfig mcfg = { P7D_SEQ_KHL_V3, fcfg, V1M, D1M, H1M, NL1M, MAXL };
        size_t ffn_p = p7d_ffn_param_count(fcfg);
        size_t tot_p = p7d_count_params(mcfg);
        double pct = 100.0 * ((double)tot_p - (double)anchor_total) / (double)anchor_total;
        bool ok = (std::fabs(pct) <= 1.50);
        if (!ok) all_ok = 0;
        std::printf("%-28s | %-17s | %10zu | %11zu | %+7.2f%% | %s\n",
                    p7d_ffn_name(t), p7d_ffn_group(t), ffn_p, tot_p, pct, ok ? "PASS" : "FAIL");
    }

    std::printf("\n  Stage 0 SwiGLU Width Ablation Param Counts (KHL-v3 vs RoPE, L=%d):\n", NL1M);
    const int pcts[4] = { 100, 50, 25, 0 };
    const int khl_dff[4]  = { 256, 128, 64, 0 };
    const int rope_dff[4] = { 312, 156, 78, 0 };
    for (int k = 0; k < 4; ++k) {
        P7dFfnConfig fk = p7d_ffn_config_1m(P7D_FFN_SWIGLU, D1M, H1M); fk.M = khl_dff[k];
        P7dFfnConfig fr = p7d_ffn_config_1m(P7D_FFN_SWIGLU, D1M, H1M); fr.M = rope_dff[k];
        P7dModelConfig mk = { P7D_SEQ_KHL_V3, fk, V1M, D1M, H1M, NL1M, MAXL };
        P7dModelConfig mr = { P7D_SEQ_ROPE,   fr, V1M, D1M, H1M, NL1M, MAXL };
        std::printf("    Width=%3d%% | KHL-v3 (D_ff=%3d): %7zu params | RoPE (D_ff=%3d): %7zu params\n",
                    pcts[k], khl_dff[k], p7d_count_params(mk), rope_dff[k], p7d_count_params(mr));
    }

    /* =====================================================================
     *  PART 2: STANDALONE FFN FP64 CENTRAL-DIFFERENCE GRADCHECK
     * ===================================================================== */
    std::printf("\n============================================================================================================\n");
    std::printf("  PART 2A: STANDALONE FFN FP64 CENTRAL-DIFFERENCE GRADCHECK (100%% of X, state_feat, params; eps=1e-6)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-30s | %8s | %10s | %10s | %6s | %s\n",
                "FFN Variant", "Checked", "MaxRelErr", "MaxAbsErr", "Fails", "Status");
    std::printf("-------------------------------+----------+------------+------------+--------+-------\n");

    const int D_MINI = 16, H_MINI = 2;
    for (int i = 0; i < P7D_FFN_COUNT; ++i) {
        P7dFfnType t = static_cast<P7dFfnType>(i);
        P7dFfnConfig fcfg = p7d_ffn_config_mini(t, D_MINI, H_MINI);
        GradCheckResult r = check_standalone_ffn(fcfg, 9101ULL + (uint64_t)i * 37ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    p7d_ffn_name(t), r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    /* Extra standalone checks: Exact zero-mul Tropical (tau=0.0) and SwiGLU 0% width */
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_F10_TROPICAL_POLY, D_MINI, H_MINI);
        fcfg.tau = 0.0;
        GradCheckResult r = check_standalone_ffn(fcfg, 9871ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "F10: Tropical-Poly (tau=0.0)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_SWIGLU, D_MINI, H_MINI);
        fcfg.M = 0;
        GradCheckResult r = check_standalone_ffn(fcfg, 9883ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "Anchor A: SwiGLU (0% width)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_F7_PADE_SPECTRAL, D_MINI, H_MINI);
        fcfg.M = 3; fcfg.K = 8;
        GradCheckResult r = check_standalone_ffn(fcfg, 9899ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "F7: Pade-Spectral (wblk=8)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    /* Scaled sub-budget FP64 gradchecks (50% and 25%) for Stage 1B finalists */
    const P7dFfnType sc_types[3] = { P7D_FFN_SWIGLU, P7D_FFN_F1_SPARSE_HOPFIELD, P7D_FFN_F2_STATE_GATED_BILINEAR };
    const char *sc_names[3] = { "SwiGLU@50%", "F1: Sparse-Hopfield@50%", "F2: State-Gated Bilinear@50%" };
    for (int k = 0; k < 3; ++k) {
        P7dFfnConfig fcfg = p7d_ffn_scale_config(p7d_ffn_config_mini(sc_types[k], D_MINI, H_MINI), 50);
        GradCheckResult r = check_standalone_ffn(fcfg, 9907ULL + (uint64_t)k * 17ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    sc_names[k], r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    {
        P7dFfnConfig fcfg = p7d_ffn_scale_config(p7d_ffn_config_mini(P7D_FFN_F2_STATE_GATED_BILINEAR, D_MINI, H_MINI), 25);
        GradCheckResult r = check_standalone_ffn(fcfg, 9967ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "F2: State-Gated Bilinear@25%", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    std::printf("\n  Stage 1B Sub-Budget 1M Param Counts (swiglu, f1, f2 @ 100/50/25%%):\n");
    for (int k = 0; k < 3; ++k) {
        for (int sp : { 100, 50, 25 }) {
            P7dFfnConfig fc = p7d_ffn_scale_config(p7d_ffn_config_1m(sc_types[k], D1M, H1M), sp);
            P7dModelConfig mc = { P7D_SEQ_KHL_V3, fc, V1M, D1M, H1M, NL1M, MAXL };
            std::printf("    %-24s @%3d%% | FFN/layer=%6zu | Total=%7zu\n",
                        p7d_ffn_cli_name(sc_types[k]), sp, p7d_ffn_param_count(fc), p7d_count_params(mc));
        }
    }

    /* =====================================================================
     *  PART 3: INTEGRATED FULL KHL-v3 BLOCK FP64 GRADCHECK (ALL 13 + RoPE)
     * ===================================================================== */
    std::printf("\n============================================================================================================\n");
    std::printf("  PART 2B: INTEGRATED FULL KHL-v3 BLOCK FP64 GRADCHECK (100%% of Model Params, D=%d, H=%d; eps=1e-6)\n",
                D_MINI, H_MINI);
    std::printf("============================================================================================================\n");
    std::printf("%-30s | %8s | %10s | %10s | %6s | %s\n",
                "Block (KHL-v3 + FFN)", "Checked", "MaxRelErr", "MaxAbsErr", "Fails", "Status");
    std::printf("-------------------------------+----------+------------+------------+--------+-------\n");

    for (int i = 0; i < P7D_FFN_COUNT; ++i) {
        P7dFfnType t = static_cast<P7dFfnType>(i);
        P7dFfnConfig fcfg = p7d_ffn_config_mini(t, D_MINI, H_MINI);
        GradCheckResult r = check_integrated_model(P7D_SEQ_KHL_V3, fcfg, 7301ULL + (uint64_t)i * 41ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    p7d_ffn_name(t), r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    /* Extra integrated checks: KHL-v3 + SwiGLU 0%, RoPE + SwiGLU 100%, RoPE + SwiGLU 0% */
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_SWIGLU, D_MINI, H_MINI); fcfg.M = 0;
        GradCheckResult r = check_integrated_model(P7D_SEQ_KHL_V3, fcfg, 7901ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "KHL-v3 + SwiGLU (0% width)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_SWIGLU, D_MINI, H_MINI);
        GradCheckResult r = check_integrated_model(P7D_SEQ_ROPE, fcfg, 7919ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "RoPE + SwiGLU (100% width)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }
    {
        P7dFfnConfig fcfg = p7d_ffn_config_mini(P7D_FFN_SWIGLU, D_MINI, H_MINI); fcfg.M = 0;
        GradCheckResult r = check_integrated_model(P7D_SEQ_ROPE, fcfg, 7937ULL);
        bool ok = (r.n_fail == 0);
        if (!ok) all_ok = 0;
        std::printf("%-30s | %8zu | %10.2e | %10.2e | %6d | %s\n",
                    "RoPE + SwiGLU (0% width)", r.n_checked, r.max_rel, r.max_abs, r.n_fail, ok ? "PASS" : "FAIL");
    }

    std::printf("============================================================================================================\n");
    std::printf("  OVERALL VERDICT: %s\n", all_ok ? "ALL 13/13 VARIANTS PASSED PARAM-MATCH & FP64 GRADCHECK!" : "FAILURE DETECTED");
    std::printf("============================================================================================================\n");
    return all_ok ? 0 : 1;
}
