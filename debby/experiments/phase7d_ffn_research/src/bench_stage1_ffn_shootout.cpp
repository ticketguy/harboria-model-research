#include "p7d_ffn.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  PHASE 7D STAGE 1: 13-WAY KHL-NATIVE FFN REPLACEMENT SHOOTOUT (1M BOOKS)
 *  Untouched KHL-v3 (d=16, D=128, H=8) with swappable parameter-matched FFN:
 *    - Anchor A: swiglu
 *    - Anchor B (External — Sloane): sloane_givens_crf
 *    - Wave 1A: f1_sparse_hopfield .. f5_polar_householder
 *    - Wave 1B: f6_wavelet_shrink  .. f11_clifford_cl3
 *  CLI: --ffn <name|all|wave1a|wave1b|anchors> --seed <s_id> --mode samedata|sametime
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int BATCH_SZ = 4;

static float cosine_lr_prog(double prog, float lr_max) {
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;
    if (prog < 0.10) return lr_max * (float)(0.1 + 0.9 * (prog / 0.10));
    double p = (prog - 0.10) / 0.90;
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

struct EvalMetrics { double ppl_1x, ppl_4x, delta_ppl; };

static EvalMetrics evaluate_matched(P7dModel *m, const std::vector<uint16_t> &test_toks, int n_eval_w) {
    double s1 = 0.0, s4 = 0.0;
    std::vector<int> in_1x(L_TRAIN), tg_1x(L_TRAIN), in_4x(L_LONG), tg_4x(L_LONG);
    const size_t stride = (test_toks.size() - (size_t)L_LONG - 2) / (size_t)std::max(1, n_eval_w);
    const int off_1x = L_LONG - L_TRAIN, ts1 = L_TRAIN - K_TARGET, ts4 = L_LONG - K_TARGET;

    for (int w = 0; w < n_eval_w; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < L_LONG; ++i) {
            in_4x[i] = (int)test_toks[st + (size_t)i];
            tg_4x[i] = (i >= ts4) ? (int)test_toks[st + (size_t)i + 1] : -1;
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            in_1x[i] = (int)test_toks[st + (size_t)off_1x + (size_t)i];
            tg_1x[i] = (i >= ts1) ? (int)test_toks[st + (size_t)off_1x + (size_t)i + 1] : -1;
        }
        for (int k = 0; k < K_TARGET; ++k) assert(tg_1x[ts1 + k] == tg_4x[ts4 + k]);
        s1 += p7d_forward(m, in_1x.data(), tg_1x.data(), L_TRAIN, nullptr);
        s4 += p7d_forward(m, in_4x.data(), tg_4x.data(), L_LONG,  nullptr);
    }
    double p1 = std::exp(s1 / n_eval_w), p4 = std::exp(s4 / n_eval_w);
    return { p1, p4, p4 - p1 };
}

int main(int argc, char **argv) {
    std::string train_path = "../phase3_scale/data/train_tokens.bin";
    std::string test_path  = "../phase3_scale/data/test_tokens.bin";
    std::string val_path   = "";
    std::string test_tag   = "p3_test";
    std::string ffn_arg = "swiglu";
    std::string mode = "samedata"; /* samedata | sametime */
    int seed = 1;
    int scale_pct = 100;
    int n_layers = 3;
    int n_steps = 400;     /* 204,800 tokens */
    int n_eval_w = 80;     /* 5,120 identical held-out target words */
    double time_budget = 45.0;
    double trop_tau = -1.0;
    bool no_header = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--ffn" && i + 1 < argc) { ffn_arg = argv[++i]; }
        else if (arg == "--seed" && i + 1 < argc) { seed = std::atoi(argv[++i]); }
        else if ((arg == "--scale-pct" || arg == "--width") && i + 1 < argc) { scale_pct = std::atoi(argv[++i]); }
        else if (arg == "--mode" && i + 1 < argc) { mode = argv[++i]; }
        else if (arg == "--layers" && i + 1 < argc) { n_layers = std::atoi(argv[++i]); }
        else if (arg == "--steps" && i + 1 < argc) { n_steps = std::atoi(argv[++i]); }
        else if (arg == "--time" && i + 1 < argc) { time_budget = std::atof(argv[++i]); }
        else if (arg == "--eval-windows" && i + 1 < argc) { n_eval_w = std::atoi(argv[++i]); }
        else if (arg == "--trop-tau" && i + 1 < argc) { trop_tau = std::atof(argv[++i]); }
        else if (arg == "--test-tokens" && i + 1 < argc) { test_path = argv[++i]; }
        else if (arg == "--val-tokens" && i + 1 < argc) { val_path = argv[++i]; }
        else if (arg == "--test-tag" && i + 1 < argc) { test_tag = argv[++i]; }
        else if (arg == "--no-header") { no_header = true; }
        else if (arg == "--smoke") { n_steps = 2; time_budget = 0.25; n_eval_w = 2; }
    }

    auto train_toks = load_tokens_bin(train_path.c_str());
    auto test_toks  = load_tokens_bin(test_path.c_str());
    std::vector<uint16_t> val_toks;
    if (!val_path.empty()) val_toks = load_tokens_bin(val_path.c_str());
    if (train_toks.empty() || test_toks.empty() || (!val_path.empty() && val_toks.empty())) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files (%s / %s / %s)\n",
                     train_path.c_str(), test_path.c_str(), val_path.c_str());
        return 1;
    }

    std::vector<P7dFfnType> targets;
    if (ffn_arg == "all") {
        for (int i = 0; i < P7D_FFN_COUNT; ++i) targets.push_back(static_cast<P7dFfnType>(i));
    } else if (ffn_arg == "anchors") {
        targets = { P7D_FFN_SWIGLU, P7D_FFN_SLOANE_GIVENS_CRF };
    } else if (ffn_arg == "wave1a") {
        for (int i = P7D_FFN_F1_SPARSE_HOPFIELD; i <= P7D_FFN_F5_POLAR_HOUSEHOLDER; ++i)
            targets.push_back(static_cast<P7dFfnType>(i));
    } else if (ffn_arg == "wave1b") {
        for (int i = P7D_FFN_F6_WAVELET_SHRINK; i <= P7D_FFN_F11_CLIFFORD_CL3; ++i)
            targets.push_back(static_cast<P7dFfnType>(i));
    } else {
        P7dFfnType parsed;
        if (!p7d_ffn_from_name(ffn_arg.c_str(), &parsed)) {
            std::fprintf(stderr, "ERROR: Unknown --ffn '%s'. Valid options:\n", ffn_arg.c_str());
            for (int i = 0; i < P7D_FFN_COUNT; ++i)
                std::fprintf(stderr, "  %s\n", p7d_ffn_cli_name(static_cast<P7dFfnType>(i)));
            return 1;
        }
        targets.push_back(parsed);
    }

    P7dModelConfig anchor_cfg = { P7D_SEQ_KHL_V3, p7d_ffn_config_1m(P7D_FFN_SWIGLU, D_MODEL, H_HEADS),
                                  V_VOCAB, D_MODEL, H_HEADS, n_layers, L_LONG + 16 };
    size_t anchor_params = p7d_count_params(anchor_cfg);

    if (!no_header) {
        std::printf("ffn,group,seed,mode,params,param_delta_pct,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time\n");
        std::fflush(stdout);
    }

    bool same_time = (mode == "sametime");

    for (P7dFfnType ft : targets) {
        P7dFfnConfig fcfg = p7d_ffn_config_1m(ft, D_MODEL, H_HEADS);
        if (scale_pct != 100) fcfg = p7d_ffn_scale_config(fcfg, scale_pct);
        if (ft == P7D_FFN_F10_TROPICAL_POLY && trop_tau >= 0.0) fcfg.tau = trop_tau;
        P7dModelConfig cfg = { P7D_SEQ_KHL_V3, fcfg, V_VOCAB, D_MODEL, H_HEADS, n_layers, L_LONG + 16 };

        P7dModel m;
        p7d_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);
        p7d_model_reset_timers(&m);

        std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
        std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
        std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);

        auto t0 = std::chrono::steady_clock::now();
        int steps = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (same_time ? (elapsed >= time_budget) : (steps >= n_steps)) break;
            double prog = same_time ? (elapsed / time_budget)
                                    : ((double)steps / (double)std::max(1, n_steps - 1));

            p7d_model_zero_grad(&m);
            for (int b = 0; b < BATCH_SZ; ++b) {
                size_t st = pd(rng);
                for (int i = 0; i < L_TRAIN; ++i) {
                    in_t[i] = (int)train_toks[st + (size_t)i];
                    tg_t[i] = (int)train_toks[st + (size_t)i + 1];
                }
                p7d_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
            p7d_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
            steps++;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double ffn_sec = m.ffn_fwd_sec + m.ffn_bwd_sec;
        double ffn_ms_step = (steps > 0) ? (1000.0 * ffn_sec / (double)steps) : 0.0;
        double ffn_pct = (secs > 1e-9) ? (100.0 * ffn_sec / secs) : 0.0;
        size_t toks = (size_t)steps * (size_t)BATCH_SZ * (size_t)L_TRAIN;
        double tps  = (double)toks / std::max(1e-6, secs);
        double pdelta = 100.0 * ((double)m.n_params - (double)anchor_params) / (double)anchor_params;

        std::string ffn_lbl = (scale_pct == 100) ? std::string(p7d_ffn_cli_name(ft))
                                                 : (std::string(p7d_ffn_cli_name(ft)) + "@" + std::to_string(scale_pct));
        std::string mode_out = (test_tag == "p3_test") ? mode : (mode + "_" + test_tag);
        EvalMetrics ev = evaluate_matched(&m, test_toks, n_eval_w);
        std::printf("%s,%s,%d,%s,%zu,%+.2f,%d,%zu,%.3f,%.1f,%.3f,%.3f,%+.3f,%.3f,%.2f\n",
                    ffn_lbl.c_str(), p7d_ffn_group(ft), seed, mode_out.c_str(),
                    m.n_params, pdelta, steps, toks, secs, tps,
                    ev.ppl_1x, ev.ppl_4x, ev.delta_ppl, ffn_ms_step, ffn_pct);
        if (!val_toks.empty()) {
            EvalMetrics evv = evaluate_matched(&m, val_toks, n_eval_w);
            std::printf("%s,%s,%d,%s_val13,%zu,%+.2f,%d,%zu,%.3f,%.1f,%.3f,%.3f,%+.3f,%.3f,%.2f\n",
                        ffn_lbl.c_str(), p7d_ffn_group(ft), seed, mode.c_str(),
                        m.n_params, pdelta, steps, toks, secs, tps,
                        evv.ppl_1x, evv.ppl_4x, evv.delta_ppl, ffn_ms_step, ffn_pct);
        }
        std::fflush(stdout);
        p7d_model_free(&m);
    }
    return 0;
}
