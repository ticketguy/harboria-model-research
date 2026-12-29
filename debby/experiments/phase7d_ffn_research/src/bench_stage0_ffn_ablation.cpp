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
 *  PHASE 7D STAGE 0: FFN NECESSITY & WIDTH ABLATION (1M GUTENBERG BOOKS)
 *  Sweeps SwiGLU width: 100%, 50%, 25%, 0% (removed)
 *  Inside BOTH KHL-v3 (d=16) and RoPE-Transformer, Same-Data & Same-Time!
 *  Outputs clean CSV rows for downstream analysis.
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
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files in ../phase3_scale/data/\n");
        return 1;
    }

    int seed_lo = 1, seed_hi = 1;
    int n_layers = 3;
    int n_steps = 400; /* 400 * 4 * 128 = 204,800 tokens (matches Phase 5/7A 1M books) */
    int n_eval_w = 80;
    double time_budget = 45.0;
    std::string mode = "both"; /* samedata | sametime | both */
    std::string arch_filter = "both"; /* khl | rope | both */
    int width_filter = -1; /* -1 = all (100,50,25,0), or specific pct */
    bool no_header = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc) { seed_lo = seed_hi = std::atoi(argv[++i]); }
        else if (arg == "--seeds" && i + 1 < argc) { seed_lo = 1; seed_hi = std::atoi(argv[++i]); }
        else if (arg == "--layers" && i + 1 < argc) { n_layers = std::atoi(argv[++i]); }
        else if (arg == "--steps" && i + 1 < argc) { n_steps = std::atoi(argv[++i]); }
        else if (arg == "--time" && i + 1 < argc) { time_budget = std::atof(argv[++i]); }
        else if (arg == "--eval-windows" && i + 1 < argc) { n_eval_w = std::atoi(argv[++i]); }
        else if (arg == "--mode" && i + 1 < argc) { mode = argv[++i]; }
        else if (arg == "--arch" && i + 1 < argc) { arch_filter = argv[++i]; }
        else if (arg == "--width" && i + 1 < argc) { width_filter = std::atoi(argv[++i]); }
        else if (arg == "--no-header") { no_header = true; }
        else if (arg == "--smoke") { n_steps = 2; time_budget = 0.25; n_eval_w = 2; mode = "samedata"; }
    }

    if (!no_header) {
        std::printf("arch,width_pct,d_ff,seed,mode,params,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time\n");
        std::fflush(stdout);
    }

    std::vector<P7dSeqArch> seqs;
    if (arch_filter == "both" || arch_filter == "khl")  seqs.push_back(P7D_SEQ_KHL_V3);
    if (arch_filter == "both" || arch_filter == "rope") seqs.push_back(P7D_SEQ_ROPE);

    std::vector<int> widths = { 100, 50, 25, 0 };
    if (width_filter >= 0) widths = { width_filter };

    std::vector<std::string> modes;
    if (mode == "both") { modes.push_back("samedata"); modes.push_back("sametime"); }
    else modes.push_back(mode);

    for (const auto &md : modes) {
        bool same_time = (md == "sametime");
        for (int seed = seed_lo; seed <= seed_hi; ++seed) {
            for (P7dSeqArch sa : seqs) {
                int base_dff = (sa == P7D_SEQ_KHL_V3) ? 256 : 312;
                for (int wpct : widths) {
                    int dff = (base_dff * wpct) / 100;
                    P7dFfnConfig fcfg = p7d_ffn_config_1m(P7D_FFN_SWIGLU, D_MODEL, H_HEADS);
                    fcfg.M = dff;
                    P7dModelConfig cfg = { sa, fcfg, V_VOCAB, D_MODEL, H_HEADS, n_layers, L_LONG + 16 };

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

                    EvalMetrics ev = evaluate_matched(&m, test_toks, n_eval_w);
                    std::printf("%s,%d,%d,%d,%s,%zu,%d,%zu,%.3f,%.1f,%.3f,%.3f,%+.3f,%.3f,%.2f\n",
                                (sa == P7D_SEQ_KHL_V3) ? "khl_v3" : "rope",
                                wpct, dff, seed, md.c_str(), m.n_params, steps, toks,
                                secs, tps, ev.ppl_1x, ev.ppl_4x, ev.delta_ppl, ffn_ms_step, ffn_pct);
                    std::fflush(stdout);
                    p7d_model_free(&m);
                }
            }
        }
    }
    return 0;
}
