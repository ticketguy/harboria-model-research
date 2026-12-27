#include "p5_engine.h"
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
 *  PHASE 5 STAGE 1B: 5-WAY REAL PROJECT GUTENBERG BOOKS BENCHMARK (1M TIER)
 *  Parameter-matched ~1.08M models | Exact same 204,800 book tokens (400 steps x B=4)
 *  + Exact matched-target 1x (L=128) vs 4x (L=512) scoring (5,120 identical targets)
 *  + Exact CPU training throughput (tok/s) and Same-Time (45s) option!
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int N_EVAL_W = 80;
static constexpr int BATCH_SZ = 4;

static P5Config make_1m_cfg(P5Arch arch, int d32_mode = 0) {
    const int dff_map[9] = { 312, 256, 238, 248, 260, 250, 263, 254, 239 };
    if (d32_mode == 1 && arch == P5_GATED_DELTANET) return { arch, V_VOCAB, D_MODEL, 266, 4, N_LAYERS, L_LONG + 16 };
    if (d32_mode == 2 && arch == P5_KHL_V3)         return { arch, V_VOCAB, D_MODEL, 261, 4, N_LAYERS, L_LONG + 16 };
    return { arch, V_VOCAB, D_MODEL, dff_map[arch], H_HEADS, N_LAYERS, L_LONG + 16 };
}

static double persistent_state_kb(P5Config c, int eval_L) {
    size_t D = (size_t)c.D, H = (size_t)c.H, d = D / H, nl = (size_t)c.n_layers;
    size_t fl = 0;
    switch (c.arch) {
        case P5_ROPE_TRANSFORMER: fl = 2 * (size_t)eval_L * D; break;
        case P5_KHL_V3:           fl = 2 * D + 2 * H * d * d; break;
        case P5_COMB_SET_DELTA:   fl = D + H * d * P5_SET_M; break;
        case P5_SPECTRAL_LAPLACE: fl = D + H * d * P5_SPEC_M; break;
        case P5_THERMO_METRIC:    fl = D + H * (2 * P5_THERMO_M * d + P5_THERMO_M); break;
        case P5_KHL_V4_SPECTRAL:  fl = 2 * D + H * (d + 1) * P5_KHL4_M; break;
        case P5_GATED_DELTANET:   fl = D + H * d * d; break;
        case P5_KHL_HYBRID:       fl = 2 * D + 2 * (H / 2) * d * d + (H - H / 2) * d * P5_SPEC_M; break;
        case P5_KHL_V3_SPECADD:   fl = 2 * D + 2 * H * d * d + H * d * P5_SPEC_M; break;
        default: break;
    }
    return (double)(nl * fl * sizeof(float)) / 1024.0;
}

static float cosine_lr_prog(double prog, float lr_max) {
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;
    if (prog < 0.10) return lr_max * (float)(0.1 + 0.9 * (prog / 0.10));
    double p = (prog - 0.10) / 0.90;
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

struct EvalMetrics { double ppl_1x, ppl_4x, delta_ppl, full_128; };

static EvalMetrics evaluate_matched(P5Model *m, const std::vector<uint16_t> &test_toks) {
    double s1 = 0.0, s4 = 0.0, sf = 0.0;
    std::vector<int> in_1x(L_TRAIN), tg_1x(L_TRAIN), tg_full(L_TRAIN), in_4x(L_LONG), tg_4x(L_LONG);
    const size_t stride = (test_toks.size() - (size_t)L_LONG - 2) / (size_t)N_EVAL_W;
    const int off_1x = L_LONG - L_TRAIN, ts1 = L_TRAIN - K_TARGET, ts4 = L_LONG - K_TARGET;

    for (int w = 0; w < N_EVAL_W; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < L_LONG; ++i) {
            in_4x[i] = (int)test_toks[st + (size_t)i];
            tg_4x[i] = (i >= ts4) ? (int)test_toks[st + (size_t)i + 1] : -1;
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            in_1x[i]   = (int)test_toks[st + (size_t)off_1x + (size_t)i];
            tg_full[i] = (int)test_toks[st + (size_t)off_1x + (size_t)i + 1];
            tg_1x[i]   = (i >= ts1) ? tg_full[i] : -1;
        }
        for (int k = 0; k < K_TARGET; ++k) assert(tg_1x[ts1 + k] == tg_4x[ts4 + k]);
        s1 += p5_forward(m, in_1x.data(), tg_1x.data(),   L_TRAIN, nullptr);
        sf += p5_forward(m, in_1x.data(), tg_full.data(), L_TRAIN, nullptr);
        s4 += p5_forward(m, in_4x.data(), tg_4x.data(),   L_LONG,  nullptr);
    }
    double p1 = std::exp(s1 / N_EVAL_W), p4 = std::exp(s4 / N_EVAL_W);
    return { p1, p4, p4 - p1, std::exp(sf / N_EVAL_W) };
}

int main(int argc, char **argv) {
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files\n");
        return 1;
    }

    int seed_lo = 1, seed_hi = 1, n_steps = 400, d32_mode = 0, train_len = L_TRAIN;
    bool same_time = false, stagger_decay = false;
    double time_budget = 45.0;
    std::vector<int> archs = { 0, 1, 2, 3, 4, 5 };

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc) { seed_lo = seed_hi = std::atoi(argv[++i]); }
        else if (arg == "--seeds" && i + 1 < argc) { seed_lo = 1; seed_hi = std::atoi(argv[++i]); }
        else if (arg == "--seed-range" && i + 2 < argc) { seed_lo = std::atoi(argv[++i]); seed_hi = std::atoi(argv[++i]); }
        else if (arg == "--same-time") { same_time = true; }
        else if (arg == "--stagger-decay") { stagger_decay = true; }
        else if (arg == "--train-len" && i + 1 < argc) { train_len = std::atoi(argv[++i]); }
        else if (arg == "--compare-khl4") { archs = { 0, 1, 5 }; }
        else if (arg == "--compare-hybrid") { archs = { 6, 7 }; }
        else if (arg == "--compare-hybrid-full") { archs = { 0, 6, 1, 7 }; }
        else if (arg == "--gdn-d32") { archs = { 6 }; d32_mode = 1; }
        else if (arg == "--khl3-d32") { archs = { 1 }; d32_mode = 2; }
        else if (arg == "--specadd") { archs = { 8 }; d32_mode = 0; }
        else if (arg == "--arch" && i + 1 < argc) { archs = { std::atoi(argv[++i]) }; }
        else if (arg == "--p7a-pair") { archs = { 0, 1 }; }
    }
    n_steps = 204800 / (BATCH_SZ * train_len);

    std::string tag;
    if (d32_mode == 1) tag += " | GDN d=32";
    else if (d32_mode == 2) tag += " | KHL-v3 d=32";
    if (stagger_decay) tag += " | Staggered b_g3 [1.5..6.0]";
    if (train_len != L_TRAIN) tag += " | L_train=" + std::to_string(train_len);

    std::printf("==============================================================================================================\n");
    if (!same_time)
        std::printf("  PHASE 7A-2 1M REAL BOOKS CONTROL (Same-Data: %d Tokens | Seeds %d..%d%s)\n",
                    n_steps * BATCH_SZ * train_len, seed_lo, seed_hi, tag.c_str());
    else
        std::printf("  PHASE 7A-2 1M REAL BOOKS CONTROL (Same-Time: %.1fs CPU | Seeds %d..%d%s)\n",
                    time_budget, seed_lo, seed_hi, tag.c_str());
    std::printf("  Parameter-matched ~1.08M models | Fair LR=3.5e-3 | Same 5,120 Held-Out Words @ 1x(128) vs 4x(512)\n");
    std::printf("==============================================================================================================\n");
    std::printf("Sd | %-18s | %9s | %7s | %5s | %8s | %6s | %7s | %10s | %10s | %9s\n",
                "Architecture", "Params", "StateKB", "Steps", "Tokens", "Time", "Tok/s", "SameTgt@1x", "SameTgt@4x", "Delta(4-1)");
    std::printf("---+--------------------+-----------+---------+-------+----------+--------+---------+------------+------------+----------\n");
    std::fflush(stdout);

    int n_seeds = seed_hi - seed_lo + 1;
    std::vector<double> sum_p1(archs.size(), 0.0), sum_p4(archs.size(), 0.0), sum_tps(archs.size(), 0.0);

    for (int seed = seed_lo; seed <= seed_hi; ++seed) {
        for (size_t ai = 0; ai < archs.size(); ++ai) {
            int a = archs[ai];
            P5Config cfg = make_1m_cfg(static_cast<P5Arch>(a), d32_mode);
            P5Model m;
            p5_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);

            if (stagger_decay && cfg.arch == P5_KHL_V3) {
                for (int l = 0; l < cfg.n_layers; ++l) {
                    for (int h = 0; h < cfg.H; ++h) {
                        double frac = (cfg.H > 1) ? ((double)h / (double)(cfg.H - 1)) : 0.5;
                        m.layers[l].b_g3[h] = (f32)(1.5 + 4.5 * frac); /* gamma0 in [0.818, 0.9975] */
                    }
                }
            }

            std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
            std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)train_len - 2);
            std::vector<int> in_t(train_len), tg_t(train_len);

            auto t0 = std::chrono::steady_clock::now();
            int steps = 0;
            while (true) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (same_time ? (elapsed >= time_budget) : (steps >= n_steps)) break;
                double prog = same_time ? (elapsed / time_budget) : ((double)steps / (double)std::max(1, n_steps - 1));

                p5_model_zero_grad(&m);
                for (int b = 0; b < BATCH_SZ; ++b) {
                    size_t st = pd(rng);
                    for (int i = 0; i < train_len; ++i) {
                        in_t[i] = (int)train_toks[st + (size_t)i];
                        tg_t[i] = (int)train_toks[st + (size_t)i + 1];
                    }
                    p5_forward_backward(&m, in_t.data(), tg_t.data(), train_len);
                }
                for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
                p5_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
                steps++;
            }
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t toks = (size_t)steps * (size_t)BATCH_SZ * (size_t)train_len;
            double tps  = (double)toks / std::max(1e-6, secs);
            EvalMetrics ev = evaluate_matched(&m, test_toks);

            sum_p1[ai] += ev.ppl_1x;
            sum_p4[ai] += ev.ppl_4x;
            sum_tps[ai] += tps;

            const char *nm = (d32_mode == 1 && a == P5_GATED_DELTANET) ? "Gated-DeltaNet-d32"
                           : ((d32_mode == 2 && a == P5_KHL_V3)        ? "KHL-v3 (d=32)"
                           : ((stagger_decay && a == P5_KHL_V3)        ? "KHL-v3 (StagDec)"
                                                                       : p5_arch_name(cfg.arch)));
            std::printf("%2d | %-18s | %9zu | %6.1fK | %5d | %8zu | %5.1fs | %7.0f | %10.2f | %10.2f | %+9.2f\n",
                        seed, nm, m.n_params, persistent_state_kb(cfg, L_LONG), steps, toks, secs, tps,
                        ev.ppl_1x, ev.ppl_4x, ev.delta_ppl);
            std::fflush(stdout);
            p5_model_free(&m);
        }
        if (seed < seed_hi) {
            std::printf("---+--------------------+-----------+---------+-------+----------+--------+---------+------------+------------+----------\n");
            std::fflush(stdout);
        }
    }

    if (n_seeds > 1) {
        std::printf("==============================================================================================================\n");
        std::printf("  MEAN OVER %d SEEDS:\n", n_seeds);
        for (size_t ai = 0; ai < archs.size(); ++ai) {
            double mp1 = sum_p1[ai] / n_seeds, mp4 = sum_p4[ai] / n_seeds, mtps = sum_tps[ai] / n_seeds;
            int a = archs[ai];
            const char *nm = (d32_mode == 1 && a == P5_GATED_DELTANET) ? "Gated-DeltaNet-d32"
                           : ((d32_mode == 2 && a == P5_KHL_V3)        ? "KHL-v3 (d=32)"
                           : ((stagger_decay && a == P5_KHL_V3)        ? "KHL-v3 (StagDec)"
                                                                       : p5_arch_name(static_cast<P5Arch>(a))));
            std::printf("  %-18s | Mean Tok/s=%7.0f | Mean@1x=%7.2f | Mean@4x=%7.2f | Mean Delta=%+6.2f\n",
                        nm, mtps, mp1, mp4, mp4 - mp1);
        }
        std::printf("==============================================================================================================\n");
    }
    return 0;
}
