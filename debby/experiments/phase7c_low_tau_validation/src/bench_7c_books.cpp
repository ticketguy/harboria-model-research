#include "p5_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/* =========================================================================
 *  PHASE 7C-3: 1M REAL GUTENBERG BOOKS CONTROLLED VALIDATION
 *  Replicates exact Phase 5/7A bench_p5_books.cpp setup:
 *    - KHL-v3: V=2048, D=128, H=8, d=16, N_LAYERS=3, D_ff=256 (~1.08M params)
 *    - L_train=128, BATCH_SZ=4, Fair LR=3.5e-3 (cosine), WD=1e-3, clip=1.0
 *    - Same-Data: 400 steps = 204,800 exact book tokens
 *    - Same-Time: 45.0s CPU wall-clock budget
 *    - Exact matched-target 1x (L=128) vs 4x (L=512) scoring (80 windows x 64 = 5,120 targets)
 *  Variants tested across 3 seeds:
 *    1) default          (b_g3=3.0, b_g4=0.0)
 *    2) low_tau_-2.0     (b_g3=3.0, b_g4=-2.0)  [Report 11 prose value]
 *    3) low_tau_-3.0     (b_g3=3.0, b_g4=-3.0)  [Phase 7B --init low_tau code value]
 *    4) stag_low_tau_-3  (b_g3 staggered 1.5..6.0, b_g4=-3.0)
 *    5) split_tau_-3     (b_g3=3.0, half heads b_g4=-3.0, half heads b_g4=0.0)
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int D_FF     = 256;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int N_EVAL_W = 80;
static constexpr int BATCH_SZ = 4;

struct BookVariant {
    const char *name;
    bool stagger_g3;
    int tau_mode; /* 0=default(0.0), 1=low_-2.0, 2=low_-3.0, 3=split_-3.0/0.0, 4=split_-2.0/0.0 */
};

static const BookVariant ALL_VARIANTS[] = {
    { "default_0.0",       false, 0 },
    { "low_tau_-2.0",      false, 1 },
    { "low_tau_-3.0",      false, 2 },
    { "stag_low_tau_-3.0", true,  2 },
    { "split_tau_-3.0",    false, 3 }
};
static constexpr int N_ALL_VARS = (int)(sizeof(ALL_VARIANTS) / sizeof(ALL_VARIANTS[0]));

static void apply_book_init(P5Model *m, const BookVariant &v) {
    for (int l = 0; l < m->cfg.n_layers; ++l) {
        for (int h = 0; h < m->cfg.H; ++h) {
            if (v.stagger_g3) {
                double frac = (m->cfg.H > 1) ? ((double)h / (double)(m->cfg.H - 1)) : 0.5;
                m->layers[l].b_g3[h] = (f32)(1.5 + 4.5 * frac);
            }
            if (v.tau_mode == 1)      m->layers[l].b_g4[h] = (f32)(-2.0);
            else if (v.tau_mode == 2) m->layers[l].b_g4[h] = (f32)(-3.0);
            else if (v.tau_mode == 3) m->layers[l].b_g4[h] = (h < m->cfg.H / 2) ? (f32)(-3.0) : (f32)(0.0);
            else if (v.tau_mode == 4) m->layers[l].b_g4[h] = (h < m->cfg.H / 2) ? (f32)(-2.0) : (f32)(0.0);
        }
    }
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

static bool file_needs_header(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "r");
    if (!f) return true;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fclose(f);
    return sz <= 0;
}

int main(int argc, char **argv) {
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing ../phase3_scale/data/{train,test}_tokens.bin\n");
        return 1;
    }

    int seed_lo = 1, seed_hi = 3;
    bool same_time = false;
    double time_budget = 45.0;
    std::string out_csv = "";
    std::string only_var = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--same-time") same_time = true;
        else if (a == "--seeds" && i + 1 < argc) { seed_lo = 1; seed_hi = std::atoi(argv[++i]); }
        else if (a == "--seed" && i + 1 < argc) { seed_lo = seed_hi = std::atoi(argv[++i]); }
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--variant" && i + 1 < argc) only_var = argv[++i];
        else if (a == "--time-budget" && i + 1 < argc) time_budget = std::atof(argv[++i]);
    }
    if (out_csv.empty()) {
        out_csv = same_time ? "results/exp7c3_books_sametime.csv" : "results/exp7c3_books_samedata.csv";
    }
    fs::path op(out_csv);
    if (op.has_parent_path()) fs::create_directories(op.parent_path());

    bool need_hdr = file_needs_header(out_csv);
    FILE *fp = std::fopen(out_csv.c_str(), "a");
    if (!fp) { std::fprintf(stderr, "ERROR: cannot open %s\n", out_csv.c_str()); return 1; }
    if (need_hdr) {
        std::fprintf(fp, "mode,variant,seed,params,steps,tokens,secs,tok_per_sec,ppl_1x,ppl_4x,delta_4_1,full_128_ppl,mean_final_b4,mean_bias_tau,nans\n");
        std::fflush(fp);
    }

    const int n_steps = 204800 / (BATCH_SZ * L_TRAIN); /* 400 */
    const char *mode_str = same_time ? "same_time" : "same_data";

    std::printf("=================================================================================================================\n");
    std::printf("  PHASE 7C-3: 1M REAL GUTENBERG BOOKS (%s | %s | Seeds %d..%d)\n",
                same_time ? "Same-Time 45.0s CPU" : "Same-Data 204,800 Tokens",
                only_var.empty() ? "All 5 Variants" : only_var.c_str(), seed_lo, seed_hi);
    std::printf("=================================================================================================================\n");
    std::printf("Sd | %-18s | %8s | %5s | %8s | %6s | %7s | %9s | %9s | %8s | %7s\n",
                "Variant", "Params", "Steps", "Tokens", "Time", "Tok/s", "PPL@1x", "PPL@4x", "D(4-1)", "Mean_b4");
    std::printf("---+--------------------+----------+-------+----------+--------+---------+-----------+-----------+----------+--------\n");
    std::fflush(stdout);

    P5Config cfg = { P5_KHL_V3, V_VOCAB, D_MODEL, D_FF, H_HEADS, N_LAYERS, L_LONG + 16 };

    for (int vi = 0; vi < N_ALL_VARS; ++vi) {
        const auto &v = ALL_VARIANTS[vi];
        if (!only_var.empty() && only_var != v.name) continue;

        for (int seed = seed_lo; seed <= seed_hi; ++seed) {
            P5Model m;
            p5_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);
            apply_book_init(&m, v);

            std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
            std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
            std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);

            auto t0 = std::chrono::steady_clock::now();
            int steps = 0, nans = 0;
            while (true) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (same_time ? (elapsed >= time_budget) : (steps >= n_steps)) break;
                double prog = same_time ? (elapsed / time_budget) : ((double)steps / (double)std::max(1, n_steps - 1));

                p5_model_zero_grad(&m);
                for (int b = 0; b < BATCH_SZ; ++b) {
                    size_t st = pd(rng);
                    for (int i = 0; i < L_TRAIN; ++i) {
                        in_t[i] = (int)train_toks[st + (size_t)i];
                        tg_t[i] = (int)train_toks[st + (size_t)i + 1];
                    }
                    f32 loss = p5_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
                    if (!std::isfinite(loss)) nans++;
                }
                for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
                p5_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
                steps++;
            }
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t toks = (size_t)steps * (size_t)BATCH_SZ * (size_t)L_TRAIN;
            double tps  = (double)toks / std::max(1e-6, secs);
            EvalMetrics ev = evaluate_matched(&m, test_toks);
            if (!std::isfinite(ev.ppl_1x) || !std::isfinite(ev.ppl_4x)) nans++;

            double b4_sum = 0.0, tau_sum = 0.0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                for (int h = 0; h < cfg.H; ++h) {
                    double b4 = (double)m.layers[l].b_g4[h];
                    b4_sum += b4;
                    tau_sum += 2.0 / (1.0 + std::exp(-b4));
                }
            }
            double mean_b4  = b4_sum / (double)(cfg.n_layers * cfg.H);
            double mean_tau = tau_sum / (double)(cfg.n_layers * cfg.H);

            std::printf("%2d | %-18s | %8zu | %5d | %8zu | %5.1fs | %7.0f | %9.2f | %9.2f | %+8.2f | %+7.3f\n",
                        seed, v.name, m.n_params, steps, toks, secs, tps,
                        ev.ppl_1x, ev.ppl_4x, ev.delta_ppl, mean_b4);
            std::fflush(stdout);

            std::fprintf(fp, "%s,%s,%d,%zu,%d,%zu,%.3f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                         mode_str, v.name, seed, m.n_params, steps, toks, secs, tps,
                         ev.ppl_1x, ev.ppl_4x, ev.delta_ppl, ev.full_128, mean_b4, mean_tau, nans);
            std::fflush(fp);

            p5_model_free(&m);
        }
    }
    std::fclose(fp);
    return 0;
}
