#include "p8g_gate.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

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

struct EvalStats {
    double ppl_1x, ppl_4x, ppl_4x_shuf, bpb;
};

static EvalStats eval_split(P8gModel *m, const std::vector<uint16_t> &toks, int n_eval_w, double cpt) {
    const int off_1x = L_LONG - L_TRAIN;
    const int ts1 = L_TRAIN - K_TARGET;
    const int ts4 = L_LONG - K_TARGET;
    const size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)std::max(1, n_eval_w);
    const size_t shift = toks.size() / 2;

    std::vector<int> in_1x(L_TRAIN), tg_1x(L_TRAIN), in_4x(L_LONG), tg_4x(L_LONG), in_sh(L_LONG);
    double s1 = 0.0, s4 = 0.0, s_sh = 0.0;
    for (int w = 0; w < n_eval_w; ++w) {
        size_t st = (size_t)w * stride;
        size_t alt = (st + shift) % (toks.size() - (size_t)L_LONG - 2);
        for (int i = 0; i < L_LONG; ++i) {
            in_4x[i] = (int)toks[st + (size_t)i];
            tg_4x[i] = (i >= ts4) ? (int)toks[st + (size_t)i + 1] : -1;
            in_sh[i] = (i < ts4) ? (int)toks[alt + (size_t)i] : (int)toks[st + (size_t)i];
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            in_1x[i] = (int)toks[st + (size_t)off_1x + (size_t)i];
            tg_1x[i] = (i >= ts1) ? (int)toks[st + (size_t)off_1x + (size_t)i + 1] : -1;
        }
        for (int k = 0; k < K_TARGET; ++k) assert(tg_1x[ts1 + k] == tg_4x[ts4 + k]);
        s1   += p8g_forward(m, in_1x.data(), tg_1x.data(), L_TRAIN, nullptr);
        s4   += p8g_forward(m, in_4x.data(), tg_4x.data(), L_LONG,  nullptr);
        s_sh += p8g_forward(m, in_sh.data(), tg_4x.data(), L_LONG,  nullptr);
    }
    double nll1 = s1 / n_eval_w;
    double nll4 = s4 / n_eval_w;
    double nllsh = s_sh / n_eval_w;
    double bpb = (nll1 / cpt) / std::log(2.0);
    return { std::exp(nll1), std::exp(nll4), std::exp(nllsh), bpb };
}

int main(int argc, char **argv) {
    std::string var_name = "frozen_khl_v3";
    std::string mode = "samedata";
    int seed = 7, n_steps = 400, n_eval_w = 80;
    double budget_sec = 45.0;
    bool no_header = false;
    std::string train_path = "../phase3_scale/data/train_tokens.bin";
    std::string test_path  = "../phase3_scale/data/test_tokens.bin";
    std::string val_path   = "../phase8_10m/data/val_tokens.bin";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var_name = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--budget-sec" && i + 1 < argc) budget_sec = std::atof(argv[++i]);
        else if (a == "--eval-windows" && i + 1 < argc) n_eval_w = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }

    P8gVariant v;
    if (!p8g_variant_from_name(var_name.c_str(), &v)) {
        std::fprintf(stderr, "ERROR: unknown variant '%s'\n", var_name.c_str());
        return 1;
    }

    auto train_toks = load_tokens_bin(train_path.c_str());
    auto test_toks  = load_tokens_bin(test_path.c_str());
    auto val_toks   = load_tokens_bin(val_path.c_str());
    if (train_toks.empty() || test_toks.empty() || val_toks.empty()) {
        std::fprintf(stderr, "ERROR: missing token bins\n");
        return 1;
    }
    const double cpt = 3.0602; /* Exact Phase 3 byte-BPE bytes/token */

    P8gConfig cfg = p8g_cfg_books(v);
    P8gModel m;
    p8g_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);

    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
    std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);

    bool is_st = (mode == "sametime");
    auto t0 = std::chrono::steady_clock::now();
    int steps_done = 0;
    double elapsed = 0.0;
    for (;;) {
        if (!is_st && steps_done >= n_steps) break;
        if (is_st && elapsed >= budget_sec) break;
        double prog = is_st ? (elapsed / budget_sec) : ((double)steps_done / (double)std::max(1, n_steps - 1));
        p8g_model_zero_grad(&m);
        for (int b = 0; b < BATCH_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) {
                in_t[i] = (int)train_toks[st + (size_t)i];
                tg_t[i] = (int)train_toks[st + (size_t)i + 1];
            }
            p8g_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
        p8g_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
        steps_done++;
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    size_t tokens = (size_t)steps_done * (size_t)BATCH_SZ * (size_t)L_TRAIN;
    double tok_s = (double)tokens / std::max(1e-6, elapsed);
    EvalStats ep3 = eval_split(&m, test_toks, n_eval_w, cpt);
    EvalStats ev13 = eval_split(&m, val_toks, n_eval_w, cpt);

    if (!no_header) {
        std::printf("variant,mode,seed,params,norm_params,steps,tokens,secs,tok_s,"
                    "p3_1x,p3_4x,p3_delta_4_1,p3_4x_shuf,p3_shuf_gain,"
                    "val13_1x,val13_4x,val13_delta_4_1,val13_4x_shuf,val13_shuf_gain,p3_bpb,val13_bpb\n");
    }
    std::printf("%s,%s,%d,%zu,%zu,%d,%zu,%.3f,%.1f,"
                "%.4f,%.4f,%+.4f,%.4f,%+.4f,"
                "%.4f,%.4f,%+.4f,%.4f,%+.4f,%.4f,%.4f\n",
                p8g_variant_name(v), mode.c_str(), seed, m.n_params, m.norm_params_total,
                steps_done, tokens, elapsed, tok_s,
                ep3.ppl_1x, ep3.ppl_4x, ep3.ppl_4x - ep3.ppl_1x, ep3.ppl_4x_shuf, ep3.ppl_4x_shuf - ep3.ppl_4x,
                ev13.ppl_1x, ev13.ppl_4x, ev13.ppl_4x - ev13.ppl_1x, ev13.ppl_4x_shuf, ev13.ppl_4x_shuf - ev13.ppl_4x,
                ep3.bpb, ev13.bpb);
    p8g_model_free(&m);
    return 0;
}
