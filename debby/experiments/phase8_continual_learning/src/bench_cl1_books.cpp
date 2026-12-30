#include "p8b_blocks.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  EXPERIMENT CL-1: SEQUENTIAL 3-DOMAIN REAL-BOOK CONTINUAL LEARNING (1M)
 *  Stage A (350 steps Dom A) -> Eval A,B,C
 *  Stage B (350 steps Dom B) -> Eval A,B,C
 *  Stage C (350 steps Dom C) -> Eval A,B,C
 *  + 15-step fast recovery probe on Dom A (cloned weights) to distinguish
 *    masked/inaccessible knowledge from erased weights!
 *  Protocols: naive (0% replay) vs replay10 (10% experience replay)
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int L_TRAIN  = 128;
static constexpr int BATCH_SZ = 4;

static float stage_lr(int st, int tot, float lrm = 3.0e-3f) {
    int wu = std::max(1, tot / 10);
    if (st < wu) return lrm * (float)(st + 1) / (float)wu;
    double p = (double)(st - wu) / std::max(1, tot - wu);
    return (0.1f * lrm) + 0.5f * (0.9f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

static double eval_dom(P8bModel *m, const std::vector<uint16_t> &toks, int n_w = 64) {
    double sum = 0.0;
    std::vector<int> inp(L_TRAIN), tgt(L_TRAIN);
    size_t stride = (toks.size() - (size_t)L_TRAIN - 2) / (size_t)std::max(1, n_w);
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < L_TRAIN; ++i) { inp[i] = toks[st + i]; tgt[i] = toks[st + i + 1]; }
        sum += p8b_forward(m, inp.data(), tgt.data(), L_TRAIN, nullptr);
    }
    return std::exp(sum / n_w);
}

static void train_step(P8bModel *m, const std::vector<uint16_t> &main_toks,
                       const std::vector<const std::vector<uint16_t>*> &replay_toks,
                       bool use_replay, std::mt19937_64 &rng, float lr) {
    std::vector<int> inp(L_TRAIN), tgt(L_TRAIN);
    p8b_model_zero_grad(m);
    for (int b = 0; b < BATCH_SZ; ++b) {
        const std::vector<uint16_t> *src = &main_toks;
        if (use_replay && !replay_toks.empty() && (rng() % 10 == 0)) {
            src = replay_toks[rng() % replay_toks.size()];
        }
        std::uniform_int_distribution<size_t> pd(0, src->size() - (size_t)L_TRAIN - 2);
        size_t st = pd(rng);
        for (int i = 0; i < L_TRAIN; ++i) { inp[i] = (*src)[st + i]; tgt[i] = (*src)[st + i + 1]; }
        p8b_forward_backward(m, inp.data(), tgt.data(), L_TRAIN);
    }
    for (size_t i = 0; i < m->n_params; ++i) m->grads[i] /= (f32)BATCH_SZ;
    p8b_adamw_step(m, lr, 1e-3f, 1.0f);
}

static P8bModelConfig make_cfg(const std::string &var, P7dFfnType nft) {
    if (var == "rope_base")
        return { P8B_ROPE_BASE, { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 312, 0,0,0,0,0.0 }, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_TRAIN + 16, 0, 0 };
    if (var == "khl_v3_base")
        return { P8B_KHL_V3_BASE, { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 }, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_TRAIN + 16, 0, 0 };
    if (var == "b2_native") {
        P7dFfnConfig f = p7d_ffn_config_1m(nft, D_MODEL, H_HEADS);
        if (nft == P7D_FFN_SWIGLU) f.M = 256;
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_TRAIN + 16, 1, 1 };
    }
    /* b2_swiglu */
    return { P8B_B2_NATIVE_V4, { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 }, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_TRAIN + 16, 1, 1 };
}

int main(int argc, char **argv) {
    std::string var = "khl_v3_base", proto = "naive", native_ffn = "swiglu";
    int seed = 1, steps = 350, rec_steps = 15;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var = argv[++i];
        else if (a == "--proto" && i + 1 < argc) proto = argv[++i];
        else if (a == "--native-ffn" && i + 1 < argc) native_ffn = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    P7dFfnType nft = P7D_FFN_SWIGLU; p7d_ffn_from_name(native_ffn.c_str(), &nft);
    auto trA = load_tokens_bin("data/domA_train.bin"), teA = load_tokens_bin("data/domA_test.bin");
    auto trB = load_tokens_bin("data/domB_train.bin"), teB = load_tokens_bin("data/domB_test.bin");
    auto trC = load_tokens_bin("data/domC_train.bin"), teC = load_tokens_bin("data/domC_test.bin");
    if (trA.empty() || trB.empty() || trC.empty()) { std::fprintf(stderr, "ERROR: missing dom*.bin\n"); return 1; }
    if (!no_header)
        std::printf("variant,ffn,proto,seed,params,secs,A_afterA,B_afterA,C_afterA,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,forget_A,forget_B,bwt_mean,A_rec15,rec_pct\n");

    bool use_rep = (proto == "replay10");
    P8bModel m;
    p8b_model_init(&m, make_cfg(var, nft), 10000ULL + (uint64_t)seed * 97ULL, 1);
    std::mt19937_64 rng(90000ULL + (uint64_t)seed * 1013ULL);
    auto t0 = std::chrono::steady_clock::now();

    /* Stage A */
    std::vector<const std::vector<uint16_t>*> rep;
    for (int s = 0; s < steps; ++s) train_step(&m, trA, rep, false, rng, stage_lr(s, steps));
    double aA = eval_dom(&m, teA), bA = eval_dom(&m, teB), cA = eval_dom(&m, teC);

    /* Stage B (reset AdamW step count gently or keep fresh? Keep optimizer state cleared for clean stage fairness) */
    rep = { &trA };
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; }
    m.adam_step = 0;
    for (int s = 0; s < steps; ++s) train_step(&m, trB, rep, use_rep, rng, stage_lr(s, steps));
    double aB = eval_dom(&m, teA), bB = eval_dom(&m, teB), cB = eval_dom(&m, teC);

    /* Stage C */
    rep = { &trA, &trB };
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; }
    m.adam_step = 0;
    for (int s = 0; s < steps; ++s) train_step(&m, trC, rep, use_rep, rng, stage_lr(s, steps));
    double aC = eval_dom(&m, teA), bC = eval_dom(&m, teB), cC = eval_dom(&m, teC);

    /* 15-step fast recovery probe on Dom A (in-place at end, after Stage C eval is recorded!) */
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; }
    m.adam_step = 0;
    std::vector<const std::vector<uint16_t>*> empty_rep;
    for (int s = 0; s < rec_steps; ++s) train_step(&m, trA, empty_rep, false, rng, 1.5e-3f);
    double aR = eval_dom(&m, teA);

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double fA = aC - aA, fB = bC - bB;
    double bwt = -(fA + fB) * 0.5; /* negative = forgetting */
    double rec_pct = (fA > 1e-6) ? (100.0 * (aC - aR) / fA) : 0.0;
    std::printf("%s,%s,%s,%d,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%+.2f,%+.2f,%+.2f,%.2f,%.1f\n",
                var.c_str(), (var == "b2_native") ? native_ffn.c_str() : "swiglu", proto.c_str(),
                seed, m.n_params, secs, aA, bA, cA, aB, bB, cB, aC, bC, cC, fA, fB, bwt, aR, rec_pct);
    p8b_model_free(&m);
    return 0;
}
