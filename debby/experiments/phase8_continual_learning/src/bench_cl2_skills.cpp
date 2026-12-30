#include "p8b_blocks.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  EXPERIMENT CL-2: SEQUENTIAL MULTI-CAPABILITY TRANSFER (126K, Stage A->B->C)
 *  Shared V=260:
 *    - Stage A: Associative KV + Update on Group 1 (keys 0..63, vals 0..31)
 *    - Stage B: Natural language next-token prediction on book tokens (tok % 64)
 *    - Stage C: Disjoint Associative KV on Group 2 (keys 64..127, vals 32..63)
 *  PLUS Zero-Weight-Update In-Context Control on post-Stage-A weights:
 *    test whether Group 2 facts inserted directly into persistent working memory
 *    (zero gradient updates!) achieve high accuracy with 0.0% forgetting on A & B!
 * ========================================================================= */

static constexpr int NV_VOCAB  = 260;
static constexpr int N_BOOK    = 64;
static constexpr int KEY_BASE  = 64;
static constexpr int VAL_BASE  = 192;
static constexpr int OP_WRITE  = 256;
static constexpr int OP_UPDATE = 257;
static constexpr int OP_QUERY  = 258;
static constexpr int D_MOD     = 64;
static constexpr int H_MOD     = 4;
static constexpr int N_LAYERS  = 2;
static constexpr int MAX_L     = 192;

struct Ep { std::vector<int> tok, tgt, qp, qt; };

static Ep gen_group_ep(const std::vector<uint16_t> &bt, int k_off, int v_off, int n_p, int n_u, int gap,
                       bool eval_ho, std::mt19937_64 &rng) {
    Ep ep; auto push = [&](int t, int g) { ep.tok.push_back(t); ep.tgt.push_back(g); };
    std::vector<int> keys(64); std::iota(keys.begin(), keys.end(), k_off);
    std::shuffle(keys.begin(), keys.end(), rng);
    std::vector<int> vals(n_p);
    for (int i = 0; i < n_p; ++i) {
        int base = (int)(rng() % 32);
        /* Deterministic 25% held-out pair split */
        int is_ho = (((keys[i] * 7 + base * 13) & 3) == 0);
        if ((bool)is_ho != eval_ho) base = (base + 1) & 31;
        vals[i] = v_off + base;
    }
    for (int i = 0; i < n_p; ++i) { push(OP_WRITE, -1); push(KEY_BASE + keys[i], -1); push(VAL_BASE + vals[i], -1); }
    size_t p1 = rng() % (bt.size() - 64);
    for (int i = 0; i < gap; ++i) push((int)(bt[(p1 + i) % bt.size()] % N_BOOK), -1);
    for (int u = 0; u < n_u; ++u) {
        int nv = v_off + ((vals[u] - v_off + 3) & 31);
        vals[u] = nv;
        push(OP_UPDATE, -1); push(KEY_BASE + keys[u], -1); push(VAL_BASE + nv, -1);
    }
    std::vector<int> qord(n_p); std::iota(qord.begin(), qord.end(), 0);
    std::shuffle(qord.begin(), qord.end(), rng);
    for (int i = 0; i < n_p; ++i) {
        int idx = qord[i];
        push(OP_QUERY, -1);
        ep.qp.push_back((int)ep.tok.size());
        ep.qt.push_back(VAL_BASE + vals[idx]);
        push(KEY_BASE + keys[idx], VAL_BASE + vals[idx]);
    }
    return ep;
}

static double eval_group(P8bModel *m, const std::vector<uint16_t> &bt, int k_off, int v_off, int n_ep = 40, uint64_t seed = 777) {
    std::mt19937_64 rng(seed);
    int ok = 0, tot = 0; std::vector<f32> lg((size_t)MAX_L * NV_VOCAB);
    for (int e = 0; e < n_ep; ++e) {
        Ep ep = gen_group_ep(bt, k_off, v_off, 8, 2, 24, true, rng);
        int L = (int)ep.tok.size();
        p8b_forward(m, ep.tok.data(), nullptr, L, lg.data());
        for (size_t q = 0; q < ep.qp.size(); ++q) {
            const f32 *row = lg.data() + (size_t)ep.qp[q] * NV_VOCAB;
            int bi = VAL_BASE + v_off; f32 bv = row[bi];
            for (int v = VAL_BASE + v_off + 1; v < VAL_BASE + v_off + 32; ++v) if (row[v] > bv) { bv = row[v]; bi = v; }
            if (bi == ep.qt[q]) ok++;
            tot++;
        }
    }
    return 100.0 * ok / std::max(1, tot);
}

static double eval_lang(P8bModel *m, const std::vector<uint16_t> &bt, int n_w = 40) {
    double sum = 0.0; const int L = 128;
    std::vector<int> inp(L), tgt(L);
    size_t stride = (bt.size() - L - 2) / n_w;
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < L; ++i) { inp[i] = (int)(bt[st + i] % N_BOOK); tgt[i] = (int)(bt[st + i + 1] % N_BOOK); }
        sum += p8b_forward(m, inp.data(), tgt.data(), L, nullptr);
    }
    return std::exp(sum / n_w);
}

static float stage_lr(int st, int tot, float lrm = 2.0e-3f) {
    int wu = std::max(1, tot / 10);
    if (st < wu) return lrm * (float)(st + 1) / (float)wu;
    double p = (double)(st - wu) / std::max(1, tot - wu);
    return (0.05f * lrm) + 0.5f * (0.95f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

static P8bModelConfig make_cfg(const std::string &var, P7dFfnType nft) {
    if (var == "rope_base")
        return { P8B_ROPE_BASE, { P7D_FFN_SWIGLU, D_MOD, H_MOD, 0, 156, 0,0,0,0,0.0 }, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_L, 0, 0 };
    if (var == "khl_v3_base")
        return { P8B_KHL_V3_BASE, { P7D_FFN_SWIGLU, D_MOD, H_MOD, 12, 128, 0,0,0,0,0.0 }, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_L, 0, 0 };
    if (var == "b2_native") {
        P7dFfnConfig f = p7d_ffn_config_passcode(nft, D_MOD, H_MOD);
        if (nft == P7D_FFN_SWIGLU) f.M = 128;
        return { P8B_B2_NATIVE_V4, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_L, 1, 1 };
    }
    return { P8B_B2_NATIVE_V4, { P7D_FFN_SWIGLU, D_MOD, H_MOD, 12, 128, 0,0,0,0,0.0 }, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_L, 1, 1 };
}

int main(int argc, char **argv) {
    std::string var = "khl_v3_base", native_ffn = "swiglu";
    int seed = 1, sA = 1200, sB = 600, sC = 1000, rec_s = 15;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var = argv[++i];
        else if (a == "--native-ffn" && i + 1 < argc) native_ffn = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    P7dFfnType nft = P7D_FFN_SWIGLU; p7d_ffn_from_name(native_ffn.c_str(), &nft);
    auto tr = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto te = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (!no_header)
        std::printf("variant,ffn,seed,params,secs,A_afterA,B_afterA,C_afterA_ic,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,A_rec15\n");

    P8bModel m; p8b_model_init(&m, make_cfg(var, nft), 40000ULL + seed * 137ULL, 1);
    std::mt19937_64 rng(88000ULL + seed * 991ULL);
    auto t0 = std::chrono::steady_clock::now();

    /* Stage A: Group 1 associative KV */
    for (int s = 0; s < sA; ++s) {
        p8b_model_zero_grad(&m);
        for (int b = 0; b < 4; ++b) {
            Ep ep = gen_group_ep(tr, 0, 0, 4 + (rng() % 5), (rng() % 3), 8 + (rng() % 17), false, rng);
            p8b_forward_backward(&m, ep.tok.data(), ep.tgt.data(), (int)ep.tok.size());
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= 4.0f;
        p8b_adamw_step(&m, stage_lr(s, sA), 1e-4f, 1.0f);
    }
    /* Note: C_afterA_ic tests zero-weight-update in-context acquisition on unseen Group 2! */
    double aA = eval_group(&m, te, 0, 0), bA = eval_lang(&m, te), cA_ic = eval_group(&m, te, 64, 32);

    /* Stage B: Real book language modeling */
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; } m.adam_step = 0;
    std::vector<int> inp(128), tgt(128);
    for (int s = 0; s < sB; ++s) {
        p8b_model_zero_grad(&m);
        for (int b = 0; b < 4; ++b) {
            size_t st = rng() % (tr.size() - 130);
            for (int i = 0; i < 128; ++i) { inp[i] = (int)(tr[st + i] % N_BOOK); tgt[i] = (int)(tr[st + i + 1] % N_BOOK); }
            p8b_forward_backward(&m, inp.data(), tgt.data(), 128);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= 4.0f;
        p8b_adamw_step(&m, stage_lr(s, sB), 1e-4f, 1.0f);
    }
    double aB = eval_group(&m, te, 0, 0), bB = eval_lang(&m, te), cB = eval_group(&m, te, 64, 32);

    /* Stage C: Disjoint Group 2 associative KV */
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; } m.adam_step = 0;
    for (int s = 0; s < sC; ++s) {
        p8b_model_zero_grad(&m);
        for (int b = 0; b < 4; ++b) {
            Ep ep = gen_group_ep(tr, 64, 32, 4 + (rng() % 5), (rng() % 3), 8 + (rng() % 17), false, rng);
            p8b_forward_backward(&m, ep.tok.data(), ep.tgt.data(), (int)ep.tok.size());
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= 4.0f;
        p8b_adamw_step(&m, stage_lr(s, sC), 1e-4f, 1.0f);
    }
    double aC = eval_group(&m, te, 0, 0), bC = eval_lang(&m, te), cC = eval_group(&m, te, 64, 32);

    /* 15-step fast recovery probe on Task A */
    for (size_t i = 0; i < m.n_params; ++i) { m.m_adam[i] = 0; m.v_adam[i] = 0; } m.adam_step = 0;
    for (int s = 0; s < rec_s; ++s) {
        p8b_model_zero_grad(&m);
        for (int b = 0; b < 4; ++b) {
            Ep ep = gen_group_ep(tr, 0, 0, 8, 2, 16, false, rng);
            p8b_forward_backward(&m, ep.tok.data(), ep.tgt.data(), (int)ep.tok.size());
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= 4.0f;
        p8b_adamw_step(&m, 1.5e-3f, 1e-4f, 1.0f);
    }
    double aR = eval_group(&m, te, 0, 0);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s,%s,%d,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                var.c_str(), (var == "b2_native") ? native_ffn.c_str() : "swiglu", seed, m.n_params, secs,
                aA, bA, cA_ic, aB, bB, cB, aC, bC, cC, aR);
    p8b_model_free(&m);
    return 0;
}
