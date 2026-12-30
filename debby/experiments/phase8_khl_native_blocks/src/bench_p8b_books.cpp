#include "p8b_blocks.h"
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

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int BATCH_SZ = 4;

static float cosine_lr(double prog, float lr_max) {
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;
    if (prog < 0.10) return lr_max * (float)(0.1 + 0.9 * (prog / 0.10));
    double p = (prog - 0.10) / 0.90;
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

static void eval_1x_4x(P8bModel *m, const std::vector<uint16_t> &toks, int n_w,
                      double &p1, double &p4) {
    double s1 = 0.0, s4 = 0.0;
    std::vector<int> i1(L_TRAIN), t1(L_TRAIN), i4(L_LONG), t4(L_LONG);
    size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)std::max(1, n_w);
    int off = L_LONG - L_TRAIN, ts1 = L_TRAIN - K_TARGET, ts4 = L_LONG - K_TARGET;
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < L_LONG; ++i) {
            i4[i] = (int)toks[st + i];
            t4[i] = (i >= ts4) ? (int)toks[st + i + 1] : -1;
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            i1[i] = (int)toks[st + off + i];
            t1[i] = (i >= ts1) ? (int)toks[st + off + i + 1] : -1;
        }
        s1 += p8b_forward(m, i1.data(), t1.data(), L_TRAIN, nullptr);
        s4 += p8b_forward(m, i4.data(), t4.data(), L_LONG, nullptr);
    }
    p1 = std::exp(s1 / n_w);
    p4 = std::exp(s4 / n_w);
}

static P8bModelConfig make_cfg(const std::string &var, P7dFfnType ffn_t) {
    P7dFfnConfig f = p7d_ffn_config_1m(ffn_t, D_MODEL, H_HEADS);
    if (var == "rope_base") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 312, 0,0,0,0,0.0 };
        return { P8B_ROPE_BASE, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 0, 0 };
    }
    if (var == "khl_v3_base") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 };
        return { P8B_KHL_V3_BASE, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 0, 0 };
    }
    if (var == "b1_consolidated_lean") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B1_UNIFIED_NOFFN, none, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    if (var == "b4_consolidated_surp") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B4_CONSOLIDATED_SURP, none, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    if (var == "b1_unified_noffn") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B1_UNIFIED_NOFFN, none, V_VOCAB, D_MODEL, H_HEADS, 29, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    if (var == "b2_swiglu") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 };
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    if (var == "b2_native") {
        /* Uses Phase 7D --native-ffn, matched to ~1,081K */
        if (ffn_t == P7D_FFN_SWIGLU) f.M = 256;
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    if (var == "b2_native_50") {
        if (ffn_t == P7D_FFN_SWIGLU) f.M = 256;
        f = p7d_ffn_scale_config(f, 50);
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
    }
    /* b3_surprise_routed */
    f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 228, 0,0,0,0,0.0 };
    return { P8B_B3_SURPRISE_ROUTED, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, L_LONG + 16, 1, 1 };
}

int main(int argc, char **argv) {
    std::string var = "khl_v3_base", mode = "samedata", native_ffn = "swiglu";
    int seed = 1, n_steps = 400, n_eval_w = 80;
    double time_budget = 45.0;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var = argv[++i];
        else if (a == "--native-ffn" && i + 1 < argc) native_ffn = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    P7dFfnType nft = P7D_FFN_SWIGLU;
    p7d_ffn_from_name(native_ffn.c_str(), &nft);

    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    auto val_toks   = load_tokens_bin("../phase8_10m/data/val_tokens.bin");
    if (train_toks.empty() || test_toks.empty() || val_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing token binaries!\n");
        return 1;
    }
    if (!no_header)
        std::printf("variant,ffn,seed,mode,params,state_kb,steps,tokens,secs,tok_s,p3_1x,p3_4x,val13_1x,val13_4x\n");

    P8bModelConfig cfg = make_cfg(var, nft);
    P8bModel m;
    p8b_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);

    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
    std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);
    bool same_time = (mode == "sametime");

    auto t0 = std::chrono::steady_clock::now();
    int steps = 0;
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (same_time ? (el >= time_budget) : (steps >= n_steps)) break;
        double prog = same_time ? (el / time_budget) : ((double)steps / std::max(1, n_steps - 1));
        p8b_model_zero_grad(&m);
        for (int b = 0; b < BATCH_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) { in_t[i] = train_toks[st + i]; tg_t[i] = train_toks[st + i + 1]; }
            p8b_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
        p8b_adamw_step(&m, cosine_lr(prog, 3.5e-3f), 1e-3f, 1.0f);
        steps++;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t toks = (size_t)steps * BATCH_SZ * L_TRAIN;
    double st_kb = (cfg.arch == P8B_ROPE_BASE)
        ? (double)(cfg.n_layers * 2 * cfg.H * cfg.d_mem * 512 * 4) / 1024.0
        : (double)(cfg.n_layers * (2 * cfg.H * cfg.d_mem * cfg.d_mem + cfg.D) * 4) / 1024.0;
    double p3_1 = 0, p3_4 = 0, v_1 = 0, v_4 = 0;
    eval_1x_4x(&m, test_toks, n_eval_w, p3_1, p3_4);
    eval_1x_4x(&m, val_toks, n_eval_w, v_1, v_4);
    std::string ffn_lbl = (var == "b1_unified_noffn" || var == "b1_consolidated_lean" || var == "b4_consolidated_surp")
        ? "none" : ((var == "b2_native") ? native_ffn : ((var == "b2_native_50") ? (native_ffn + "@50") : "swiglu"));
    std::printf("%s,%s,%d,%s,%zu,%.1f,%d,%zu,%.3f,%.1f,%.3f,%.3f,%.3f,%.3f\n",
                var.c_str(), ffn_lbl.c_str(),
                seed, mode.c_str(), m.n_params, st_kb, steps, toks, secs, (double)toks / std::max(1e-6, secs),
                p3_1, p3_4, v_1, v_4);
    p8b_model_free(&m);
    return 0;
}
