#include "p8b_blocks.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int MAX_L    = 528;

static P8bModelConfig make_lat_cfg(const std::string &var, P7dFfnType nft) {
    P7dFfnConfig f = p7d_ffn_config_1m(nft, D_MODEL, H_HEADS);
    P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 0, 0,0,0,0,0.0 };
    if (var == "rope_base") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 0, 312, 0,0,0,0,0.0 };
        return { P8B_ROPE_BASE, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 0, 0 };
    }
    if (var == "khl_v3_base") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 };
        return { P8B_KHL_V3_BASE, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 0, 0 };
    }
    if (var == "b1_consolidated_lean")
        return { P8B_B1_UNIFIED_NOFFN, none, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
    if (var == "b4_consolidated_surp")
        return { P8B_B4_CONSOLIDATED_SURP, none, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
    if (var == "b1_unified_noffn")
        return { P8B_B1_UNIFIED_NOFFN, none, V_VOCAB, D_MODEL, H_HEADS, 29, N_LAYERS, MAX_L, 1, 1 };
    if (var == "b2_swiglu") {
        f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 256, 0,0,0,0,0.0 };
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
    }
    if (var == "b2_native") {
        if (nft == P7D_FFN_SWIGLU) f.M = 256;
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
    }
    if (var == "b2_native_50") {
        if (nft == P7D_FFN_SWIGLU) f.M = 256;
        f = p7d_ffn_scale_config(f, 50);
        return { P8B_B2_NATIVE_V4, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
    }
    f = { P7D_FFN_SWIGLU, D_MODEL, H_HEADS, 24, 228, 0,0,0,0,0.0 };
    return { P8B_B3_SURPRISE_ROUTED, f, V_VOCAB, D_MODEL, H_HEADS, 16, N_LAYERS, MAX_L, 1, 1 };
}

static double time_fwd_us_per_tok(P8bModel *m, int L, int warmup, int iters) {
    std::vector<int> toks(L);
    for (int i = 0; i < L; ++i) toks[i] = (i * 13 + 7) % V_VOCAB;
    for (int w = 0; w < warmup; ++w) p8b_forward(m, toks.data(), nullptr, L, nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < iters; ++r) p8b_forward(m, toks.data(), nullptr, L, nullptr);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return us / ((double)iters * (double)L);
}

int main(int argc, char **argv) {
    std::string native_ffn = "swiglu";
    int warmup = 10, iters = 60;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--native-ffn" && i + 1 < argc) native_ffn = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    P7dFfnType nft = P7D_FFN_SWIGLU;
    p7d_ffn_from_name(native_ffn.c_str(), &nft);
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    std::vector<std::string> vars = {
        "rope_base", "khl_v3_base", "b1_consolidated_lean", "b4_consolidated_surp",
        "b1_unified_noffn", "b2_swiglu", "b2_native", "b2_native_50", "b3_surprise_routed"
    };
    std::printf("variant,ffn,threads,params,state_kb_512,us_per_tok_L128,us_per_tok_L512\n");
    for (const auto &v : vars) {
        P8bModelConfig cfg = make_lat_cfg(v, nft);
        P8bModel m;
        p8b_model_init(&m, cfg, 10000ULL, 0);
        double st_kb = (cfg.arch == P8B_ROPE_BASE)
            ? (double)(cfg.n_layers * 2 * cfg.H * cfg.d_mem * 512 * 4) / 1024.0
            : (double)(cfg.n_layers * (2 * cfg.H * cfg.d_mem * cfg.d_mem + cfg.D) * 4) / 1024.0;
        double u128 = time_fwd_us_per_tok(&m, 128, warmup, iters);
        double u512 = time_fwd_us_per_tok(&m, 512, warmup, iters);
        std::string ffn_lbl = (v == "b1_consolidated_lean" || v == "b4_consolidated_surp" || v == "b1_unified_noffn")
            ? "none" : ((v == "b2_native") ? native_ffn : ((v == "b2_native_50") ? (native_ffn + "@50") : "swiglu"));
        std::printf("%s,%s,%d,%zu,%.1f,%.3f,%.3f\n",
                    v.c_str(), ffn_lbl.c_str(), n_threads, m.n_params, st_kb, u128, u512);
        std::fflush(stdout);
        p8b_model_free(&m);
    }
    return 0;
}
