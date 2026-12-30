#include "p8b_blocks.h"
#include "../../cleanroom_lab/src/benchmarks.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int argmax_f(const f32 *v, int n) {
    int b = 0; f32 bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; b = i; }
    return b;
}

static float cosine_lr(int st, int tot, float lrm = 4e-3f) {
    int wu = std::max(1, tot / 10);
    if (st < wu) return lrm * (float)(st + 1) / (float)wu;
    double p = (double)(st - wu) / std::max(1, tot - wu);
    return (0.05f * lrm) + 0.5f * (0.95f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

static P8bModelConfig make_s5_cfg(const std::string &var) {
    const int V = 12, D = 64, H = 4, L = 2, maxL = 160;
    if (var == "rope_base")
        return { P8B_ROPE_BASE, { P7D_FFN_SWIGLU, D, H, 0, 118, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 0, 0 };
    if (var == "khl_v3_base")
        return { P8B_KHL_V3_BASE, { P7D_FFN_SWIGLU, D, H, 12, 96, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 0, 0 };
    if (var == "b1_consolidated_lean")
        return { P8B_B1_UNIFIED_NOFFN, { P7D_FFN_SWIGLU, D, H, 0, 0, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 1, 1 };
    if (var == "b4_consolidated_surp")
        return { P8B_B4_CONSOLIDATED_SURP, { P7D_FFN_SWIGLU, D, H, 0, 0, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 1, 1 };
    if (var == "b1_unified_noffn")
        return { P8B_B1_UNIFIED_NOFFN, { P7D_FFN_SWIGLU, D, H, 0, 0, 0,0,0,0,0.0 }, V, D, H, 26, L, maxL, 1, 1 };
    if (var == "b2_swiglu")
        return { P8B_B2_NATIVE_V4, { P7D_FFN_SWIGLU, D, H, 12, 96, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 1, 1 };
    return { P8B_B3_SURPRISE_ROUTED, { P7D_FFN_SWIGLU, D, H, 12, 85, 0,0,0,0,0.0 }, V, D, H, 16, L, maxL, 1, 1 };
}

int main(int argc, char **argv) {
    std::string var = "khl_v3_base";
    int seed = 101, n_steps = 1000;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    if (!no_header) std::printf("variant,seed,params,secs,final_loss,acc_L12,acc_L32,acc_L64\n");

    P8bModel m;
    p8b_model_init(&m, make_s5_cfg(var), (uint64_t)seed, 1);
    std::mt19937_64 rng((uint64_t)seed * 6364136223846793005ULL + 101ULL);
    auto t0 = std::chrono::steady_clock::now();
    double last_l = 0.0;
    const int B = 8;
    for (int step = 0; step < n_steps; ++step) {
        p8b_model_zero_grad(&m);
        double ls = 0.0;
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_gate_a_s5(12, rng);
            ls += p8b_forward_backward(&m, ep.tokens.data(), ep.targets.data(), 12);
        }
        last_l = ls / B;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
        p8b_adamw_step(&m, cosine_lr(step, n_steps), 1e-4f, 1.0f);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto ev = [&](int L) {
        std::mt19937_64 erng(900000ULL + (uint64_t)L * 131ULL);
        int ok = 0, tot = 0; std::vector<f32> lg((size_t)L * 12);
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_a_s5(L, erng);
            p8b_forward(&m, ep.tokens.data(), nullptr, L, lg.data());
            for (size_t q = 0; q < ep.query_pos.size(); ++q) {
                if (argmax_f(lg.data() + (size_t)ep.query_pos[q] * 12, 5) == ep.query_target[q]) ok++;
                tot++;
            }
        }
        return 100.0 * ok / std::max(1, tot);
    };
    double a12 = ev(12), a32 = ev(32), a64 = ev(64);
    std::printf("%s,%d,%zu,%.2f,%.5f,%.2f,%.2f,%.2f\n",
                var.c_str(), seed, m.n_params, secs, last_l, a12, a32, a64);
    p8b_model_free(&m);
    return 0;
}
