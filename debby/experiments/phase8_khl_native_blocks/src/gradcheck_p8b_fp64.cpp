#include "p8b_blocks.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int check_arch(P8bModelConfig cfg, const char *label, double eps = 1e-6, double rtol = 1e-5, double atol = 1e-7) {
    P8bModel m;
    p8b_model_init(&m, cfg, 12345ULL, 1);

    int L = 8;
    std::vector<int> toks(L), tgts(L);
    for (int t = 0; t < L; ++t) {
        toks[t] = (t * 7 + 3) % cfg.V;
        tgts[t] = (t >= 2) ? ((t * 5 + 1) % cfg.V) : -1;
    }

    p8b_model_zero_grad(&m);
    p8b_forward_backward(&m, toks.data(), tgts.data(), L);
    std::vector<double> ag(m.n_params);
    for (size_t i = 0; i < m.n_params; ++i) ag[i] = (double)m.grads[i];

    double max_rel = 0.0, max_abs = 0.0;
    size_t worst_i = 0;
    int fails = 0;
    for (size_t i = 0; i < m.n_params; ++i) {
        f32 orig = m.params[i];
        m.params[i] = orig + (f32)eps;
        double lp = p8b_forward(&m, toks.data(), tgts.data(), L, nullptr);
        m.params[i] = orig - (f32)eps;
        double lm = p8b_forward(&m, toks.data(), tgts.data(), L, nullptr);
        m.params[i] = orig;

        double ng = (lp - lm) / (2.0 * eps);
        double ae = std::fabs(ag[i] - ng);
        double denom = std::fmax(1e-8, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        double re = ae / denom;
        if (ae > max_abs) max_abs = ae;
        if (ae > atol && re > max_rel) { max_rel = re; worst_i = i; }
        if (ae > atol && re > rtol) fails++;
    }
    std::printf("%-24s | L=%d | params=%6zu | max_rel=%.3e | max_abs=%.3e | worst=%zu | %s\n",
                label, L, m.n_params, max_rel, max_abs, worst_i, fails == 0 ? "PASS" : "FAIL");
    std::fflush(stdout);
    p8b_model_free(&m);
    return fails == 0 ? 0 : 1;
}

int main() {
    std::printf("=====================================================================================================\n");
    std::printf("  PHASE 8B EXHAUSTIVE FP64 GRADIENT CHECK (100%% of Parameters, Central Diff eps=1e-6)\n");
    std::printf("=====================================================================================================\n");
    int bad = 0;
    const int V = 24, D = 16, H = 4, nl = 3, maxL = 16;

    P7dFfnConfig sw = { P7D_FFN_SWIGLU, D, H, 0, 24, 0, 0, 0, 0, 0.0 };
    bad += check_arch({ P8B_ROPE_BASE, sw, V, D, H, D/H, nl, maxL, 0, 0 }, "rope_base");
    bad += check_arch({ P8B_KHL_V3_BASE, sw, V, D, H, D/H, nl, maxL, 0, 0 }, "khl_v3_base");

    /* B1 Unified No-FFN with expanded d_mem=8 (D_mem=32 > D=16!) */
    P7dFfnConfig none = { P7D_FFN_SWIGLU, D, H, 0, 0, 0, 0, 0, 0, 0.0 };
    bad += check_arch({ P8B_B1_UNIFIED_NOFFN, none, V, D, H, 8, nl, maxL, 1, 1 }, "b1_unified_noffn");

    /* B2 Native-v4 with SwiGLU and split_tau */
    bad += check_arch({ P8B_B2_NATIVE_V4, sw, V, D, H, D/H, nl, maxL, 1, 1 }, "b2_native_v4 (SwiGLU)");

    /* B3 Surprise-Routed (3 layers so cross-layer W_surp is exercised across l=0->1->2!) */
    bad += check_arch({ P8B_B3_SURPRISE_ROUTED, sw, V, D, H, D/H, nl, maxL, 1, 1 }, "b3_surprise_routed");

    /* B4 Consolidated Zero-FFN + Surprise (all 6 functions in 1 operator across 3 layers!) */
    bad += check_arch({ P8B_B4_CONSOLIDATED_SURP, none, V, D, H, D/H, nl, maxL, 1, 1 }, "b4_consolidated_surp");

    /* Print exact 1M & 126K parameter calibration table */
    std::printf("\n=== 1M Books Parameter Calibration (V=2048, D=128, H=8, target ~1,080,891) ===\n");
    auto show = [](P8bModelConfig c, const char *n, size_t ref) {
        size_t np = p8b_count_params(c);
        std::printf("  %-26s | L=%d d_mem=%2d D_ff=%3d | params=%7zu (%+.2f%%)\n",
                    n, c.n_layers, c.d_mem, c.ffn.M, np, 100.0 * ((double)np - (double)ref) / (double)ref);
    };
    P7dFfnConfig sw_1m_khl = { P7D_FFN_SWIGLU, 128, 8, 24, 256, 0, 0, 0, 0, 0.0 };
    size_t ref1m = p8b_count_params({ P8B_KHL_V3_BASE, sw_1m_khl, 2048, 128, 8, 16, 3, 528, 0, 0 });
    show({ P8B_ROPE_BASE, { P7D_FFN_SWIGLU, 128, 8, 0, 312, 0,0,0,0,0.0 }, 2048, 128, 8, 16, 3, 528, 0, 0 }, "rope_base", ref1m);
    show({ P8B_KHL_V3_BASE, sw_1m_khl, 2048, 128, 8, 16, 3, 528, 0, 0 }, "khl_v3_base", ref1m);
    show({ P8B_B1_UNIFIED_NOFFN, none, 2048, 128, 8, 16, 3, 528, 1, 1 }, "b1_consolidated_lean", ref1m);
    show({ P8B_B4_CONSOLIDATED_SURP, none, 2048, 128, 8, 16, 3, 528, 1, 1 }, "b4_consolidated_surp", ref1m);
    show({ P8B_B1_UNIFIED_NOFFN, none, 2048, 128, 8, 29, 3, 528, 1, 1 }, "b1_unified_noffn", ref1m);
    show({ P8B_B2_NATIVE_V4, { P7D_FFN_SWIGLU, 128, 8, 24, 256, 0,0,0,0,0.0 }, 2048, 128, 8, 16, 3, 528, 1, 1 }, "b2_native_v4 (D_ff=256)", ref1m);
    show({ P8B_B3_SURPRISE_ROUTED, { P7D_FFN_SWIGLU, 128, 8, 24, 228, 0,0,0,0,0.0 }, 2048, 128, 8, 16, 3, 528, 1, 1 }, "b3_surprise_routed (228)", ref1m);

    std::printf("\n=== 126K Passcode Parameter Calibration (V=260, D=64, H=4, target ~126,254) ===\n");
    P7dFfnConfig sw_pc_khl = { P7D_FFN_SWIGLU, 64, 4, 12, 128, 0, 0, 0, 0, 0.0 };
    size_t refpc = p8b_count_params({ P8B_KHL_V3_BASE, sw_pc_khl, 260, 64, 4, 16, 2, 544, 0, 0 });
    show({ P8B_ROPE_BASE, { P7D_FFN_SWIGLU, 64, 4, 0, 156, 0,0,0,0,0.0 }, 260, 64, 4, 16, 2, 544, 0, 0 }, "rope_base", refpc);
    show({ P8B_KHL_V3_BASE, sw_pc_khl, 260, 64, 4, 16, 2, 544, 0, 0 }, "khl_v3_base", refpc);
    show({ P8B_B1_UNIFIED_NOFFN, none, 260, 64, 4, 16, 2, 544, 1, 1 }, "b1_consolidated_lean", refpc);
    show({ P8B_B4_CONSOLIDATED_SURP, none, 260, 64, 4, 16, 2, 544, 1, 1 }, "b4_consolidated_surp", refpc);
    show({ P8B_B1_UNIFIED_NOFFN, none, 260, 64, 4, 29, 2, 544, 1, 1 }, "b1_unified_noffn", refpc);
    show({ P8B_B2_NATIVE_V4, { P7D_FFN_SWIGLU, 64, 4, 12, 128, 0,0,0,0,0.0 }, 260, 64, 4, 16, 2, 544, 1, 1 }, "b2_native_v4 (D_ff=128)", refpc);
    show({ P8B_B3_SURPRISE_ROUTED, { P7D_FFN_SWIGLU, 64, 4, 12, 117, 0,0,0,0,0.0 }, 260, 64, 4, 16, 2, 544, 1, 1 }, "b3_surprise_routed (117)", refpc);

    std::printf("\nTOTAL FAILED: %d\n", bad);
    return bad ? 1 : 0;
}
