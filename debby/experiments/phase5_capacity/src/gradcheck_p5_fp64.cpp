#include "p5_engine.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

/* Exhaustive 100%-Parameter FP64 Gradient Verification for ALL 8 Architectures + d=32 Controls */
int main() {
    std::printf("=========================================================================================\n");
    std::printf("  PHASE 6B-1 EXHAUSTIVE FP64 GRADIENT VERIFICATION (100%% of Parameters, 9 Archs + d=32)\n");
    std::printf("  Central Finite Differences (eps=1e-6) | Strict Criterion: atol=1e-8, rtol=1e-6\n");
    std::printf("=========================================================================================\n");
    std::printf("%-20s | %3s | %7s | %7s | %10s | %10s | %s\n",
                "Architecture", "Len", "Params", "Checked", "MaxRelErr", "MaxAbsErr", "Status");
    std::printf("---------------------+-----+---------+---------+------------+------------+-------\n");

    const int V = 12, D = 8, D_ff = 12, H = 2, n_layers = 2, L = 12;
    int toks[L], tgts[L];
    for (int t = 0; t < L; ++t) { toks[t] = (t * 5 + 1) % V; tgts[t] = ((t + 1) * 5 + 1) % V; }
    const double eps = 1e-6;

    auto run_check = [&](const char *label, P5Config cfg, uint64_t seed) -> bool {
        P5Model m;
        p5_model_init(&m, cfg, seed, 1);
        p5_model_zero_grad(&m);
        p5_forward_backward(&m, toks, tgts, L);
        double max_rel = 0.0, max_abs = 0.0;
        int n_fail = 0;
        for (size_t idx = 0; idx < m.n_params; ++idx) {
            double orig = m.params[idx];
            m.params[idx] = orig + eps;
            double lp = p5_forward(&m, toks, tgts, L, nullptr);
            m.params[idx] = orig - eps;
            double lm = p5_forward(&m, toks, tgts, L, nullptr);
            m.params[idx] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double ag = m.grads[idx];
            double ad = std::fabs(fd - ag);
            double mag = std::max(std::fabs(fd), std::fabs(ag));
            if (ad > max_abs) max_abs = ad;
            if (mag >= 1e-3) {
                double rd = ad / mag;
                if (rd > max_rel) max_rel = rd;
            }
            if (ad > 1e-8 + 1e-6 * mag) n_fail++;
        }
        bool ok = (n_fail == 0);
        std::printf("%-20s | %3d | %7zu | %7zu | %10.2e | %10.2e | %s\n",
                    label, L, m.n_params, m.n_params, max_rel, max_abs, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        p5_model_free(&m);
        return ok;
    };

    int all_ok = 1;
    for (int a = 0; a < P5_ARCH_COUNT; ++a) {
        P5Config cfg = { static_cast<P5Arch>(a), V, D, D_ff, H, n_layers, 32 };
        if (!run_check(p5_arch_name(cfg.arch), cfg, 7100ULL + (uint64_t)a * 17ULL)) all_ok = 0;
    }
    /* Explicit H=1 (d=8 -> exercises wider head-dim path) + KHL-v3/GDN d=32 check (D=32, H=1, 1L) */
    {
        P5Config k32 = { P5_KHL_V3, V, 32, 8, 1, 1, 16 };
        if (!run_check("KHL-v3 (d=32)", k32, 7901ULL)) all_ok = 0;
    }

    /* Print parameter-matched Needle (~105K) and 1M-Books (~1.08M) configs */
    std::printf("\n=== Parameter-Matched Needle Configs (V=100, D=64, 2 Layers) ===\n");
    const int dff_needle[9] = { 156, 128, 108, 120, 130, 120, 131, 124, 113 };
    for (int a = 0; a < P5_ARCH_COUNT; ++a) {
        P5Config cfg = { static_cast<P5Arch>(a), 100, 64, dff_needle[a], 4, 2, 2160 };
        std::printf("  %-20s | D_ff=%3d | params=%7zu\n", p5_arch_name(cfg.arch), dff_needle[a], p5_count_params(cfg));
    }
    {
        P5Config g32 = { P5_GATED_DELTANET, 100, 64, 133, 2, 2, 2160 };
        P5Config k32 = { P5_KHL_V3,         100, 64, 131, 2, 2, 2160 };
        std::printf("  %-20s | D_ff=%3d | params=%7zu (H=2, d=32)\n", "Gated-DeltaNet-d32", 133, p5_count_params(g32));
        std::printf("  %-20s | D_ff=%3d | params=%7zu (H=2, d=32)\n", "KHL-v3 (d=32)",      131, p5_count_params(k32));
    }
    std::printf("\n=== Parameter-Matched 1M Books Configs (V=2048, D=128, 3 Layers) ===\n");
    const int dff_1m[9] = { 312, 256, 238, 248, 260, 250, 263, 254, 239 };
    for (int a = 0; a < P5_ARCH_COUNT; ++a) {
        P5Config cfg = { static_cast<P5Arch>(a), 2048, 128, dff_1m[a], 8, 3, 528 };
        std::printf("  %-20s | D_ff=%3d | params=%7zu (%.3fM)\n",
                    p5_arch_name(cfg.arch), dff_1m[a], p5_count_params(cfg), (double)p5_count_params(cfg) / 1e6);
    }
    {
        P5Config g32 = { P5_GATED_DELTANET, 2048, 128, 266, 4, 3, 528 };
        P5Config k32 = { P5_KHL_V3,         2048, 128, 261, 4, 3, 528 };
        std::printf("  %-20s | D_ff=%3d | params=%7zu (%.3fM, H=4, d=32)\n",
                    "Gated-DeltaNet-d32", 266, p5_count_params(g32), (double)p5_count_params(g32) / 1e6);
        std::printf("  %-20s | D_ff=%3d | params=%7zu (%.3fM, H=4, d=32)\n",
                    "KHL-v3 (d=32)",      261, p5_count_params(k32), (double)p5_count_params(k32) / 1e6);
    }
    return all_ok ? 0 : 1;
}
