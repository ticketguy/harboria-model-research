#include "p4_engine.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    std::printf("=== Phase 4 Optimized Engine: Analytical Gradient Verification (Central FD) ===\n");
    const int V = 16, D = 16, D_ff = 24, H = 4, L = 10, n_layers = 2;
    int toks[L] = {1, 5, 3, 9, 2, 7, 4, 11, 6, 13};
    int tgts[L] = {5, 3, 9, 2, 7, 4, 11, 6, 13, 0};

    int all_ok = 1;
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        P4Config cfg = { static_cast<P4Arch>(a), V, D, D_ff, H, n_layers, 32 };
        P4Model m;
        p4_model_init(&m, cfg, 1337ULL + a * 11ULL, 1);

        p4_model_zero_grad(&m);
        p4_forward_backward(&m, toks, tgts, L);

        std::mt19937_64 rng(999ULL + a);
        std::uniform_int_distribution<size_t> dist(0, m.n_params - 1);
        const f32 eps = 2e-3f;
        double max_rel = 0.0, max_abs = 0.0;
        for (int s = 0; s < 160; ++s) {
            size_t idx = dist(rng);
            f32 orig = m.params[idx];
            m.params[idx] = orig + eps;
            double lp = p4_forward(&m, toks, tgts, L, nullptr);
            m.params[idx] = orig - eps;
            double lm = p4_forward(&m, toks, tgts, L, nullptr);
            m.params[idx] = orig;

            double fd = (lp - lm) / (2.0 * (double)eps);
            double ag = (double)m.grads[idx];
            double ad = std::fabs(fd - ag);
            double rd = ad / std::max(1e-3, std::max(std::fabs(fd), std::fabs(ag)));
            if (ad > max_abs) max_abs = ad;
            if (rd > max_rel) max_rel = rd;
        }
        bool ok = (max_rel < 2e-2);
        if (!ok) all_ok = 0;
        std::printf("  %-20s | params=%5zu | max_rel=%.2e | max_abs=%.2e | %s\n",
                    p4_arch_name(cfg.arch), m.n_params, max_rel, max_abs, ok ? "PASS" : "FAIL");
        p4_model_free(&m);
    }

    /* Also print exact 1M-tier parameter-matched configurations */
    std::printf("\n=== 1M-Tier Parameter-Matched Configurations (V=2048, D=128, H=8, 3 Layers) ===\n");
    const int dff_map[3] = { 312, 260, 256 };
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        P4Config cfg = { static_cast<P4Arch>(a), 2048, 128, dff_map[a], 8, 3, 528 };
        std::printf("  %-20s | D=%d D_ff=%d H=%d Lyr=%d | params=%zu (%.3fM)\n",
                    p4_arch_name(cfg.arch), cfg.D, cfg.D_ff, cfg.H, cfg.n_layers,
                    p4_count_params(cfg), (double)p4_count_params(cfg) / 1e6);
    }
    return all_ok ? 0 : 1;
}
