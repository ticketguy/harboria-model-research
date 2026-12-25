#include "phase3_engine.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

int main() {
    const int V = 16, D = 16, D_ff = 24, H = 2, n_layers = 2, L = 8;
    int tokens[L]  = {1, 5, 3, 9, 2, 7, 4, 11};
    int targets[L] = {5, 3, 9, 2, 7, 4, 11, 6};

    std::printf("=== Phase 3 Float32 Engine: Gradient & Incremental Decode Verification ===\n");
    bool all_ok = true;

    for (int a = 0; a < P3_ARCH_COUNT; ++a) {
        P3Config cfg = { static_cast<P3Arch>(a), V, D, D_ff, H, n_layers, 512 };
        P3Model m;
        p3_model_init(&m, cfg, 1337ULL + a * 73ULL, 1);

        /* 1. Gradient verification (float32 central finite differences, eps=2e-3) */
        p3_model_zero_grad(&m);
        double loss0 = p3_forward_backward(&m, tokens, targets, L);
        std::vector<f32> anal(m.grads, m.grads + m.n_params);

        const f32 eps = 2e-3f;
        double max_rel = 0.0, max_abs = 0.0;
        size_t stride = std::max<size_t>(1, m.n_params / 250);
        for (size_t idx = 0; idx < m.n_params; idx += stride) {
            f32 orig = m.params[idx];
            m.params[idx] = orig + eps;
            double lp = p3_forward(&m, tokens, targets, L, nullptr);
            m.params[idx] = orig - eps;
            double lm = p3_forward(&m, tokens, targets, L, nullptr);
            m.params[idx] = orig;

            double num_g = (lp - lm) / (2.0 * (double)eps);
            double ana_g = (double)anal[idx];
            double diff  = std::fabs(num_g - ana_g);
            double rel   = diff / std::max(1e-2, std::fabs(num_g) + std::fabs(ana_g));
            if (rel > max_rel) max_rel = rel;
            if (diff > max_abs) max_abs = diff;
        }

        /* 2. Full-sequence forward vs Incremental single-token decode equivalence */
        std::vector<f32> full_logits((size_t)L * V);
        p3_forward(&m, tokens, nullptr, L, full_logits.data());

        P3DecodeState st;
        p3_decode_state_init(&st, &m, 512);
        std::vector<f32> step_logits(V);
        double max_dec_diff = 0.0;
        for (int t = 0; t < L; ++t) {
            p3_decode_step(&m, &st, tokens[t], step_logits.data());
            for (int v = 0; v < V; ++v) {
                double d = std::fabs((double)step_logits[v] - (double)full_logits[(size_t)t * V + v]);
                if (d > max_dec_diff) max_dec_diff = d;
            }
        }
        p3_decode_state_free(&st);

        bool pass = std::isfinite(loss0) && (max_rel < 2e-2) && (max_dec_diff < 1e-4);
        if (!pass) all_ok = false;

        std::printf("  %-20s | params=%5zu | grad_rel=%.2e | grad_abs=%.2e | dec_diff=%.2e | %s\n",
                    p3_arch_name(cfg.arch), m.n_params, max_rel, max_abs, max_dec_diff,
                    pass ? "PASS" : "FAIL");
        p3_model_free(&m);
    }

    if (!all_ok) { std::fprintf(stderr, "PHASE 3 VERIFICATION FAILED!\n"); return 1; }
    std::printf("All %d Phase 3 engines passed gradient & incremental-decode verification!\n", P3_ARCH_COUNT);
    return 0;
}
