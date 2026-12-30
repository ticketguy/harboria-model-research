#include "p8c_chunk.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int check_variant(P8cVariant v) {
    P8cConfig cfg = p8c_cfg_mini(v);
    P8cModel m;
    p8c_model_init(&m, cfg, 4242ULL + (uint64_t)v * 97ULL, 1);

    const int L = 6;
    const int tokens[L]  = { 1, 5, 2, 9, 4, 7 };
    const int targets[L] = { 5, 2, 9, 4, 7, 3 };

    /* Small deterministic perturbation so |x| stays away from zero subgradient kink */
    for (size_t i = 0; i < m.n_params; ++i) {
        m.params[i] += 0.013 * std::sin((double)i * 0.371 + 0.19);
    }

    p8c_model_zero_grad(&m);
    (void)p8c_forward_backward(&m, tokens, targets, L);
    std::vector<double> ag(m.n_params);
    for (size_t i = 0; i < m.n_params; ++i) ag[i] = (double)m.grads[i];

    const double eps = 1e-6;
    const double rtol = 1e-5;
    const double atol = 1e-7;
    size_t failed = 0;
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst_idx = 0;

    for (size_t i = 0; i < m.n_params; ++i) {
        double orig = (double)m.params[i];
        m.params[i] = (f32)(orig + eps);
        double lp = p8c_forward(&m, tokens, targets, L, nullptr);
        m.params[i] = (f32)(orig - eps);
        double lm = p8c_forward(&m, tokens, targets, L, nullptr);
        m.params[i] = (f32)orig;

        double ng = (lp - lm) / (2.0 * eps);
        double ad = std::fabs(ag[i] - ng);
        double den = std::fmax(1.0, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        double rel = (std::fabs(ag[i] - ng)) / std::fmax(1e-12, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        if (ad > max_abs) { max_abs = ad; worst_idx = i; }
        if (ad > atol + rtol * den) {
            if (rel > max_rel) max_rel = rel;
            failed++;
            if (failed <= 5) {
                std::printf("  [FAIL] %s idx=%zu analytic=%.9e numeric=%.9e diff=%.3e\n",
                            p8c_variant_name(v), i, ag[i], ng, ad);
            }
        }
    }

    std::printf("[%-23s] checked=%zu norm_p=%zu max_abs=%.3e worst=%zu failed=%zu -> %s\n",
                p8c_variant_name(v), m.n_params, m.norm_params_total, max_abs, worst_idx, failed,
                (failed == 0) ? "PASS" : "FAIL");
    p8c_model_free(&m);
    return (failed == 0) ? 0 : 1;
}

int main() {
    std::printf("=== Phase 8 Chunked FFN + Cross-Coordinator + Sieve: Exhaustive FP64 Gradcheck ===\n");
    int tot_fail = 0;
    for (int i = 0; i < P8C_VARIANT_COUNT; ++i) {
        tot_fail += check_variant((P8cVariant)i);
    }
    std::printf("TOTAL FAILED: %d\n", tot_fail);
    return (tot_fail == 0) ? 0 : 1;
}
