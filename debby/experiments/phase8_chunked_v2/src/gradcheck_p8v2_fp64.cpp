#include "p8v2.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int check_variant(P8v2Variant v) {
    P8v2Config cfg = p8v2_cfg_mini(v);
    P8v2Model m;
    p8v2_model_init(&m, cfg, 5252ULL + (uint64_t)v * 113ULL, 1);

    const int L = 6;
    const int tokens[L]  = { 1, 5, 2, 9, 4, 7 };
    const int targets[L] = { 5, 2, 9, 4, 7, 3 };

    /* Small deterministic perturbation to avoid |x| == 0 kink */
    for (size_t i = 0; i < m.n_params; ++i) {
        m.params[i] += 0.013 * std::sin((double)i * 0.371 + 0.19);
    }

    p8v2_model_zero_grad(&m);
    (void)p8v2_forward_backward(&m, tokens, targets, L);
    std::vector<double> ag(m.n_params);
    for (size_t i = 0; i < m.n_params; ++i) ag[i] = (double)m.grads[i];

    const double eps = 1e-6;
    const double rtol = 1e-5;
    const double atol = 1e-7;
    size_t failed = 0;
    double max_abs = 0.0;
    size_t worst_idx = 0;

    for (size_t i = 0; i < m.n_params; ++i) {
        double orig = (double)m.params[i];
        m.params[i] = (f32)(orig + eps);
        double lp = p8v2_forward(&m, tokens, targets, L, nullptr);
        m.params[i] = (f32)(orig - eps);
        double lm = p8v2_forward(&m, tokens, targets, L, nullptr);
        m.params[i] = (f32)orig;

        double ng = (lp - lm) / (2.0 * eps);
        double ad = std::fabs(ag[i] - ng);
        double den = std::fmax(1.0, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        if (ad > max_abs) { max_abs = ad; worst_idx = i; }
        if (ad > atol + rtol * den) {
            failed++;
            if (failed <= 5) {
                std::printf("  [FAIL] %s idx=%zu analytic=%.9e numeric=%.9e diff=%.3e\n",
                            p8v2_variant_name(v), i, ag[i], ng, ad);
            }
        }
    }

    std::printf("[%-18s] checked=%zu norm_p=%zu ffn_p=%zu act_p=%zu max_abs=%.3e worst=%zu failed=%zu -> %s\n",
                p8v2_variant_name(v), m.n_params, m.norm_params_total,
                p8v2_ffn_param_count(cfg.ffn), p8v2_ffn_active_param_count(cfg.ffn),
                max_abs, worst_idx, failed, (failed == 0) ? "PASS" : "FAIL");
    p8v2_model_free(&m);
    return (failed == 0) ? 0 : 1;
}

int main() {
    std::printf("=== Phase 8 Chunked V2 (Parallel D2 + Merged D1+D2): Exhaustive FP64 Gradcheck ===\n");
    int tot_fail = 0;
    for (int i = 0; i < P8V2_VARIANT_COUNT; ++i) {
        tot_fail += check_variant((P8v2Variant)i);
    }
    std::printf("TOTAL FAILED: %d\n", tot_fail);
    return (tot_fail == 0) ? 0 : 1;
}
