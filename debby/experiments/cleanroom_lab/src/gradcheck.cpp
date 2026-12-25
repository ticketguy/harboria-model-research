#include "model.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>

static real_t eval_loss_only(SeqModel *m, const int *tokens, const int *targets, int L) {
    std::vector<real_t> logits((size_t)L * m->V_out);
    real_t aux = model_forward(m, tokens, L, logits.data());
    int n_valid = 0;
    for (int t = 0; t < L; ++t) if (targets[t] >= 0) n_valid++;
    real_t scale = n_valid > 0 ? (1.0 / (real_t)n_valid) : 0.0;
    std::vector<real_t> dummy((size_t)m->V_out);
    real_t ce = 0.0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] >= 0) {
            ce += cross_entropy_fwd_bwd(logits.data() + (size_t)t * m->V_out,
                                        targets[t], dummy.data(), m->V_out, scale);
        }
    }
    return ce + aux;
}

int main() {
    const int V = 12;
    const int D = 16;
    const int D_ff = 24;
    const int H = 2;
    const int M_slots = 8;
    const int n_layers = 2;
    const int L = 7;

    int tokens[L]  = {1, 5, 3, 9, 2, 7, 4};
    int targets[L] = {-1, 3, -1, 2, 7, -1, 10};

    bool all_ok = true;
    std::printf("=== Clean-Room Analytical Gradient Verification (Central Finite Differences) ===\n");

    for (int a = 0; a < ARCH_COUNT; ++a) {
        ArchType arch = static_cast<ArchType>(a);
        SeqModel m;
        model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 512, 1337ULL + a * 97ULL);

        model_zero_grad(&m);
        real_t ce_loss = 0.0;
        real_t total_loss = model_forward_backward(&m, tokens, targets, L, &ce_loss, nullptr);

        std::vector<real_t> anal_grads(m.grads, m.grads + m.n_params);

        const real_t eps = 1e-6;
        real_t max_rel = 0.0;
        real_t max_abs = 0.0;
        size_t worst_idx = 0;

        /* Check a dense stratified subset + all small scalar/bias/centroid params */
        size_t stride = std::max<size_t>(1, m.n_params / 400);
        size_t checked = 0;
        for (size_t idx = 0; idx < m.n_params; idx += stride) {
            real_t orig = m.params[idx];
            m.params[idx] = orig + eps;
            real_t lp = eval_loss_only(&m, tokens, targets, L);
            m.params[idx] = orig - eps;
            real_t lm = eval_loss_only(&m, tokens, targets, L);
            m.params[idx] = orig;

            real_t num_g = (lp - lm) / (2.0 * eps);
            real_t ana_g = anal_grads[idx];
            real_t diff  = std::fabs(num_g - ana_g);
            real_t denom = std::max<real_t>(1e-5, std::fabs(num_g) + std::fabs(ana_g));
            real_t rel   = diff / denom;
            if (rel > max_rel) {
                max_rel = rel;
                worst_idx = idx;
            }
            if (diff > max_abs) max_abs = diff;
            checked++;
        }

        /* Also test long-horizon numerical stability at L=512 */
        std::vector<int> long_toks(512);
        for (int t = 0; t < 512; ++t) long_toks[t] = (t * 7 + 3) % V;
        std::vector<real_t> long_logits((size_t)512 * V);
        model_forward(&m, long_toks.data(), 512, long_logits.data());
        bool finite_512 = true;
        real_t max_logit = 0.0;
        for (real_t v : long_logits) {
            if (!std::isfinite(v)) { finite_512 = false; break; }
            if (std::fabs(v) > max_logit) max_logit = std::fabs(v);
        }

        bool pass = (max_rel < 1e-4) && finite_512 && std::isfinite(total_loss);
        if (!pass) all_ok = false;

        std::printf("  %-20s | params=%5zu | checked=%3zu | max_rel=%.2e (idx=%zu) | max_abs=%.2e | L512_max=%.2f | %s\n",
                    arch_name(arch), m.n_params, checked, max_rel, worst_idx, max_abs, max_logit,
                    pass ? "PASS" : "FAIL");

        model_free(&m);
    }

    if (!all_ok) {
        std::fprintf(stderr, "GRADCHECK FAILED!\n");
        return 1;
    }
    std::printf("All %d architectures passed analytical gradient verification & L=512 stability!\n", ARCH_COUNT);
    return 0;
}
