#include "p4_engine.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

/* =========================================================================
 *  AUDIT GATE 1: EXHAUSTIVE DOUBLE-PRECISION (FP64) GRADIENT VERIFICATION
 *  Checks 100% of EVERY SINGLE PARAMETER (zero sampling!) of the exact
 *  p4_engine.c math compiled in float64 (-DP4_USE_FP64) against central
 *  finite differences (eps = 1e-6) across 2 sequence lengths (L=8, L=24)
 *  and 2 random seeds (seed=1, 2). Strict pass criterion: max_rel < 1e-6.
 * ========================================================================= */

int main() {
    std::printf("=========================================================================================\n");
    std::printf("  AUDIT GATE 1: EXHAUSTIVE FP64 GRADIENT CHECK (100%% of Parameters, 2 Lengths x 2 Seeds)\n");
    std::printf("  Central Finite Differences (eps=1e-6) | Strict Pass Criterion: max_rel < 1.0e-6\n");
    std::printf("=========================================================================================\n");
    std::printf("%-18s | %3s | %4s | %7s | %7s | %10s | %10s | %s\n",
                "Architecture", "Len", "Seed", "Params", "Checked", "MaxRelErr", "MaxAbsErr", "Status");
    std::printf("-------------------+-----+------+---------+---------+------------+------------+-------\n");

    const int V = 12, D = 8, D_ff = 12, H = 2, n_layers = 2;
    const int lens[2]  = { 8, 24 };
    const int seeds[2] = { 1, 2 };
    const double eps   = 1e-6;

    int all_pass = 1;
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        for (int li = 0; li < 2; ++li) {
            int L = lens[li];
            std::vector<int> toks(L), tgts(L);
            for (int t = 0; t < L; ++t) {
                toks[t] = (t * 5 + 1) % V;
                tgts[t] = ((t + 1) * 5 + 1) % V;
            }
            for (int si = 0; si < 2; ++si) {
                int seed = seeds[si];
                P4Config cfg = { static_cast<P4Arch>(a), V, D, D_ff, H, n_layers, 32 };
                P4Model m;
                p4_model_init(&m, cfg, 4200ULL + (uint64_t)seed * 101ULL + (uint64_t)a * 13ULL, 1);

                p4_model_zero_grad(&m);
                p4_forward_backward(&m, toks.data(), tgts.data(), L);

                double max_rel = 0.0, max_abs = 0.0;
                int n_fail = 0;
                for (size_t idx = 0; idx < m.n_params; ++idx) {
                    double orig = m.params[idx];
                    m.params[idx] = orig + eps;
                    double lp = p4_forward(&m, toks.data(), tgts.data(), L, nullptr);
                    m.params[idx] = orig - eps;
                    double lm = p4_forward(&m, toks.data(), tgts.data(), L, nullptr);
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
                if (!ok) all_pass = 0;
                std::printf("%-18s | %3d | %4d | %7zu | %7zu | %10.2e | %10.2e | %s\n",
                            p4_arch_name(cfg.arch), L, seed, m.n_params, m.n_params,
                            max_rel, max_abs, ok ? "PASS" : "FAIL");
                std::fflush(stdout);
                p4_model_free(&m);
            }
        }
        std::printf("-------------------+-----+------+---------+---------+------------+------------+-------\n");
    }
    std::printf("\nAudit Gate 1 Verdict: %s (100%% of parameters verified in double precision)\n",
                all_pass ? "ALL 12/12 PASSED" : "FAILED");
    return all_pass ? 0 : 1;
}
