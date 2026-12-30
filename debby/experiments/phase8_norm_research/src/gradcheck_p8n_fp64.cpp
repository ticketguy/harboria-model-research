#include "p8n_norm.h"

#include <cmath>
#include <cstdio>
#include <vector>

static double check_min_abs_norm_in(const P8nModel *m, int L) {
    /* Diagnostic check: verify random activations inside N1/N2 do not hit |x|==0 kink */
    int D = m->cfg.D;
    size_t per_l = 6 * (size_t)L * D + 6 * (size_t)L + 2;
    double mn = 1e30;
    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const f32 *base = m->act_buf + (size_t)l * per_l;
        const f32 *x0 = base;
        const f32 *x0m = base + 3 * (size_t)L * D + 3 * (size_t)L + 1;
        for (size_t i = 0; i < (size_t)L * D; ++i) {
            double a = std::fabs((double)x0[i]);
            double b = std::fabs((double)x0m[i]);
            if (a < mn) mn = a;
            if (b < mn) mn = b;
        }
    }
    const f32 *xf = m->act_buf + (size_t)m->cfg.n_layers * per_l;
    for (size_t i = 0; i < (size_t)L * D; ++i) {
        double a = std::fabs((double)xf[i]);
        if (a < mn) mn = a;
    }
    return mn;
}

static int check_mode(P8nMode mode, double eps = 1e-6, double rtol = 1e-5, double atol = 1e-7) {
    P8nConfig cfg = { mode, 24, 16, 24, 2, 2, 12 };
    P8nModel m;
    p8n_model_init(&m, cfg, 777ULL + (uint64_t)mode * 13ULL, 1);

    int L = 6;
    std::vector<int> tok(L), tgt(L);
    for (int t = 0; t < L; ++t) {
        tok[t] = (t * 5 + 1) % cfg.V;
        tgt[t] = (t >= 1) ? ((t * 3 + 2) % cfg.V) : -1;
    }

    p8n_model_zero_grad(&m);
    p8n_forward_backward(&m, tok.data(), tgt.data(), L);
    double min_x = p8n_is_sphere(mode) ? -1.0 : check_min_abs_norm_in(&m, L);

    std::vector<double> ag(m.n_params);
    for (size_t i = 0; i < m.n_params; ++i) ag[i] = (double)m.grads[i];

    double mr = 0.0, ma = 0.0;
    size_t wi = 0;
    int fails = 0;
    for (size_t i = 0; i < m.n_params; ++i) {
        f32 o = m.params[i];
        m.params[i] = o + (f32)eps;
        double lp = p8n_forward(&m, tok.data(), tgt.data(), L, nullptr);
        m.params[i] = o - (f32)eps;
        double lm = p8n_forward(&m, tok.data(), tgt.data(), L, nullptr);
        m.params[i] = o;
        double ng = (lp - lm) / (2.0 * eps);
        double ae = std::fabs(ag[i] - ng);
        double re = ae / std::fmax(1e-8, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        if (ae > ma) ma = ae;
        if (ae > atol && re > mr) { mr = re; wi = i; }
        if (ae > atol && re > rtol) fails++;
    }

    if (min_x >= 0.0) {
        std::printf("%-20s | params=%5zu | max_rel=%.3e | max_abs=%.3e | worst=%5zu | min|x|=%.3e | %s\n",
                    p8n_mode_name(mode), m.n_params, mr, ma, wi, min_x, fails == 0 ? "PASS" : "FAIL");
    } else {
        std::printf("%-20s | params=%5zu | max_rel=%.3e | max_abs=%.3e | worst=%5zu | min|x|=   n/a   | %s\n",
                    p8n_mode_name(mode), m.n_params, mr, ma, wi, fails == 0 ? "PASS" : "FAIL");
    }
    p8n_model_free(&m);
    return fails == 0 ? 0 : 1;
}

static int check_standalone_ema_edge(double eps = 1e-6, double rtol = 1e-5, double atol = 1e-7) {
    /* Also verify standalone N4 BPTT across L=10 with extreme rho ~ 0.98 and varying magnitudes */
    int L = 10, D = 8;
    std::vector<f32> X((size_t)L * D), dY((size_t)L * D), dX((size_t)L * D, 0);
    std::vector<f32> Y((size_t)L * D), cache((size_t)(3 * L + 1));
    f32 p[2] = { 1.15, 3.89 }; /* rho ~ 0.98 */
    f32 dp[2] = { 0, 0 };
    for (int t = 0; t < L; ++t) {
        double sc = (t % 3 == 0) ? 2.5 : ((t % 3 == 1) ? 0.3 : 1.0);
        for (int i = 0; i < D; ++i) {
            X[(size_t)t * D + i] = sc * std::sin(0.7 * (t * D + i) + 0.25);
            dY[(size_t)t * D + i] = std::cos(0.31 * (t * D + i) - 0.1);
        }
    }
    auto loss_fn = [&](const std::vector<f32> &Xv, const f32 *pv) {
        std::vector<f32> ytmp((size_t)L * D), ctmp((size_t)(3 * L + 1));
        p8n_norm_fwd_kernel(P8N_EMA_ONLINE_NORM, Xv.data(), pv, ytmp.data(), ctmp.data(), L, D);
        double s = 0.0;
        for (size_t i = 0; i < (size_t)L * D; ++i) s += ytmp[i] * dY[i];
        return s;
    };
    p8n_norm_fwd_kernel(P8N_EMA_ONLINE_NORM, X.data(), p, Y.data(), cache.data(), L, D);
    p8n_norm_bwd_kernel(P8N_EMA_ONLINE_NORM, X.data(), p, cache.data(), dY.data(), dX.data(), dp, L, D);

    double mr = 0.0;
    int fails = 0;
    for (int k = 0; k < 2; ++k) {
        f32 o = p[k];
        p[k] = o + eps; double lp = loss_fn(X, p);
        p[k] = o - eps; double lm = loss_fn(X, p);
        p[k] = o;
        double ng = (lp - lm) / (2.0 * eps), ae = std::fabs(dp[k] - ng);
        double re = ae / std::fmax(1e-8, std::fmax(std::fabs(dp[k]), std::fabs(ng)));
        if (ae > atol && re > mr) mr = re;
        if (ae > atol && re > rtol) fails++;
    }
    for (size_t i = 0; i < (size_t)L * D; ++i) {
        f32 o = X[i];
        X[i] = o + eps; double lp = loss_fn(X, p);
        X[i] = o - eps; double lm = loss_fn(X, p);
        X[i] = o;
        double ng = (lp - lm) / (2.0 * eps), ae = std::fabs(dX[i] - ng);
        double re = ae / std::fmax(1e-8, std::fmax(std::fabs(dX[i]), std::fabs(ng)));
        if (ae > atol && re > mr) mr = re;
        if (ae > atol && re > rtol) fails++;
    }
    std::printf("%-20s | params=%5d | max_rel=%.3e | L=10 rho=0.98 edge       | %s\n",
                "N4_ema_edge_check", 2 + L * D, mr, fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

int main() {
    std::printf("==============================================================================================\n");
    std::printf("  PHASE 8 NORM RESEARCH FP64 GRADCHECK (100%% of Parameters, eps=1e-6, rtol=1e-5, atol=1e-7)\n");
    std::printf("==============================================================================================\n");
    int bad = 0;
    for (int mode = 0; mode < P8N_MODE_COUNT; ++mode) {
        bad += check_mode((P8nMode)mode);
    }
    bad += check_standalone_ema_edge();
    std::printf("\nTOTAL FAILED: %d\n", bad);
    return bad ? 1 : 0;
}
