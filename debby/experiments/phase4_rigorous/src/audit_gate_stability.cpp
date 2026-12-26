#include "p4_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/* =========================================================================
 *  AUDIT GATE 2: 16,384-STEP RECURRENT NUMERICAL STABILITY & EIGENVALUE AUDIT
 *  Runs KHL-v3 (1M-tier config: D=128, H=8, d=16, 3L) for 16,384 continuous
 *  float32 recurrent steps on real unseen Project Gutenberg book tokens.
 *  Compares BOTH:
 *    - Raw un-symmetrized path (exact batched recurrence math, no 0.5*(P+P^T))
 *    - Symmetrized decode path (with explicit 0.5*(P+P^T) hygiene)
 *  Records: ||S||_F, ||P||_F, max|P_ij - P_ji|, lambda_min(P), condition
 *  number kappa(P), and NaN/Inf counts at t = 256, 1K, 4K, 8K, 16K!
 * ========================================================================= */

static inline f32 sig_f(f32 x) {
    if (x >= 0.0f) { f32 z = expf(-x); return 1.0f / (1.0f + z); }
    f32 z = expf(x); return z / (1.0f + z);
}
static inline f32 sp_f(f32 x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}
static inline f32 silu_f(f32 x) { return x * sig_f(x); }

/* Exact Jacobi symmetric eigensolver for small d x d matrix (d=16) in float64 */
static void jacobi_eigs(const f32 *P_in, int d, double &lam_min, double &lam_max) {
    double A[32][32];
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j)
            A[i][j] = 0.5 * ((double)P_in[i * d + j] + (double)P_in[j * d + i]);

    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < d; ++p)
            for (int q = p + 1; q < d; ++q) off += A[p][q] * A[p][q];
        if (off < 1e-24) break;
        for (int p = 0; p < d; ++p) {
            for (int q = p + 1; q < d; ++q) {
                double apq = A[p][q];
                if (std::fabs(apq) < 1e-15) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < d; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
            }
        }
    }
    lam_min = A[0][0];
    lam_max = A[0][0];
    for (int i = 1; i < d; ++i) {
        if (A[i][i] < lam_min) lam_min = A[i][i];
        if (A[i][i] > lam_max) lam_max = A[i][i];
    }
}

static void matvec(const f32 *W, const f32 *x, const f32 *b, f32 *y, int M, int K) {
    for (int m = 0; m < M; ++m) {
        const f32 *r = W + (size_t)m * K;
        f32 acc = b ? b[m] : 0.0f;
        for (int k = 0; k < K; ++k) acc += r[k] * x[k];
        y[m] = acc;
    }
}

static void run_stability_mode(const P4Model *m, const std::vector<uint16_t> &toks,
                               int total_steps, bool do_symmetrize, const char *label) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, d = D / H, dd = d * d, C = D / 2;
    int nL = m->cfg.n_layers;

    std::vector<f32> c_st((size_t)nL * D, 0.0f);
    std::vector<f32> S_st((size_t)nL * H * dd, 0.0f);
    std::vector<f32> P_st((size_t)nL * H * dd, 0.0f);
    std::vector<f32> lr_st((size_t)nL * C, 0.0f), li_st((size_t)nL * C, 0.0f);

    for (int l = 0; l < nL; ++l) {
        for (int h = 0; h < H; ++h) {
            f32 s0 = m->layers[l].scalars[1 + h];
            f32 *Sh = S_st.data() + ((size_t)l * H + h) * dd;
            f32 *Ph = P_st.data() + ((size_t)l * H + h) * dd;
            for (int i = 0; i < d; ++i) { Sh[i * d + i] = s0; Ph[i * d + i] = 1.0f; }
        }
    }

    std::vector<f32> x(D), xn(D), q0(D), k0(D), v(D), mv(D), q(D), k(D), o(D), y(D);
    std::vector<f32> ffg(D_ff), ffu(D_ff), ffh(D_ff), g1(H), g2(H), g3(H), g4(H);
    const int checkpoints[5] = { 256, 1024, 4096, 8192, 16384 };
    int cp_idx = 0;
    long long nan_count = 0;

    std::printf("\n--- Mode: %s ---\n", label);
    std::printf("%6s | %9s | %9s | %11s | %11s | %10s | %7s\n",
                "Step", "Max||S||F", "Max||P||F", "MaxSymErr", "MinEig(P)", "MaxCond(P)", "NaN/Inf");
    std::printf("-------+-----------+-----------+-------------+-------------+------------+--------\n");

    for (int t = 1; t <= total_steps; ++t) {
        int tok = (int)toks[(size_t)(t - 1) % toks.size()];
        memcpy(x.data(), m->emb + (size_t)tok * D, (size_t)D * sizeof(f32));

        for (int l = 0; l < nL; ++l) {
            const P4Layer *ly = &m->layers[l];
            f32 ss = 0.0f;
            for (int i = 0; i < D; ++i) ss += x[i] * x[i];
            f32 ir = 1.0f / sqrtf(ss / (f32)D + 1e-5f);
            for (int i = 0; i < D; ++i) xn[i] = x[i] * ir * ly->gamma1[i];

            f32 *cs = c_st.data() + (size_t)l * D;
            matvec(ly->W_bind, cs, nullptr, mv.data(), D, D);
            for (int i = 0; i < D; ++i) mv[i] = tanhf(mv[i]);
            f32 rho_c = sig_f(ly->scalars[0]);
            for (int i = 0; i < D; ++i) cs[i] = rho_c * cs[i] + (1.0f - rho_c) * xn[i];

            matvec(ly->Wq, xn.data(), nullptr, q0.data(), D, D);
            matvec(ly->Wk, xn.data(), nullptr, k0.data(), D, D);
            matvec(ly->Wv, xn.data(), nullptr, v.data(),  D, D);

            auto bind_n = [&](const f32 *v0, f32 *vo) {
                f32 vt[256];
                for (int i = 0; i < D; ++i) {
                    int ip = (i + 1 == D) ? 0 : (i + 1);
                    vt[i] = v0[i] * (1.0f + mv[i]) + v0[ip] * mv[i];
                }
                for (int h = 0; h < H; ++h) {
                    f32 s2 = 0.0f;
                    for (int i = 0; i < d; ++i) s2 += vt[h * d + i] * vt[h * d + i];
                    f32 inv = 1.0f / sqrtf(s2 + 1e-5f);
                    for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * inv;
                }
            };
            bind_n(q0.data(), q.data());
            bind_n(k0.data(), k.data());

            matvec(ly->W_g1, xn.data(), ly->b_g1, g1.data(), H, D);
            matvec(ly->W_g2, xn.data(), ly->b_g2, g2.data(), H, D);
            matvec(ly->W_g3, xn.data(), ly->b_g3, g3.data(), H, D);
            matvec(ly->W_g4, xn.data(), ly->b_g4, g4.data(), H, D);

            for (int h = 0; h < H; ++h) {
                f32 lt = sig_f(g1[h]), wt = sig_f(g2[h]);
                f32 gt = sig_f(g3[h]), tt = 2.0f * sig_f(g4[h]);
                f32 *Sh = S_st.data() + ((size_t)l * H + h) * dd;
                f32 *Ph = P_st.data() + ((size_t)l * H + h) * dd;
                const f32 *kh = k.data() + h * d, *qh = q.data() + h * d, *vh = v.data() + h * d;
                f32 *oh = o.data() + h * d;

                f32 u_loc[32], p_loc[32], qs_loc[32], z_loc[32];
                f32 alpha = 0.0f;
                for (int i = 0; i < d; ++i) {
                    f32 ua = 0.0f, pa = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 ptv = lt * Ph[i * d + j] + (i == j ? (1.0f - lt) : 0.0f);
                        Ph[i * d + j] = ptv;
                        ua += ptv * kh[j];
                        pa += Sh[i * d + j] * kh[j];
                    }
                    u_loc[i] = ua; p_loc[i] = pa; alpha += kh[i] * ua;
                }
                f32 et = wt / (1.0f + wt * alpha);
                for (int i = 0; i < d; ++i) {
                    f32 e_et = (vh[i] - gt * p_loc[i]) * et;
                    f32 u_et = u_loc[i] * et;
                    f32 qsa = 0.0f, za = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 smv = gt * Sh[i * d + j] + e_et * u_loc[j];
                        f32 pmv = Ph[i * d + j] - u_et * u_loc[j];
                        Sh[i * d + j] = smv; Ph[i * d + j] = pmv;
                        qsa += smv * kh[j]; za += pmv * kh[j];
                    }
                    qs_loc[i] = qsa; z_loc[i] = za;
                }
                f32 zeta = 0.0f;
                for (int i = 0; i < d; ++i) zeta += kh[i] * z_loc[i];
                f32 t2z = tt * tt * zeta;
                for (int i = 0; i < d; ++i) {
                    f32 oa = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 scv = Sh[i * d + j] - tt * qs_loc[i] * kh[j];
                        f32 pcv = Ph[i * d + j] - tt * (z_loc[i] * kh[j] + kh[i] * z_loc[j])
                                                + t2z * kh[i] * kh[j];
                        Sh[i * d + j] = scv; Ph[i * d + j] = pcv;
                        oa += scv * qh[j];
                        if (!std::isfinite(scv) || !std::isfinite(pcv)) nan_count++;
                    }
                    oh[i] = oa;
                }
                if (do_symmetrize) {
                    for (int i = 0; i < d; ++i) {
                        for (int j = i + 1; j < d; ++j) {
                            f32 avg = 0.5f * (Ph[i * d + j] + Ph[j * d + i]);
                            Ph[i * d + j] = avg; Ph[j * d + i] = avg;
                        }
                    }
                }
            }
            const f32 *la = ly->scalars + 1 + H, *lw = la + C, *lm = lw + C;
            f32 *lr = lr_st.data() + (size_t)l * C, *li = li_st.data() + (size_t)l * C;
            for (int ci = 0; ci < C; ++ci) {
                f32 r = expf(-(sp_f(la[ci]) + 1e-4f));
                f32 ar = r * cosf(lw[ci]), ai = r * sinf(lw[ci]), bs = 1.0f - r;
                f32 nr = ar * lr[ci] - ai * li[ci] + bs * xn[2 * ci];
                f32 ni = ai * lr[ci] + ar * li[ci] + bs * xn[2 * ci + 1];
                lr[ci] = nr; li[ci] = ni;
                o[2 * ci] += lm[ci] * nr; o[2 * ci + 1] += lm[ci] * ni;
            }
            matvec(ly->Wo, o.data(), nullptr, y.data(), D, D);
            for (int i = 0; i < D; ++i) x[i] += y[i];

            ss = 0.0f;
            for (int i = 0; i < D; ++i) ss += x[i] * x[i];
            ir = 1.0f / sqrtf(ss / (f32)D + 1e-5f);
            for (int i = 0; i < D; ++i) xn[i] = x[i] * ir * ly->gamma2[i];
            matvec(ly->W_gate, xn.data(), nullptr, ffg.data(), D_ff, D);
            matvec(ly->W_up,   xn.data(), nullptr, ffu.data(), D_ff, D);
            for (int i = 0; i < D_ff; ++i) ffh[i] = silu_f(ffg[i]) * ffu[i];
            matvec(ly->W_down, ffh.data(), nullptr, y.data(), D, D_ff);
            for (int i = 0; i < D; ++i) x[i] += y[i];
        }

        if (cp_idx < 5 && t == checkpoints[cp_idx]) {
            double max_s = 0.0, max_p = 0.0, max_sym = 0.0, min_eig = 1e9, max_cond = 0.0;
            for (int l = 0; l < nL; ++l) {
                for (int h = 0; h < H; ++h) {
                    const f32 *Sh = S_st.data() + ((size_t)l * H + h) * dd;
                    const f32 *Ph = P_st.data() + ((size_t)l * H + h) * dd;
                    double sn = 0.0, pn = 0.0;
                    for (int i = 0; i < dd; ++i) { sn += (double)Sh[i] * Sh[i]; pn += (double)Ph[i] * Ph[i]; }
                    sn = std::sqrt(sn); pn = std::sqrt(pn);
                    if (sn > max_s) max_s = sn;
                    if (pn > max_p) max_p = pn;
                    for (int i = 0; i < d; ++i) {
                        for (int j = i + 1; j < d; ++j) {
                            double se = std::fabs((double)Ph[i * d + j] - (double)Ph[j * d + i]);
                            if (se > max_sym) max_sym = se;
                        }
                    }
                    double lmin = 0.0, lmax = 0.0;
                    jacobi_eigs(Ph, d, lmin, lmax);
                    if (lmin < min_eig) min_eig = lmin;
                    double cond = lmax / std::max(1e-12, std::fabs(lmin));
                    if (cond > max_cond) max_cond = cond;
                }
            }
            std::printf("%6d | %9.4f | %9.4f | %11.3e | %11.5f | %10.3f | %7lld\n",
                        t, max_s, max_p, max_sym, min_eig, max_cond, nan_count);
            std::fflush(stdout);
            cp_idx++;
        }
    }
}

int main() {
    auto test_toks = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    if (test_toks.empty() || train_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files\n");
        return 1;
    }

    std::printf("=========================================================================================\n");
    std::printf("  AUDIT GATE 2: 16,384-STEP RECURRENT NUMERICAL STABILITY & EIGENVALUE AUDIT (FLOAT32)\n");
    std::printf("  Model: Trained 1.08M KHL-v3 (D=128, H=8, d=16, 3L) run on 16,384 real unseen book tokens\n");
    std::printf("=========================================================================================\n");
    std::fflush(stdout);

    P4Config cfg = { P4_KHL_V3, 2048, 128, 256, 8, 3, 144 };
    P4Model m;
    p4_model_init(&m, cfg, 7777ULL, 1);

    /* Train 120 steps on real books first so weights & gates are realistic trained weights (not random init!) */
    std::vector<int> in_t(128), tg_t(128);
    for (int step = 0; step < 120; ++step) {
        p4_model_zero_grad(&m);
        for (int b = 0; b < 4; ++b) {
            size_t st = ((size_t)step * 4 + (size_t)b) * 128ULL;
            for (int i = 0; i < 128; ++i) { in_t[i] = train_toks[st + i]; tg_t[i] = train_toks[st + i + 1]; }
            p4_forward_backward(&m, in_t.data(), tg_t.data(), 128);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= 4.0f;
        p4_adamw_step(&m, 3.0e-3f, 1e-3f, 1.0f);
    }

    run_stability_mode(&m, test_toks, 16384, false, "RAW Batched Math (NO explicit 0.5*(P+P^T) symmetrization)");
    run_stability_mode(&m, test_toks, 16384, true,  "SYMMETRIZED Decode Path (WITH explicit 0.5*(P+P^T) hygiene)");

    p4_model_free(&m);
    std::printf("\nAudit Gate 2 Complete.\n");
    return 0;
}
