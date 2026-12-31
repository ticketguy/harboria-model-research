#include "p8v2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline f32 sig_f32(f32 x) {
    return (f32)1.0 / ((f32)1.0 + expf(-x));
}

static inline f32 silu_f32(f32 x) {
    return x * sig_f32(x);
}

static inline f32 silu_grad_f32(f32 x) {
    f32 s = sig_f32(x);
    return s * ((f32)1.0 + x * ((f32)1.0 - s));
}

/* ---------- Single-Threaded L1-Friendly GEMMs (zero nested OpenMP barriers!) ----------
 * Used inside outer chunk-parallel OpenMP loops so 4 chunks run on 4 cores simultaneously. */

static void gemm_nt_fwd_1t(const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT W,
                           const f32 *P8V2_RESTRICT b, f32 *P8V2_RESTRICT Y,
                           int T, int M, int K) {
    for (int m = 0; m < M; ++m) {
        const f32 *wm = W + (size_t)m * K;
        f32 bv = b ? b[m] : (f32)0.0;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const f32 *x0 = X + (size_t)(t + 0) * K;
            const f32 *x1 = X + (size_t)(t + 1) * K;
            const f32 *x2 = X + (size_t)(t + 2) * K;
            const f32 *x3 = X + (size_t)(t + 3) * K;
            f32 s0 = bv, s1 = bv, s2 = bv, s3 = bv;
            for (int k = 0; k < K; ++k) {
                f32 w = wm[k];
                s0 += x0[k] * w;
                s1 += x1[k] * w;
                s2 += x2[k] * w;
                s3 += x3[k] * w;
            }
            Y[(size_t)(t + 0) * M + m] = s0;
            Y[(size_t)(t + 1) * M + m] = s1;
            Y[(size_t)(t + 2) * M + m] = s2;
            Y[(size_t)(t + 3) * M + m] = s3;
        }
        for (; t < T; ++t) {
            const f32 *xt = X + (size_t)t * K;
            f32 s = bv;
            for (int k = 0; k < K; ++k) s += xt[k] * wm[k];
            Y[(size_t)t * M + m] = s;
        }
    }
}

static void gemm_nt_bwd_1t(const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT W,
                           const f32 *P8V2_RESTRICT dY, f32 *P8V2_RESTRICT dX,
                           f32 *P8V2_RESTRICT dW, f32 *P8V2_RESTRICT db,
                           int T, int M, int K) {
    /* dX += dY @ W (4-token blocked so wm stays hot in L1!) */
    if (dX) {
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const f32 *dy0 = dY + (size_t)(t + 0) * M;
            const f32 *dy1 = dY + (size_t)(t + 1) * M;
            const f32 *dy2 = dY + (size_t)(t + 2) * M;
            const f32 *dy3 = dY + (size_t)(t + 3) * M;
            f32 *dx0 = dX + (size_t)(t + 0) * K;
            f32 *dx1 = dX + (size_t)(t + 1) * K;
            f32 *dx2 = dX + (size_t)(t + 2) * K;
            f32 *dx3 = dX + (size_t)(t + 3) * K;
            for (int m = 0; m < M; ++m) {
                f32 g0 = dy0[m], g1 = dy1[m], g2 = dy2[m], g3 = dy3[m];
                const f32 *wm = W + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    f32 w = wm[k];
                    dx0[k] += g0 * w;
                    dx1[k] += g1 * w;
                    dx2[k] += g2 * w;
                    dx3[k] += g3 * w;
                }
            }
        }
        for (; t < T; ++t) {
            const f32 *dyt = dY + (size_t)t * M;
            f32 *dxt = dX + (size_t)t * K;
            for (int m = 0; m < M; ++m) {
                f32 g = dyt[m];
                const f32 *wm = W + (size_t)m * K;
                for (int k = 0; k < K; ++k) dxt[k] += g * wm[k];
            }
        }
    }
    /* dW += dY^T @ X ; db += sum_t dY */
    if (dW || db) {
        for (int m = 0; m < M; ++m) {
            f32 *dwm = dW ? (dW + (size_t)m * K) : NULL;
            f32 sb = (f32)0.0;
            int t = 0;
            for (; t + 3 < T; t += 4) {
                f32 g0 = dY[(size_t)(t + 0) * M + m];
                f32 g1 = dY[(size_t)(t + 1) * M + m];
                f32 g2 = dY[(size_t)(t + 2) * M + m];
                f32 g3 = dY[(size_t)(t + 3) * M + m];
                sb += g0 + g1 + g2 + g3;
                if (dwm) {
                    const f32 *x0 = X + (size_t)(t + 0) * K;
                    const f32 *x1 = X + (size_t)(t + 1) * K;
                    const f32 *x2 = X + (size_t)(t + 2) * K;
                    const f32 *x3 = X + (size_t)(t + 3) * K;
                    for (int k = 0; k < K; ++k) {
                        dwm[k] += g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
                    }
                }
            }
            for (; t < T; ++t) {
                f32 g = dY[(size_t)t * M + m];
                sb += g;
                if (dwm) {
                    const f32 *xt = X + (size_t)t * K;
                    for (int k = 0; k < K; ++k) dwm[k] += g * xt[k];
                }
            }
            if (db) db[m] += sb;
        }
    }
}

/* Normalized orthogonal Fast Walsh-Hadamard Transform: H_D^T = H_D, H_D^2 = I. */
static void fwht_inplace(f32 *v, int D) {
    for (int len = 1; len < D; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < D; i += step) {
            for (int j = 0; j < len; ++j) {
                f32 a = v[i + j];
                f32 b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    f32 inv_sq = (f32)1.0 / sqrtf((f32)D);
    for (int i = 0; i < D; ++i) v[i] *= inv_sq;
}

static void fwht_copy(const f32 *src, f32 *dst, int D) {
    memcpy(dst, src, (size_t)D * sizeof(f32));
    fwht_inplace(dst, D);
}

static void select_topk_subset(const f32 *scores, const int *cand_idx, int n_cand, int k, int *out_idx) {
    int used[64];
    for (int i = 0; i < n_cand; ++i) used[i] = 0;
    for (int j = 0; j < k; ++j) {
        int best_pos = -1;
        f32 best_val = (f32)-1e30;
        for (int i = 0; i < n_cand; ++i) {
            if (used[i]) continue;
            int idx = cand_idx ? cand_idx[i] : i;
            f32 sc = scores[idx];
            if (best_pos < 0 || sc > best_val) {
                best_val = sc;
                best_pos = i;
            }
        }
        used[best_pos] = 1;
        out_idx[j] = cand_idx ? cand_idx[best_pos] : best_pos;
    }
}

/* ---------- Parameter & Workspace Counting ---------- */

size_t p8v2_ffn_param_count(P8v2FfnConfig cfg) {
    size_t D = (size_t)cfg.D, sd = (size_t)cfg.state_dim;
    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        return 3ULL * D * (size_t)cfg.d_ff;
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        /* 2 butterfly stages of G slice-chunks + alpha1[D] + W_as[D, sd] */
        size_t stage = 3ULL * D * (size_t)cfg.r_group;
        return 2ULL * stage + D + D * sd;
    } else {
        /* d12_merged_sieve: Hot Butterfly Core (2 stages of G slice-chunks) +
         * M Cold Contiguous Slabs + Router (Wrx, Wrs, br) + Unified Coord (alpha1, alpha2, W_as) */
        size_t hot = 2ULL * 3ULL * D * (size_t)cfg.r_group;
        size_t cold = (size_t)cfg.n_chunks * 3ULL * D * (size_t)cfg.r_chunk;
        size_t router = (size_t)cfg.n_chunks * (D + sd + 1ULL);
        size_t coord = 2ULL * D + D * sd;
        return hot + cold + router + coord;
    }
}

size_t p8v2_ffn_active_param_count(P8v2FfnConfig cfg) {
    size_t D = (size_t)cfg.D, sd = (size_t)cfg.state_dim;
    if (cfg.variant == P8V2_D12_MERGED_SIEVE) {
        size_t hot = 2ULL * 3ULL * D * (size_t)cfg.r_group;
        size_t cold_act = (size_t)cfg.top_k * 3ULL * D * (size_t)cfg.r_chunk;
        size_t router = (size_t)cfg.n_chunks * (D + sd + 1ULL);
        size_t coord = 2ULL * D + D * sd;
        return hot + cold_act + router + coord;
    }
    return p8v2_ffn_param_count(cfg);
}

size_t p8v2_ffn_ws_floats(P8v2FfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D;
    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        return 3ULL * L * (size_t)cfg.d_ff + 64ULL;
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        size_t G = (size_t)cfg.n_groups, rg = (size_t)cfg.r_group;
        return 6ULL * L * D             /* X0, u1, m1, h1, s2, a_eff */
             + 2ULL * G * 3ULL * L * rg /* st1_buf, st2_buf */
             + 2ULL * L * D             /* per-group sl_in[G*L*dg], sl_out[G*L*dg] = 2*L*D */
             + 256ULL;
    } else {
        size_t G = (size_t)cfg.n_groups, rg = (size_t)cfg.r_group;
        size_t M = (size_t)cfg.n_chunks, k = (size_t)cfg.top_k, rc = (size_t)cfg.r_chunk;
        return 9ULL * L * D             /* X0, u1, m1, h1, s2, s_hot, u_cold, q_buf, a_eff */
             + L                        /* inv_q */
             + 2ULL * G * 3ULL * L * rg /* hot butterfly st1_buf, st2_buf */
             + 2ULL * L * D             /* per-group sl_in, sl_out */
             + L * M                    /* z_rt */
             + 2ULL * L * k             /* tk_idx, tk_p */
             + 2ULL * L * k * rc        /* g_all, u_all */
             + L * k * D                /* c_hat */
             + M * L * (2ULL * D + 3ULL * rc) /* per-chunk parallel cold scratch (zero lock!) */
             + 512ULL;
    }
}

size_t p8v2_ffn_grad_ws_floats(P8v2FfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D;
    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        return 3ULL * L * (size_t)cfg.d_ff + 64ULL;
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        size_t G = (size_t)cfg.n_groups, rg = (size_t)cfg.r_group;
        return 4ULL * L * D             /* du1, dm1, dh1, du2 */
             + G * 3ULL * L * rg        /* per-group dg, du, dh */
             + 3ULL * L * D             /* per-group sl_in, sl_dy, sl_dx */
             + 256ULL;
    } else {
        size_t G = (size_t)cfg.n_groups, rg = (size_t)cfg.r_group;
        size_t M = (size_t)cfg.n_chunks, k = (size_t)cfg.top_k, rc = (size_t)cfg.r_chunk;
        return 4ULL * L * D             /* du1, dm1, dh1, du2 */
             + G * 3ULL * L * rg        /* per-group hot bwd dg, du, dh */
             + 3ULL * L * D             /* per-group sl_in, sl_dy, sl_dx */
             + L * k * D                /* dc_all */
             + L * M                    /* dz_rt */
             + M * L * (3ULL * D + 3ULL * rc) /* per-chunk parallel cold bwd scratch */
             + 512ULL;
    }
}

/* ---------- Parameter Initialization ---------- */

void p8v2_ffn_init(P8v2FfnConfig cfg, f32 *params, uint64_t *rng, int n_layers) {
    size_t D = (size_t)cfg.D, sd = (size_t)cfg.state_dim;
    f32 s_d = (f32)1.0 / sqrtf((f32)D);

    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        size_t df = (size_t)cfg.d_ff;
        f32 s_dres = ((f32)1.0 / sqrtf((f32)df)) / sqrtf((f32)2.0 * (f32)n_layers);
        f32 *Wg = params, *Wu = Wg + df * D, *Wd = Wu + df * D;
        p7d_init_mat(Wg, df * D, rng, s_d);
        p7d_init_mat(Wu, df * D, rng, s_d);
        p7d_init_mat(Wd, D * df, rng, s_dres);
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        size_t G = (size_t)cfg.n_groups, dg = D / G, rg = (size_t)cfg.r_group;
        f32 s_dg = (f32)1.0 / sqrtf((f32)dg);
        f32 s_rg_res = ((f32)1.0 / sqrtf((f32)rg)) / sqrtf((f32)4.0 * (f32)n_layers);
        f32 *p = params;
        for (int st = 0; st < 2; ++st) {
            for (size_t g = 0; g < G; ++g) {
                p7d_init_mat(p, rg * dg, rng, s_dg); p += rg * dg;
                p7d_init_mat(p, rg * dg, rng, s_dg); p += rg * dg;
                p7d_init_mat(p, dg * rg, rng, s_rg_res); p += dg * rg;
            }
        }
        for (size_t i = 0; i < D; ++i) p[i] = (f32)0.1;
        p += D;
        p7d_init_mat(p, D * sd, rng, (f32)0.05 / sqrtf((f32)(sd > 0 ? sd : 1)));
    } else {
        /* d12_merged_sieve */
        size_t G = (size_t)cfg.n_groups, dg = D / G, rg = (size_t)cfg.r_group;
        size_t M = (size_t)cfg.n_chunks, rc = (size_t)cfg.r_chunk;
        f32 s_dg = (f32)1.0 / sqrtf((f32)dg);
        f32 s_rg_res = ((f32)1.0 / sqrtf((f32)rg)) / sqrtf((f32)4.0 * (f32)n_layers);
        f32 s_rc_res = ((f32)1.0 / sqrtf((f32)rc)) / sqrtf((f32)2.0 * (f32)n_layers);
        f32 *p = params;
        /* Hot Butterfly Core */
        for (int st = 0; st < 2; ++st) {
            for (size_t g = 0; g < G; ++g) {
                p7d_init_mat(p, rg * dg, rng, s_dg); p += rg * dg;
                p7d_init_mat(p, rg * dg, rng, s_dg); p += rg * dg;
                p7d_init_mat(p, dg * rg, rng, s_rg_res); p += dg * rg;
            }
        }
        /* Cold Contiguous Slabs */
        for (size_t b = 0; b < M; ++b) {
            p7d_init_mat(p, rc * D, rng, s_d); p += rc * D;
            p7d_init_mat(p, rc * D, rng, s_d); p += rc * D;
            p7d_init_mat(p, D * rc, rng, s_rc_res); p += D * rc;
        }
        /* Router: Wrx [M, D], Wrs [M, sd], br [M] */
        p7d_init_mat(p, M * D, rng, s_d * (f32)0.5); p += M * D;
        p7d_init_mat(p, M * sd, rng, (f32)0.15); p += M * sd;
        for (size_t b = 0; b < M; ++b) p[b] = (f32)0.0;
        p += M;
        /* Unified State-Conditioned Coordinator: alpha1[D], alpha2[D], W_as[D, sd] */
        for (size_t i = 0; i < D; ++i) p[i] = (f32)0.1;
        p += D;
        for (size_t i = 0; i < D; ++i) p[i] = (f32)0.1;
        p += D;
        p7d_init_mat(p, D * sd, rng, (f32)0.05 / sqrtf((f32)(sd > 0 ? sd : 1)));
    }
}

/* ---------- Parallel Design 2 v2 (4 Teams = 4 Cores, Zero Inner Barriers!) ---------- */

static void d2_v2_fwd(P8v2FfnConfig cfg, const f32 *P8V2_RESTRICT params,
                      const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT S,
                      f32 *P8V2_RESTRICT Y, int L, f32 *P8V2_RESTRICT ws) {
    const int D = cfg.D, sd = cfg.state_dim, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const size_t grp_stride = 3ULL * (size_t)dg * (size_t)rg;
    const f32 *W_st1  = params;
    const f32 *W_st2  = W_st1 + (size_t)G * grp_stride;
    const f32 *alpha1 = W_st2 + (size_t)G * grp_stride;
    const f32 *W_as   = alpha1 + D;

    f32 *X0      = ws;
    f32 *u1      = X0 + (size_t)L * D;
    f32 *m1      = u1 + (size_t)L * D;
    f32 *h1      = m1 + (size_t)L * D;
    f32 *s2      = h1 + (size_t)L * D;
    f32 *a_eff   = s2 + (size_t)L * D;
    f32 *st1_buf = a_eff + (size_t)L * D;
    f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;
    f32 *sl_in   = st2_buf + (size_t)G * 3ULL * L * rg; /* G * L * dg */
    f32 *sl_out  = sl_in + (size_t)L * D;               /* G * L * dg */

    #pragma omp parallel if(L >= 16)
    {
        #pragma omp for schedule(static)
        for (int t = 0; t < L; ++t) fwht_copy(X + (size_t)t * D, X0 + (size_t)t * D, D);

        /* Stage 1: ALL G=4 slice-chunks run in parallel — 1 core per team, ZERO inner barriers! */
        #pragma omp for schedule(static)
        for (int g = 0; g < G; ++g) {
            f32 *in_g  = sl_in  + (size_t)g * L * dg;
            f32 *out_g = sl_out + (size_t)g * L * dg;
            for (int t = 0; t < L; ++t) {
                memcpy(in_g + (size_t)t * dg, X0 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            }
            const f32 *Wgg = W_st1 + (size_t)g * grp_stride;
            const f32 *Wug = Wgg + (size_t)rg * dg;
            const f32 *Wdg = Wug + (size_t)rg * dg;
            f32 *gg = st1_buf + (size_t)g * 3ULL * L * rg;
            f32 *ug = gg + (size_t)L * rg;
            f32 *hg = ug + (size_t)L * rg;
            gemm_nt_fwd_1t(in_g, Wgg, NULL, gg, L, rg, dg);
            gemm_nt_fwd_1t(in_g, Wug, NULL, ug, L, rg, dg);
            for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
            gemm_nt_fwd_1t(hg, Wdg, NULL, out_g, L, dg, rg);
            for (int t = 0; t < L; ++t) {
                memcpy(u1 + (size_t)t * D + g * dg, out_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
            }
        }

        /* Global Butterfly Cross-Mix: m1 = FWHT(u1), h1 = X + m1 */
        #pragma omp for schedule(static)
        for (int t = 0; t < L; ++t) {
            fwht_copy(u1 + (size_t)t * D, m1 + (size_t)t * D, D);
            const f32 *xt = X + (size_t)t * D;
            const f32 *mt = m1 + (size_t)t * D;
            f32 *ht = h1 + (size_t)t * D;
            for (int i = 0; i < D; ++i) ht[i] = xt[i] + mt[i];
        }

        /* Stage 2: ALL G=4 slice-chunks run in parallel — 1 core per team! */
        #pragma omp for schedule(static)
        for (int g = 0; g < G; ++g) {
            f32 *in_g  = sl_in  + (size_t)g * L * dg;
            f32 *out_g = sl_out + (size_t)g * L * dg;
            for (int t = 0; t < L; ++t) {
                memcpy(in_g + (size_t)t * dg, h1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            }
            const f32 *Wgg = W_st2 + (size_t)g * grp_stride;
            const f32 *Wug = Wgg + (size_t)rg * dg;
            const f32 *Wdg = Wug + (size_t)rg * dg;
            f32 *gg = st2_buf + (size_t)g * 3ULL * L * rg;
            f32 *ug = gg + (size_t)L * rg;
            f32 *hg = ug + (size_t)L * rg;
            gemm_nt_fwd_1t(in_g, Wgg, NULL, gg, L, rg, dg);
            gemm_nt_fwd_1t(in_g, Wug, NULL, ug, L, rg, dg);
            for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
            gemm_nt_fwd_1t(hg, Wdg, NULL, out_g, L, dg, rg);
            for (int t = 0; t < L; ++t) {
                memcpy(s2 + (size_t)t * D + g * dg, out_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
            }
        }

        /* KHL State-Conditioned Cross-Coordinator: a_eff = alpha1 + W_as @ S_t */
        #pragma omp for schedule(static)
        for (int t = 0; t < L; ++t) {
            f32 *s2t = s2 + (size_t)t * D;
            const f32 *u1t = u1 + (size_t)t * D;
            const f32 *st = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
            f32 *at = a_eff + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            fwht_inplace(s2t, D);
            for (int i = 0; i < D; ++i) {
                f32 ai = alpha1[i];
                if (st) {
                    const f32 *wr = W_as + (size_t)i * sd;
                    for (int j = 0; j < sd; ++j) ai += wr[j] * st[j];
                }
                at[i] = ai;
                yt[i] = u1t[i] + s2t[i] + ai * silu_f32(u1t[i]) * s2t[i];
            }
            fwht_inplace(yt, D);
        }
    }
}

static void d2_v2_bwd(P8v2FfnConfig cfg, const f32 *P8V2_RESTRICT params,
                      const f32 *P8V2_RESTRICT S, const f32 *P8V2_RESTRICT dY,
                      f32 *P8V2_RESTRICT dX, f32 *P8V2_RESTRICT dS,
                      f32 *P8V2_RESTRICT d_params, int L,
                      const f32 *P8V2_RESTRICT ws, f32 *P8V2_RESTRICT gws) {
    const int D = cfg.D, sd = cfg.state_dim, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const size_t grp_stride = 3ULL * (size_t)dg * (size_t)rg;
    const f32 *W_st1  = params;
    const f32 *W_st2  = W_st1 + (size_t)G * grp_stride;
    const f32 *alpha1 = W_st2 + (size_t)G * grp_stride;
    const f32 *W_as   = alpha1 + D;

    f32 *dW_st1 = d_params;
    f32 *dW_st2 = dW_st1 + (size_t)G * grp_stride;
    f32 *da1    = dW_st2 + (size_t)G * grp_stride;
    f32 *dW_as  = da1 + D;

    const f32 *X0      = ws;
    const f32 *u1      = X0 + (size_t)L * D;
    const f32 *m1      = u1 + (size_t)L * D;
    const f32 *h1      = m1 + (size_t)L * D;
    const f32 *s2      = h1 + (size_t)L * D;
    const f32 *a_eff   = s2 + (size_t)L * D;
    const f32 *st1_buf = a_eff + (size_t)L * D;
    const f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;

    f32 *du1    = gws;
    f32 *dm1    = du1 + (size_t)L * D;
    f32 *dh1    = dm1 + (size_t)L * D;
    f32 *du2    = dh1 + (size_t)L * D;
    f32 *gb_all = du2 + (size_t)L * D;                /* G * 3 * L * rg */
    f32 *sl_in  = gb_all + (size_t)G * 3ULL * L * rg; /* G * L * dg */
    f32 *sl_dy  = sl_in + (size_t)L * D;              /* G * L * dg */
    f32 *sl_dx  = sl_dy + (size_t)L * D;              /* G * L * dg */

    /* 1. State-Conditioned Cross-Coordinator Backward */
    for (int t = 0; t < L; ++t) {
        const f32 *u1t = u1 + (size_t)t * D;
        const f32 *s2t = s2 + (size_t)t * D;
        const f32 *at  = a_eff + (size_t)t * D;
        const f32 *st  = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
        f32 *dst       = (dS && sd > 0) ? (dS + (size_t)t * sd) : NULL;
        f32 *du1t = du1 + (size_t)t * D;
        f32 *du2t = du2 + (size_t)t * D;
        f32 dyh[256], ds2[256];
        fwht_copy(dY + (size_t)t * D, dyh, D);
        for (int i = 0; i < D; ++i) {
            f32 su1 = silu_f32(u1t[i]);
            f32 g_a = dyh[i] * su1 * s2t[i];
            da1[i] += g_a;
            if (st) {
                const f32 *wr = W_as + (size_t)i * sd;
                f32 *dwr = dW_as + (size_t)i * sd;
                for (int j = 0; j < sd; ++j) {
                    dwr[j] += g_a * st[j];
                    if (dst) dst[j] += g_a * wr[j];
                }
            }
            du1t[i] = dyh[i] * ((f32)1.0 + at[i] * s2t[i] * silu_grad_f32(u1t[i]));
            ds2[i]  = dyh[i] * ((f32)1.0 + at[i] * su1);
        }
        fwht_copy(ds2, du2t, D);
    }

    /* 2-4. Fused Single-Team OpenMP Region for Stage 2 Bwd + Residual + Stage 1 Bwd + FWHT */
    #pragma omp parallel if(L >= 16)
    {
        #pragma omp for schedule(static)
        for (int g = 0; g < G; ++g) {
            f32 *in_g = sl_in + (size_t)g * L * dg;
            f32 *dy_g = sl_dy + (size_t)g * L * dg;
            f32 *dx_g = sl_dx + (size_t)g * L * dg;
            f32 *dg_b = gb_all + (size_t)g * 3ULL * L * rg;
            f32 *du_b = dg_b + (size_t)L * rg;
            f32 *dh_b = du_b + (size_t)L * rg;
            for (int t = 0; t < L; ++t) {
                memcpy(in_g + (size_t)t * dg, h1  + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
                memcpy(dy_g + (size_t)t * dg, du2 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            }
            const f32 *Wgg = W_st2 + (size_t)g * grp_stride;
            const f32 *Wug = Wgg + (size_t)rg * dg;
            const f32 *Wdg = Wug + (size_t)rg * dg;
            f32 *dWgg = dW_st2 + (size_t)g * grp_stride;
            f32 *dWug = dWgg + (size_t)rg * dg;
            f32 *dWdg = dWug + (size_t)rg * dg;
            const f32 *gg = st2_buf + (size_t)g * 3ULL * L * rg;
            const f32 *ug = gg + (size_t)L * rg;
            const f32 *hg = ug + (size_t)L * rg;

            memset(dh_b, 0, (size_t)L * rg * sizeof(f32));
            gemm_nt_bwd_1t(hg, Wdg, dy_g, dh_b, dWdg, NULL, L, dg, rg);
            for (size_t i = 0; i < (size_t)L * rg; ++i) {
                dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
                du_b[i] = dh_b[i] * silu_f32(gg[i]);
            }
            memset(dx_g, 0, (size_t)L * dg * sizeof(f32));
            gemm_nt_bwd_1t(in_g, Wgg, dg_b, dx_g, dWgg, NULL, L, rg, dg);
            gemm_nt_bwd_1t(in_g, Wug, du_b, dx_g, dWug, NULL, L, rg, dg);
            for (int t = 0; t < L; ++t) {
                memcpy(dh1 + (size_t)t * D + g * dg, dx_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
            }
        }

        #pragma omp for schedule(static)
        for (int t = 0; t < L; ++t) {
            const f32 *dh1t = dh1 + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D;
            for (int i = 0; i < D; ++i) dxt[i] += dh1t[i];
            f32 dtmp[256];
            fwht_copy(dh1t, dtmp, D);
            f32 *du1t = du1 + (size_t)t * D;
            for (int i = 0; i < D; ++i) du1t[i] += dtmp[i];
        }

        #pragma omp for schedule(static)
        for (int g = 0; g < G; ++g) {
            f32 *in_g = sl_in + (size_t)g * L * dg;
            f32 *dy_g = sl_dy + (size_t)g * L * dg;
            f32 *dx_g = sl_dx + (size_t)g * L * dg;
            f32 *dg_b = gb_all + (size_t)g * 3ULL * L * rg;
            f32 *du_b = dg_b + (size_t)L * rg;
            f32 *dh_b = du_b + (size_t)L * rg;
            for (int t = 0; t < L; ++t) {
                memcpy(in_g + (size_t)t * dg, X0  + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
                memcpy(dy_g + (size_t)t * dg, du1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            }
            const f32 *Wgg = W_st1 + (size_t)g * grp_stride;
            const f32 *Wug = Wgg + (size_t)rg * dg;
            const f32 *Wdg = Wug + (size_t)rg * dg;
            f32 *dWgg = dW_st1 + (size_t)g * grp_stride;
            f32 *dWug = dWgg + (size_t)rg * dg;
            f32 *dWdg = dWug + (size_t)rg * dg;
            const f32 *gg = st1_buf + (size_t)g * 3ULL * L * rg;
            const f32 *ug = gg + (size_t)L * rg;
            const f32 *hg = ug + (size_t)L * rg;

            memset(dh_b, 0, (size_t)L * rg * sizeof(f32));
            gemm_nt_bwd_1t(hg, Wdg, dy_g, dh_b, dWdg, NULL, L, dg, rg);
            for (size_t i = 0; i < (size_t)L * rg; ++i) {
                dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
                du_b[i] = dh_b[i] * silu_f32(gg[i]);
            }
            memset(dx_g, 0, (size_t)L * dg * sizeof(f32));
            gemm_nt_bwd_1t(in_g, Wgg, dg_b, dx_g, dWgg, NULL, L, rg, dg);
            gemm_nt_bwd_1t(in_g, Wug, du_b, dx_g, dWug, NULL, L, rg, dg);
            for (int t = 0; t < L; ++t) {
                memcpy(dm1 + (size_t)t * D + g * dg, dx_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
            }
        }

        #pragma omp for schedule(static)
        for (int t = 0; t < L; ++t) {
            f32 dx_tmp[256];
            fwht_copy(dm1 + (size_t)t * D, dx_tmp, D);
            f32 *dxt = dX + (size_t)t * D;
            for (int i = 0; i < D; ++i) dxt[i] += dx_tmp[i];
        }
    }
}

/* ---------- Merged Design 1 + Design 2 (Kestrel Storage-Native + 1-Bit Sieve) ---------- */

static void d12_fwd(P8v2FfnConfig cfg, const f32 *P8V2_RESTRICT params,
                    const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT S,
                    f32 *P8V2_RESTRICT Y, int L, f32 *P8V2_RESTRICT ws) {
    const int D = cfg.D, sd = cfg.state_dim, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const int M = cfg.n_chunks, k = cfg.top_k, rc = cfg.r_chunk;
    const size_t grp_stride   = 3ULL * (size_t)dg * (size_t)rg;
    const size_t chunk_stride = 3ULL * (size_t)D * (size_t)rc;

    const f32 *W_st1    = params;
    const f32 *W_st2    = W_st1 + (size_t)G * grp_stride;
    const f32 *W_chunks = W_st2 + (size_t)G * grp_stride;
    const f32 *Wrx      = W_chunks + (size_t)M * chunk_stride;
    const f32 *Wrs      = Wrx + (size_t)M * D;
    const f32 *br       = Wrs + (size_t)M * sd;
    const f32 *alpha1   = br + M;
    const f32 *alpha2   = alpha1 + D;
    const f32 *W_as     = alpha2 + D;

    f32 *X0      = ws;
    f32 *u1      = X0 + (size_t)L * D;
    f32 *m1      = u1 + (size_t)L * D;
    f32 *h1      = m1 + (size_t)L * D;
    f32 *s2      = h1 + (size_t)L * D;
    f32 *s_hot   = s2 + (size_t)L * D;
    f32 *u_cold  = s_hot + (size_t)L * D;
    f32 *q_buf   = u_cold + (size_t)L * D;
    f32 *a_eff   = q_buf + (size_t)L * D;
    f32 *inv_q   = a_eff + (size_t)L * D;
    f32 *st1_buf = inv_q + (size_t)L;
    f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;
    f32 *sl_in   = st2_buf + (size_t)G * 3ULL * L * rg;
    f32 *sl_out  = sl_in + (size_t)L * D;
    f32 *z_rt    = sl_out + (size_t)L * D;
    f32 *tk_idx  = z_rt + (size_t)L * M;
    f32 *tk_p    = tk_idx + (size_t)L * k;
    f32 *g_all   = tk_p + (size_t)L * k;
    f32 *u_all   = g_all + (size_t)L * k * rc;
    f32 *c_hat   = u_all + (size_t)L * k * rc;
    f32 *cold_sc = c_hat + (size_t)L * k * D; /* M * L * (2*D + 3*rc) */
    const size_t per_c_sc = (size_t)L * (2ULL * D + 3ULL * rc);

    /* 1. Hot RAM-Pinned Butterfly Core (Design 2 — 4 parallel slice-chunks) */
    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) fwht_copy(X + (size_t)t * D, X0 + (size_t)t * D, D);

    #pragma omp parallel for schedule(static) if(L >= 16)
    for (int g = 0; g < G; ++g) {
        f32 *in_g  = sl_in  + (size_t)g * L * dg;
        f32 *out_g = sl_out + (size_t)g * L * dg;
        for (int t = 0; t < L; ++t)
            memcpy(in_g + (size_t)t * dg, X0 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        const f32 *Wgg = W_st1 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *gg = st1_buf + (size_t)g * 3ULL * L * rg;
        f32 *ug = gg + (size_t)L * rg;
        f32 *hg = ug + (size_t)L * rg;
        gemm_nt_fwd_1t(in_g, Wgg, NULL, gg, L, rg, dg);
        gemm_nt_fwd_1t(in_g, Wug, NULL, ug, L, rg, dg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
        gemm_nt_fwd_1t(hg, Wdg, NULL, out_g, L, dg, rg);
        for (int t = 0; t < L; ++t)
            memcpy(u1 + (size_t)t * D + g * dg, out_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
    }

    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) {
        fwht_copy(u1 + (size_t)t * D, m1 + (size_t)t * D, D);
        const f32 *xt = X + (size_t)t * D, *mt = m1 + (size_t)t * D;
        f32 *ht = h1 + (size_t)t * D;
        for (int i = 0; i < D; ++i) ht[i] = xt[i] + mt[i];
    }

    #pragma omp parallel for schedule(static) if(L >= 16)
    for (int g = 0; g < G; ++g) {
        f32 *in_g  = sl_in  + (size_t)g * L * dg;
        f32 *out_g = sl_out + (size_t)g * L * dg;
        for (int t = 0; t < L; ++t)
            memcpy(in_g + (size_t)t * dg, h1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        const f32 *Wgg = W_st2 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *gg = st2_buf + (size_t)g * 3ULL * L * rg;
        f32 *ug = gg + (size_t)L * rg;
        f32 *hg = ug + (size_t)L * rg;
        gemm_nt_fwd_1t(in_g, Wgg, NULL, gg, L, rg, dg);
        gemm_nt_fwd_1t(in_g, Wug, NULL, ug, L, rg, dg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
        gemm_nt_fwd_1t(hg, Wdg, NULL, out_g, L, dg, rg);
        for (int t = 0; t < L; ++t)
            memcpy(s2 + (size_t)t * D + g * dg, out_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
    }

    /* Hot Butterfly representation in Hadamard basis: s_hot = u1 + FWHT(u2) */
    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) {
        f32 *s2t = s2 + (size_t)t * D;
        const f32 *u1t = u1 + (size_t)t * D;
        f32 *sht = s_hot + (size_t)t * D;
        fwht_inplace(s2t, D);
        for (int i = 0; i < D; ++i) sht[i] = u1t[i] + s2t[i];
    }

    /* 2. Two-Stage 1-Bit Coarse-to-Fine Sieve Router for Cold Slabs (8 -> 4 -> Top-2) */
    f32 row_scale[64];
    int8_t row_sign[64 * 256];
    f32 inv_D = (f32)1.0 / (f32)D;
    for (int b = 0; b < M; ++b) {
        const f32 *wr = Wrx + (size_t)b * D;
        f32 sa = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            sa += fabsf(wr[i]);
            row_sign[b * D + i] = (wr[i] >= (f32)0.0) ? 1 : -1;
        }
        row_scale[b] = sa * inv_D;
    }
    int m1_sh = cfg.sieve_short;
    if (m1_sh < k) m1_sh = k;
    if (m1_sh > M) m1_sh = M;

    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        const f32 *st = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
        f32 *zt = z_rt + (size_t)t * M;
        f32 z_coarse[64], s_part[64];
        for (int b = 0; b < M; ++b) {
            f32 dot1 = (f32)0.0;
            const int8_t *sg = row_sign + b * D;
            for (int i = 0; i < D; ++i) dot1 += (sg[i] > 0) ? xt[i] : -xt[i];
            f32 sp = br[b];
            if (st) {
                const f32 *wsb = Wrs + (size_t)b * sd;
                for (int i = 0; i < sd; ++i) sp += wsb[i] * st[i];
            }
            s_part[b] = sp;
            z_coarse[b] = row_scale[b] * dot1 + sp;
            zt[b] = (f32)-1e30;
        }
        int shortlist[64];
        select_topk_subset(z_coarse, NULL, M, m1_sh, shortlist);
        for (int si = 0; si < m1_sh; ++si) {
            int b = shortlist[si];
            const f32 *wr = Wrx + (size_t)b * D;
            f32 dot_ex = (f32)0.0;
            for (int i = 0; i < D; ++i) dot_ex += wr[i] * xt[i];
            zt[b] = dot_ex + s_part[b];
        }
        int sel[16];
        select_topk_subset(zt, shortlist, m1_sh, k, sel);
        f32 zmax = zt[sel[0]];
        for (int j = 1; j < k; ++j) if (zt[sel[j]] > zmax) zmax = zt[sel[j]];
        f32 sexp = (f32)0.0;
        for (int j = 0; j < k; ++j) {
            tk_idx[(size_t)t * k + j] = (f32)sel[j];
            f32 e = expf(zt[sel[j]] - zmax);
            tk_p[(size_t)t * k + j] = e;
            sexp += e;
        }
        f32 inv_se = (f32)1.0 / sexp;
        for (int j = 0; j < k; ++j) tk_p[(size_t)t * k + j] *= inv_se;
    }

    /* 3. Parallel Active Cold Slab Execution (1 thread per slab, zero shared buffers!) */
    #pragma omp parallel for schedule(dynamic, 1) if(L >= 16)
    for (int b = 0; b < M; ++b) {
        int bt[544 * 4], bj[544 * 4];
        f32 *base_sc = cold_sc + (size_t)b * per_c_sc;
        f32 *X_b = base_sc;
        f32 *C_b = X_b + (size_t)L * D;
        f32 *G_b = C_b + (size_t)L * D;
        f32 *U_b = G_b + (size_t)L * rc;
        f32 *H_b = U_b + (size_t)L * rc;
        int cnt = 0;
        for (int t = 0; t < L; ++t) {
            for (int j = 0; j < k; ++j) {
                if ((int)tk_idx[(size_t)t * k + j] == b) {
                    bt[cnt] = t; bj[cnt] = j;
                    memcpy(X_b + (size_t)cnt * D, X + (size_t)t * D, (size_t)D * sizeof(f32));
                    cnt++;
                }
            }
        }
        if (cnt == 0) continue;
        const f32 *Wgb = W_chunks + (size_t)b * chunk_stride;
        const f32 *Wub = Wgb + (size_t)rc * D;
        const f32 *Wdb = Wub + (size_t)rc * D;
        gemm_nt_fwd_1t(X_b, Wgb, NULL, G_b, cnt, rc, D);
        gemm_nt_fwd_1t(X_b, Wub, NULL, U_b, cnt, rc, D);
        for (size_t i = 0; i < (size_t)cnt * rc; ++i) H_b[i] = silu_f32(G_b[i]) * U_b[i];
        gemm_nt_fwd_1t(H_b, Wdb, NULL, C_b, cnt, D, rc);
        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)bt[bi] * k + (size_t)bj[bi];
            memcpy(g_all + slot * rc, G_b + (size_t)bi * rc, (size_t)rc * sizeof(f32));
            memcpy(u_all + slot * rc, U_b + (size_t)bi * rc, (size_t)rc * sizeof(f32));
            fwht_copy(C_b + (size_t)bi * D, c_hat + slot * D, D);
        }
    }

    /* 4. Unified State-Conditioned Cross-Coordinator (Hot Butterfly x Cold Slabs + Pairwise Cross-Talk) */
    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) {
        const f32 *sh = s_hot + (size_t)t * D;
        const f32 *st = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
        f32 *uc = u_cold + (size_t)t * D;
        f32 *qt = q_buf + (size_t)t * D;
        f32 *at = a_eff + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;

        f32 sum_w2[256];
        for (int i = 0; i < D; ++i) { uc[i] = (f32)0.0; sum_w2[i] = (f32)0.0; }
        for (int j = 0; j < k; ++j) {
            size_t slot = (size_t)t * k + (size_t)j;
            f32 pj = tk_p[slot];
            const f32 *ch = c_hat + slot * D;
            for (int i = 0; i < D; ++i) {
                f32 w = pj * ch[i];
                uc[i] += w;
                sum_w2[i] += w * w;
            }
        }
        f32 mq = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 qi = (f32)0.5 * (uc[i] * uc[i] - sum_w2[i]);
            qt[i] = qi;
            mq += fabsf(qi);
        }
        f32 iq = (f32)1.0 / ((f32)1.0 + mq * inv_D);
        inv_q[t] = iq;

        for (int i = 0; i < D; ++i) {
            f32 ai = alpha1[i];
            if (st) {
                const f32 *wr = W_as + (size_t)i * sd;
                for (int j = 0; j < sd; ++j) ai += wr[j] * st[j];
            }
            at[i] = ai;
            f32 qh = qt[i] * iq;
            yt[i] = sh[i] + uc[i] + ai * silu_f32(sh[i]) * uc[i] + alpha2[i] * qh;
        }
        fwht_inplace(yt, D);
    }
}

static void d12_bwd(P8v2FfnConfig cfg, const f32 *P8V2_RESTRICT params,
                    const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT S,
                    const f32 *P8V2_RESTRICT dY, f32 *P8V2_RESTRICT dX, f32 *P8V2_RESTRICT dS,
                    f32 *P8V2_RESTRICT d_params, int L,
                    const f32 *P8V2_RESTRICT ws, f32 *P8V2_RESTRICT gws) {
    const int D = cfg.D, sd = cfg.state_dim, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const int M = cfg.n_chunks, k = cfg.top_k, rc = cfg.r_chunk;
    const size_t grp_stride   = 3ULL * (size_t)dg * (size_t)rg;
    const size_t chunk_stride = 3ULL * (size_t)D * (size_t)rc;

    const f32 *W_st1    = params;
    const f32 *W_st2    = W_st1 + (size_t)G * grp_stride;
    const f32 *W_chunks = W_st2 + (size_t)G * grp_stride;
    const f32 *Wrx      = W_chunks + (size_t)M * chunk_stride;
    const f32 *Wrs      = Wrx + (size_t)M * D;
    const f32 *br       = Wrs + (size_t)M * sd;
    const f32 *alpha1   = br + M;
    const f32 *alpha2   = alpha1 + D;
    const f32 *W_as     = alpha2 + D;

    f32 *dW_st1    = d_params;
    f32 *dW_st2    = dW_st1 + (size_t)G * grp_stride;
    f32 *dW_chunks = dW_st2 + (size_t)G * grp_stride;
    f32 *dWrx      = dW_chunks + (size_t)M * chunk_stride;
    f32 *dWrs      = dWrx + (size_t)M * D;
    f32 *dbr       = dWrs + (size_t)M * sd;
    f32 *da1       = dbr + M;
    f32 *da2       = da1 + D;
    f32 *dW_as     = da2 + D;

    /* Forward cache */
    const f32 *X0      = ws;
    const f32 *u1      = X0 + (size_t)L * D;
    const f32 *m1      = u1 + (size_t)L * D;
    const f32 *h1      = m1 + (size_t)L * D;
    const f32 *s2      = h1 + (size_t)L * D;
    const f32 *s_hot   = s2 + (size_t)L * D;
    const f32 *u_cold  = s_hot + (size_t)L * D;
    const f32 *q_buf   = u_cold + (size_t)L * D;
    const f32 *a_eff   = q_buf + (size_t)L * D;
    const f32 *inv_q   = a_eff + (size_t)L * D;
    const f32 *st1_buf = inv_q + (size_t)L;
    const f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;
    const f32 *sl_in_f = st2_buf + (size_t)G * 3ULL * L * rg;
    const f32 *sl_out_f= sl_in_f + (size_t)L * D;
    const f32 *z_rt    = sl_out_f + (size_t)L * D;
    const f32 *tk_idx  = z_rt + (size_t)L * M;
    const f32 *tk_p    = tk_idx + (size_t)L * k;
    const f32 *g_all   = tk_p + (size_t)L * k;
    const f32 *u_all   = g_all + (size_t)L * k * rc;
    const f32 *c_hat   = u_all + (size_t)L * k * rc;

    /* Backward scratch */
    f32 *du1     = gws;
    f32 *dm1     = du1 + (size_t)L * D;
    f32 *dh1     = dm1 + (size_t)L * D;
    f32 *du2     = dh1 + (size_t)L * D;
    f32 *gb_all  = du2 + (size_t)L * D;
    f32 *sl_in   = gb_all + (size_t)G * 3ULL * L * rg;
    f32 *sl_dy   = sl_in + (size_t)L * D;
    f32 *sl_dx   = sl_dy + (size_t)L * D;
    f32 *dc_all  = sl_dx + (size_t)L * D;
    f32 *dz_rt   = dc_all + (size_t)L * k * D;
    f32 *cold_sc = dz_rt + (size_t)L * M; /* M * L * (3*D + 3*rc) */
    const size_t per_c_bwd = (size_t)L * (3ULL * D + 3ULL * rc);

    memset(dz_rt, 0, (size_t)L * M * sizeof(f32));

    /* 1. Unified Cross-Coordinator Backward */
    f32 inv_D = (f32)1.0 / (f32)D;
    for (int t = 0; t < L; ++t) {
        const f32 *sh = s_hot + (size_t)t * D;
        const f32 *uc = u_cold + (size_t)t * D;
        const f32 *qt = q_buf + (size_t)t * D;
        const f32 *at = a_eff + (size_t)t * D;
        const f32 *st = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
        f32 *dst      = (dS && sd > 0) ? (dS + (size_t)t * sd) : NULL;
        f32 iq = inv_q[t];

        f32 dyh[256], dsh[256], du_tot[256], dq_vec[256];
        fwht_copy(dY + (size_t)t * D, dyh, D);

        f32 dot_q = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 qh = qt[i] * iq;
            da2[i] += dyh[i] * qh;
            dot_q += (dyh[i] * alpha2[i]) * qh;
        }
        f32 dot_q_mean = dot_q * inv_D;
        for (int i = 0; i < D; ++i) {
            f32 sgn = (qt[i] > (f32)0.0) ? (f32)1.0 : ((qt[i] < (f32)0.0) ? (f32)-1.0 : (f32)0.0);
            dq_vec[i] = iq * (dyh[i] * alpha2[i] - dot_q_mean * sgn);

            f32 ss = silu_f32(sh[i]);
            f32 g_a = dyh[i] * ss * uc[i];
            da1[i] += g_a;
            if (st) {
                const f32 *wr = W_as + (size_t)i * sd;
                f32 *dwr = dW_as + (size_t)i * sd;
                for (int j = 0; j < sd; ++j) {
                    dwr[j] += g_a * st[j];
                    if (dst) dst[j] += g_a * wr[j];
                }
            }
            dsh[i]    = dyh[i] * ((f32)1.0 + at[i] * uc[i] * silu_grad_f32(sh[i]));
            du_tot[i] = dyh[i] * ((f32)1.0 + at[i] * ss) + dq_vec[i] * uc[i];
        }
        /* s_hot = u1 + s2 (where s2 = FWHT(u2)) */
        memcpy(du1 + (size_t)t * D, dsh, (size_t)D * sizeof(f32));
        fwht_copy(dsh, du2 + (size_t)t * D, D);

        /* Router + Cold chunk outputs */
        f32 dp[16];
        f32 p_dot_dp = (f32)0.0;
        for (int j = 0; j < k; ++j) {
            size_t slot = (size_t)t * k + (size_t)j;
            f32 pj = tk_p[slot];
            const f32 *ch = c_hat + slot * D;
            f32 dch[256];
            f32 dpj = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                f32 w = pj * ch[i];
                f32 dw = du_tot[i] - dq_vec[i] * w;
                dpj += dw * ch[i];
                dch[i] = pj * dw;
            }
            dp[j] = dpj;
            p_dot_dp += pj * dpj;
            fwht_copy(dch, dc_all + slot * D, D);
        }
        f32 *dzt = dz_rt + (size_t)t * M;
        for (int j = 0; j < k; ++j) {
            size_t slot = (size_t)t * k + (size_t)j;
            int b = (int)tk_idx[slot];
            dzt[b] += tk_p[slot] * (dp[j] - p_dot_dp);
        }
    }

    /* 2. Parallel Cold Slabs Backward (disjoint per-slab weights & dX_b; scatter-add after!) */
    int slab_cnt[64];
    int slab_bt[64 * 544]; /* k<=2 -> max cnt<=L<=544 per slab! Wait: each token picks distinct slabs, so cnt <= L! */
    #pragma omp parallel for schedule(dynamic, 1) if(L >= 16)
    for (int b = 0; b < M; ++b) {
        int bj_loc[544];
        f32 *base_sc = cold_sc + (size_t)b * per_c_bwd;
        f32 *X_b  = base_sc;
        f32 *dX_b = X_b + (size_t)L * D;
        f32 *dC_b = dX_b + (size_t)L * D;
        f32 *dG_b = dC_b + (size_t)L * D;
        f32 *dU_b = dG_b + (size_t)L * rc;
        f32 *dH_b = dU_b + (size_t)L * rc;
        int cnt = 0;
        for (int t = 0; t < L; ++t) {
            for (int j = 0; j < k; ++j) {
                if ((int)tk_idx[(size_t)t * k + j] == b) {
                    slab_bt[b * 544 + cnt] = t;
                    bj_loc[cnt] = j;
                    size_t slot = (size_t)t * k + (size_t)j;
                    memcpy(X_b  + (size_t)cnt * D, X      + (size_t)t * D, (size_t)D * sizeof(f32));
                    memcpy(dC_b + (size_t)cnt * D, dc_all + slot * D,      (size_t)D * sizeof(f32));
                    cnt++;
                }
            }
        }
        slab_cnt[b] = cnt;
        if (cnt == 0) continue;
        const f32 *Wgb = W_chunks + (size_t)b * chunk_stride;
        const f32 *Wub = Wgb + (size_t)rc * D;
        const f32 *Wdb = Wub + (size_t)rc * D;
        f32 *dWgb = dW_chunks + (size_t)b * chunk_stride;
        f32 *dWub = dWgb + (size_t)rc * D;
        f32 *dWdb = dWub + (size_t)rc * D;

        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)slab_bt[b * 544 + bi] * k + (size_t)bj_loc[bi];
            const f32 *gb = g_all + slot * rc, *ub = u_all + slot * rc;
            f32 *hb = dU_b + (size_t)bi * rc;
            for (int i = 0; i < rc; ++i) hb[i] = silu_f32(gb[i]) * ub[i];
        }
        memset(dH_b, 0, (size_t)cnt * rc * sizeof(f32));
        gemm_nt_bwd_1t(dU_b, Wdb, dC_b, dH_b, dWdb, NULL, cnt, D, rc);
        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)slab_bt[b * 544 + bi] * k + (size_t)bj_loc[bi];
            const f32 *gb = g_all + slot * rc, *ub = u_all + slot * rc;
            const f32 *dh = dH_b + (size_t)bi * rc;
            f32 *dg_o = dG_b + (size_t)bi * rc, *du_o = dU_b + (size_t)bi * rc;
            for (int i = 0; i < rc; ++i) {
                dg_o[i] = dh[i] * ub[i] * silu_grad_f32(gb[i]);
                du_o[i] = dh[i] * silu_f32(gb[i]);
            }
        }
        memset(dX_b, 0, (size_t)cnt * D * sizeof(f32));
        gemm_nt_bwd_1t(X_b, Wgb, dG_b, dX_b, dWgb, NULL, cnt, rc, D);
        gemm_nt_bwd_1t(X_b, Wub, dU_b, dX_b, dWub, NULL, cnt, rc, D);
    }
    /* Deterministic sequential scatter-add of dX_b into dX (zero races, bit-reproducible!) */
    for (int b = 0; b < M; ++b) {
        int cnt = slab_cnt[b];
        if (cnt == 0) continue;
        const f32 *dX_b = cold_sc + (size_t)b * per_c_bwd + (size_t)L * D;
        for (int bi = 0; bi < cnt; ++bi) {
            f32 *dxt = dX + (size_t)slab_bt[b * 544 + bi] * D;
            const f32 *src = dX_b + (size_t)bi * D;
            for (int i = 0; i < D; ++i) dxt[i] += src[i];
        }
    }

    /* 3. Router Backward */
    gemm_nt_bwd_1t(X, Wrx, dz_rt, dX, dWrx, dbr, L, M, D);
    if (S && sd > 0) {
        for (int t = 0; t < L; ++t) {
            const f32 *st = S + (size_t)t * sd;
            const f32 *dzt = dz_rt + (size_t)t * M;
            f32 *dst = dS ? (dS + (size_t)t * sd) : NULL;
            for (int b = 0; b < M; ++b) {
                f32 g = dzt[b];
                if (g == (f32)0.0) continue;
                const f32 *wsb = Wrs + (size_t)b * sd;
                f32 *dwsb = dWrs + (size_t)b * sd;
                for (int i = 0; i < sd; ++i) {
                    dwsb[i] += g * st[i];
                    if (dst) dst[i] += g * wsb[i];
                }
            }
        }
    }

    /* 4. Hot Butterfly Core Backward (4 parallel slice-chunks!) */
    #pragma omp parallel for schedule(static) if(L >= 16)
    for (int g = 0; g < G; ++g) {
        f32 *in_g = sl_in + (size_t)g * L * dg;
        f32 *dy_g = sl_dy + (size_t)g * L * dg;
        f32 *dx_g = sl_dx + (size_t)g * L * dg;
        f32 *dg_b = gb_all + (size_t)g * 3ULL * L * rg;
        f32 *du_b = dg_b + (size_t)L * rg;
        f32 *dh_b = du_b + (size_t)L * rg;
        for (int t = 0; t < L; ++t) {
            memcpy(in_g + (size_t)t * dg, h1  + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            memcpy(dy_g + (size_t)t * dg, du2 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        }
        const f32 *Wgg = W_st2 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *dWgg = dW_st2 + (size_t)g * grp_stride;
        f32 *dWug = dWgg + (size_t)rg * dg;
        f32 *dWdg = dWug + (size_t)rg * dg;
        const f32 *gg = st2_buf + (size_t)g * 3ULL * L * rg;
        const f32 *ug = gg + (size_t)L * rg;
        const f32 *hg = ug + (size_t)L * rg;

        memset(dh_b, 0, (size_t)L * rg * sizeof(f32));
        gemm_nt_bwd_1t(hg, Wdg, dy_g, dh_b, dWdg, NULL, L, dg, rg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) {
            dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
            du_b[i] = dh_b[i] * silu_f32(gg[i]);
        }
        memset(dx_g, 0, (size_t)L * dg * sizeof(f32));
        gemm_nt_bwd_1t(in_g, Wgg, dg_b, dx_g, dWgg, NULL, L, rg, dg);
        gemm_nt_bwd_1t(in_g, Wug, du_b, dx_g, dWug, NULL, L, rg, dg);
        for (int t = 0; t < L; ++t)
            memcpy(dh1 + (size_t)t * D + g * dg, dx_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
    }

    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) {
        const f32 *dh1t = dh1 + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) dxt[i] += dh1t[i];
        f32 dtmp[256];
        fwht_copy(dh1t, dtmp, D);
        f32 *du1t = du1 + (size_t)t * D;
        for (int i = 0; i < D; ++i) du1t[i] += dtmp[i];
    }

    #pragma omp parallel for schedule(static) if(L >= 16)
    for (int g = 0; g < G; ++g) {
        f32 *in_g = sl_in + (size_t)g * L * dg;
        f32 *dy_g = sl_dy + (size_t)g * L * dg;
        f32 *dx_g = sl_dx + (size_t)g * L * dg;
        f32 *dg_b = gb_all + (size_t)g * 3ULL * L * rg;
        f32 *du_b = dg_b + (size_t)L * rg;
        f32 *dh_b = du_b + (size_t)L * rg;
        for (int t = 0; t < L; ++t) {
            memcpy(in_g + (size_t)t * dg, X0  + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            memcpy(dy_g + (size_t)t * dg, du1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        }
        const f32 *Wgg = W_st1 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *dWgg = dW_st1 + (size_t)g * grp_stride;
        f32 *dWug = dWgg + (size_t)rg * dg;
        f32 *dWdg = dWug + (size_t)rg * dg;
        const f32 *gg = st1_buf + (size_t)g * 3ULL * L * rg;
        const f32 *ug = gg + (size_t)L * rg;
        const f32 *hg = ug + (size_t)L * rg;

        memset(dh_b, 0, (size_t)L * rg * sizeof(f32));
        gemm_nt_bwd_1t(hg, Wdg, dy_g, dh_b, dWdg, NULL, L, dg, rg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) {
            dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
            du_b[i] = dh_b[i] * silu_f32(gg[i]);
        }
        memset(dx_g, 0, (size_t)L * dg * sizeof(f32));
        gemm_nt_bwd_1t(in_g, Wgg, dg_b, dx_g, dWgg, NULL, L, rg, dg);
        gemm_nt_bwd_1t(in_g, Wug, du_b, dx_g, dWug, NULL, L, rg, dg);
        for (int t = 0; t < L; ++t)
            memcpy(dm1 + (size_t)t * D + g * dg, dx_g + (size_t)t * dg, (size_t)dg * sizeof(f32));
    }
    #pragma omp parallel for schedule(static) if(L >= 32)
    for (int t = 0; t < L; ++t) {
        f32 dx_tmp[256];
        fwht_copy(dm1 + (size_t)t * D, dx_tmp, D);
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) dxt[i] += dx_tmp[i];
    }
}

/* ---------- Public FFN Dispatch ---------- */

void p8v2_ffn_fwd(P8v2FfnConfig cfg, const f32 *params,
                  const f32 *X, const f32 *state_feat,
                  f32 *Y, int L, f32 *ws) {
    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        int D = cfg.D, df = cfg.d_ff;
        const f32 *Wg = params, *Wu = Wg + (size_t)df * D, *Wd = Wu + (size_t)df * D;
        f32 *g = ws, *u = g + (size_t)L * df, *h = u + (size_t)L * df;
        p7d_gemm_nt_fwd(X, Wg, NULL, g, L, df, D);
        p7d_gemm_nt_fwd(X, Wu, NULL, u, L, df, D);
        for (size_t i = 0; i < (size_t)L * df; ++i) h[i] = silu_f32(g[i]) * u[i];
        p7d_gemm_nt_fwd(h, Wd, NULL, Y, L, D, df);
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        d2_v2_fwd(cfg, params, X, state_feat, Y, L, ws);
    } else {
        d12_fwd(cfg, params, X, state_feat, Y, L, ws);
    }
}

void p8v2_ffn_bwd(P8v2FfnConfig cfg, const f32 *params,
                  const f32 *X, const f32 *state_feat,
                  const f32 *dY, f32 *dX, f32 *d_state_feat,
                  f32 *d_params, int L, const f32 *ws, f32 *gws) {
    if (cfg.variant == P8V2_COMBO_A_SWIGLU) {
        int D = cfg.D, df = cfg.d_ff;
        const f32 *Wg = params, *Wu = Wg + (size_t)df * D, *Wd = Wu + (size_t)df * D;
        f32 *dWg = d_params, *dWu = dWg + (size_t)df * D, *dWd = dWu + (size_t)df * D;
        const f32 *g = ws, *u = g + (size_t)L * df, *h = u + (size_t)L * df;
        f32 *dg = gws, *du = dg + (size_t)L * df, *dh = du + (size_t)L * df;
        memset(dh, 0, (size_t)L * df * sizeof(f32));
        p7d_gemm_nt_bwd(h, Wd, dY, dh, dWd, NULL, L, D, df);
        for (size_t i = 0; i < (size_t)L * df; ++i) {
            dg[i] = dh[i] * u[i] * silu_grad_f32(g[i]);
            du[i] = dh[i] * silu_f32(g[i]);
        }
        p7d_gemm_nt_bwd(X, Wg, dg, dX, dWg, NULL, L, df, D);
        p7d_gemm_nt_bwd(X, Wu, du, dX, dWu, NULL, L, df, D);
    } else if (cfg.variant == P8V2_D2_V2_PAR50 || cfg.variant == P8V2_D2_V2_PAR75) {
        d2_v2_bwd(cfg, params, state_feat, dY, dX, d_state_feat, d_params, L, ws, gws);
    } else {
        d12_bwd(cfg, params, X, state_feat, dY, dX, d_state_feat, d_params, L, ws, gws);
    }
}

/* ---------- Fast 2-Bit / 1-Bit LM-Head Sieve Index & Timed Evaluator ---------- */

void p8v2_sieve_build(const P8v2Model *m, int bits, P8v2LmSieveIndex *idx) {
    int V = m->cfg.V, D = m->cfg.D;
    idx->V = V; idx->D = D; idx->bits = bits;
    idx->row_sc = (f32 *)calloc((size_t)V, sizeof(f32));
    idx->q_mat  = (int8_t *)calloc((size_t)V * D, sizeof(int8_t));
    for (int v = 0; v < V; ++v) {
        const f32 *wv = m->W_head + (size_t)v * D;
        if (bits == 1) {
            f32 sa = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                sa += fabsf(wv[i]);
                idx->q_mat[(size_t)v * D + i] = (wv[i] >= (f32)0.0) ? 1 : -1;
            }
            idx->row_sc[v] = sa / (f32)D;
        } else {
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += wv[i] * wv[i];
            f32 sigma = sqrtf(ss / (f32)D + (f32)1e-12);
            f32 thr = (f32)0.9816 * sigma;
            f32 num = (f32)0.0, den = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                int8_t qv = (wv[i] >= thr) ? 3 : ((wv[i] >= (f32)0.0) ? 1 : ((wv[i] <= -thr) ? -3 : -1));
                idx->q_mat[(size_t)v * D + i] = qv;
                num += wv[i] * (f32)qv;
                den += (f32)(qv * qv);
            }
            idx->row_sc[v] = (den > (f32)0.0) ? (num / den) : (f32)0.0;
        }
    }
}

void p8v2_sieve_free(P8v2LmSieveIndex *idx) {
    free(idx->row_sc); free(idx->q_mat);
    memset(idx, 0, sizeof(*idx));
}

void p8v2_eval_lm_head_sieve(const P8v2Model *m, const f32 *x_fn_all, const int *targets_all,
                             int n_eval, int bits, int top_k, P8v2SieveMetrics *out) {
    const int V = m->cfg.V, D = m->cfg.D;
    if (top_k > V) top_k = V;
    P8v2LmSieveIndex idx;
    p8v2_sieve_build(m, bits, &idx);

    f32 *ex_f = (f32 *)calloc((size_t)V, sizeof(f32));
    f32 *co_f = (f32 *)calloc((size_t)V, sizeof(f32));
    double *p_ex = (double *)calloc((size_t)V, sizeof(double));
    double *p_sv = (double *)calloc((size_t)V, sizeof(double));
    int *order = (int *)calloc((size_t)V, sizeof(int));

    double sum_nll_ex = 0.0, sum_nll_sv = 0.0, sum_kl = 0.0;
    int top1_ok = 0, tgt_hit = 0;

    /* Quantize activations to int16 for ultra-fast integer Stage-1 coarse scoring */
    double t_ex_total = 0.0, t_sv_total = 0.0;
    int16_t xq[256];

    for (int t = 0; t < n_eval; ++t) {
        const f32 *xt = x_fn_all + (size_t)t * D;
        int tgt = targets_all[t];

        /* 1. Timed Exact W_head */
#ifdef _OPENMP
        double t0 = omp_get_wtime();
#else
        double t0 = 0.0;
#endif
        int ex_arg = 0;
        f32 ex_max = (f32)-1e30;
        for (int v = 0; v < V; ++v) {
            const f32 *wv = m->W_head + (size_t)v * D;
            f32 d = m->b_head[v];
            for (int i = 0; i < D; ++i) d += wv[i] * xt[i];
            ex_f[v] = d;
            if (d > ex_max) { ex_max = d; ex_arg = v; }
        }
#ifdef _OPENMP
        double t1 = omp_get_wtime();
#else
        double t1 = 0.0;
#endif
        t_ex_total += (t1 - t0);

        /* 2. Timed 2-Stage Sieve W_head (int8 x int16 Stage 1 + exact FP32 Stage 2 on Top-K) */
#ifdef _OPENMP
        double s0 = omp_get_wtime();
#else
        double s0 = 0.0;
#endif
        f32 amax = (f32)1e-8;
        for (int i = 0; i < D; ++i) { f32 a = fabsf(xt[i]); if (a > amax) amax = a; }
        f32 x_scale = amax / (f32)127.0;
        f32 inv_xs = (f32)127.0 / amax;
        for (int i = 0; i < D; ++i) xq[i] = (int16_t)lrintf((double)(xt[i] * inv_xs));

        int heap_sz = 0;
        for (int v = 0; v < V; ++v) {
            const int8_t *qv = idx.q_mat + (size_t)v * D;
            int32_t acc = 0;
            for (int i = 0; i < D; ++i) acc += (int32_t)qv[i] * (int32_t)xq[i];
            f32 sc = (f32)acc * (idx.row_sc[v] * x_scale) + m->b_head[v];
            co_f[v] = sc;
            if (heap_sz < top_k) {
                int pos = heap_sz++;
                order[pos] = v;
                while (pos > 0) {
                    int par = (pos - 1) >> 1;
                    if (co_f[order[par]] <= co_f[order[pos]]) break;
                    int tmp = order[par]; order[par] = order[pos]; order[pos] = tmp;
                    pos = par;
                }
            } else if (sc > co_f[order[0]]) {
                order[0] = v;
                int pos = 0;
                for (;;) {
                    int l = 2 * pos + 1, r = l + 1, sm = pos;
                    if (l < top_k && co_f[order[l]] < co_f[order[sm]]) sm = l;
                    if (r < top_k && co_f[order[r]] < co_f[order[sm]]) sm = r;
                    if (sm == pos) break;
                    int tmp = order[pos]; order[pos] = order[sm]; order[sm] = tmp;
                    pos = sm;
                }
            }
        }
        int sv_arg = order[0];
        f32 sv_arg_val = (f32)-1e30;
        int hit = 0;
        for (int j = 0; j < top_k; ++j) {
            int v = order[j];
            const f32 *wv = m->W_head + (size_t)v * D;
            f32 d = m->b_head[v];
            for (int i = 0; i < D; ++i) d += wv[i] * xt[i];
            co_f[v] = d;
            if (v == tgt) hit = 1;
            if (d > sv_arg_val) { sv_arg_val = d; sv_arg = v; }
        }
#ifdef _OPENMP
        double s1 = omp_get_wtime();
#else
        double s1 = 0.0;
#endif
        t_sv_total += (s1 - s0);

        if (hit) tgt_hit++;
        if (sv_arg == ex_arg) top1_ok++;

        double sv_max = (double)co_f[0];
        for (int v = 1; v < V; ++v) if ((double)co_f[v] > sv_max) sv_max = (double)co_f[v];
        double sex = 0.0, ssv = 0.0;
        for (int v = 0; v < V; ++v) {
            p_ex[v] = exp((double)ex_f[v] - (double)ex_max); sex += p_ex[v];
            p_sv[v] = exp((double)co_f[v] - sv_max);         ssv += p_sv[v];
        }
        double inv_ex = 1.0 / sex, inv_sv = 1.0 / ssv;
        double kl = 0.0;
        for (int v = 0; v < V; ++v) {
            double pe = p_ex[v] * inv_ex, ps = p_sv[v] * inv_sv;
            if (pe > 1e-15) kl += pe * log(pe / (ps + 1e-30));
        }
        sum_nll_ex += -log(p_ex[tgt] * inv_ex + 1e-30);
        sum_nll_sv += -log(p_sv[tgt] * inv_sv + 1e-30);
        sum_kl += kl;
    }

    double coarse_bytes     = (double)V * ((double)D * (double)bits / 8.0 + 2.0);
    double exact_fp32_bytes = (double)V * (double)D * 4.0;
    double fine_fp32_bytes  = (double)top_k * (double)D * 4.0;
    double exact_q4_bytes   = (double)V * (double)D * 0.5625;
    double fine_q4_bytes    = (double)top_k * (double)D * 0.5625;

    out->bits          = bits;
    out->top_k         = top_k;
    out->exact_ppl     = exp(sum_nll_ex / (double)n_eval);
    out->sieve_ppl     = exp(sum_nll_sv / (double)n_eval);
    out->top1_match    = (double)top1_ok / (double)n_eval;
    out->target_recall = (double)tgt_hit / (double)n_eval;
    out->mean_kl       = sum_kl / (double)n_eval;
    out->exact_us_tok  = (t_ex_total * 1e6) / (double)n_eval;
    out->sieve_us_tok  = (t_sv_total * 1e6) / (double)n_eval;
    out->bw_ratio_fp32 = (coarse_bytes + fine_fp32_bytes) / exact_fp32_bytes;
    out->bw_ratio_q4   = (coarse_bytes + fine_q4_bytes) / exact_q4_bytes;

    p8v2_sieve_free(&idx);
    free(ex_f); free(co_f); free(p_ex); free(p_sv); free(order);
}
