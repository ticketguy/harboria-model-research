#include "p8c_chunk.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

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

/* Deterministic Top-K selection over n scores (returns indices sorted descending by score). */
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

size_t p8c_ffn_param_count(P8cFfnConfig cfg) {
    size_t D = (size_t)cfg.D;
    size_t sd = (size_t)cfg.state_dim;
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        return 3ULL * D * (size_t)cfg.d_ff;
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        size_t stem = 3ULL * D * (size_t)cfg.r_stem;
        size_t chunks = (size_t)cfg.n_chunks * 3ULL * D * (size_t)cfg.r_chunk;
        size_t router = (size_t)cfg.n_chunks * (D + sd + 1ULL);
        size_t coord = 2ULL * D;
        return stem + chunks + router + coord;
    } else {
        /* Design 2: 2 FWHT-interleaved butterfly stages of G parallel slice-chunks + alpha1[D] */
        size_t stage = 3ULL * D * (size_t)cfg.r_group; /* G * 3 * (D/G) * r_group */
        return 2ULL * stage + D;
    }
}

size_t p8c_ffn_active_param_count(P8cFfnConfig cfg) {
    size_t D = (size_t)cfg.D;
    size_t sd = (size_t)cfg.state_dim;
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        return 3ULL * D * (size_t)cfg.d_ff;
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        size_t stem = 3ULL * D * (size_t)cfg.r_stem;
        size_t active_chunks = (size_t)cfg.top_k * 3ULL * D * (size_t)cfg.r_chunk;
        size_t router = (size_t)cfg.n_chunks * (D + sd + 1ULL);
        size_t coord = 2ULL * D;
        return stem + active_chunks + router + coord;
    } else {
        return p8c_ffn_param_count(cfg);
    }
}

size_t p8c_ffn_ws_floats(P8cFfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D;
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        return 3ULL * L * (size_t)cfg.d_ff + 64ULL;
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        size_t rs = (size_t)cfg.r_stem, M = (size_t)cfg.n_chunks;
        size_t k = (size_t)cfg.top_k, rc = (size_t)cfg.r_chunk;
        return 3ULL * L * rs           /* g0, u0, h0 */
             + 4ULL * L * D            /* y_stem, s_hat, u_hat, q */
             + L                       /* inv_q */
             + L * M                   /* router logits z */
             + L * k * 2ULL            /* topk_idx (as f32 bits/int), topk_p */
             + 2ULL * L * k * rc       /* g_all, u_all */
             + 2ULL * L * k * D        /* c_hat, w_hat? actually c_hat + temp X_b/G_b/U_b/H_b/C_b */
             + L * (D + 3ULL * rc + D) /* grouped chunk scratch */
             + 256ULL;
    } else {
        size_t rg = (size_t)cfg.r_group, G = (size_t)cfg.n_groups;
        size_t dg = D / G;
        return 5ULL * L * D            /* X0, u1, m1, h1, s2 */
             + 2ULL * G * 3ULL * L * rg/* stage1 & stage2 g, u, h */
             + 2ULL * L * dg           /* slice gather scratch */
             + 256ULL;
    }
}

size_t p8c_ffn_grad_ws_floats(P8cFfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D;
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        return 3ULL * L * (size_t)cfg.d_ff + 64ULL;
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        size_t rs = (size_t)cfg.r_stem, M = (size_t)cfg.n_chunks;
        size_t k = (size_t)cfg.top_k, rc = (size_t)cfg.r_chunk;
        return 3ULL * L * rs           /* dg0, du0, dh0 */
             + L * D                   /* dy_stem */
             + L * k * D               /* dc_all */
             + L * M                   /* dz_router */
             + L * (2ULL * D + 3ULL * rc) /* grouped chunk bwd scratch: X_b, dX_b, dC_b, dG_b, dU_b, dH_b */
             + 256ULL;
    } else {
        size_t rg = (size_t)cfg.r_group, G = (size_t)cfg.n_groups;
        size_t dg = D / G;
        return 4ULL * L * D            /* du1, dm1, dh1, du2 */
             + 3ULL * L * rg           /* dg, du, dh per slice */
             + 3ULL * L * dg           /* slice scratch */
             + 256ULL;
    }
}

/* ---------- Parameter Initialization ---------- */

void p8c_ffn_init(P8cFfnConfig cfg, f32 *params, uint64_t *rng, int n_layers) {
    size_t D = (size_t)cfg.D;
    size_t sd = (size_t)cfg.state_dim;
    f32 s_d = (f32)1.0 / sqrtf((f32)D);
    f32 s_res = s_d / sqrtf((f32)2.0 * (f32)n_layers);

    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        size_t df = (size_t)cfg.d_ff;
        f32 s_df = (f32)1.0 / sqrtf((f32)df);
        f32 s_dres = s_df / sqrtf((f32)2.0 * (f32)n_layers);
        f32 *Wg = params;
        f32 *Wu = Wg + df * D;
        f32 *Wd = Wu + df * D;
        p7d_init_mat(Wg, df * D, rng, s_d);
        p7d_init_mat(Wu, df * D, rng, s_d);
        p7d_init_mat(Wd, D * df, rng, s_dres);
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        size_t rs = (size_t)cfg.r_stem, M = (size_t)cfg.n_chunks, rc = (size_t)cfg.r_chunk;
        f32 s_rs_res = ((f32)1.0 / sqrtf((f32)rs)) / sqrtf((f32)2.0 * (f32)n_layers);
        f32 s_rc_res = ((f32)1.0 / sqrtf((f32)rc)) / sqrtf((f32)2.0 * (f32)n_layers);
        f32 *p = params;
        p7d_init_mat(p, rs * D, rng, s_d); p += rs * D;
        p7d_init_mat(p, rs * D, rng, s_d); p += rs * D;
        p7d_init_mat(p, D * rs, rng, s_rs_res); p += D * rs;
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
        /* Cross-Coordinator alpha1, alpha2 */
        for (size_t i = 0; i < D; ++i) p[i] = (f32)0.1;
        p += D;
        for (size_t i = 0; i < D; ++i) p[i] = (f32)0.1;
    } else {
        /* Design 2: 2 stages of G slice-chunks (dg = D/G, hidden rg) + alpha1[D] */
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
        (void)s_res;
    }
}

/* ---------- Forward Kernels ---------- */

static void d1_fwd(P8cFfnConfig cfg, const f32 *P8C_RESTRICT params,
                   const f32 *P8C_RESTRICT X, const f32 *P8C_RESTRICT S,
                   f32 *P8C_RESTRICT Y, int L, f32 *P8C_RESTRICT ws) {
    const int D = cfg.D, sd = cfg.state_dim;
    const int rs = cfg.r_stem, M = cfg.n_chunks, k = cfg.top_k, rc = cfg.r_chunk;
    const size_t chunk_stride = 3ULL * (size_t)D * (size_t)rc;

    const f32 *Wg0 = params;
    const f32 *Wu0 = Wg0 + (size_t)rs * D;
    const f32 *Wd0 = Wu0 + (size_t)rs * D;
    const f32 *W_chunks = Wd0 + (size_t)D * rs;
    const f32 *Wrx = W_chunks + (size_t)M * chunk_stride;
    const f32 *Wrs = Wrx + (size_t)M * D;
    const f32 *br  = Wrs + (size_t)M * sd;
    const f32 *alpha1 = br + M;
    const f32 *alpha2 = alpha1 + D;

    /* Workspace slices */
    f32 *g0     = ws;
    f32 *u0     = g0 + (size_t)L * rs;
    f32 *h0     = u0 + (size_t)L * rs;
    f32 *y_stem = h0 + (size_t)L * rs;
    f32 *s_hat  = y_stem + (size_t)L * D;
    f32 *u_hat  = s_hat + (size_t)L * D;
    f32 *q_buf  = u_hat + (size_t)L * D;
    f32 *inv_q  = q_buf + (size_t)L * D;
    f32 *z_rt   = inv_q + (size_t)L;
    f32 *tk_idx = z_rt + (size_t)L * M;
    f32 *tk_p   = tk_idx + (size_t)L * k;
    f32 *g_all  = tk_p + (size_t)L * k;
    f32 *u_all  = g_all + (size_t)L * k * rc;
    f32 *c_hat  = u_all + (size_t)L * k * rc;
    f32 *X_b    = c_hat + (size_t)L * k * D;
    f32 *G_b    = X_b + (size_t)L * D;
    f32 *U_b    = G_b + (size_t)L * rc;
    f32 *H_b    = U_b + (size_t)L * rc;
    f32 *C_b    = H_b + (size_t)L * rc;

    /* 1. Always-on Grammar Stem (1 batched GEMM across all L tokens) */
    p7d_gemm_nt_fwd(X, Wg0, NULL, g0, L, rs, D);
    p7d_gemm_nt_fwd(X, Wu0, NULL, u0, L, rs, D);
    for (size_t i = 0; i < (size_t)L * rs; ++i) h0[i] = silu_f32(g0[i]) * u0[i];
    p7d_gemm_nt_fwd(h0, Wd0, NULL, y_stem, L, D, rs);

    /* 2. State-Conditioned Routing (Exact OR 2-Stage 1-Bit Coarse-to-Fine Sieve) */
    if (!cfg.use_sieve) {
        p7d_gemm_nt_fwd(X, Wrx, br, z_rt, L, M, D);
        if (S && sd > 0) {
            for (int t = 0; t < L; ++t) {
                const f32 *st = S + (size_t)t * sd;
                f32 *zt = z_rt + (size_t)t * M;
                for (int b = 0; b < M; ++b) {
                    const f32 *wsb = Wrs + (size_t)b * sd;
                    f32 acc = (f32)0.0;
                    for (int i = 0; i < sd; ++i) acc += wsb[i] * st[i];
                    zt[b] += acc;
                }
            }
        }
        for (int t = 0; t < L; ++t) {
            const f32 *zt = z_rt + (size_t)t * M;
            int sel[16];
            select_topk_subset(zt, NULL, M, k, sel);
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
    } else {
        /* Precompute 1-bit sign sketch & L1 row scales of Wrx (matches Lila 1-bit sieve) */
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
        int m1 = cfg.sieve_short;
        if (m1 < k) m1 = k;
        if (m1 > M) m1 = M;

        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            const f32 *st = (S && sd > 0) ? (S + (size_t)t * sd) : NULL;
            f32 *zt = z_rt + (size_t)t * M;
            f32 z_coarse[64];
            f32 s_part[64];
            /* Stage 1: 1-bit coarse sieve over all M chunks */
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
            select_topk_subset(z_coarse, NULL, M, m1, shortlist);
            /* Stage 2: exact fine router score ONLY on Stage-1 shortlist */
            for (int si = 0; si < m1; ++si) {
                int b = shortlist[si];
                const f32 *wr = Wrx + (size_t)b * D;
                f32 dot_ex = (f32)0.0;
                for (int i = 0; i < D; ++i) dot_ex += wr[i] * xt[i];
                zt[b] = dot_ex + s_part[b];
            }
            int sel[16];
            select_topk_subset(zt, shortlist, m1, k, sel);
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
    }

    /* 3. Grouped Batched Active Chunk Execution (cache-local contiguous blocks) */
    int bucket_t[544 * 4];
    int bucket_j[544 * 4];
    for (int b = 0; b < M; ++b) {
        int cnt = 0;
        for (int t = 0; t < L; ++t) {
            for (int j = 0; j < k; ++j) {
                if ((int)tk_idx[(size_t)t * k + j] == b) {
                    bucket_t[cnt] = t;
                    bucket_j[cnt] = j;
                    memcpy(X_b + (size_t)cnt * D, X + (size_t)t * D, (size_t)D * sizeof(f32));
                    cnt++;
                }
            }
        }
        if (cnt == 0) continue;
        const f32 *Wgb = W_chunks + (size_t)b * chunk_stride;
        const f32 *Wub = Wgb + (size_t)rc * D;
        const f32 *Wdb = Wub + (size_t)rc * D;
        p7d_gemm_nt_fwd(X_b, Wgb, NULL, G_b, cnt, rc, D);
        p7d_gemm_nt_fwd(X_b, Wub, NULL, U_b, cnt, rc, D);
        for (size_t i = 0; i < (size_t)cnt * rc; ++i) H_b[i] = silu_f32(G_b[i]) * U_b[i];
        p7d_gemm_nt_fwd(H_b, Wdb, NULL, C_b, cnt, D, rc);
        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)bucket_t[bi] * k + (size_t)bucket_j[bi];
            memcpy(g_all + slot * rc, G_b + (size_t)bi * rc, (size_t)rc * sizeof(f32));
            memcpy(u_all + slot * rc, U_b + (size_t)bi * rc, (size_t)rc * sizeof(f32));
            fwht_copy(C_b + (size_t)bi * D, c_hat + slot * D, D);
        }
    }

    /* 4. Cross-Coordinator: Hadamard Stem-x-Chunk + Pairwise Chunk-x-Chunk Interaction */
    f32 inv_D = (f32)1.0 / (f32)D;
    for (int t = 0; t < L; ++t) {
        f32 *sh = s_hat + (size_t)t * D;
        f32 *uh = u_hat + (size_t)t * D;
        f32 *qt = q_buf + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        fwht_copy(y_stem + (size_t)t * D, sh, D);

        f32 sum_w2[256];
        for (int i = 0; i < D; ++i) { uh[i] = (f32)0.0; sum_w2[i] = (f32)0.0; }
        for (int j = 0; j < k; ++j) {
            size_t slot = (size_t)t * k + (size_t)j;
            f32 pj = tk_p[slot];
            const f32 *ch = c_hat + slot * D;
            for (int i = 0; i < D; ++i) {
                f32 w = pj * ch[i];
                uh[i] += w;
                sum_w2[i] += w * w;
            }
        }
        f32 mq = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 qi = (f32)0.5 * (uh[i] * uh[i] - sum_w2[i]);
            qt[i] = qi;
            mq += fabsf(qi);
        }
        f32 iq = (f32)1.0 / ((f32)1.0 + mq * inv_D);
        inv_q[t] = iq;

        for (int i = 0; i < D; ++i) {
            f32 qh = qt[i] * iq;
            yt[i] = sh[i] + uh[i] + alpha1[i] * silu_f32(sh[i]) * uh[i] + alpha2[i] * qh;
        }
        fwht_inplace(yt, D);
    }
}

static void d1_bwd(P8cFfnConfig cfg, const f32 *P8C_RESTRICT params,
                   const f32 *P8C_RESTRICT X, const f32 *P8C_RESTRICT S,
                   const f32 *P8C_RESTRICT dY, f32 *P8C_RESTRICT dX, f32 *P8C_RESTRICT dS,
                   f32 *P8C_RESTRICT d_params, int L, const f32 *P8C_RESTRICT ws, f32 *P8C_RESTRICT gws) {
    const int D = cfg.D, sd = cfg.state_dim;
    const int rs = cfg.r_stem, M = cfg.n_chunks, k = cfg.top_k, rc = cfg.r_chunk;
    const size_t chunk_stride = 3ULL * (size_t)D * (size_t)rc;

    const f32 *Wg0 = params;
    const f32 *Wu0 = Wg0 + (size_t)rs * D;
    const f32 *Wd0 = Wu0 + (size_t)rs * D;
    const f32 *W_chunks = Wd0 + (size_t)D * rs;
    const f32 *Wrx = W_chunks + (size_t)M * chunk_stride;
    const f32 *Wrs = Wrx + (size_t)M * D;
    const f32 *br  = Wrs + (size_t)M * sd;
    const f32 *alpha1 = br + M;
    const f32 *alpha2 = alpha1 + D;

    f32 *dWg0 = d_params;
    f32 *dWu0 = dWg0 + (size_t)rs * D;
    f32 *dWd0 = dWu0 + (size_t)rs * D;
    f32 *dW_chunks = dWd0 + (size_t)D * rs;
    f32 *dWrx = dW_chunks + (size_t)M * chunk_stride;
    f32 *dWrs = dWrx + (size_t)M * D;
    f32 *dbr  = dWrs + (size_t)M * sd;
    f32 *da1  = dbr + M;
    f32 *da2  = da1 + D;

    /* Forward cache */
    const f32 *g0     = ws;
    const f32 *u0     = g0 + (size_t)L * rs;
    const f32 *h0     = u0 + (size_t)L * rs;
    const f32 *y_stem = h0 + (size_t)L * rs;
    const f32 *s_hat  = y_stem + (size_t)L * D;
    const f32 *u_hat  = s_hat + (size_t)L * D;
    const f32 *q_buf  = u_hat + (size_t)L * D;
    const f32 *inv_q  = q_buf + (size_t)L * D;
    const f32 *z_rt   = inv_q + (size_t)L;
    const f32 *tk_idx = z_rt + (size_t)L * M;
    const f32 *tk_p   = tk_idx + (size_t)L * k;
    const f32 *g_all  = tk_p + (size_t)L * k;
    const f32 *u_all  = g_all + (size_t)L * k * rc;
    const f32 *c_hat  = u_all + (size_t)L * k * rc;

    /* Backward scratch */
    f32 *dg0     = gws;
    f32 *du0     = dg0 + (size_t)L * rs;
    f32 *dh0     = du0 + (size_t)L * rs;
    f32 *dy_stem = dh0 + (size_t)L * rs;
    f32 *dc_all  = dy_stem + (size_t)L * D;
    f32 *dz_rt   = dc_all + (size_t)L * k * D;
    f32 *X_b     = dz_rt + (size_t)L * M;
    f32 *dX_b    = X_b + (size_t)L * D;
    f32 *dC_b    = dX_b + (size_t)L * D;
    f32 *dG_b    = dC_b + (size_t)L * D;
    f32 *dU_b    = dG_b + (size_t)L * rc;
    f32 *dH_b    = dU_b + (size_t)L * rc;

    memset(dz_rt, 0, (size_t)L * M * sizeof(f32));

    /* 1. Cross-Coordinator Backward + Router Softmax-over-TopK Backward */
    f32 inv_D = (f32)1.0 / (f32)D;
    for (int t = 0; t < L; ++t) {
        const f32 *sh = s_hat + (size_t)t * D;
        const f32 *uh = u_hat + (size_t)t * D;
        const f32 *qt = q_buf + (size_t)t * D;
        f32 iq = inv_q[t];

        f32 dyh[256], ds_vec[256], du_tot[256], dq_vec[256];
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
            da1[i] += dyh[i] * ss * uh[i];
            ds_vec[i] = dyh[i] * ((f32)1.0 + alpha1[i] * uh[i] * silu_grad_f32(sh[i]));
            du_tot[i] = dyh[i] * ((f32)1.0 + alpha1[i] * ss) + dq_vec[i] * uh[i];
        }
        fwht_copy(ds_vec, dy_stem + (size_t)t * D, D);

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

    /* 2. Grouped Batched Active Chunk Backward */
    int bucket_t[544 * 4];
    int bucket_j[544 * 4];
    for (int b = 0; b < M; ++b) {
        int cnt = 0;
        for (int t = 0; t < L; ++t) {
            for (int j = 0; j < k; ++j) {
                if ((int)tk_idx[(size_t)t * k + j] == b) {
                    bucket_t[cnt] = t;
                    bucket_j[cnt] = j;
                    size_t slot = (size_t)t * k + (size_t)j;
                    memcpy(X_b + (size_t)cnt * D, X + (size_t)t * D, (size_t)D * sizeof(f32));
                    memcpy(dC_b + (size_t)cnt * D, dc_all + slot * D, (size_t)D * sizeof(f32));
                    cnt++;
                }
            }
        }
        if (cnt == 0) continue;
        const f32 *Wgb = W_chunks + (size_t)b * chunk_stride;
        const f32 *Wub = Wgb + (size_t)rc * D;
        const f32 *Wdb = Wub + (size_t)rc * D;
        f32 *dWgb = dW_chunks + (size_t)b * chunk_stride;
        f32 *dWub = dWgb + (size_t)rc * D;
        f32 *dWdb = dWub + (size_t)rc * D;

        /* Reconstruct H_b into dG_b temporarily? Use dU_b as H_b first! */
        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)bucket_t[bi] * k + (size_t)bucket_j[bi];
            const f32 *gb = g_all + slot * rc;
            const f32 *ub = u_all + slot * rc;
            f32 *hb = dU_b + (size_t)bi * rc;
            for (int i = 0; i < rc; ++i) hb[i] = silu_f32(gb[i]) * ub[i];
        }
        memset(dH_b, 0, (size_t)cnt * rc * sizeof(f32));
        p7d_gemm_nt_bwd(dU_b, Wdb, dC_b, dH_b, dWdb, NULL, cnt, D, rc);
        for (int bi = 0; bi < cnt; ++bi) {
            size_t slot = (size_t)bucket_t[bi] * k + (size_t)bucket_j[bi];
            const f32 *gb = g_all + slot * rc;
            const f32 *ub = u_all + slot * rc;
            const f32 *dh = dH_b + (size_t)bi * rc;
            f32 *dg = dG_b + (size_t)bi * rc;
            f32 *du = dU_b + (size_t)bi * rc;
            for (int i = 0; i < rc; ++i) {
                dg[i] = dh[i] * ub[i] * silu_grad_f32(gb[i]);
                du[i] = dh[i] * silu_f32(gb[i]);
            }
        }
        memset(dX_b, 0, (size_t)cnt * D * sizeof(f32));
        p7d_gemm_nt_bwd(X_b, Wgb, dG_b, dX_b, dWgb, NULL, cnt, rc, D);
        p7d_gemm_nt_bwd(X_b, Wub, dU_b, dX_b, dWub, NULL, cnt, rc, D);
        for (int bi = 0; bi < cnt; ++bi) {
            f32 *dxt = dX + (size_t)bucket_t[bi] * D;
            const f32 *src = dX_b + (size_t)bi * D;
            for (int i = 0; i < D; ++i) dxt[i] += src[i];
        }
    }

    /* 3. Router Backward (Wrx, Wrs, br, dX, dS) */
    p7d_gemm_nt_bwd(X, Wrx, dz_rt, dX, dWrx, dbr, L, M, D);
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

    /* 4. Always-on Grammar Stem Backward */
    memset(dh0, 0, (size_t)L * rs * sizeof(f32));
    p7d_gemm_nt_bwd(h0, Wd0, dy_stem, dh0, dWd0, NULL, L, D, rs);
    for (size_t i = 0; i < (size_t)L * rs; ++i) {
        dg0[i] = dh0[i] * u0[i] * silu_grad_f32(g0[i]);
        du0[i] = dh0[i] * silu_f32(g0[i]);
    }
    p7d_gemm_nt_bwd(X, Wg0, dg0, dX, dWg0, NULL, L, rs, D);
    p7d_gemm_nt_bwd(X, Wu0, du0, dX, dWu0, NULL, L, rs, D);
}

static void d2_fwd(P8cFfnConfig cfg, const f32 *P8C_RESTRICT params,
                   const f32 *P8C_RESTRICT X, f32 *P8C_RESTRICT Y, int L, f32 *P8C_RESTRICT ws) {
    const int D = cfg.D, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const size_t grp_stride = 3ULL * (size_t)dg * (size_t)rg;
    const f32 *W_st1 = params;
    const f32 *W_st2 = W_st1 + (size_t)G * grp_stride;
    const f32 *alpha1 = W_st2 + (size_t)G * grp_stride;

    f32 *X0   = ws;
    f32 *u1   = X0 + (size_t)L * D;
    f32 *m1   = u1 + (size_t)L * D;
    f32 *h1   = m1 + (size_t)L * D;
    f32 *s2   = h1 + (size_t)L * D;
    f32 *st1_buf = s2 + (size_t)L * D; /* G * 3 * L * rg */
    f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;
    f32 *sl_in   = st2_buf + (size_t)G * 3ULL * L * rg;
    f32 *sl_out  = sl_in + (size_t)L * dg;

    for (int t = 0; t < L; ++t) fwht_copy(X + (size_t)t * D, X0 + (size_t)t * D, D);

    /* Stage 1: G parallel slice-chunks in Hadamard space */
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < L; ++t) {
            memcpy(sl_in + (size_t)t * dg, X0 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        }
        const f32 *Wgg = W_st1 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *gg = st1_buf + (size_t)g * 3ULL * L * rg;
        f32 *ug = gg + (size_t)L * rg;
        f32 *hg = ug + (size_t)L * rg;
        p7d_gemm_nt_fwd(sl_in, Wgg, NULL, gg, L, rg, dg);
        p7d_gemm_nt_fwd(sl_in, Wug, NULL, ug, L, rg, dg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
        p7d_gemm_nt_fwd(hg, Wdg, NULL, sl_out, L, dg, rg);
        for (int t = 0; t < L; ++t) {
            memcpy(u1 + (size_t)t * D + g * dg, sl_out + (size_t)t * dg, (size_t)dg * sizeof(f32));
        }
    }

    /* Global Butterfly Cross-Mix: m1 = FWHT(u1), h1 = X + m1 */
    for (int t = 0; t < L; ++t) {
        fwht_copy(u1 + (size_t)t * D, m1 + (size_t)t * D, D);
        const f32 *xt = X + (size_t)t * D;
        const f32 *mt = m1 + (size_t)t * D;
        f32 *ht = h1 + (size_t)t * D;
        for (int i = 0; i < D; ++i) ht[i] = xt[i] + mt[i];
    }

    /* Stage 2: G parallel slice-chunks in standard space */
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < L; ++t) {
            memcpy(sl_in + (size_t)t * dg, h1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
        }
        const f32 *Wgg = W_st2 + (size_t)g * grp_stride;
        const f32 *Wug = Wgg + (size_t)rg * dg;
        const f32 *Wdg = Wug + (size_t)rg * dg;
        f32 *gg = st2_buf + (size_t)g * 3ULL * L * rg;
        f32 *ug = gg + (size_t)L * rg;
        f32 *hg = ug + (size_t)L * rg;
        p7d_gemm_nt_fwd(sl_in, Wgg, NULL, gg, L, rg, dg);
        p7d_gemm_nt_fwd(sl_in, Wug, NULL, ug, L, rg, dg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) hg[i] = silu_f32(gg[i]) * ug[i];
        p7d_gemm_nt_fwd(hg, Wdg, NULL, sl_out, L, dg, rg);
        for (int t = 0; t < L; ++t) {
            memcpy(s2 + (size_t)t * D + g * dg, sl_out + (size_t)t * dg, (size_t)dg * sizeof(f32));
        }
    }

    /* Cross-Coordinator connecting Stage 1 (u1) and Stage 2 (FWHT(u2)) */
    for (int t = 0; t < L; ++t) {
        f32 *s2t = s2 + (size_t)t * D;
        const f32 *u1t = u1 + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        fwht_inplace(s2t, D);
        for (int i = 0; i < D; ++i) {
            yt[i] = u1t[i] + s2t[i] + alpha1[i] * silu_f32(u1t[i]) * s2t[i];
        }
        fwht_inplace(yt, D);
    }
}

static void d2_bwd(P8cFfnConfig cfg, const f32 *P8C_RESTRICT params,
                   const f32 *P8C_RESTRICT dY, f32 *P8C_RESTRICT dX,
                   f32 *P8C_RESTRICT d_params, int L, const f32 *P8C_RESTRICT ws, f32 *P8C_RESTRICT gws) {
    const int D = cfg.D, G = cfg.n_groups, dg = D / G, rg = cfg.r_group;
    const size_t grp_stride = 3ULL * (size_t)dg * (size_t)rg;
    const f32 *W_st1 = params;
    const f32 *W_st2 = W_st1 + (size_t)G * grp_stride;
    const f32 *alpha1 = W_st2 + (size_t)G * grp_stride;

    f32 *dW_st1 = d_params;
    f32 *dW_st2 = dW_st1 + (size_t)G * grp_stride;
    f32 *da1    = dW_st2 + (size_t)G * grp_stride;

    const f32 *X0   = ws;
    const f32 *u1   = X0 + (size_t)L * D;
    const f32 *m1   = u1 + (size_t)L * D;
    const f32 *h1   = m1 + (size_t)L * D;
    const f32 *s2   = h1 + (size_t)L * D;
    const f32 *st1_buf = s2 + (size_t)L * D;
    const f32 *st2_buf = st1_buf + (size_t)G * 3ULL * L * rg;

    f32 *du1   = gws;
    f32 *dm1   = du1 + (size_t)L * D;
    f32 *dh1   = dm1 + (size_t)L * D;
    f32 *du2   = dh1 + (size_t)L * D;
    f32 *dg_b  = du2 + (size_t)L * D;
    f32 *du_b  = dg_b + (size_t)L * rg;
    f32 *dh_b  = du_b + (size_t)L * rg;
    f32 *sl_in = dh_b + (size_t)L * rg;
    f32 *sl_dy = sl_in + (size_t)L * dg;
    f32 *sl_dx = sl_dy + (size_t)L * dg;

    /* 1. Cross-Coordinator Backward */
    for (int t = 0; t < L; ++t) {
        const f32 *u1t = u1 + (size_t)t * D;
        const f32 *s2t = s2 + (size_t)t * D;
        f32 *du1t = du1 + (size_t)t * D;
        f32 *du2t = du2 + (size_t)t * D;
        f32 dyh[256], ds2[256];
        fwht_copy(dY + (size_t)t * D, dyh, D);
        for (int i = 0; i < D; ++i) {
            f32 su1 = silu_f32(u1t[i]);
            da1[i] += dyh[i] * su1 * s2t[i];
            du1t[i] = dyh[i] * ((f32)1.0 + alpha1[i] * s2t[i] * silu_grad_f32(u1t[i]));
            ds2[i]  = dyh[i] * ((f32)1.0 + alpha1[i] * su1);
        }
        fwht_copy(ds2, du2t, D);
    }

    /* 2. Stage 2 Slice-Chunks Backward -> dh1 */
    memset(dh1, 0, (size_t)L * D * sizeof(f32));
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < L; ++t) {
            memcpy(sl_in + (size_t)t * dg, h1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            memcpy(sl_dy + (size_t)t * dg, du2 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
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
        p7d_gemm_nt_bwd(hg, Wdg, sl_dy, dh_b, dWdg, NULL, L, dg, rg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) {
            dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
            du_b[i] = dh_b[i] * silu_f32(gg[i]);
        }
        memset(sl_dx, 0, (size_t)L * dg * sizeof(f32));
        p7d_gemm_nt_bwd(sl_in, Wgg, dg_b, sl_dx, dWgg, NULL, L, rg, dg);
        p7d_gemm_nt_bwd(sl_in, Wug, du_b, sl_dx, dWug, NULL, L, rg, dg);
        for (int t = 0; t < L; ++t) {
            memcpy(dh1 + (size_t)t * D + g * dg, sl_dx + (size_t)t * dg, (size_t)dg * sizeof(f32));
        }
    }

    /* 3. Residual h1 = X + m1, m1 = FWHT(u1) -> add dh1 to dX and FWHT(dh1) to du1 */
    for (int t = 0; t < L; ++t) {
        const f32 *dh1t = dh1 + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) dxt[i] += dh1t[i];
        f32 dtmp[256];
        fwht_copy(dh1t, dtmp, D);
        f32 *du1t = du1 + (size_t)t * D;
        for (int i = 0; i < D; ++i) du1t[i] += dtmp[i];
    }

    /* 4. Stage 1 Slice-Chunks Backward -> dX0 -> FWHT(dX0) into dX */
    memset(dm1, 0, (size_t)L * D * sizeof(f32)); /* reuse dm1 as dX0 */
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < L; ++t) {
            memcpy(sl_in + (size_t)t * dg, X0 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
            memcpy(sl_dy + (size_t)t * dg, du1 + (size_t)t * D + g * dg, (size_t)dg * sizeof(f32));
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
        p7d_gemm_nt_bwd(hg, Wdg, sl_dy, dh_b, dWdg, NULL, L, dg, rg);
        for (size_t i = 0; i < (size_t)L * rg; ++i) {
            dg_b[i] = dh_b[i] * ug[i] * silu_grad_f32(gg[i]);
            du_b[i] = dh_b[i] * silu_f32(gg[i]);
        }
        memset(sl_dx, 0, (size_t)L * dg * sizeof(f32));
        p7d_gemm_nt_bwd(sl_in, Wgg, dg_b, sl_dx, dWgg, NULL, L, rg, dg);
        p7d_gemm_nt_bwd(sl_in, Wug, du_b, sl_dx, dWug, NULL, L, rg, dg);
        for (int t = 0; t < L; ++t) {
            memcpy(dm1 + (size_t)t * D + g * dg, sl_dx + (size_t)t * dg, (size_t)dg * sizeof(f32));
        }
    }
    for (int t = 0; t < L; ++t) {
        f32 dx_tmp[256];
        fwht_copy(dm1 + (size_t)t * D, dx_tmp, D);
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) dxt[i] += dx_tmp[i];
    }
}

/* ---------- Public FFN Dispatch ---------- */

void p8c_ffn_fwd(P8cFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 f32 *Y, int L, f32 *ws) {
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        int D = cfg.D, df = cfg.d_ff;
        const f32 *Wg = params;
        const f32 *Wu = Wg + (size_t)df * D;
        const f32 *Wd = Wu + (size_t)df * D;
        f32 *g = ws;
        f32 *u = g + (size_t)L * df;
        f32 *h = u + (size_t)L * df;
        p7d_gemm_nt_fwd(X, Wg, NULL, g, L, df, D);
        p7d_gemm_nt_fwd(X, Wu, NULL, u, L, df, D);
        for (size_t i = 0; i < (size_t)L * df; ++i) h[i] = silu_f32(g[i]) * u[i];
        p7d_gemm_nt_fwd(h, Wd, NULL, Y, L, D, df);
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        d1_fwd(cfg, params, X, state_feat, Y, L, ws);
    } else {
        d2_fwd(cfg, params, X, Y, L, ws);
    }
}

void p8c_ffn_bwd(P8cFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 const f32 *dY, f32 *dX, f32 *d_state_feat,
                 f32 *d_params, int L, const f32 *ws, f32 *gws) {
    if (cfg.variant == P8C_COMBO_A_SWIGLU || cfg.variant == P8C_COMBO_A_SWIGLU50) {
        int D = cfg.D, df = cfg.d_ff;
        const f32 *Wg = params;
        const f32 *Wu = Wg + (size_t)df * D;
        const f32 *Wd = Wu + (size_t)df * D;
        f32 *dWg = d_params;
        f32 *dWu = dWg + (size_t)df * D;
        f32 *dWd = dWu + (size_t)df * D;
        const f32 *g = ws;
        const f32 *u = g + (size_t)L * df;
        const f32 *h = u + (size_t)L * df;
        f32 *dg = gws;
        f32 *du = dg + (size_t)L * df;
        f32 *dh = du + (size_t)L * df;
        memset(dh, 0, (size_t)L * df * sizeof(f32));
        p7d_gemm_nt_bwd(h, Wd, dY, dh, dWd, NULL, L, D, df);
        for (size_t i = 0; i < (size_t)L * df; ++i) {
            dg[i] = dh[i] * u[i] * silu_grad_f32(g[i]);
            du[i] = dh[i] * silu_f32(g[i]);
        }
        p7d_gemm_nt_bwd(X, Wg, dg, dX, dWg, NULL, L, df, D);
        p7d_gemm_nt_bwd(X, Wu, du, dX, dWu, NULL, L, df, D);
    } else if (cfg.variant == P8C_D1_CHUNK_COORD || cfg.variant == P8C_D1_CHUNK_COORD_SIEVE) {
        d1_bwd(cfg, params, X, state_feat, dY, dX, d_state_feat, d_params, L, ws, gws);
    } else {
        d2_bwd(cfg, params, dY, dX, d_params, L, ws, gws);
    }
}

/* ---------- 2-Stage 1-Bit / 2-Bit Lila-Style LM-Head Sieve Audit ---------- */

void p8c_eval_lm_head_sieve(const P8cModel *m, const f32 *x_fn_all, const int *targets_all,
                            int n_eval, int bits, int top_k, P8cSieveMetrics *out) {
    const int V = m->cfg.V, D = m->cfg.D;
    if (top_k > V) top_k = V;

    /* Precompute quantized coarse sketch of W_head [V, D] */
    f32 *row_sc = (f32 *)calloc((size_t)V, sizeof(f32));
    int8_t *q_mat = (int8_t *)calloc((size_t)V * D, sizeof(int8_t));
    for (int v = 0; v < V; ++v) {
        const f32 *wv = m->W_head + (size_t)v * D;
        if (bits == 1) {
            f32 sa = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                sa += fabsf(wv[i]);
                q_mat[(size_t)v * D + i] = (wv[i] >= (f32)0.0) ? 1 : -1;
            }
            row_sc[v] = sa / (f32)D;
        } else {
            /* 2-bit symmetric Lloyd-Max levels {-3, -1, +1, +3} * (scale/2) */
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += wv[i] * wv[i];
            f32 sigma = sqrtf(ss / (f32)D + (f32)1e-12);
            f32 thr = (f32)0.9816 * sigma; /* optimal Gaussian 2-bit Lloyd-Max boundary */
            /* Best L2 fit scale: alpha = sum(w * q) / sum(q^2) for q in {-3,-1,1,3} */
            f32 num = (f32)0.0, den = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                int8_t qv;
                if (wv[i] >= thr)       qv = 3;
                else if (wv[i] >= 0.0)  qv = 1;
                else if (wv[i] <= -thr) qv = -3;
                else                    qv = -1;
                q_mat[(size_t)v * D + i] = qv;
                num += wv[i] * (f32)qv;
                den += (f32)(qv * qv);
            }
            row_sc[v] = (den > (f32)0.0) ? (num / den) : (f32)0.0;
        }
    }

    double *ex_log = (double *)calloc((size_t)V, sizeof(double));
    double *co_log = (double *)calloc((size_t)V, sizeof(double));
    double *sv_log = (double *)calloc((size_t)V, sizeof(double));
    double *p_ex   = (double *)calloc((size_t)V, sizeof(double));
    double *p_sv   = (double *)calloc((size_t)V, sizeof(double));
    int    *order  = (int *)calloc((size_t)V, sizeof(int));

    double sum_nll_ex = 0.0, sum_nll_sv = 0.0, sum_kl = 0.0;
    int top1_ok = 0, tgt_hit = 0;

    for (int t = 0; t < n_eval; ++t) {
        const f32 *xt = x_fn_all + (size_t)t * D;
        int tgt = targets_all[t];

        /* Exact & coarse scores */
        int ex_arg = 0;
        double ex_max = -1e30;
        for (int v = 0; v < V; ++v) {
            const f32 *wv = m->W_head + (size_t)v * D;
            const int8_t *qv = q_mat + (size_t)v * D;
            double de = (double)m->b_head[v];
            double dc = 0.0;
            for (int i = 0; i < D; ++i) {
                double xi = (double)xt[i];
                de += (double)wv[i] * xi;
                dc += (double)qv[i] * xi;
            }
            ex_log[v] = de;
            co_log[v] = (double)row_sc[v] * dc + (double)m->b_head[v];
            if (de > ex_max) { ex_max = de; ex_arg = v; }
        }

        /* Select top_k survivors from co_log using simple O(V * top_k) or partial sort */
        /* For V=2048, heap of size top_k is instant: use min-heap */
        int heap_sz = 0;
        for (int v = 0; v < V; ++v) {
            double sc = co_log[v];
            if (heap_sz < top_k) {
                int pos = heap_sz++;
                order[pos] = v;
                while (pos > 0) {
                    int par = (pos - 1) >> 1;
                    if (co_log[order[par]] <= co_log[order[pos]]) break;
                    int tmp = order[par]; order[par] = order[pos]; order[pos] = tmp;
                    pos = par;
                }
            } else if (sc > co_log[order[0]]) {
                order[0] = v;
                int pos = 0;
                for (;;) {
                    int l = 2 * pos + 1, r = l + 1, sm = pos;
                    if (l < top_k && co_log[order[l]] < co_log[order[sm]]) sm = l;
                    if (r < top_k && co_log[order[r]] < co_log[order[sm]]) sm = r;
                    if (sm == pos) break;
                    int tmp = order[pos]; order[pos] = order[sm]; order[sm] = tmp;
                    pos = sm;
                }
            }
        }

        /* Stage 2: exact logits on top_k survivors, coarse logits elsewhere */
        for (int v = 0; v < V; ++v) sv_log[v] = co_log[v];
        int sv_arg = order[0];
        double sv_arg_val = -1e30;
        int hit = 0;
        for (int j = 0; j < top_k; ++j) {
            int v = order[j];
            sv_log[v] = ex_log[v];
            if (v == tgt) hit = 1;
            if (ex_log[v] > sv_arg_val) { sv_arg_val = ex_log[v]; sv_arg = v; }
        }
        if (hit) tgt_hit++;
        if (sv_arg == ex_arg) top1_ok++;

        /* Softmax & KL(p_ex || p_sv) */
        double sv_max = sv_log[0];
        for (int v = 1; v < V; ++v) if (sv_log[v] > sv_max) sv_max = sv_log[v];
        double sex = 0.0, ssv = 0.0;
        for (int v = 0; v < V; ++v) {
            p_ex[v] = exp(ex_log[v] - ex_max); sex += p_ex[v];
            p_sv[v] = exp(sv_log[v] - sv_max); ssv += p_sv[v];
        }
        double inv_ex = 1.0 / sex, inv_sv = 1.0 / ssv;
        double kl = 0.0;
        for (int v = 0; v < V; ++v) {
            double pe = p_ex[v] * inv_ex;
            double ps = p_sv[v] * inv_sv;
            if (pe > 1e-15) kl += pe * log(pe / (ps + 1e-30));
        }
        sum_nll_ex += -log(p_ex[tgt] * inv_ex + 1e-30);
        sum_nll_sv += -log(p_sv[tgt] * inv_sv + 1e-30);
        sum_kl += kl;
    }

    double coarse_bytes = (double)V * ((double)D * (double)bits / 8.0 + 2.0); /* bits/w + FP16 scale */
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
    out->bw_ratio      = (coarse_bytes + fine_fp32_bytes) / exact_fp32_bytes;
    out->bw_ratio_q4   = (coarse_bytes + fine_q4_bytes) / exact_q4_bytes;

    free(row_sc); free(q_mat);
    free(ex_log); free(co_log); free(sv_log);
    free(p_ex); free(p_sv); free(order);
}
