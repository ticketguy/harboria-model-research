#include "p5_engine.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

const char *p5_arch_name(P5Arch arch) {
    switch (arch) {
        case P5_ROPE_TRANSFORMER:  return "RoPE-Transformer";
        case P5_KHL_V3:            return "KHL-v3 (HPH^T)";
        case P5_COMB_SET_DELTA:    return "Comb-Set-Delta";
        case P5_SPECTRAL_LAPLACE:  return "Spectral-Laplace";
        case P5_THERMO_METRIC:     return "Thermo-Metric-Slot";
        case P5_KHL_V4_SPECTRAL:   return "KHL-v4 (Spec-Lap)";
        case P5_GATED_DELTANET:    return "Gated-DeltaNet";
        case P5_KHL_HYBRID:        return "KHL-Hybrid (50/50)";
        case P5_KHL_V3_SPECADD:    return "KHL-v3+SpecAdd";
        default:                   return "Unknown";
    }
}

/* ---------- Deterministic PRNG ---------- */

static uint64_t p5_xorshift(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double p5_randu(uint64_t *rng) {
    return (double)(p5_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static f32 p5_randn(uint64_t *rng) {
    double u1 = p5_randu(rng);
    double u2 = p5_randu(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    return (f32)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

static void p5_init_mat(f32 *W, size_t n, uint64_t *rng, f32 scale) {
    for (size_t i = 0; i < n; ++i) W[i] = p5_randn(rng) * scale;
}

static inline f32 sig_f32(f32 x) {
    if (x >= (f32)0.0) { f32 z = expf(-x); return (f32)1.0 / ((f32)1.0 + z); }
    f32 z = expf(x); return z / ((f32)1.0 + z);
}

static inline f32 softplus_f32(f32 x) {
    if (x > (f32)20.0) return x;
    if (x < (f32)-20.0) return expf(x);
    return logf((f32)1.0 + expf(x));
}

static inline f32 silu_f32(f32 x) { return x * sig_f32(x); }

/* ---------- Shared 4-Token Blocked Float32 GEMM (AVX-512 + OpenMP) ---------- */

static void gemm_nt_fwd(const f32 *P5_RESTRICT X, const f32 *P5_RESTRICT W,
                        const f32 *P5_RESTRICT b, f32 *P5_RESTRICT Y,
                        int T, int M, int K) {
    int use_omp = ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        const f32 *w_row = W + (size_t)m * K;
        f32 bias = b ? b[m] : (f32)0.0;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const f32 *x0 = X + (size_t)(t + 0) * K;
            const f32 *x1 = X + (size_t)(t + 1) * K;
            const f32 *x2 = X + (size_t)(t + 2) * K;
            const f32 *x3 = X + (size_t)(t + 3) * K;
            f32 a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int k = 0; k < K; ++k) {
                f32 wk = w_row[k];
                a0 += x0[k] * wk; a1 += x1[k] * wk;
                a2 += x2[k] * wk; a3 += x3[k] * wk;
            }
            Y[(size_t)(t + 0) * M + m] = a0;
            Y[(size_t)(t + 1) * M + m] = a1;
            Y[(size_t)(t + 2) * M + m] = a2;
            Y[(size_t)(t + 3) * M + m] = a3;
        }
        for (; t < T; ++t) {
            const f32 *xt = X + (size_t)t * K;
            f32 acc = bias;
            for (int k = 0; k < K; ++k) acc += xt[k] * w_row[k];
            Y[(size_t)t * M + m] = acc;
        }
    }
}

static void gemm_nt_bwd(const f32 *P5_RESTRICT X, const f32 *P5_RESTRICT W,
                        const f32 *P5_RESTRICT dY, f32 *P5_RESTRICT dX,
                        f32 *P5_RESTRICT dW, f32 *P5_RESTRICT db,
                        int T, int M, int K) {
    int use_omp = ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        f32 *dw_row = dW + (size_t)m * K;
        f32 bs = (f32)0.0;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            f32 g0 = dY[(size_t)(t + 0) * M + m];
            f32 g1 = dY[(size_t)(t + 1) * M + m];
            f32 g2 = dY[(size_t)(t + 2) * M + m];
            f32 g3 = dY[(size_t)(t + 3) * M + m];
            bs += g0 + g1 + g2 + g3;
            const f32 *x0 = X + (size_t)(t + 0) * K;
            const f32 *x1 = X + (size_t)(t + 1) * K;
            const f32 *x2 = X + (size_t)(t + 2) * K;
            const f32 *x3 = X + (size_t)(t + 3) * K;
            for (int k = 0; k < K; ++k)
                dw_row[k] += g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        }
        for (; t < T; ++t) {
            f32 g = dY[(size_t)t * M + m];
            bs += g;
            const f32 *xt = X + (size_t)t * K;
            for (int k = 0; k < K; ++k) dw_row[k] += g * xt[k];
        }
        if (db) db[m] += bs;
    }
    int n_blk = (T + 3) / 4;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int blk = 0; blk < n_blk; ++blk) {
        int t0 = blk * 4;
        if (t0 + 3 < T) {
            f32 *dx0 = dX + (size_t)(t0 + 0) * K, *dx1 = dX + (size_t)(t0 + 1) * K;
            f32 *dx2 = dX + (size_t)(t0 + 2) * K, *dx3 = dX + (size_t)(t0 + 3) * K;
            const f32 *dy0 = dY + (size_t)(t0 + 0) * M, *dy1 = dY + (size_t)(t0 + 1) * M;
            const f32 *dy2 = dY + (size_t)(t0 + 2) * M, *dy3 = dY + (size_t)(t0 + 3) * M;
            for (int m = 0; m < M; ++m) {
                f32 g0 = dy0[m], g1 = dy1[m], g2 = dy2[m], g3 = dy3[m];
                const f32 *w_row = W + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    f32 wk = w_row[k];
                    dx0[k] += g0 * wk; dx1[k] += g1 * wk;
                    dx2[k] += g2 * wk; dx3[k] += g3 * wk;
                }
            }
        } else {
            for (int t = t0; t < T; ++t) {
                f32 *dxt = dX + (size_t)t * K;
                const f32 *dyt = dY + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    f32 g = dyt[m];
                    const f32 *w_row = W + (size_t)m * K;
                    for (int k = 0; k < K; ++k) dxt[k] += g * w_row[k];
                }
            }
        }
    }
}

static void rmsnorm_fwd_batch(const f32 *P5_RESTRICT X, const f32 *P5_RESTRICT g,
                              f32 *P5_RESTRICT Y, f32 *P5_RESTRICT inv_rms, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        f32 ss = (f32)0.0;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        f32 ir = (f32)1.0 / sqrtf(ss / (f32)D + (f32)1e-5);
        inv_rms[t] = ir;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
    }
}

static void rmsnorm_bwd_batch(const f32 *P5_RESTRICT X, const f32 *P5_RESTRICT g,
                              const f32 *P5_RESTRICT inv_rms, const f32 *P5_RESTRICT dY,
                              f32 *P5_RESTRICT dX, f32 *P5_RESTRICT dg, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D, ir = inv_rms[t], dot = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 u = xt[i] * ir;
            dot += (dyt[i] * g[i]) * u;
            dg[i] += dyt[i] * u;
        }
        dot /= (f32)D;
        for (int i = 0; i < D; ++i) {
            f32 u = xt[i] * ir;
            dxt[i] += ir * (dyt[i] * g[i] - u * dot);
        }
    }
}

/* ---------- Parameter Counting & Workspace Layout ---------- */

static size_t layer_param_count(P5Config cfg) {
    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H, d = D / H, C = D / 2;
    size_t common = 2 * D + 4 * D * D + 3 * D_ff * D;
    if (cfg.arch == P5_ROPE_TRANSFORMER) return common;
    if (cfg.arch == P5_KHL_V3) {
        return common + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C);
    }
    if (cfg.arch == P5_COMB_SET_DELTA) {
        /* W_bind + W_g1/b_g1 + W_g2/b_g2 + A[H*M*d] + scalars[1 + H] */
        return common + D * D + 2 * H * D + 2 * H + H * P5_SET_M * d + (1 + H);
    }
    if (cfg.arch == P5_SPECTRAL_LAPLACE) {
        /* W_bind + W_g1/b_g1 + W_g2/b_g2 + Omega[H*(M/2)*d] + phase[H*(M/2)] + scalars[1 + H] */
        size_t F = P5_SPEC_M / 2;
        return common + D * D + 2 * H * D + 2 * H + H * F * d + H * F + (1 + H);
    }
    if (cfg.arch == P5_THERMO_METRIC) {
        /* W_bind + W_g1/b_g1 + W_g2/b_g2 + scalars[1 + 5*H] */
        return common + D * D + 2 * H * D + 2 * H + (1 + 5 * H);
    }
    if (cfg.arch == P5_KHL_V4_SPECTRAL) {
        size_t F = P5_KHL4_M / 2;
        return common + D * D + 3 * H * D + 3 * H + H * F * d + H * F + (1 + H + 3 * C);
    }
    if (cfg.arch == P5_GATED_DELTANET) {
        /* W_bind + W_g1/b_g1 (beta) + W_g2/b_g2 (gam) + scalars[1] (rho_c) */
        return common + D * D + 2 * H * D + 2 * H + 1;
    }
    if (cfg.arch == P5_KHL_HYBRID) {
        size_t H_v3 = H / 2, H_sp = H - H_v3, F = P5_SPEC_M / 2;
        return common + D * D + (2 * H + 2 * H_v3) * D + (2 * H + 2 * H_v3)
               + H_sp * F * d + H_sp * F + (1 + H + 3 * C);
    }
    /* P5_KHL_V3_SPECADD:
     * Full KHL-v3 (W_bind + 4 gates + scalars[1 + H + 3*C])
     * + Parallel Spectral-Laplace M=64 (2 gates + Omega[H*F*d] + phase[H*F] + scalars[2*H: bw_raw, sp_mix]) */
    {
        size_t F = P5_SPEC_M / 2;
        return common + D * D + 6 * H * D + 6 * H + H * F * d + H * F + (1 + 3 * H + 3 * C);
    }
}

size_t p5_count_params(P5Config cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D;
    return V * D + (size_t)cfg.n_layers * layer_param_count(cfg) + D + V * D + V;
}

static size_t seq_layer_ws_floats(P5Config cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2;
    size_t tL = (size_t)L;
    if (cfg.arch == P5_ROPE_TRANSFORMER) {
        return 5 * tL * D + H * tL * tL + 64;
    }
    if (cfg.arch == P5_KHL_V3) {
        return (15 * tL + 1) * D + 9 * tL * H + (5 * tL + 2) * H * dd + 2 * (tL + 1) * C + 64;
    }
    if (cfg.arch == P5_COMB_SET_DELTA) {
        /* c,m,q0,k0,qt,kt,q,k,v,p,o + invn*2 + beta,gam +
         * sparse saves per (t,h): q_idx(r), q_phi(r), q_diff(r), q_r1(1), q_invn(1) + same for k = 2*(3r+2)
         * + S[(L+1)*H*d*M] */
        return (11 * tL + 1) * D + (4 + 2 * (3 * P5_SET_R + 2)) * tL * H +
               (tL + 1) * H * d * P5_SET_M + 128;
    }
    if (cfg.arch == P5_SPECTRAL_LAPLACE) {
        /* c,m,q0,k0,qt,kt,q,k,v,p,o + invn*2 + beta,gam + phi_q[L*H*M] + phi_k[L*H*M] + S[(L+1)*H*d*M] */
        return (11 * tL + 1) * D + 4 * tL * H + 2 * tL * H * P5_SPEC_M +
               (tL + 1) * H * d * P5_SPEC_M + 128;
    }
    if (cfg.arch == P5_THERMO_METRIC) {
        /* P5_THERMO_METRIC:
         * c,m,q0,k0,qt,kt,q,k,v,o + invn*2 + w,gam +
         * K[(L+1)*H*M*d] + V[(L+1)*H*M*d] + u[(L+1)*H*M] +
         * a_hit,a_alloc,a,g,r [5*L*H*M] + p_hit [L*H] */
        return (10 * tL + 1) * D + 5 * tL * H +
               2 * (tL + 1) * H * P5_THERMO_M * d +
               (6 * tL + 1) * H * P5_THERMO_M + 128;
    }
    if (cfg.arch == P5_KHL_V4_SPECTRAL) {
        return (12 * tL + 1) * D + 7 * tL * H + (5 * tL + 1) * H * P5_KHL4_M +
               (tL + 1) * H * d * P5_KHL4_M + 2 * (tL + 1) * C + 128;
    }
    if (cfg.arch == P5_GATED_DELTANET) {
        /* c[(L+1)*D] + m,q0,k0,qt,kt,q,k,v,p,o [10*L*D] + invn*2,beta,gam [4*L*H] + S[(L+1)*H*dd] */
        return (11 * tL + 1) * D + 4 * tL * H + (tL + 1) * H * dd + 128;
    }
    if (cfg.arch == P5_KHL_HYBRID) {
        size_t H_v3 = H / 2, H_sp = H - H_v3;
        return (12 * tL + 1) * D + 4 * tL * H + 3 * tL * H_v3 * d + 5 * tL * H_v3 +
               (5 * tL + 2) * H_v3 * dd + 2 * tL * H_sp * P5_SPEC_M +
               (tL + 1) * H_sp * d * P5_SPEC_M + 2 * (tL + 1) * C + 128;
    }
    /* P5_KHL_V3_SPECADD */
    return (17 * tL + 1) * D + 11 * tL * H + (5 * tL + 2) * H * dd +
           2 * (tL + 1) * C + 2 * tL * H * P5_SPEC_M +
           (tL + 1) * H * d * P5_SPEC_M + 128;
}

void p5_model_init(P5Model *m, P5Config cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    m->n_params = p5_count_params(cfg);
    m->has_optimizer = alloc_train;
    m->has_train_bufs = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads  = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
    }
    m->layers = (P5Layer *)calloc((size_t)cfg.n_layers, sizeof(P5Layer));

    int d_head = cfg.D / cfg.H, half_d = d_head / 2;
    m->rope_cos = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    m->rope_sin = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    for (int p = 0; p < half_d; ++p) {
        double freq = pow(10000.0, -2.0 * (double)p / (double)d_head);
        for (int t = 0; t < cfg.max_L; ++t) {
            double theta = (double)t * freq;
            m->rope_cos[(size_t)t * half_d + p] = (f32)cos(theta);
            m->rope_sin[(size_t)t * half_d + p] = (f32)sin(theta);
        }
    }

    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H;
    size_t d = D / H, C = D / 2, V = (size_t)cfg.V;
    f32 *p = m->params;
    m->emb = p; p += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P5Layer *ly = &m->layers[l];
        ly->gamma1 = p; p += D;
        ly->gamma2 = p; p += D;
        ly->Wq = p; p += D * D;
        ly->Wk = p; p += D * D;
        ly->Wv = p; p += D * D;
        ly->Wo = p; p += D * D;
        if (cfg.arch == P5_KHL_V3) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_g3    = p; p += H * D; ly->b_g3 = p; p += H;
            ly->W_g4    = p; p += H * D; ly->b_g4 = p; p += H;
            ly->scalars = p; p += (1 + H + 3 * C);
        } else if (cfg.arch == P5_COMB_SET_DELTA) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_aux   = p; p += H * P5_SET_M * d;
            ly->scalars = p; p += (1 + H);
        } else if (cfg.arch == P5_SPECTRAL_LAPLACE) {
            size_t F = P5_SPEC_M / 2;
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_aux   = p; p += H * F * d + H * F;
            ly->scalars = p; p += (1 + H);
        } else if (cfg.arch == P5_THERMO_METRIC) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->scalars = p; p += (1 + 5 * H);
        } else if (cfg.arch == P5_KHL_V4_SPECTRAL) {
            size_t F = P5_KHL4_M / 2;
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_g3    = p; p += H * D; ly->b_g3 = p; p += H;
            ly->W_aux   = p; p += H * F * d + H * F;
            ly->scalars = p; p += (1 + H + 3 * C);
        } else if (cfg.arch == P5_GATED_DELTANET) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->scalars = p; p += 1;
        } else if (cfg.arch == P5_KHL_HYBRID) {
            size_t H_v3 = H / 2, H_sp = H - H_v3, F = P5_SPEC_M / 2;
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H_v3 * D; ly->b_g1 = p; p += H_v3;
            ly->W_g2    = p; p += H * D;    ly->b_g2 = p; p += H;
            ly->W_g3    = p; p += H * D;    ly->b_g3 = p; p += H;
            ly->W_g4    = p; p += H_v3 * D; ly->b_g4 = p; p += H_v3;
            ly->W_aux   = p; p += H_sp * F * d + H_sp * F;
            ly->scalars = p; p += (1 + H + 3 * C);
        } else if (cfg.arch == P5_KHL_V3_SPECADD) {
            size_t F = P5_SPEC_M / 2;
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_g3    = p; p += H * D; ly->b_g3 = p; p += H;
            ly->W_g4    = p; p += H * D; ly->b_g4 = p; p += H;
            ly->W_g5    = p; p += H * D; ly->b_g5 = p; p += H;
            ly->W_g6    = p; p += H * D; ly->b_g6 = p; p += H;
            ly->W_aux   = p; p += H * F * d + H * F;
            ly->scalars = p; p += (1 + 3 * H + 3 * C);
        }
        ly->W_gate = p; p += D_ff * D;
        ly->W_up   = p; p += D_ff * D;
        ly->W_down = p; p += D * D_ff;
    }
    m->gamma_final = p; p += D;
    m->W_head      = p; p += V * D;
    m->b_head      = p;

    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d   = (f32)1.0 / sqrtf((f32)D);
    f32 s_ff  = (f32)1.0 / sqrtf((f32)D_ff);
    f32 s_res = s_d / sqrtf((f32)2.0 * (f32)cfg.n_layers);
    f32 s_ffr = s_ff / sqrtf((f32)2.0 * (f32)cfg.n_layers);

    p5_init_mat(m->emb, V * D, &rng, (f32)0.25);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P5Layer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) { ly->gamma1[i] = (f32)1.0; ly->gamma2[i] = (f32)1.0; }
        p5_init_mat(ly->Wq, D * D, &rng, s_d);
        p5_init_mat(ly->Wk, D * D, &rng, s_d);
        p5_init_mat(ly->Wv, D * D, &rng, s_d);
        p5_init_mat(ly->Wo, D * D, &rng, s_res);

        if (cfg.arch == P5_KHL_V3) {
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g3, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g4, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = (f32)2.5; ly->b_g2[h] = (f32)0.0;
                ly->b_g3[h] = (f32)3.0; ly->b_g4[h] = (f32)0.0;
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.2;
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
        } else if (cfg.arch == P5_COMB_SET_DELTA) {
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = (f32)0.0; ly->b_g2[h] = (f32)3.0; }
            /* Initialize slot address prototypes on unit sphere for well-spread combinatorial coverage */
            p5_init_mat(ly->W_aux, H * P5_SET_M * d, &rng, (f32)1.0);
            for (size_t hm = 0; hm < H * P5_SET_M; ++hm) {
                f32 *row = ly->W_aux + hm * d;
                f32 ss = (f32)0.0;
                for (size_t i = 0; i < d; ++i) ss += row[i] * row[i];
                f32 inv = (f32)1.0 / sqrtf(ss + (f32)1e-8);
                for (size_t i = 0; i < d; ++i) row[i] *= inv;
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)1.0; /* alpha ~ 2.3 */
        } else if (cfg.arch == P5_SPECTRAL_LAPLACE) {
            size_t F = P5_SPEC_M / 2;
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = (f32)0.0; ly->b_g2[h] = (f32)3.0; }
            /* Heavy-tailed Cauchy-Laplace / multi-scale RBF spectral frequencies (Bochner's Theorem!) */
            f32 *Om = ly->W_aux;
            f32 *ph = Om + H * F * d;
            for (size_t h = 0; h < H; ++h) {
                for (size_t f = 0; f < F; ++f) {
                    /* First half: Cauchy (Laplace L1 kernel), second half: Gaussian (RBF L2 kernel) */
                    for (size_t i = 0; i < d; ++i) {
                        double val;
                        if (f < F / 2) {
                            double u = p5_randu(&rng);
                            if (u < 0.05) u = 0.05;
                            if (u > 0.95) u = 0.95;
                            val = 0.6 * tan(3.141592653589793 * (u - 0.5));
                        } else {
                            val = 1.2 * (double)p5_randn(&rng);
                        }
                        Om[(h * F + f) * d + i] = (f32)val;
                    }
                    ph[h * F + f] = (f32)(6.283185307179586 * p5_randu(&rng));
                }
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.5; /* bw ~ 1.47 */
        } else if (cfg.arch == P5_THERMO_METRIC) {
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = (f32)(-0.5); ly->b_g2[h] = (f32)3.5; }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) {
                f32 *sh = ly->scalars + 1 + 5 * h;
                sh[0] = (f32)2.0; /* bw_raw -> beta_w ~ 2.6 */
                sh[1] = (f32)2.0; /* bq_raw -> beta_q ~ 2.6 */
                sh[2] = (f32)3.0; /* bu_raw -> beta_u ~ 4.0 */
                sh[3] = (f32)3.0; /* mu_raw -> mu ~ 4.0 */
                sh[4] = (f32)0.5; /* tau_hit */
            }
        } else if (cfg.arch == P5_KHL_V4_SPECTRAL) {
            size_t F = P5_KHL4_M / 2;
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g3, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = (f32)2.5; /* lam ~ 0.924 */
                ly->b_g2[h] = (f32)0.0; /* w = 4*sig(0) = 2.0 */
                ly->b_g3[h] = (f32)3.0; /* gam ~ 0.953 */
            }
            f32 *Om = ly->W_aux;
            f32 *ph = Om + H * F * d;
            for (size_t h = 0; h < H; ++h) {
                for (size_t f = 0; f < F; ++f) {
                    for (size_t i = 0; i < d; ++i) {
                        double val;
                        if (f < F / 2) {
                            double u = p5_randu(&rng);
                            if (u < 0.05) u = 0.05;
                            if (u > 0.95) u = 0.95;
                            val = 0.6 * tan(3.141592653589793 * (u - 0.5));
                        } else {
                            val = 1.2 * (double)p5_randn(&rng);
                        }
                        Om[(h * F + f) * d + i] = (f32)val;
                    }
                    ph[h * F + f] = (f32)(6.283185307179586 * p5_randu(&rng));
                }
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.5; /* bw ~ 1.47 */
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
        } else if (cfg.arch == P5_GATED_DELTANET) {
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = (f32)0.0; ly->b_g2[h] = (f32)3.0; }
            ly->scalars[0] = (f32)0.0;
        } else if (cfg.arch == P5_KHL_HYBRID) {
            size_t H_v3 = H / 2, H_sp = H - H_v3, F = P5_SPEC_M / 2;
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H_v3 * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D,    &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g3, H * D,    &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g4, H_v3 * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H_v3; ++h) { ly->b_g1[h] = (f32)2.5; ly->b_g4[h] = (f32)0.0; }
            for (size_t h = 0; h < H; ++h)    { ly->b_g2[h] = (f32)0.0; ly->b_g3[h] = (f32)3.0; }
            f32 *Om = ly->W_aux;
            f32 *ph = Om + H_sp * F * d;
            for (size_t hs = 0; hs < H_sp; ++hs) {
                for (size_t f = 0; f < F; ++f) {
                    for (size_t i = 0; i < d; ++i) {
                        double val;
                        if (f < F / 2) {
                            double u = p5_randu(&rng);
                            if (u < 0.05) u = 0.05;
                            if (u > 0.95) u = 0.95;
                            val = 0.6 * tan(3.141592653589793 * (u - 0.5));
                        } else {
                            val = 1.2 * (double)p5_randn(&rng);
                        }
                        Om[(hs * F + f) * d + i] = (f32)val;
                    }
                    ph[hs * F + f] = (f32)(6.283185307179586 * p5_randu(&rng));
                }
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H_v3; ++h) ly->scalars[1 + h]        = (f32)0.2; /* s0 for KHL-v3 heads */
            for (size_t hs = 0; hs < H_sp; ++hs) ly->scalars[1 + H_v3 + hs] = (f32)0.5; /* bw for Spec-Lap heads */
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
        } else if (cfg.arch == P5_KHL_V3_SPECADD) {
            size_t F = P5_SPEC_M / 2;
            p5_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g3, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g4, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g5, H * D, &rng, s_d * (f32)0.5);
            p5_init_mat(ly->W_g6, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = (f32)2.5; ly->b_g2[h] = (f32)0.0;
                ly->b_g3[h] = (f32)3.0; ly->b_g4[h] = (f32)0.0;
                ly->b_g5[h] = (f32)0.0; ly->b_g6[h] = (f32)3.0;
            }
            f32 *Om = ly->W_aux;
            f32 *ph = Om + H * F * d;
            for (size_t h = 0; h < H; ++h) {
                for (size_t f = 0; f < F; ++f) {
                    for (size_t i = 0; i < d; ++i) {
                        double val;
                        if (f < F / 2) {
                            double u = p5_randu(&rng);
                            if (u < 0.05) u = 0.05;
                            if (u > 0.95) u = 0.95;
                            val = 0.6 * tan(3.141592653589793 * (u - 0.5));
                        } else {
                            val = 1.2 * (double)p5_randn(&rng);
                        }
                        Om[(h * F + f) * d + i] = (f32)val;
                    }
                    ph[h * F + f] = (f32)(6.283185307179586 * p5_randu(&rng));
                }
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.2; /* s0 for KHL-v3 heads */
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
            for (size_t h = 0; h < H; ++h) {
                ly->scalars[1 + H + 3 * C + h]     = (f32)0.5; /* bw_raw (~1.47) */
                ly->scalars[1 + 2 * H + 3 * C + h] = (f32)0.5; /* sp_mix */
            }
        }
        p5_init_mat(ly->W_gate, D_ff * D, &rng, s_d);
        p5_init_mat(ly->W_up,   D_ff * D, &rng, s_d);
        p5_init_mat(ly->W_down, D * D_ff, &rng, s_ffr);
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = (f32)1.0;
    p5_init_mat(m->W_head, V * D, &rng, s_d * (f32)0.5);

    if (alloc_train) {
        size_t L = (size_t)cfg.max_L;
        size_t per_l_act = 5 * L * D + 2 * L + 3 * L * D_ff;
        size_t act_cap   = (size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64;
        m->act_buf = (f32 *)calloc(act_cap, sizeof(f32));

        size_t per_l_seq = seq_layer_ws_floats(cfg, cfg.max_L);
        m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_seq, sizeof(f32));

        size_t dd = d * d;
        size_t max_state_g = H * (2 * P5_THERMO_M * d + P5_THERMO_M);
        if (H * d * P5_SET_M > max_state_g) max_state_g = H * d * P5_SET_M;
        if (H * (d + 1) * P5_KHL4_M > max_state_g) max_state_g = H * (d + 1) * P5_KHL4_M;
        if (2 * H * dd + H * d * P5_SPEC_M > max_state_g) max_state_g = 2 * H * dd + H * d * P5_SPEC_M;
        if (6 * H * dd > max_state_g)       max_state_g = 6 * H * dd;
        size_t g_cap = 14 * L * D + 4 * L * D_ff + L * V + max_state_g + 8 * H * L +
                       16 * D + 8 * H + 4 * L + 2048;
        m->grad_buf = (f32 *)calloc(g_cap, sizeof(f32));
    }
}

void p5_model_free(P5Model *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam);
    free(m->layers); free(m->rope_cos); free(m->rope_sin);
    free(m->act_buf); free(m->seq_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p5_model_zero_grad(P5Model *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P5Model *m, const f32 *ptr) {
    return m->grads + (ptr - m->params);
}

/* ---------- Shared Bilinear Context Key/Query Binding ---------- */
static void bind_norm_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn,
                          int D, int H, int d) {
#ifdef P5_WITHIN_HEAD_WRAP
    (void)D;
    for (int h = 0; h < H; ++h) {
        int base = h * d;
        for (int j = 0; j < d; ++j) {
            int i  = base + j;
            int ip = base + ((j + 1 == d) ? 0 : (j + 1));
            vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
        }
    }
#else
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
    }
#endif
    for (int h = 0; h < H; ++h) {
        f32 ss = (f32)0.0;
        for (int i = 0; i < d; ++i) { f32 val = vt[h * d + i]; ss += val * val; }
        f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5);
        invn[h] = in;
        for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * in;
    }
}

static void bind_norm_bwd(const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                          const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt_tmp,
                          int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        f32 dot = (f32)0.0;
        for (int i = 0; i < d; ++i) dot += dvo[h * d + i] * vo[h * d + i];
        f32 in = invn[h];
        for (int i = 0; i < d; ++i) dvt_tmp[h * d + i] = in * (dvo[h * d + i] - vo[h * d + i] * dot);
    }
    memset(dv0, 0, (size_t)D * sizeof(f32));
#ifdef P5_WITHIN_HEAD_WRAP
    for (int h = 0; h < H; ++h) {
        int base = h * d;
        for (int j = 0; j < d; ++j) {
            int i  = base + j;
            int ip = base + ((j + 1 == d) ? 0 : (j + 1));
            f32 g = dvt_tmp[i];
            dv0[i]  += g * ((f32)1.0 + m[i]);
            dv0[ip] += g * m[i];
            dm[i]   += g * (v0[i] + v0[ip]);
        }
    }
#else
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        f32 g = dvt_tmp[i];
        dv0[i]  += g * ((f32)1.0 + m[i]);
        dv0[ip] += g * m[i];
        dm[i]   += g * (v0[i] + v0[ip]);
    }
#endif
}

/* ---------- 0. Optimized RoPE Causal Attention (Baseline 1) ---------- */

static void rope_seq_fwd(const P5Model *mod, const P5Layer *ly, const f32 *X, f32 *Y,
                         int L, int D, int H, f32 *ws) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;

    f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    f32 *O_raw = V_h + (size_t)L * D, *tmp = O_raw + (size_t)L * D, *attn = tmp + (size_t)L * D;

    gemm_nt_fwd(X, ly->Wq, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *qb = Q_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = qb + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p] = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }
    gemm_nt_fwd(X, ly->Wk, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *kb = K_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = kb + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p] = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }
    gemm_nt_fwd(X, ly->Wv, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *vb = V_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t)
            memcpy(vb + (size_t)t * d, tmp + (size_t)t * D + h * d, (size_t)d * sizeof(f32));
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        f32 *ah = attn + (size_t)h * L * L, o_loc[64];
        for (int t = 0; t < L; ++t) {
            const f32 *qt = qb + (size_t)t * d;
            f32 *row = ah + (size_t)t * L, mx = (f32)-1e30;
            int j = 0;
            for (; j + 3 <= t; j += 4) {
                const f32 *k0 = kb + (size_t)(j + 0) * d, *k1 = kb + (size_t)(j + 1) * d;
                const f32 *k2 = kb + (size_t)(j + 2) * d, *k3 = kb + (size_t)(j + 3) * d;
                f32 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int i = 0; i < d; ++i) {
                    f32 qv = qt[i];
                    s0 += qv * k0[i]; s1 += qv * k1[i]; s2 += qv * k2[i]; s3 += qv * k3[i];
                }
                s0 *= scale; s1 *= scale; s2 *= scale; s3 *= scale;
                row[j] = s0; row[j+1] = s1; row[j+2] = s2; row[j+3] = s3;
                if (s0 > mx) mx = s0;
                if (s1 > mx) mx = s1;
                if (s2 > mx) mx = s2;
                if (s3 > mx) mx = s3;
            }
            for (; j <= t; ++j) {
                const f32 *kj = kb + (size_t)j * d;
                f32 dot = 0;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                f32 sc = dot * scale;
                row[j] = sc;
                if (sc > mx) mx = sc;
            }
            f32 sum = 0;
            for (j = 0; j <= t; ++j) { f32 e = expf(row[j] - mx); row[j] = e; sum += e; }
            f32 inv_s = (f32)1.0 / sum;
            for (int i = 0; i < d; ++i) o_loc[i] = 0;
            for (j = 0; j <= t; ++j) {
                f32 w = row[j] * inv_s; row[j] = w;
                const f32 *vj = vb + (size_t)j * d;
                for (int i = 0; i < d; ++i) o_loc[i] += w * vj[i];
            }
            memcpy(O_raw + (size_t)t * D + h * d, o_loc, (size_t)d * sizeof(f32));
        }
    }
    gemm_nt_fwd(O_raw, ly->Wo, NULL, Y, L, D, D);
}

static void rope_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                         const f32 *dY, f32 *dX, int L, int D, int H,
                         const f32 *ws, f32 *gbuf) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;
    const f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    const f32 *O_raw = V_h + (size_t)L * D, *attn = O_raw + (size_t)2 * L * D;

    f32 *dO_raw = gbuf, *dQ_raw = dO_raw + (size_t)L * D;
    f32 *dK_raw = dQ_raw + (size_t)L * D, *dV_raw = dK_raw + (size_t)L * D;
    f32 *dK_h = dV_raw + (size_t)L * D, *dV_h = dK_h + (size_t)L * D;
    f32 *dalpha_all = dV_h + (size_t)L * D;

    memset(dO_raw, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(O_raw, ly->Wo, dY, dO_raw, gptr(mod, ly->Wo), NULL, L, D, D);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        const f32 *ah = attn + (size_t)h * L * L;
        f32 *dkb = dK_h + (size_t)h * L * d, *dvb = dV_h + (size_t)h * L * d;
        f32 *dalpha = dalpha_all + (size_t)h * L, dq_loc[64];
        memset(dkb, 0, (size_t)L * d * sizeof(f32));
        memset(dvb, 0, (size_t)L * d * sizeof(f32));
        for (int t = 0; t < L; ++t) {
            const f32 *row = ah + (size_t)t * L, *dot_o = dO_raw + (size_t)t * D + h * d;
            f32 sum_ad = 0;
            for (int j = 0; j <= t; ++j) {
                const f32 *vj = vb + (size_t)j * d; f32 *dvj = dvb + (size_t)j * d;
                f32 da = 0, w = row[j];
                for (int i = 0; i < d; ++i) { da += dot_o[i] * vj[i]; dvj[i] += w * dot_o[i]; }
                dalpha[j] = da; sum_ad += w * da;
            }
            const f32 *qt = qb + (size_t)t * d;
            for (int i = 0; i < d; ++i) dq_loc[i] = 0;
            for (int j = 0; j <= t; ++j) {
                f32 ds = row[j] * (dalpha[j] - sum_ad) * scale;
                const f32 *kj = kb + (size_t)j * d; f32 *dkj = dkb + (size_t)j * d;
                for (int i = 0; i < d; ++i) { dq_loc[i] += ds * kj[i]; dkj[i] += ds * qt[i]; }
            }
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            f32 *dq_dst = dQ_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dq_loc[2 * p], x1 = dq_loc[2 * p + 1];
                dq_dst[2 * p] = ct[p] * x0 + st[p] * x1;
                dq_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
        }
        for (int t = 0; t < L; ++t) {
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            const f32 *dk_src = dkb + (size_t)t * d; f32 *dk_dst = dK_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dk_src[2 * p], x1 = dk_src[2 * p + 1];
                dk_dst[2 * p] = ct[p] * x0 + st[p] * x1;
                dk_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
            memcpy(dV_raw + (size_t)t * D + h * d, dvb + (size_t)t * d, (size_t)d * sizeof(f32));
        }
    }
    gemm_nt_bwd(X, ly->Wq, dQ_raw, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dK_raw, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dV_raw, dX, gptr(mod, ly->Wv), NULL, L, D, D);
}

/* ---------- 1. Preserved KHL-v3 (H*P*H^T + Laplace) (Baseline 2) ---------- */

static void khl_v3_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dd = d * d, C = D / 2;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *u_vec = v + (size_t)L * D, *p_vec = u_vec + (size_t)L * D;
    f32 *qS_vec = p_vec + (size_t)L * D, *z_vec = qS_vec + (size_t)L * D;
    f32 *o_khl = z_vec + (size_t)L * D, *o_tot = o_khl + (size_t)L * D;
    f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H;
    f32 *gam = w_gate + (size_t)L * H, *tau = gam + (size_t)L * H;
    f32 *eta_sc = tau + (size_t)L * H, *s_den = eta_sc + (size_t)L * H, *zeta_sv = s_den + (size_t)L * H;
    f32 *S = zeta_sv + (size_t)L * H, *S_mid = S + (size_t)(L + 1) * H * dd;
    f32 *P = S_mid + (size_t)L * H * dd, *Ptilde = P + (size_t)(L + 1) * H * dd;
    f32 *P_mid = Ptilde + (size_t)L * H * dd;
    f32 *lap_re = P_mid + (size_t)L * H * dd, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D;
        f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,    L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate, L, H, D);
    gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam,    L, H, D);
    gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau,    L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i] = sig_f32(lam[i]); w_gate[i] = sig_f32(w_gate[i]);
        gam[i] = sig_f32(gam[i]); tau[i] = (f32)2.0 * sig_f32(tau[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    memset(lap_re, 0, (size_t)C * sizeof(f32));
    memset(lap_im, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 a_re = r * cosf(lap_w[ci]), a_im = r * sinf(lap_w[ci]), b_sc = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = S + (size_t)h * dd, *P0 = P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
        f32 s0 = ly->scalars[1 + h];
        for (int i = 0; i < d; ++i) { S0[i * d + i] = s0; P0[i * d + i] = (f32)1.0; }
        for (int t = 0; t < L; ++t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pc = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *ut = u_vec + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            f32 *qst = qS_vec + (size_t)t * D + h * d, *zt = z_vec + (size_t)t * D + h * d, *ok = o_khl + (size_t)t * D + h * d;

            f32 alpha = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *pp_r = Pp + i * d, *sp_r = Sp + i * d; f32 *pt_r = Pt + i * d;
                f32 ua = 0, pa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 ptv = lt * pp_r[j] + (i == j ? ((f32)1.0 - lt) : (f32)0.0);
                    pt_r[j] = ptv; ua += ptv * kt[j]; pa += sp_r[j] * kt[j];
                }
                ut[i] = ua; pt[i] = pa; alpha += kt[i] * ua;
            }
            f32 sd = (f32)1.0 + wt * alpha, et = wt / sd;
            s_den[(size_t)t * H + h] = sd; eta_sc[(size_t)t * H + h] = et;
            for (int i = 0; i < d; ++i) {
                f32 e_et = (vt[i] - gt * pt[i]) * et, u_et = ut[i] * et;
                const f32 *sp_r = Sp + i * d, *pt_r = Pt + i * d; f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 qsa = 0, za = 0;
                for (int j = 0; j < d; ++j) {
                    f32 smv = gt * sp_r[j] + e_et * ut[j], pmv = pt_r[j] - u_et * ut[j];
                    sm_r[j] = smv; pm_r[j] = pmv; qsa += smv * kt[j]; za += pmv * kt[j];
                }
                qst[i] = qsa; zt[i] = za;
            }
            f32 zeta = 0;
            for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
            zeta_sv[(size_t)t * H + h] = zeta;
            f32 t2_zeta = tt * tt * zeta;
            for (int i = 0; i < d; ++i) {
                const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d; f32 *sc_r = Sc + i * d, *pc_r = Pc + i * d;
                f32 oa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                    f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j]) + t2_zeta * kt[i] * kt[j];
                    sc_r[j] = scv; pc_r[j] = pcv; oa += scv * qt[j];
                }
                ok[i] = oa;
            }
        }
    }
    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D; const f32 *ok = o_khl + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C, *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci] = ok[2 * ci] + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v3_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                           const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d, C = D / 2;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *u_vec = v + (size_t)L * D, *p_vec = u_vec + (size_t)L * D;
    const f32 *qS_vec = p_vec + (size_t)L * D, *z_vec = qS_vec + (size_t)L * D;
    const f32 *o_khl = z_vec + (size_t)L * D, *o_tot = o_khl + (size_t)L * D;
    const f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H;
    const f32 *gam = w_gate + (size_t)L * H, *tau = gam + (size_t)L * H;
    const f32 *eta_sc = tau + (size_t)L * H, *s_den = eta_sc + (size_t)L * H, *zeta_sv = s_den + (size_t)L * H;
    const f32 *S = zeta_sv + (size_t)L * H, *S_mid = S + (size_t)(L + 1) * H * dd;
    const f32 *P = S_mid + (size_t)L * H * dd, *Ptilde = P + (size_t)(L + 1) * H * dd;
    const f32 *P_mid = Ptilde + (size_t)L * H * dd;
    const f32 *lap_re = P_mid + (size_t)L * H * dd, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 *do_t = gbuf, *dq = do_t + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_l = dc_in + (size_t)L * D, *draw_w = draw_l + (size_t)L * H;
    f32 *draw_g = draw_w + (size_t)L * H, *draw_t = draw_g + (size_t)L * H, *dSP_all = draw_t + (size_t)L * H;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    f32 *dlap_a = dsc + 1 + H, *dlap_w = dlap_a + C, *dlap_m = dlap_w + C;

    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]), a_re = r * cw, a_im = r * sw, b_sc = (f32)1.0 - r;
        f32 dhr = 0, dhi = 0, da_re = 0, da_im = 0, db_sc = 0, dmix = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D, *xt = X + (size_t)t * D; f32 *dxt = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci], li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci], gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p; da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci] += gr * b_sc; dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi; dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dS = dSP_all + (size_t)(2 * h) * dd, *dP = dSP_all + (size_t)(2 * h + 1) * dd;
        memset(dS, 0, (size_t)dd * sizeof(f32)); memset(dP, 0, (size_t)dd * sizeof(f32));
        f32 dS_mid_loc[1024], dP_mid_loc[1024], dqS[64], dz[64], du[64], dp_v[64], e_v[64], dP_kt[64];

        for (int t = L - 1; t >= 0; --t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
            f32 et = eta_sc[(size_t)t * H + h], sd = s_den[(size_t)t * H + h], zt_sc = zeta_sv[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd, *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd, *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd, *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            const f32 *ut = u_vec + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            const f32 *qst = qS_vec + (size_t)t * D + h * d, *zv = z_vec + (size_t)t * D + h * d, *otg = do_t + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < d; ++j) dqt[j] = 0;
            for (int i = 0; i < d; ++i) {
                f32 gi = otg[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dS + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }
            f32 dtau = 0, dzeta = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                f32 acc_s = 0, acc_p1 = 0;
                for (int j = 0; j < d; ++j) { acc_s += ds_r[j] * kt[j]; acc_p1 += dp_r[j] * kt[j]; }
                dqS[i] = -tt * acc_s; dtau -= qst[i] * acc_s; dP_kt[i] = acc_p1;
            }
            f32 kt_dP_kt = 0, kt_dP_z = 0, z_dP_kt = 0;
            for (int i = 0; i < d; ++i) {
                kt_dP_kt += kt[i] * dP_kt[i]; z_dP_kt += zv[i] * dP_kt[i];
                f32 col_dp_kt = 0;
                for (int r = 0; r < d; ++r) col_dp_kt += dP[r * d + i] * kt[r];
                dz[i] = -tt * (dP_kt[i] + col_dp_kt); kt_dP_z += col_dp_kt * zv[i];
            }
            dtau += -(z_dP_kt + kt_dP_z) + (f32)2.0 * tt * zt_sc * kt_dP_kt;
            dzeta = tt * tt * kt_dP_kt;
            draw_t[(size_t)t * H + h] = dtau * tt * ((f32)1.0 - (f32)0.5 * tt);

            for (int j = 0; j < d; ++j) dkt[j] = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                f32 qsi = qst[i], zi = zv[i], ki = kt[i];
                for (int j = 0; j < d; ++j) {
                    f32 dp_ij = dp_r[j];
                    dkt[j] += -tt * qsi * ds_r[j] + (-tt * zi + tt * tt * zt_sc * ki) * dp_ij;
                    dkt[i] += (-tt * zv[j] + tt * tt * zt_sc * kt[j]) * dp_ij;
                }
            }
            for (int i = 0; i < d; ++i) { dkt[i] += dzeta * zv[i]; dz[i] += dzeta * kt[i]; }
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d, *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, dqsi = dqS[i], dzi = dz[i];
                for (int j = 0; j < d; ++j) {
                    dsm_r[j] = ds_r[j] + dqsi * kt[j]; dpm_r[j] = dp_r[j] + dzi * kt[j];
                    dkt[j] += dqsi * sm_r[j] + dzi * pm_r[j];
                }
            }
            f32 deta = 0, dgam = 0;
            for (int i = 0; i < d; ++i) { du[i] = 0; dp_v[i] = 0; e_v[i] = vt[i] - gt * pt[i]; }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, *sp_r = Sp + i * d;
                f32 acc_su = 0, acc_pu = 0;
                for (int j = 0; j < d; ++j) {
                    acc_su += dsm_r[j] * ut[j]; acc_pu += dpm_r[j] * ut[j]; dgam += dsm_r[j] * sp_r[j];
                }
                deta += e_v[i] * acc_su - ut[i] * acc_pu;
                dvt[i] = et * acc_su; dp_v[i] = -gt * et * acc_su;
                dgam -= pt[i] * et * acc_su; du[i] -= et * acc_pu;
            }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                f32 e_et = et * e_v[i], u_et = et * ut[i];
                for (int j = 0; j < d; ++j) du[j] += e_et * dsm_r[j] - u_et * dpm_r[j];
            }
            draw_g[(size_t)t * H + h] = dgam * gt * ((f32)1.0 - gt);
            f32 dw_val = deta / (sd * sd), dalpha = -deta * et * et;
            draw_w[(size_t)t * H + h] = dw_val * wt * ((f32)1.0 - wt);
            for (int i = 0; i < d; ++i) { dkt[i] += dalpha * ut[i]; du[i] += dalpha * kt[i]; }
            f32 dlam_val = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                const f32 *sp_r = Sp + i * d, *pp_r = Pp + i * d, *pt_r = Pt + i * d;
                f32 *ds_r = dS + i * d, *dp_r = dP + i * d, dpi = dp_v[i], dui = du[i];
                for (int j = 0; j < d; ++j) {
                    dkt[j] += dpi * sp_r[j] + dui * pt_r[j];
                    f32 dpt_ij = dpm_r[j] + dui * kt[j];
                    dlam_val += dpt_ij * (pp_r[j] - (i == j ? (f32)1.0 : (f32)0.0));
                    ds_r[j] = gt * dsm_r[j] + dpi * kt[j];
                    dp_r[j] = lt * dpt_ij;
                }
            }
            draw_l[(size_t)t * H + h] = dlam_val * lt * ((f32)1.0 - lt);
        }
        f32 tr = 0;
        for (int i = 0; i < d; ++i) tr += dS[i * d + i];
        dsc[1 + h] += tr;
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_l, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_w, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    gemm_nt_bwd(X, ly->W_g3, draw_g, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    gemm_nt_bwd(X, ly->W_g4, draw_t, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 2. Candidate 1 (Sets & Combinatorics): k-of-M Sparse-Set Delta ---------- */

static void sparse_set_fwd(const f32 *x, const f32 *Ah, f32 alpha, int d,
                           f32 *sv_slot /* 3*R + 2 floats */) {
    f32 z[P5_SET_M];
    for (int m = 0; m < P5_SET_M; ++m) {
        const f32 *am = Ah + m * d;
        f32 dot = 0;
        for (int i = 0; i < d; ++i) dot += am[i] * x[i];
        z[m] = alpha * dot;
    }
    /* Partial selection of top R+1 indices (descending) */
    int top_idx[P5_SET_R + 1];
    f32 top_val[P5_SET_R + 1];
    for (int j = 0; j <= P5_SET_R; ++j) { top_idx[j] = -1; top_val[j] = (f32)-1e30; }
    for (int m = 0; m < P5_SET_M; ++m) {
        f32 v = z[m];
        if (v > top_val[P5_SET_R]) {
            int pos = P5_SET_R;
            while (pos > 0 && v > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                pos--;
            }
            top_val[pos] = v;
            top_idx[pos] = m;
        }
    }
    f32 tau = top_val[P5_SET_R];
    f32 g[P5_SET_R], ss = (f32)1e-6;
    for (int j = 0; j < P5_SET_R; ++j) {
        f32 df = top_val[j] - tau;
        if (df < (f32)0.0) df = (f32)0.0;
        sv_slot[j]                = (f32)top_idx[j];
        sv_slot[P5_SET_R + j]     = df;
        g[j] = df * df;
        ss += g[j] * g[j];
    }
    f32 invn = (f32)1.0 / sqrtf(ss);
    for (int j = 0; j < P5_SET_R; ++j) sv_slot[2 * P5_SET_R + j] = g[j] * invn;
    sv_slot[3 * P5_SET_R + 0] = (f32)top_idx[P5_SET_R];
    sv_slot[3 * P5_SET_R + 1] = invn;
}

static void sparse_set_bwd(const f32 *x, const f32 *Ah, f32 alpha, int d,
                           const f32 *sv_slot, const f32 *dphi,
                           f32 *dx, f32 *dAh, f32 *dalpha) {
    f32 invn = sv_slot[3 * P5_SET_R + 1];
    int m_tau = (int)(sv_slot[3 * P5_SET_R + 0] + (f32)0.5);
    f32 dot_dp = 0;
    for (int j = 0; j < P5_SET_R; ++j) dot_dp += dphi[j] * sv_slot[2 * P5_SET_R + j];
    f32 sum_dz = 0;
    for (int j = 0; j < P5_SET_R; ++j) {
        int m = (int)(sv_slot[j] + (f32)0.5);
        f32 df = sv_slot[P5_SET_R + j];
        f32 ph = sv_slot[2 * P5_SET_R + j];
        f32 dg = invn * (dphi[j] - ph * dot_dp);
        f32 dz = dg * (f32)2.0 * df;
        sum_dz += dz;
        const f32 *am = Ah + m * d;
        f32 *dam = dAh + m * d;
        f32 ax = 0;
        for (int i = 0; i < d; ++i) {
            ax += am[i] * x[i];
            dx[i]  += alpha * dz * am[i];
            dam[i] += alpha * dz * x[i];
        }
        *dalpha += dz * ax;
    }
    /* Exact boundary derivative wrt z_{(r+1)} */
    f32 dz_t = -sum_dz;
    const f32 *at = Ah + m_tau * d;
    f32 *dat = dAh + m_tau * d;
    f32 ax_t = 0;
    for (int i = 0; i < d; ++i) {
        ax_t += at[i] * x[i];
        dx[i]  += alpha * dz_t * at[i];
        dat[i] += alpha * dz_t * x[i];
    }
    *dalpha += dz_t * ax_t;
}

static void comb_set_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dM = d * P5_SET_M, sv_sz = 3 * P5_SET_R + 2;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    f32 *q_sv = gam + (size_t)L * H, *k_sv = q_sv + (size_t)L * H * sv_sz;
    f32 *S = k_sv + (size_t)L * H * sv_sz;

    f32 rho_c = sig_f32(ly->scalars[0]);
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, beta, L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, gam,  L, H, D);
    for (size_t i = 0; i < (size_t)L * H; ++i) {
        beta[i] = (f32)2.0 * sig_f32(beta[i]);
        gam[i]  = sig_f32(gam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Ah = ly->W_aux + (size_t)h * P5_SET_M * d;
        f32 alpha = softplus_f32(ly->scalars[1 + h]) + (f32)1.0;
        f32 *S0 = S + (size_t)h * dM;
        memset(S0, 0, (size_t)dM * sizeof(f32));

        for (int t = 0; t < L; ++t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dM + (size_t)h * dM;
            f32 *Sc       = S + (size_t)(t + 1) * H * dM + (size_t)h * dM;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *pt = p_vec + (size_t)t * D + h * d, *ot = o_vec + (size_t)t * D + h * d;
            f32 *qsv = q_sv + ((size_t)t * H + h) * sv_sz;
            f32 *ksv = k_sv + ((size_t)t * H + h) * sv_sz;

            sparse_set_fwd(qt, Ah, alpha, d, qsv);
            sparse_set_fwd(kt, Ah, alpha, d, ksv);

            int ki[P5_SET_R], qi[P5_SET_R];
            f32 kp[P5_SET_R], qp[P5_SET_R];
            for (int j = 0; j < P5_SET_R; ++j) {
                ki[j] = (int)(ksv[j] + (f32)0.5); kp[j] = ksv[2 * P5_SET_R + j];
                qi[j] = (int)(qsv[j] + (f32)0.5); qp[j] = qsv[2 * P5_SET_R + j];
            }
            for (int i = 0; i < d; ++i) {
                const f32 *sp_r = Sp + i * P5_SET_M;
                f32 *sc_r = Sc + i * P5_SET_M;
                f32 pa = 0;
                for (int j = 0; j < P5_SET_R; ++j) pa += sp_r[ki[j]] * kp[j];
                pt[i] = pa;
                f32 bei = bt * (vt[i] - gt * pa);
                for (int col = 0; col < P5_SET_M; ++col) sc_r[col] = gt * sp_r[col];
                for (int j = 0; j < P5_SET_R; ++j) sc_r[ki[j]] += bei * kp[j];
                f32 oa = 0;
                for (int j = 0; j < P5_SET_R; ++j) oa += sc_r[qi[j]] * qp[j];
                ot[i] = oa;
            }
        }
    }
    gemm_nt_fwd(o_vec, ly->Wo, NULL, Y, L, D, D);
}

static void comb_set_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                             const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, dM = d * P5_SET_M, sv_sz = 3 * P5_SET_R + 2;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    const f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    const f32 *q_sv = gam + (size_t)L * H, *k_sv = q_sv + (size_t)L * H * sv_sz;
    const f32 *S = k_sv + (size_t)L * H * sv_sz;

    f32 *do_v = gbuf, *dq = do_v + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_b = dc_in + (size_t)L * D, *draw_g = draw_b + (size_t)L * H;
    f32 *dS_all = draw_g + (size_t)L * H;

    memset(do_v, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_vec, ly->Wo, dY, do_v, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    f32 *dW_aux = gptr(mod, ly->W_aux);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Ah = ly->W_aux + (size_t)h * P5_SET_M * d;
        f32 *dAh = dW_aux + (size_t)h * P5_SET_M * d;
        f32 alpha = softplus_f32(ly->scalars[1 + h]) + (f32)1.0, dalpha = 0;
        f32 *dSh = dS_all + (size_t)h * dM;
        memset(dSh, 0, (size_t)dM * sizeof(f32));
        f32 dp_v[64], e_v[64], dphi_q[P5_SET_R], dphi_k[P5_SET_R];

        for (int t = L - 1; t >= 0; --t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dM + (size_t)h * dM;
            const f32 *Sc = S + (size_t)(t + 1) * H * dM + (size_t)h * dM;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_v + (size_t)t * D + h * d;
            const f32 *qsv = q_sv + ((size_t)t * H + h) * sv_sz;
            const f32 *ksv = k_sv + ((size_t)t * H + h) * sv_sz;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            int ki[P5_SET_R], qi[P5_SET_R];
            f32 kp[P5_SET_R], qp[P5_SET_R];
            for (int j = 0; j < P5_SET_R; ++j) {
                ki[j] = (int)(ksv[j] + (f32)0.5); kp[j] = ksv[2 * P5_SET_R + j];
                qi[j] = (int)(qsv[j] + (f32)0.5); qp[j] = qsv[2 * P5_SET_R + j];
                dphi_q[j] = 0; dphi_k[j] = 0;
            }
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i];
                const f32 *sc_r = Sc + i * P5_SET_M;
                f32 *ds_r = dSh + i * P5_SET_M;
                for (int j = 0; j < P5_SET_R; ++j) {
                    dphi_q[j] += sc_r[qi[j]] * gi;
                    ds_r[qi[j]] += gi * qp[j];
                }
            }
            f32 dbeta = 0, dgam_p = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * P5_SET_M;
                f32 acc = 0;
                for (int j = 0; j < P5_SET_R; ++j) acc += ds_r[ki[j]] * kp[j];
                e_v[i] = vt[i] - gt * pt[i];
                dbeta  += e_v[i] * acc;
                dgam_p += pt[i] * acc;
                dvt[i]  = bt * acc;
                dp_v[i] = -bt * gt * acc;
            }
            f32 tr_ds_sp = 0;
            for (int i = 0; i < d; ++i) {
                f32 bei = bt * e_v[i], dpi = dp_v[i];
                const f32 *ds_r = dSh + i * P5_SET_M, *sp_r = Sp + i * P5_SET_M;
                for (int j = 0; j < P5_SET_R; ++j)
                    dphi_k[j] += bei * ds_r[ki[j]] + dpi * sp_r[ki[j]];
                for (int col = 0; col < P5_SET_M; ++col) tr_ds_sp += ds_r[col] * sp_r[col];
            }
            draw_b[(size_t)t * H + h] = dbeta * bt * ((f32)1.0 - (f32)0.5 * bt);
            draw_g[(size_t)t * H + h] = (tr_ds_sp - bt * dgam_p) * gt * ((f32)1.0 - gt);

            for (int i = 0; i < d; ++i) {
                f32 dpi = dp_v[i];
                f32 *ds_r = dSh + i * P5_SET_M;
                for (int col = 0; col < P5_SET_M; ++col) ds_r[col] *= gt;
                for (int j = 0; j < P5_SET_R; ++j) ds_r[ki[j]] += dpi * kp[j];
            }
            for (int i = 0; i < d; ++i) { dqt[i] = 0; dkt[i] = 0; }
            sparse_set_bwd(qt, Ah, alpha, d, qsv, dphi_q, dqt, dAh, &dalpha);
            sparse_set_bwd(kt, Ah, alpha, d, ksv, dphi_k, dkt, dAh, &dalpha);
        }
        dsc[1 + h] += dalpha * sig_f32(ly->scalars[1 + h]);
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_b, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_g, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 3. Candidate 2 (Bochner / Laplace Distance): Spectral-Laplace Delta ---------- */

static void spec_laplace_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, M = P5_SPEC_M, F = M / 2, dM = d * M;
    f32 inv_sf = (f32)1.0 / sqrtf((f32)F);
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    f32 *phi_q = gam + (size_t)L * H, *phi_k = phi_q + (size_t)L * H * M;
    f32 *S = phi_k + (size_t)L * H * M;

    f32 rho_c = sig_f32(ly->scalars[0]);
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, beta, L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, gam,  L, H, D);
    for (size_t i = 0; i < (size_t)L * H; ++i) {
        beta[i] = (f32)2.0 * sig_f32(beta[i]);
        gam[i]  = sig_f32(gam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    const f32 *Om_all = ly->W_aux;
    const f32 *ph_all = Om_all + (size_t)H * F * d;

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Om = Om_all + (size_t)h * F * d;
        const f32 *ph = ph_all + (size_t)h * F;
        f32 bw = softplus_f32(ly->scalars[1 + h]) + (f32)0.5;
        f32 *S0 = S + (size_t)h * dM;
        memset(S0, 0, (size_t)dM * sizeof(f32));

        for (int t = 0; t < L; ++t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dM + (size_t)h * dM;
            f32 *Sc       = S + (size_t)(t + 1) * H * dM + (size_t)h * dM;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *pt = p_vec + (size_t)t * D + h * d, *ot = o_vec + (size_t)t * D + h * d;
            f32 *pq = phi_q + ((size_t)t * H + h) * M;
            f32 *pk = phi_k + ((size_t)t * H + h) * M;

            for (int f = 0; f < F; ++f) {
                const f32 *of = Om + f * d;
                f32 dq_v = 0, dk_v = 0;
                for (int i = 0; i < d; ++i) { dq_v += of[i] * qt[i]; dk_v += of[i] * kt[i]; }
                f32 thq = bw * dq_v + ph[f], thk = bw * dk_v + ph[f];
                pq[2 * f] = inv_sf * cosf(thq); pq[2 * f + 1] = inv_sf * sinf(thq);
                pk[2 * f] = inv_sf * cosf(thk); pk[2 * f + 1] = inv_sf * sinf(thk);
            }
            for (int i = 0; i < d; ++i) {
                const f32 *sp_r = Sp + i * M;
                f32 *sc_r = Sc + i * M;
                f32 pa = 0;
                for (int j = 0; j < M; ++j) pa += sp_r[j] * pk[j];
                pt[i] = pa;
                f32 bei = bt * (vt[i] - gt * pa), oa = 0;
                for (int j = 0; j < M; ++j) {
                    f32 sv = gt * sp_r[j] + bei * pk[j];
                    sc_r[j] = sv;
                    oa += sv * pq[j];
                }
                ot[i] = oa;
            }
        }
    }
    gemm_nt_fwd(o_vec, ly->Wo, NULL, Y, L, D, D);
}

static void spec_laplace_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                                 const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, M = P5_SPEC_M, F = M / 2, dM = d * M;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    const f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    const f32 *phi_q = gam + (size_t)L * H, *phi_k = phi_q + (size_t)L * H * M;
    const f32 *S = phi_k + (size_t)L * H * M;

    f32 *do_v = gbuf, *dq = do_v + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_b = dc_in + (size_t)L * D, *draw_g = draw_b + (size_t)L * H;
    f32 *dS_all = draw_g + (size_t)L * H;

    memset(do_v, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_vec, ly->Wo, dY, do_v, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *Om_all = ly->W_aux;
    f32 *dOm_all = gptr(mod, ly->W_aux);
    f32 *dph_all = dOm_all + (size_t)H * F * d;

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Om = Om_all + (size_t)h * F * d;
        f32 *dOm = dOm_all + (size_t)h * F * d, *dph = dph_all + (size_t)h * F;
        f32 bw = softplus_f32(ly->scalars[1 + h]) + (f32)0.5, dbw = 0;
        f32 *dSh = dS_all + (size_t)h * dM;
        memset(dSh, 0, (size_t)dM * sizeof(f32));
        f32 dp_v[64], e_v[64], dphi_q[P5_SPEC_M], dphi_k[P5_SPEC_M];

        for (int t = L - 1; t >= 0; --t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dM + (size_t)h * dM;
            const f32 *Sc = S + (size_t)(t + 1) * H * dM + (size_t)h * dM;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_v + (size_t)t * D + h * d;
            const f32 *pq = phi_q + ((size_t)t * H + h) * M, *pk = phi_k + ((size_t)t * H + h) * M;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < M; ++j) { dphi_q[j] = 0; dphi_k[j] = 0; }
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i]; const f32 *sc_r = Sc + i * M; f32 *ds_r = dSh + i * M;
                for (int j = 0; j < M; ++j) { dphi_q[j] += sc_r[j] * gi; ds_r[j] += gi * pq[j]; }
            }
            f32 dbeta = 0, dgam_p = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * M;
                f32 acc = 0;
                for (int j = 0; j < M; ++j) acc += ds_r[j] * pk[j];
                e_v[i] = vt[i] - gt * pt[i];
                dbeta  += e_v[i] * acc;
                dgam_p += pt[i] * acc;
                dvt[i]  = bt * acc;
                dp_v[i] = -bt * gt * acc;
            }
            f32 tr_ds_sp = 0;
            for (int i = 0; i < d; ++i) {
                f32 bei = bt * e_v[i], dpi = dp_v[i];
                const f32 *ds_r = dSh + i * M, *sp_r = Sp + i * M;
                for (int j = 0; j < M; ++j) {
                    dphi_k[j] += bei * ds_r[j] + dpi * sp_r[j];
                    tr_ds_sp  += ds_r[j] * sp_r[j];
                }
            }
            draw_b[(size_t)t * H + h] = dbeta * bt * ((f32)1.0 - (f32)0.5 * bt);
            draw_g[(size_t)t * H + h] = (tr_ds_sp - bt * dgam_p) * gt * ((f32)1.0 - gt);

            for (int i = 0; i < d; ++i) {
                f32 dpi = dp_v[i]; f32 *ds_r = dSh + i * M;
                for (int j = 0; j < M; ++j) ds_r[j] = gt * ds_r[j] + dpi * pk[j];
            }

            /* Exact cos/sin backward (zero trig calls!) */
            for (int i = 0; i < d; ++i) { dqt[i] = 0; dkt[i] = 0; }
            for (int f = 0; f < F; ++f) {
                f32 dthq = -dphi_q[2 * f] * pq[2 * f + 1] + dphi_q[2 * f + 1] * pq[2 * f];
                f32 dthk = -dphi_k[2 * f] * pk[2 * f + 1] + dphi_k[2 * f + 1] * pk[2 * f];
                dph[f] += dthq + dthk;
                const f32 *of = Om + f * d; f32 *dof = dOm + f * d;
                f32 oq = 0, ok_v = 0;
                for (int i = 0; i < d; ++i) {
                    f32 ofi = of[i];
                    oq += ofi * qt[i]; ok_v += ofi * kt[i];
                    dqt[i] += bw * dthq * ofi;
                    dkt[i] += bw * dthk * ofi;
                    dof[i] += bw * (dthq * qt[i] + dthk * kt[i]);
                }
                dbw += dthq * oq + dthk * ok_v;
            }
        }
        dsc[1 + h] += dbw * sig_f32(ly->scalars[1 + h]);
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_b, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_g, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 4. Candidate 3 (Statistical Physics): Fixed-M Thermodynamic Metric-Slot Memory ---------- */

static void thermo_metric_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, M = P5_THERMO_M, Md = M * d;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *o_vec = v + (size_t)L * D;
    f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *w_gate = k_invn + (size_t)L * H, *gam = w_gate + (size_t)L * H, *p_hit_sv = gam + (size_t)L * H;
    f32 *K_st = p_hit_sv + (size_t)L * H;
    f32 *V_st = K_st + (size_t)(L + 1) * H * Md;
    f32 *u_st = V_st + (size_t)(L + 1) * H * Md;
    f32 *ah_sv = u_st + (size_t)(L + 1) * H * M;
    f32 *aa_sv = ah_sv + (size_t)L * H * M;
    f32 *a_sv  = aa_sv + (size_t)L * H * M;
    f32 *g_sv  = a_sv  + (size_t)L * H * M;
    f32 *r_sv  = g_sv  + (size_t)L * H * M;

    f32 rho_c = sig_f32(ly->scalars[0]);
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, w_gate, L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, gam,    L, H, D);
    for (size_t i = 0; i < (size_t)L * H; ++i) {
        w_gate[i] = sig_f32(w_gate[i]);
        gam[i]    = sig_f32(gam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *sh = ly->scalars + 1 + 5 * h;
        f32 bw = softplus_f32(sh[0]) + (f32)0.5;
        f32 bq = softplus_f32(sh[1]) + (f32)0.5;
        f32 bu = softplus_f32(sh[2]) + (f32)1.0;
        f32 mu = softplus_f32(sh[3]) + (f32)1.0;
        f32 tau_hit = sh[4];

        memset(K_st + (size_t)h * Md, 0, (size_t)Md * sizeof(f32));
        memset(V_st + (size_t)h * Md, 0, (size_t)Md * sizeof(f32));
        memset(u_st + (size_t)h * M,  0, (size_t)M  * sizeof(f32));

        f32 e_sc[P5_THERMO_M], za_sc[P5_THERMO_M], rs_sc[P5_THERMO_M];
        for (int t = 0; t < L; ++t) {
            f32 wt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Kp = K_st + ((size_t)t * H + h) * Md, *Vp = V_st + ((size_t)t * H + h) * Md;
            const f32 *up = u_st + ((size_t)t * H + h) * M;
            f32 *Kc = K_st + ((size_t)(t + 1) * H + h) * Md, *Vc = V_st + ((size_t)(t + 1) * H + h) * Md;
            f32 *uc = u_st + ((size_t)(t + 1) * H + h) * M;
            f32 *ah = ah_sv + ((size_t)t * H + h) * M, *aa = aa_sv + ((size_t)t * H + h) * M;
            f32 *av = a_sv  + ((size_t)t * H + h) * M, *gv = g_sv  + ((size_t)t * H + h) * M;
            f32 *rv = r_sv  + ((size_t)t * H + h) * M;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *ot = o_vec + (size_t)t * D + h * d;

            /* 1. Metric write-match energy & empty-slot free energy */
            f32 mx_e = (f32)-1e30, mx_a = (f32)-1e30;
            for (int sm = 0; sm < M; ++sm) {
                const f32 *km = Kp + sm * d;
                f32 dist = 0;
                for (int i = 0; i < d; ++i) { f32 df = kt[i] - km[i]; dist += df * df; }
                f32 occ = up[sm] / (up[sm] + (f32)0.25);
                f32 es = -bw * dist - mu * ((f32)1.0 - occ);
                e_sc[sm] = es;
                if (es > mx_e) mx_e = es;
                f32 za = -bu * (up[sm] + (f32)0.05 * ((f32)sm / (f32)M));
                za_sc[sm] = za;
                if (za > mx_a) mx_a = za;
            }
            f32 sum_e = 0, sum_a = 0;
            for (int sm = 0; sm < M; ++sm) {
                ah[sm] = expf(e_sc[sm] - mx_e); sum_e += ah[sm];
                aa[sm] = expf(za_sc[sm] - mx_a); sum_a += aa[sm];
            }
            f32 F_hit = mx_e + logf(sum_e);
            f32 phit = sig_f32(F_hit + tau_hit);
            p_hit_sv[(size_t)t * H + h] = phit;
            f32 inv_se = (f32)1.0 / sum_e, inv_sa = (f32)1.0 / sum_a;

            /* 2. Convex slot update (exact overwrite OR empty-slot allocation) */
            f32 mx_r = (f32)-1e30;
            for (int sm = 0; sm < M; ++sm) {
                ah[sm] *= inv_se;
                aa[sm] *= inv_sa;
                f32 am = phit * ah[sm] + ((f32)1.0 - phit) * aa[sm];
                f32 gm = wt * am;
                av[sm] = am; gv[sm] = gm;
                f32 om = (f32)1.0 - gm;
                const f32 *kpm = Kp + sm * d, *vpm = Vp + sm * d;
                f32 *kcm = Kc + sm * d, *vcm = Vc + sm * d;
                f32 dist_r = 0;
                for (int i = 0; i < d; ++i) {
                    f32 kn = om * kpm[i] + gm * kt[i];
                    kcm[i] = kn;
                    vcm[i] = om * vpm[i] + gm * vt[i];
                    f32 df = qt[i] - kn;
                    dist_r += df * df;
                }
                f32 un = gt * up[sm] + gm;
                uc[sm] = un;
                f32 occ_c = un / (un + (f32)0.25);
                f32 rs = -bq * dist_r - mu * ((f32)1.0 - occ_c);
                rs_sc[sm] = rs;
                if (rs > mx_r) mx_r = rs;
            }

            /* 3. Metric-distance Boltzmann read */
            f32 sum_r = 0;
            for (int sm = 0; sm < M; ++sm) { rv[sm] = expf(rs_sc[sm] - mx_r); sum_r += rv[sm]; }
            f32 inv_sr = (f32)1.0 / sum_r;
            for (int i = 0; i < d; ++i) ot[i] = 0;
            for (int sm = 0; sm < M; ++sm) {
                f32 w = rv[sm] * inv_sr;
                rv[sm] = w;
                const f32 *vcm = Vc + sm * d;
                for (int i = 0; i < d; ++i) ot[i] += w * vcm[i];
            }
        }
    }
    gemm_nt_fwd(o_vec, ly->Wo, NULL, Y, L, D, D);
}

static void thermo_metric_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                                  const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, M = P5_THERMO_M, Md = M * d;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *o_vec = v + (size_t)L * D;
    const f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *w_gate = k_invn + (size_t)L * H, *gam = w_gate + (size_t)L * H, *p_hit_sv = gam + (size_t)L * H;
    const f32 *K_st = p_hit_sv + (size_t)L * H;
    const f32 *V_st = K_st + (size_t)(L + 1) * H * Md;
    const f32 *u_st = V_st + (size_t)(L + 1) * H * Md;
    const f32 *ah_sv = u_st + (size_t)(L + 1) * H * M;
    const f32 *aa_sv = ah_sv + (size_t)L * H * M;
    const f32 *a_sv  = aa_sv + (size_t)L * H * M;
    const f32 *g_sv  = a_sv  + (size_t)L * H * M;
    const f32 *r_sv  = g_sv  + (size_t)L * H * M;

    f32 *do_v = gbuf, *dq = do_v + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_w = dc_in + (size_t)L * D, *draw_g = draw_w + (size_t)L * H;
    f32 *dState = draw_g + (size_t)L * H;

    memset(do_v, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_vec, ly->Wo, dY, do_v, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *sh = ly->scalars + 1 + 5 * h;
        f32 *dsh = dsc + 1 + 5 * h;
        f32 bw = softplus_f32(sh[0]) + (f32)0.5;
        f32 bq = softplus_f32(sh[1]) + (f32)0.5;
        f32 bu = softplus_f32(sh[2]) + (f32)1.0;
        f32 mu = softplus_f32(sh[3]) + (f32)1.0;
        f32 dbw = 0, dbq = 0, dbu = 0, dmu = 0, dtau = 0;

        size_t per_h_st = (size_t)(2 * Md + M);
        f32 *dK = dState + (size_t)h * per_h_st;
        f32 *dV = dK + Md;
        f32 *du = dV + Md;
        memset(dK, 0, per_h_st * sizeof(f32));

        f32 dr[P5_THERMO_M], dg[P5_THERMO_M], da[P5_THERMO_M];
        for (int t = L - 1; t >= 0; --t) {
            f32 wt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h], phit = p_hit_sv[(size_t)t * H + h];
            const f32 *Kp = K_st + ((size_t)t * H + h) * Md, *Vp = V_st + ((size_t)t * H + h) * Md;
            const f32 *up = u_st + ((size_t)t * H + h) * M;
            const f32 *Kc = K_st + ((size_t)(t + 1) * H + h) * Md, *Vc = V_st + ((size_t)(t + 1) * H + h) * Md;
            const f32 *uc = u_st + ((size_t)(t + 1) * H + h) * M;
            const f32 *ah = ah_sv + ((size_t)t * H + h) * M, *aa = aa_sv + ((size_t)t * H + h) * M;
            const f32 *av = a_sv  + ((size_t)t * H + h) * M, *gv = g_sv  + ((size_t)t * H + h) * M;
            const f32 *rv = r_sv  + ((size_t)t * H + h) * M;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            const f32 *ot_g = do_v + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            /* 1. Read backward */
            f32 sum_rdr = 0;
            for (int sm = 0; sm < M; ++sm) {
                const f32 *vcm = Vc + sm * d; f32 *dvm = dV + sm * d;
                f32 acc = 0, w = rv[sm];
                for (int i = 0; i < d; ++i) { acc += ot_g[i] * vcm[i]; dvm[i] += w * ot_g[i]; }
                dr[sm] = acc; sum_rdr += w * acc;
            }
            for (int i = 0; i < d; ++i) { dqt[i] = 0; dkt[i] = 0; dvt[i] = 0; }
            for (int sm = 0; sm < M; ++sm) {
                f32 drs = rv[sm] * (dr[sm] - sum_rdr);
                const f32 *kcm = Kc + sm * d; f32 *dkm = dK + sm * d;
                f32 dist_r = 0;
                for (int i = 0; i < d; ++i) {
                    f32 df = qt[i] - kcm[i];
                    dist_r += df * df;
                    f32 c2 = (f32)2.0 * bq * drs * df;
                    dqt[i] -= c2; dkm[i] += c2;
                }
                dbq -= drs * dist_r;
                f32 denom = uc[sm] + (f32)0.25;
                f32 occ_c = uc[sm] / denom;
                dmu -= drs * ((f32)1.0 - occ_c);
                du[sm] += (drs * mu) * (f32)0.25 / (denom * denom);
            }

            /* 2. Slot update backward */
            f32 dgam_t = 0;
            for (int sm = 0; sm < M; ++sm) {
                f32 gm = gv[sm], om = (f32)1.0 - gm;
                const f32 *kpm = Kp + sm * d, *vpm = Vp + sm * d;
                f32 *dkm = dK + sm * d, *dvm = dV + sm * d;
                f32 dgm = du[sm];
                for (int i = 0; i < d; ++i) {
                    dgm += dkm[i] * (kt[i] - kpm[i]) + dvm[i] * (vt[i] - vpm[i]);
                    dkt[i] += gm * dkm[i];
                    dvt[i] += gm * dvm[i];
                    dkm[i] *= om;
                    dvm[i] *= om;
                }
                dg[sm] = dgm;
                dgam_t += du[sm] * up[sm];
                du[sm] *= gt;
            }
            draw_g[(size_t)t * H + h] = dgam_t * gt * ((f32)1.0 - gt);

            /* 3. Write routing backward */
            f32 dw_t = 0, dp_hit = 0, sum_ah = 0, sum_aa = 0;
            for (int sm = 0; sm < M; ++sm) {
                dw_t += dg[sm] * av[sm];
                f32 dam = dg[sm] * wt;
                da[sm] = dam;
                dp_hit += dam * (ah[sm] - aa[sm]);
                sum_ah += ah[sm] * (dam * phit);
                sum_aa += aa[sm] * (dam * ((f32)1.0 - phit));
            }
            draw_w[(size_t)t * H + h] = dw_t * wt * ((f32)1.0 - wt);
            f32 dF_hit = dp_hit * phit * ((f32)1.0 - phit);
            dtau += dF_hit;

            for (int sm = 0; sm < M; ++sm) {
                f32 de = ah[sm] * (da[sm] * phit - sum_ah) + dF_hit * ah[sm];
                f32 dza = aa[sm] * (da[sm] * ((f32)1.0 - phit) - sum_aa);

                const f32 *kpm = Kp + sm * d; f32 *dkm = dK + sm * d;
                f32 dist_w = 0;
                for (int i = 0; i < d; ++i) {
                    f32 df = kt[i] - kpm[i];
                    dist_w += df * df;
                    f32 c2 = (f32)2.0 * bw * de * df;
                    dkt[i] -= c2; dkm[i] += c2;
                }
                dbw -= de * dist_w;
                f32 denom = up[sm] + (f32)0.25;
                f32 occ_p = up[sm] / denom;
                dmu -= de * ((f32)1.0 - occ_p);
                du[sm] += (de * mu) * (f32)0.25 / (denom * denom);

                dbu -= dza * (up[sm] + (f32)0.05 * ((f32)sm / (f32)M));
                du[sm] -= dza * bu;
            }
        }
        dsh[0] += dbw * sig_f32(sh[0]);
        dsh[1] += dbq * sig_f32(sh[1]);
        dsh[2] += dbu * sig_f32(sh[2]);
        dsh[3] += dmu * sig_f32(sh[3]);
        dsh[4] += dtau;
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_w, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_g, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 5. Stage 2 Integration: KHL-v4 (Bochner Spectral-Laplace + Diag Kalman + 1D Laplace Bank) ---------- */

static void khl_v4_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, C = D / 2, M = P5_KHL4_M, F = M / 2, dM = d * M;
    f32 inv_sf = (f32)1.0 / sqrtf((f32)F);

    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *p_vec = v + (size_t)L * D, *o_spec = p_vec + (size_t)L * D, *o_tot = o_spec + (size_t)L * D;
    f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H, *gam = w_gate + (size_t)L * H;
    f32 *eta_sc = gam + (size_t)L * H, *s_den = eta_sc + (size_t)L * H;
    f32 *phi_q = s_den + (size_t)L * H, *phi_k = phi_q + (size_t)L * H * M;
    f32 *u_vec = phi_k + (size_t)L * H * M, *ptilde = u_vec + (size_t)L * H * M;
    f32 *P_diag = ptilde + (size_t)L * H * M;
    f32 *S = P_diag + (size_t)(L + 1) * H * M;
    f32 *lap_re = S + (size_t)(L + 1) * H * dM, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,    L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate, L, H, D);
    gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam,    L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i]    = sig_f32(lam[i]);
        w_gate[i] = (f32)4.0 * sig_f32(w_gate[i]);
        gam[i]    = sig_f32(gam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    /* Parallel Multi-Timescale 1D Complex-Pole Laplace Context Bank */
    memset(lap_re, 0, (size_t)C * sizeof(f32));
    memset(lap_im, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 a_re = r * cosf(lap_w[ci]), a_im = r * sinf(lap_w[ci]), b_sc = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    const f32 *Om_all = ly->W_aux;
    const f32 *ph_all = Om_all + (size_t)H * F * d;

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Om = Om_all + (size_t)h * F * d;
        const f32 *ph = ph_all + (size_t)h * F;
        f32 bw = softplus_f32(ly->scalars[1 + h]) + (f32)0.5;

        f32 *S0 = S + (size_t)h * dM;
        f32 *P0 = P_diag + (size_t)h * M;
        memset(S0, 0, (size_t)dM * sizeof(f32));
        for (int j = 0; j < M; ++j) P0[j] = (f32)1.0;

        for (int t = 0; t < L; ++t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + ((size_t)t * H + h) * dM;
            f32 *Sc       = S + ((size_t)(t + 1) * H + h) * dM;
            const f32 *Pp = P_diag + ((size_t)t * H + h) * M;
            f32 *Pc       = P_diag + ((size_t)(t + 1) * H + h) * M;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *pv = p_vec + (size_t)t * D + h * d, *os = o_spec + (size_t)t * D + h * d;
            f32 *pq = phi_q + ((size_t)t * H + h) * M, *pk = phi_k + ((size_t)t * H + h) * M;
            f32 *ut = u_vec + ((size_t)t * H + h) * M, *pt = ptilde + ((size_t)t * H + h) * M;

            /* 1. Bochner Spectral-Laplace Distance Lifting */
            for (int f = 0; f < F; ++f) {
                const f32 *of = Om + f * d;
                f32 dq_v = 0, dk_v = 0;
                for (int i = 0; i < d; ++i) { dq_v += of[i] * qt[i]; dk_v += of[i] * kt[i]; }
                f32 thq = bw * dq_v + ph[f], thk = bw * dk_v + ph[f];
                pq[2 * f] = inv_sf * cosf(thq); pq[2 * f + 1] = inv_sf * sinf(thq);
                pk[2 * f] = inv_sf * cosf(thk); pk[2 * f + 1] = inv_sf * sinf(thk);
            }

            /* 2. O(M) Diagonal Spectral Kalman Precision (strictly positive in (0, 1] forever) */
            f32 alpha = 0;
            f32 om_lt = (f32)1.0 - lt;
            for (int j = 0; j < M; ++j) {
                f32 ptv = lt * Pp[j] + om_lt;
                f32 uv  = ptv * pk[j];
                pt[j] = ptv;
                ut[j] = uv;
                alpha += pk[j] * uv;
            }
            f32 sd = (f32)1.0 + wt * alpha;
            f32 et = wt / sd;
            s_den[(size_t)t * H + h]  = sd;
            eta_sc[(size_t)t * H + h] = et;
            for (int j = 0; j < M; ++j) Pc[j] = pt[j] - et * ut[j] * ut[j];

            /* 3. Kalman-Weighted Spectral Associative Update & Read */
            for (int i = 0; i < d; ++i) {
                const f32 *sp_r = Sp + i * M;
                f32 *sc_r = Sc + i * M;
                f32 pa = 0;
                for (int j = 0; j < M; ++j) pa += sp_r[j] * pk[j];
                pv[i] = pa;
                f32 e_et = et * (vt[i] - gt * pa), oa = 0;
                for (int j = 0; j < M; ++j) {
                    f32 sv = gt * sp_r[j] + e_et * ut[j];
                    sc_r[j] = sv;
                    oa += sv * pq[j];
                }
                os[i] = oa;
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D; const f32 *os = o_spec + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C, *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = os[2 * ci]     + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = os[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v4_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                           const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, C = D / 2, M = P5_KHL4_M, F = M / 2, dM = d * M;

    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *p_vec = v + (size_t)L * D, *o_spec = p_vec + (size_t)L * D, *o_tot = o_spec + (size_t)L * D;
    const f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H, *gam = w_gate + (size_t)L * H;
    const f32 *eta_sc = gam + (size_t)L * H, *s_den = eta_sc + (size_t)L * H;
    const f32 *phi_q = s_den + (size_t)L * H, *phi_k = phi_q + (size_t)L * H * M;
    const f32 *u_vec = phi_k + (size_t)L * H * M, *ptilde = u_vec + (size_t)L * H * M;
    const f32 *P_diag = ptilde + (size_t)L * H * M;
    const f32 *S = P_diag + (size_t)(L + 1) * H * M;
    const f32 *lap_re = S + (size_t)(L + 1) * H * dM, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 *do_t = gbuf, *dq = do_t + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D;
    f32 *draw_l = dc_in + (size_t)L * D, *draw_w = draw_l + (size_t)L * H, *draw_g = draw_w + (size_t)L * H;
    f32 *dS_all = draw_g + (size_t)L * H, *dP_all = dS_all + (size_t)H * dM;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    f32 *dlap_a = dsc + 1 + H, *dlap_w = dlap_a + C, *dlap_m = dlap_w + C;

    /* 1. Multi-Timescale 1D Laplace Context Bank Backward */
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]), a_re = r * cw, a_im = r * sw, b_sc = (f32)1.0 - r;
        f32 dhr = 0, dhi = 0, da_re = 0, da_im = 0, db_sc = 0, dmix = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D, *xt = X + (size_t)t * D; f32 *dxt = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci], li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci], gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p; da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci] += gr * b_sc; dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi; dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    const f32 *Om_all = ly->W_aux;
    f32 *dOm_all = gptr(mod, ly->W_aux);
    f32 *dph_all = dOm_all + (size_t)H * F * d;

    /* 2. Bochner Spectral-Laplace + Diagonal Kalman Precision Backward */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *Om = Om_all + (size_t)h * F * d;
        f32 *dOm = dOm_all + (size_t)h * F * d, *dph = dph_all + (size_t)h * F;
        f32 bw = softplus_f32(ly->scalars[1 + h]) + (f32)0.5, dbw = 0;

        f32 *dSh = dS_all + (size_t)h * dM;
        f32 *dPh = dP_all + (size_t)h * M;
        memset(dSh, 0, (size_t)dM * sizeof(f32));
        memset(dPh, 0, (size_t)M  * sizeof(f32));
        f32 dp_v[64], e_v[64], dphi_q[P5_KHL4_M], dphi_k[P5_KHL4_M], du[P5_KHL4_M];

        for (int t = L - 1; t >= 0; --t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            f32 et = eta_sc[(size_t)t * H + h], sd = s_den[(size_t)t * H + h];
            const f32 *Sp = S + ((size_t)t * H + h) * dM, *Sc = S + ((size_t)(t + 1) * H + h) * dM;
            const f32 *Pp = P_diag + ((size_t)t * H + h) * M;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d, *pv = p_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_t + (size_t)t * D + h * d;
            const f32 *pq = phi_q + ((size_t)t * H + h) * M, *pk = phi_k + ((size_t)t * H + h) * M;
            const f32 *ut = u_vec + ((size_t)t * H + h) * M, *pt = ptilde + ((size_t)t * H + h) * M;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < M; ++j) { dphi_q[j] = 0; dphi_k[j] = 0; du[j] = 0; }
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i]; const f32 *sc_r = Sc + i * M; f32 *ds_r = dSh + i * M;
                for (int j = 0; j < M; ++j) { dphi_q[j] += sc_r[j] * gi; ds_r[j] += gi * pq[j]; }
            }

            f32 deta = 0, dgam = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * M, *sp_r = Sp + i * M;
                f32 acc_su = 0;
                for (int j = 0; j < M; ++j) {
                    acc_su += ds_r[j] * ut[j];
                    dgam   += ds_r[j] * sp_r[j];
                }
                e_v[i] = vt[i] - gt * pv[i];
                deta  += e_v[i] * acc_su;
                dvt[i] = et * acc_su;
                dp_v[i] = -gt * et * acc_su;
                dgam  -= pv[i] * et * acc_su;
                f32 e_et = et * e_v[i];
                for (int j = 0; j < M; ++j) du[j] += e_et * ds_r[j];
            }
            for (int j = 0; j < M; ++j) {
                deta  -= dPh[j] * ut[j] * ut[j];
                du[j] -= (f32)2.0 * et * ut[j] * dPh[j];
            }

            draw_g[(size_t)t * H + h] = dgam * gt * ((f32)1.0 - gt);
            f32 dw_val = deta / (sd * sd), dalpha = -deta * et * et;
            draw_w[(size_t)t * H + h] = dw_val * wt * ((f32)1.0 - (f32)0.25 * wt);

            for (int j = 0; j < M; ++j) {
                dphi_k[j] += dalpha * ut[j];
                du[j]     += dalpha * pk[j];
            }
            for (int i = 0; i < d; ++i) {
                f32 dpi = dp_v[i];
                const f32 *sp_r = Sp + i * M; f32 *ds_r = dSh + i * M;
                for (int j = 0; j < M; ++j) {
                    dphi_k[j] += dpi * sp_r[j];
                    ds_r[j]    = gt * ds_r[j] + dpi * pk[j];
                }
            }
            f32 dlam_val = 0;
            for (int j = 0; j < M; ++j) {
                dphi_k[j] += du[j] * pt[j];
                f32 dpt_j  = dPh[j] + du[j] * pk[j];
                dlam_val  += dpt_j * (Pp[j] - (f32)1.0);
                dPh[j]     = lt * dpt_j;
            }
            draw_l[(size_t)t * H + h] = dlam_val * lt * ((f32)1.0 - lt);

            /* Exact cos/sin backward (zero trig calls!) */
            for (int i = 0; i < d; ++i) { dqt[i] = 0; dkt[i] = 0; }
            for (int f = 0; f < F; ++f) {
                f32 dthq = -dphi_q[2 * f] * pq[2 * f + 1] + dphi_q[2 * f + 1] * pq[2 * f];
                f32 dthk = -dphi_k[2 * f] * pk[2 * f + 1] + dphi_k[2 * f + 1] * pk[2 * f];
                dph[f] += dthq + dthk;
                const f32 *of = Om + f * d; f32 *dof = dOm + f * d;
                f32 oq = 0, ok_v = 0;
                for (int i = 0; i < d; ++i) {
                    f32 ofi = of[i];
                    oq += ofi * qt[i]; ok_v += ofi * kt[i];
                    dqt[i] += bw * dthq * ofi;
                    dkt[i] += bw * dthk * ofi;
                    dof[i] += bw * (dthq * qt[i] + dthk * kt[i]);
                }
                dbw += dthq * oq + dthk * ok_v;
            }
        }
        dsc[1 + h] += dbw * sig_f32(ly->scalars[1 + h]);
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_l, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_w, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    gemm_nt_bwd(X, ly->W_g3, draw_g, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 6. Literature Baseline: Gated DeltaNet (Yang et al., 2024) ---------- */

static void gated_deltanet_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dd = d * d;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    f32 *S = gam + (size_t)L * H;

    f32 rho_c = sig_f32(ly->scalars[0]);
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, beta, L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, gam,  L, H, D);
    for (size_t i = 0; i < (size_t)L * H; ++i) {
        beta[i] = (f32)2.0 * sig_f32(beta[i]);
        gam[i]  = sig_f32(gam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        memset(S + (size_t)h * dd, 0, (size_t)dd * sizeof(f32));
        for (int t = 0; t < L; ++t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + ((size_t)t * H + h) * dd;
            f32 *Sc       = S + ((size_t)(t + 1) * H + h) * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *pt = p_vec + (size_t)t * D + h * d, *ot = o_vec + (size_t)t * D + h * d;
            for (int i = 0; i < d; ++i) {
                const f32 *sp_r = Sp + i * d; f32 *sc_r = Sc + i * d;
                f32 pa = 0;
                for (int j = 0; j < d; ++j) pa += sp_r[j] * kt[j];
                pt[i] = pa;
                f32 bei = bt * (vt[i] - gt * pa), oa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 sv = gt * sp_r[j] + bei * kt[j];
                    sc_r[j] = sv;
                    oa += sv * qt[j];
                }
                ot[i] = oa;
            }
        }
    }
    gemm_nt_fwd(o_vec, ly->Wo, NULL, Y, L, D, D);
}

static void gated_deltanet_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                                   const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *p_vec = v + (size_t)L * D, *o_vec = p_vec + (size_t)L * D;
    const f32 *q_invn = o_vec + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *beta = k_invn + (size_t)L * H, *gam = beta + (size_t)L * H;
    const f32 *S = gam + (size_t)L * H;

    f32 *do_v = gbuf, *dq = do_v + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_b = dc_in + (size_t)L * D, *draw_g = draw_b + (size_t)L * H;
    f32 *dS_all = draw_g + (size_t)L * H;

    memset(do_v, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_vec, ly->Wo, dY, do_v, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dSh = dS_all + (size_t)h * dd;
        memset(dSh, 0, (size_t)dd * sizeof(f32));
        f32 dp_v[64], e_v[64];
        for (int t = L - 1; t >= 0; --t) {
            f32 bt = beta[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
            const f32 *Sp = S + ((size_t)t * H + h) * dd, *Sc = S + ((size_t)(t + 1) * H + h) * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_v + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < d; ++j) { dqt[j] = 0; dkt[j] = 0; }
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }
            f32 dbeta = 0, dgam_p = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * d;
                f32 acc = 0;
                for (int j = 0; j < d; ++j) acc += ds_r[j] * kt[j];
                e_v[i] = vt[i] - gt * pt[i];
                dbeta  += e_v[i] * acc;
                dgam_p += pt[i] * acc;
                dvt[i]  = bt * acc;
                dp_v[i] = -bt * gt * acc;
            }
            f32 tr_ds_sp = 0;
            for (int i = 0; i < d; ++i) {
                f32 bei = bt * e_v[i], dpi = dp_v[i];
                const f32 *ds_r = dSh + i * d, *sp_r = Sp + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]   += bei * ds_r[j] + dpi * sp_r[j];
                    tr_ds_sp += ds_r[j] * sp_r[j];
                }
            }
            draw_b[(size_t)t * H + h] = dbeta * bt * ((f32)1.0 - (f32)0.5 * bt);
            draw_g[(size_t)t * H + h] = (tr_ds_sp - bt * dgam_p) * gt * ((f32)1.0 - gt);
            for (int i = 0; i < d; ++i) {
                f32 dpi = dp_v[i]; f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) ds_r[j] = gt * ds_r[j] + dpi * kt[j];
            }
        }
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_b, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_g, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 7. Phase 6A: 50/50 Split-Head KHL-Hybrid (50% Untouched KHL-v3 HPH^T + 50% Spectral-Laplace M=64 + Full 1D Laplace Bank) ---------- */

static void khl_hybrid_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dd = d * d, C = D / 2;
    int H_v3 = H / 2, H_sp = H - H_v3, M = P5_SPEC_M, F = M / 2, dM = d * M;
    f32 inv_sf = (f32)1.0 / sqrtf((f32)F);

    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *p_vec = v + (size_t)L * D, *o_seq = p_vec + (size_t)L * D, *o_tot = o_seq + (size_t)L * D;
    f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *w_gate = k_invn + (size_t)L * H, *gam = w_gate + (size_t)L * H;

    /* KHL-v3 half (H_v3 heads) */
    f32 *u_vec  = gam + (size_t)L * H;
    f32 *qS_vec = u_vec  + (size_t)L * H_v3 * d;
    f32 *z_vec  = qS_vec + (size_t)L * H_v3 * d;
    f32 *lam    = z_vec  + (size_t)L * H_v3 * d;
    f32 *tau    = lam    + (size_t)L * H_v3;
    f32 *eta_sc = tau    + (size_t)L * H_v3;
    f32 *s_den  = eta_sc + (size_t)L * H_v3;
    f32 *zeta_sv = s_den + (size_t)L * H_v3;
    f32 *S_v3   = zeta_sv + (size_t)L * H_v3;
    f32 *S_mid  = S_v3   + (size_t)(L + 1) * H_v3 * dd;
    f32 *P      = S_mid  + (size_t)L * H_v3 * dd;
    f32 *Ptilde = P      + (size_t)(L + 1) * H_v3 * dd;
    f32 *P_mid  = Ptilde + (size_t)L * H_v3 * dd;

    /* Spectral-Laplace M=64 half (H_sp heads) */
    f32 *phi_q  = P_mid + (size_t)L * H_v3 * dd;
    f32 *phi_k  = phi_q + (size_t)L * H_sp * M;
    f32 *S_sp   = phi_k + (size_t)L * H_sp * M;

    /* Shared Full 1D Complex-Pole Laplace Bank */
    f32 *lap_re = S_sp  + (size_t)(L + 1) * H_sp * dM;
    f32 *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,    L, H_v3, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate, L, H,    D);
    gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam,    L, H,    D);
    gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau,    L, H_v3, D);

    for (size_t i = 0; i < (size_t)L * H_v3; ++i) {
        lam[i] = sig_f32(lam[i]);
        tau[i] = (f32)2.0 * sig_f32(tau[i]);
    }
    for (int t = 0; t < L; ++t) {
        f32 *wt_row = w_gate + (size_t)t * H, *gt_row = gam + (size_t)t * H;
        for (int h = 0; h < H_v3; ++h) {
            wt_row[h] = sig_f32(wt_row[h]);
            gt_row[h] = sig_f32(gt_row[h]);
        }
        for (int h = H_v3; h < H; ++h) {
            wt_row[h] = (f32)2.0 * sig_f32(wt_row[h]);
            gt_row[h] = sig_f32(gt_row[h]);
        }
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    /* Full 1D Complex-Pole Laplace Context Bank (identical to KHL-v3) */
    memset(lap_re, 0, (size_t)C * sizeof(f32));
    memset(lap_im, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 a_re = r * cosf(lap_w[ci]), a_im = r * sinf(lap_w[ci]), b_sc = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    const f32 *Om_all = ly->W_aux;
    const f32 *ph_all = Om_all + (size_t)H_sp * F * d;

    #pragma omp parallel for schedule(dynamic, 1) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        if (h < H_v3) {
            /* EXACT UNTOUCHED KHL-v3 (H*P*H^T) DENSE PROSE HEAD */
            f32 *S0 = S_v3 + (size_t)h * dd, *P0 = P + (size_t)h * dd;
            memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
            f32 s0 = ly->scalars[1 + h];
            for (int i = 0; i < d; ++i) { S0[i * d + i] = s0; P0[i * d + i] = (f32)1.0; }
            for (int t = 0; t < L; ++t) {
                f32 lt = lam[(size_t)t * H_v3 + h], wt = w_gate[(size_t)t * H + h];
                f32 gt = gam[(size_t)t * H + h],    tt = tau[(size_t)t * H_v3 + h];
                const f32 *Sp = S_v3 + ((size_t)t * H_v3 + h) * dd;
                f32 *Sm = S_mid + ((size_t)t * H_v3 + h) * dd;
                f32 *Sc = S_v3 + ((size_t)(t + 1) * H_v3 + h) * dd;
                const f32 *Pp = P + ((size_t)t * H_v3 + h) * dd;
                f32 *Pt = Ptilde + ((size_t)t * H_v3 + h) * dd;
                f32 *Pm = P_mid + ((size_t)t * H_v3 + h) * dd;
                f32 *Pc = P + ((size_t)(t + 1) * H_v3 + h) * dd;
                const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
                f32 *ut = u_vec + ((size_t)t * H_v3 + h) * d, *pt = p_vec + (size_t)t * D + h * d;
                f32 *qst = qS_vec + ((size_t)t * H_v3 + h) * d, *zt = z_vec + ((size_t)t * H_v3 + h) * d;
                f32 *ok = o_seq + (size_t)t * D + h * d;

                f32 alpha = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *pp_r = Pp + i * d, *sp_r = Sp + i * d; f32 *pt_r = Pt + i * d;
                    f32 ua = 0, pa = 0;
                    for (int j = 0; j < d; ++j) {
                        f32 ptv = lt * pp_r[j] + (i == j ? ((f32)1.0 - lt) : (f32)0.0);
                        pt_r[j] = ptv; ua += ptv * kt[j]; pa += sp_r[j] * kt[j];
                    }
                    ut[i] = ua; pt[i] = pa; alpha += kt[i] * ua;
                }
                f32 sd = (f32)1.0 + wt * alpha, et = wt / sd;
                s_den[(size_t)t * H_v3 + h] = sd; eta_sc[(size_t)t * H_v3 + h] = et;
                for (int i = 0; i < d; ++i) {
                    f32 e_et = (vt[i] - gt * pt[i]) * et, u_et = ut[i] * et;
                    const f32 *sp_r = Sp + i * d, *pt_r = Pt + i * d; f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                    f32 qsa = 0, za = 0;
                    for (int j = 0; j < d; ++j) {
                        f32 smv = gt * sp_r[j] + e_et * ut[j], pmv = pt_r[j] - u_et * ut[j];
                        sm_r[j] = smv; pm_r[j] = pmv; qsa += smv * kt[j]; za += pmv * kt[j];
                    }
                    qst[i] = qsa; zt[i] = za;
                }
                f32 zeta = 0;
                for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
                zeta_sv[(size_t)t * H_v3 + h] = zeta;
                f32 t2_zeta = tt * tt * zeta;
                for (int i = 0; i < d; ++i) {
                    const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d; f32 *sc_r = Sc + i * d, *pc_r = Pc + i * d;
                    f32 oa = 0;
                    for (int j = 0; j < d; ++j) {
                        f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                        f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j]) + t2_zeta * kt[i] * kt[j];
                        sc_r[j] = scv; pc_r[j] = pcv; oa += scv * qt[j];
                    }
                    ok[i] = oa;
                }
            }
        } else {
            /* EXACT STAGE 1 WINNER: BOCHNER SPECTRAL-LAPLACE (M=64) EXACT-FACT HEAD */
            int hs = h - H_v3;
            const f32 *Om = Om_all + (size_t)hs * F * d;
            const f32 *ph = ph_all + (size_t)hs * F;
            f32 bw = softplus_f32(ly->scalars[1 + H_v3 + hs]) + (f32)0.5;
            memset(S_sp + (size_t)hs * dM, 0, (size_t)dM * sizeof(f32));

            for (int t = 0; t < L; ++t) {
                f32 bt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
                const f32 *Sp = S_sp + ((size_t)t * H_sp + hs) * dM;
                f32 *Sc       = S_sp + ((size_t)(t + 1) * H_sp + hs) * dM;
                const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
                f32 *pt = p_vec + (size_t)t * D + h * d, *ot = o_seq + (size_t)t * D + h * d;
                f32 *pq = phi_q + ((size_t)t * H_sp + hs) * M;
                f32 *pk = phi_k + ((size_t)t * H_sp + hs) * M;

                for (int f = 0; f < F; ++f) {
                    const f32 *of = Om + f * d;
                    f32 dq_v = 0, dk_v = 0;
                    for (int i = 0; i < d; ++i) { dq_v += of[i] * qt[i]; dk_v += of[i] * kt[i]; }
                    f32 thq = bw * dq_v + ph[f], thk = bw * dk_v + ph[f];
                    pq[2 * f] = inv_sf * cosf(thq); pq[2 * f + 1] = inv_sf * sinf(thq);
                    pk[2 * f] = inv_sf * cosf(thk); pk[2 * f + 1] = inv_sf * sinf(thk);
                }
                for (int i = 0; i < d; ++i) {
                    const f32 *sp_r = Sp + i * M; f32 *sc_r = Sc + i * M;
                    f32 pa = 0;
                    for (int j = 0; j < M; ++j) pa += sp_r[j] * pk[j];
                    pt[i] = pa;
                    f32 bei = bt * (vt[i] - gt * pa), oa = 0;
                    for (int j = 0; j < M; ++j) {
                        f32 sv = gt * sp_r[j] + bei * pk[j];
                        sc_r[j] = sv;
                        oa += sv * pq[j];
                    }
                    ot[i] = oa;
                }
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D; const f32 *os = o_seq + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C, *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = os[2 * ci]     + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = os[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_hybrid_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                               const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d, C = D / 2;
    int H_v3 = H / 2, H_sp = H - H_v3, M = P5_SPEC_M, F = M / 2, dM = d * M;

    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *p_vec = v + (size_t)L * D, *o_seq = p_vec + (size_t)L * D, *o_tot = o_seq + (size_t)L * D;
    const f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *w_gate = k_invn + (size_t)L * H, *gam = w_gate + (size_t)L * H;

    const f32 *u_vec   = gam + (size_t)L * H;
    const f32 *qS_vec  = u_vec  + (size_t)L * H_v3 * d;
    const f32 *z_vec   = qS_vec + (size_t)L * H_v3 * d;
    const f32 *lam     = z_vec  + (size_t)L * H_v3 * d;
    const f32 *tau     = lam    + (size_t)L * H_v3;
    const f32 *eta_sc  = tau    + (size_t)L * H_v3;
    const f32 *s_den   = eta_sc + (size_t)L * H_v3;
    const f32 *zeta_sv = s_den  + (size_t)L * H_v3;
    const f32 *S_v3    = zeta_sv + (size_t)L * H_v3;
    const f32 *S_mid   = S_v3   + (size_t)(L + 1) * H_v3 * dd;
    const f32 *P       = S_mid  + (size_t)L * H_v3 * dd;
    const f32 *Ptilde  = P      + (size_t)(L + 1) * H_v3 * dd;
    const f32 *P_mid   = Ptilde + (size_t)L * H_v3 * dd;

    const f32 *phi_q   = P_mid + (size_t)L * H_v3 * dd;
    const f32 *phi_k   = phi_q + (size_t)L * H_sp * M;
    const f32 *S_sp    = phi_k + (size_t)L * H_sp * M;

    const f32 *lap_re  = S_sp  + (size_t)(L + 1) * H_sp * dM;
    const f32 *lap_im  = lap_re + (size_t)(L + 1) * C;

    f32 *do_t = gbuf, *dq = do_t + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in  = dm_raw + (size_t)L * D;
    f32 *draw_l = dc_in  + (size_t)L * D;
    f32 *draw_w = draw_l + (size_t)L * H_v3;
    f32 *draw_g = draw_w + (size_t)L * H;
    f32 *draw_t = draw_g + (size_t)L * H;
    f32 *dSP_v3 = draw_t + (size_t)L * H_v3;
    f32 *dS_sp  = dSP_v3 + (size_t)(2 * H_v3) * dd;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    f32 *dlap_a = dsc + 1 + H, *dlap_w = dlap_a + C, *dlap_m = dlap_w + C;

    /* 1. Full 1D Laplace Context Bank Backward */
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]), a_re = r * cw, a_im = r * sw, b_sc = (f32)1.0 - r;
        f32 dhr = 0, dhi = 0, da_re = 0, da_im = 0, db_sc = 0, dmix = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D, *xt = X + (size_t)t * D; f32 *dxt = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci], li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci], gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p; da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci] += gr * b_sc; dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi; dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    const f32 *Om_all = ly->W_aux;
    f32 *dOm_all = gptr(mod, ly->W_aux);
    f32 *dph_all = dOm_all + (size_t)H_sp * F * d;

    #pragma omp parallel for schedule(dynamic, 1) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        if (h < H_v3) {
            /* EXACT UNTOUCHED KHL-v3 BACKWARD */
            f32 *dS = dSP_v3 + (size_t)(2 * h) * dd, *dP = dSP_v3 + (size_t)(2 * h + 1) * dd;
            memset(dS, 0, (size_t)dd * sizeof(f32)); memset(dP, 0, (size_t)dd * sizeof(f32));
            f32 dS_mid_loc[1024], dP_mid_loc[1024], dqS[64], dz[64], du[64], dp_v[64], e_v[64], dP_kt[64];

            for (int t = L - 1; t >= 0; --t) {
                f32 lt = lam[(size_t)t * H_v3 + h], wt = w_gate[(size_t)t * H + h];
                f32 gt = gam[(size_t)t * H + h],    tt = tau[(size_t)t * H_v3 + h];
                f32 et = eta_sc[(size_t)t * H_v3 + h], sd = s_den[(size_t)t * H_v3 + h], zt_sc = zeta_sv[(size_t)t * H_v3 + h];
                const f32 *Sp = S_v3 + ((size_t)t * H_v3 + h) * dd, *Sm = S_mid + ((size_t)t * H_v3 + h) * dd;
                const f32 *Sc = S_v3 + ((size_t)(t + 1) * H_v3 + h) * dd, *Pp = P + ((size_t)t * H_v3 + h) * dd;
                const f32 *Pt = Ptilde + ((size_t)t * H_v3 + h) * dd, *Pm = P_mid + ((size_t)t * H_v3 + h) * dd;
                const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
                const f32 *ut = u_vec + ((size_t)t * H_v3 + h) * d, *pt = p_vec + (size_t)t * D + h * d;
                const f32 *qst = qS_vec + ((size_t)t * H_v3 + h) * d, *zv = z_vec + ((size_t)t * H_v3 + h) * d;
                const f32 *otg = do_t + (size_t)t * D + h * d;
                f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

                for (int j = 0; j < d; ++j) dqt[j] = 0;
                for (int i = 0; i < d; ++i) {
                    f32 gi = otg[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dS + i * d;
                    for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
                }
                f32 dtau = 0, dzeta = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                    f32 acc_s = 0, acc_p1 = 0;
                    for (int j = 0; j < d; ++j) { acc_s += ds_r[j] * kt[j]; acc_p1 += dp_r[j] * kt[j]; }
                    dqS[i] = -tt * acc_s; dtau -= qst[i] * acc_s; dP_kt[i] = acc_p1;
                }
                f32 kt_dP_kt = 0, kt_dP_z = 0, z_dP_kt = 0;
                for (int i = 0; i < d; ++i) {
                    kt_dP_kt += kt[i] * dP_kt[i]; z_dP_kt += zv[i] * dP_kt[i];
                    f32 col_dp_kt = 0;
                    for (int r = 0; r < d; ++r) col_dp_kt += dP[r * d + i] * kt[r];
                    dz[i] = -tt * (dP_kt[i] + col_dp_kt); kt_dP_z += col_dp_kt * zv[i];
                }
                dtau += -(z_dP_kt + kt_dP_z) + (f32)2.0 * tt * zt_sc * kt_dP_kt;
                dzeta = tt * tt * kt_dP_kt;
                draw_t[(size_t)t * H_v3 + h] = dtau * tt * ((f32)1.0 - (f32)0.5 * tt);

                for (int j = 0; j < d; ++j) dkt[j] = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                    f32 qsi = qst[i], zi = zv[i], ki = kt[i];
                    for (int j = 0; j < d; ++j) {
                        f32 dp_ij = dp_r[j];
                        dkt[j] += -tt * qsi * ds_r[j] + (-tt * zi + tt * tt * zt_sc * ki) * dp_ij;
                        dkt[i] += (-tt * zv[j] + tt * tt * zt_sc * kt[j]) * dp_ij;
                    }
                }
                for (int i = 0; i < d; ++i) { dkt[i] += dzeta * zv[i]; dz[i] += dzeta * kt[i]; }
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d, *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                    f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, dqsi = dqS[i], dzi = dz[i];
                    for (int j = 0; j < d; ++j) {
                        dsm_r[j] = ds_r[j] + dqsi * kt[j]; dpm_r[j] = dp_r[j] + dzi * kt[j];
                        dkt[j] += dqsi * sm_r[j] + dzi * pm_r[j];
                    }
                }
                f32 deta = 0, dgam = 0;
                for (int i = 0; i < d; ++i) { du[i] = 0; dp_v[i] = 0; e_v[i] = vt[i] - gt * pt[i]; }
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, *sp_r = Sp + i * d;
                    f32 acc_su = 0, acc_pu = 0;
                    for (int j = 0; j < d; ++j) {
                        acc_su += dsm_r[j] * ut[j]; acc_pu += dpm_r[j] * ut[j]; dgam += dsm_r[j] * sp_r[j];
                    }
                    deta += e_v[i] * acc_su - ut[i] * acc_pu;
                    dvt[i] = et * acc_su; dp_v[i] = -gt * et * acc_su;
                    dgam -= pt[i] * et * acc_su; du[i] -= et * acc_pu;
                }
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                    f32 e_et = et * e_v[i], u_et = et * ut[i];
                    for (int j = 0; j < d; ++j) du[j] += e_et * dsm_r[j] - u_et * dpm_r[j];
                }
                draw_g[(size_t)t * H + h] = dgam * gt * ((f32)1.0 - gt);
                f32 dw_val = deta / (sd * sd), dalpha = -deta * et * et;
                draw_w[(size_t)t * H + h] = dw_val * wt * ((f32)1.0 - wt);
                for (int i = 0; i < d; ++i) { dkt[i] += dalpha * ut[i]; du[i] += dalpha * kt[i]; }
                f32 dlam_val = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                    const f32 *sp_r = Sp + i * d, *pp_r = Pp + i * d, *pt_r = Pt + i * d;
                    f32 *ds_r = dS + i * d, *dp_r = dP + i * d, dpi = dp_v[i], dui = du[i];
                    for (int j = 0; j < d; ++j) {
                        dkt[j] += dpi * sp_r[j] + dui * pt_r[j];
                        f32 dpt_ij = dpm_r[j] + dui * kt[j];
                        dlam_val += dpt_ij * (pp_r[j] - (i == j ? (f32)1.0 : (f32)0.0));
                        ds_r[j] = gt * dsm_r[j] + dpi * kt[j];
                        dp_r[j] = lt * dpt_ij;
                    }
                }
                draw_l[(size_t)t * H_v3 + h] = dlam_val * lt * ((f32)1.0 - lt);
            }
            f32 tr = 0;
            for (int i = 0; i < d; ++i) tr += dS[i * d + i];
            dsc[1 + h] += tr;
        } else {
            /* EXACT BOCHNER SPECTRAL-LAPLACE (M=64) BACKWARD */
            int hs = h - H_v3;
            const f32 *Om = Om_all + (size_t)hs * F * d;
            f32 *dOm = dOm_all + (size_t)hs * F * d, *dph = dph_all + (size_t)hs * F;
            f32 bw = softplus_f32(ly->scalars[1 + H_v3 + hs]) + (f32)0.5, dbw = 0;
            f32 *dSh = dS_sp + (size_t)hs * dM;
            memset(dSh, 0, (size_t)dM * sizeof(f32));
            f32 dp_v[64], e_v[64], dphi_q[P5_SPEC_M], dphi_k[P5_SPEC_M];

            for (int t = L - 1; t >= 0; --t) {
                f32 bt = w_gate[(size_t)t * H + h], gt = gam[(size_t)t * H + h];
                const f32 *Sp = S_sp + ((size_t)t * H_sp + hs) * dM;
                const f32 *Sc = S_sp + ((size_t)(t + 1) * H_sp + hs) * dM;
                const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d;
                const f32 *vt = v + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
                const f32 *ot_g = do_t + (size_t)t * D + h * d;
                const f32 *pq = phi_q + ((size_t)t * H_sp + hs) * M, *pk = phi_k + ((size_t)t * H_sp + hs) * M;
                f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

                for (int j = 0; j < M; ++j) { dphi_q[j] = 0; dphi_k[j] = 0; }
                for (int i = 0; i < d; ++i) {
                    f32 gi = ot_g[i]; const f32 *sc_r = Sc + i * M; f32 *ds_r = dSh + i * M;
                    for (int j = 0; j < M; ++j) { dphi_q[j] += sc_r[j] * gi; ds_r[j] += gi * pq[j]; }
                }
                f32 dbeta = 0, dgam_p = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dSh + i * M;
                    f32 acc = 0;
                    for (int j = 0; j < M; ++j) acc += ds_r[j] * pk[j];
                    e_v[i] = vt[i] - gt * pt[i];
                    dbeta  += e_v[i] * acc;
                    dgam_p += pt[i] * acc;
                    dvt[i]  = bt * acc;
                    dp_v[i] = -bt * gt * acc;
                }
                f32 tr_ds_sp = 0;
                for (int i = 0; i < d; ++i) {
                    f32 bei = bt * e_v[i], dpi = dp_v[i];
                    const f32 *ds_r = dSh + i * M, *sp_r = Sp + i * M;
                    for (int j = 0; j < M; ++j) {
                        dphi_k[j] += bei * ds_r[j] + dpi * sp_r[j];
                        tr_ds_sp  += ds_r[j] * sp_r[j];
                    }
                }
                draw_w[(size_t)t * H + h] = dbeta * bt * ((f32)1.0 - (f32)0.5 * bt);
                draw_g[(size_t)t * H + h] = (tr_ds_sp - bt * dgam_p) * gt * ((f32)1.0 - gt);

                for (int i = 0; i < d; ++i) {
                    f32 dpi = dp_v[i]; f32 *ds_r = dSh + i * M;
                    for (int j = 0; j < M; ++j) ds_r[j] = gt * ds_r[j] + dpi * pk[j];
                }
                for (int i = 0; i < d; ++i) { dqt[i] = 0; dkt[i] = 0; }
                for (int f = 0; f < F; ++f) {
                    f32 dthq = -dphi_q[2 * f] * pq[2 * f + 1] + dphi_q[2 * f + 1] * pq[2 * f];
                    f32 dthk = -dphi_k[2 * f] * pk[2 * f + 1] + dphi_k[2 * f + 1] * pk[2 * f];
                    dph[f] += dthq + dthk;
                    const f32 *of = Om + f * d; f32 *dof = dOm + f * d;
                    f32 oq = 0, ok_v = 0;
                    for (int i = 0; i < d; ++i) {
                        f32 ofi = of[i];
                        oq += ofi * qt[i]; ok_v += ofi * kt[i];
                        dqt[i] += bw * dthq * ofi;
                        dkt[i] += bw * dthk * ofi;
                        dof[i] += bw * (dthq * qt[i] + dthk * kt[i]);
                    }
                    dbw += dthq * oq + dthk * ok_v;
                }
            }
            dsc[1 + H_v3 + hs] += dbw * sig_f32(ly->scalars[1 + H_v3 + hs]);
        }
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_l, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H_v3, D);
    gemm_nt_bwd(X, ly->W_g2, draw_w, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H,    D);
    gemm_nt_bwd(X, ly->W_g3, draw_g, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H,    D);
    gemm_nt_bwd(X, ly->W_g4, draw_t, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H_v3, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- 8. Phase 6B-1: 100% Untouched KHL-v3 (d=16, All Heads) + Parallel Additive Spectral-Laplace (M=64) ---------- */

static void khl_v3_specadd_seq_fwd(const P5Layer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dd = d * d, C = D / 2;
    int M = P5_SPEC_M, F = M / 2, dM = d * M;
    f32 inv_sf = (f32)1.0 / sqrtf((f32)F);

    /* (17*L + 1) * D */
    f32 *c       = ws;
    f32 *m       = c       + (size_t)(L + 1) * D;
    f32 *q0      = m       + (size_t)L * D;
    f32 *k0      = q0      + (size_t)L * D;
    f32 *q_tilde = k0      + (size_t)L * D;
    f32 *k_tilde = q_tilde + (size_t)L * D;
    f32 *q       = k_tilde + (size_t)L * D;
    f32 *k       = q       + (size_t)L * D;
    f32 *v       = k       + (size_t)L * D;
    f32 *u_vec   = v       + (size_t)L * D;
    f32 *p_v3    = u_vec   + (size_t)L * D;
    f32 *qS_vec  = p_v3    + (size_t)L * D;
    f32 *z_vec   = qS_vec  + (size_t)L * D;
    f32 *p_sp    = z_vec   + (size_t)L * D;
    f32 *o_sp    = p_sp    + (size_t)L * D;
    f32 *o_seq   = o_sp    + (size_t)L * D;
    f32 *o_tot   = o_seq   + (size_t)L * D;

    /* 11 * L * H */
    f32 *q_invn  = o_tot   + (size_t)L * D;
    f32 *k_invn  = q_invn  + (size_t)L * H;
    f32 *lam     = k_invn  + (size_t)L * H;
    f32 *w_gate  = lam     + (size_t)L * H;
    f32 *gam_v3  = w_gate  + (size_t)L * H;
    f32 *tau     = gam_v3  + (size_t)L * H;
    f32 *beta_sp = tau     + (size_t)L * H;
    f32 *gam_sp  = beta_sp + (size_t)L * H;
    f32 *eta_sc  = gam_sp  + (size_t)L * H;
    f32 *s_den   = eta_sc  + (size_t)L * H;
    f32 *zeta_sv = s_den   + (size_t)L * H;

    /* (5*L + 2) * H * dd */
    f32 *S_v3    = zeta_sv + (size_t)L * H;
    f32 *S_mid   = S_v3    + (size_t)(L + 1) * H * dd;
    f32 *P       = S_mid   + (size_t)L * H * dd;
    f32 *Ptilde  = P       + (size_t)(L + 1) * H * dd;
    f32 *P_mid   = Ptilde  + (size_t)L * H * dd;

    /* 2 * L * H * M + (L + 1) * H * d * M */
    f32 *phi_q   = P_mid   + (size_t)L * H * dd;
    f32 *phi_k   = phi_q   + (size_t)L * H * M;
    f32 *S_sp    = phi_k   + (size_t)L * H * M;

    /* 2 * (L + 1) * C */
    f32 *lap_re  = S_sp    + (size_t)(L + 1) * H * dM;
    f32 *lap_im  = lap_re  + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    const f32 *bw_raw_all = ly->scalars + 1 + H + 3 * C;
    const f32 *sp_mix_all = ly->scalars + 1 + 2 * H + 3 * C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D; f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,     L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate,  L, H, D);
    gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam_v3,  L, H, D);
    gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau,     L, H, D);
    gemm_nt_fwd(X, ly->W_g5, ly->b_g5, beta_sp, L, H, D);
    gemm_nt_fwd(X, ly->W_g6, ly->b_g6, gam_sp,  L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i]     = sig_f32(lam[i]);
        w_gate[i]  = sig_f32(w_gate[i]);
        gam_v3[i]  = sig_f32(gam_v3[i]);
        tau[i]     = (f32)2.0 * sig_f32(tau[i]);
        beta_sp[i] = (f32)2.0 * sig_f32(beta_sp[i]);
        gam_sp[i]  = sig_f32(gam_sp[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    /* 100% Untouched 1D Complex-Pole Laplace Context Bank */
    memset(lap_re, 0, (size_t)C * sizeof(f32));
    memset(lap_im, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 a_re = r * cosf(lap_w[ci]), a_im = r * sinf(lap_w[ci]), b_sc = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    const f32 *Om_all = ly->W_aux;
    const f32 *ph_all = Om_all + (size_t)H * F * d;

    #pragma omp parallel for schedule(dynamic, 1) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        /* A. 100% UNTOUCHED KHL-v3 (H*P*H^T) HEAD h */
        f32 *S0 = S_v3 + (size_t)h * dd, *P0 = P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
        f32 s0 = ly->scalars[1 + h];
        for (int i = 0; i < d; ++i) { S0[i * d + i] = s0; P0[i * d + i] = (f32)1.0; }

        /* B. PARALLEL ADDITIVE BOCHNER SPECTRAL-LAPLACE (M=64) BRANCH h */
        const f32 *Om = Om_all + (size_t)h * F * d;
        const f32 *ph = ph_all + (size_t)h * F;
        f32 bw   = softplus_f32(bw_raw_all[h]) + (f32)0.5;
        f32 sp_m = sp_mix_all[h];
        memset(S_sp + (size_t)h * dM, 0, (size_t)dM * sizeof(f32));

        for (int t = 0; t < L; ++t) {
            const f32 *kt = k + (size_t)t * D + h * d;
            const f32 *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d;

            /* --- Stage A: Exact KHL-v3 recurrence --- */
            f32 lt = lam[(size_t)t * H + h],    wt = w_gate[(size_t)t * H + h];
            f32 gv = gam_v3[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
            const f32 *Sp = S_v3   + ((size_t)t * H + h) * dd;
            f32 *Sm       = S_mid  + ((size_t)t * H + h) * dd;
            f32 *Sc       = S_v3   + ((size_t)(t + 1) * H + h) * dd;
            const f32 *Pp = P      + ((size_t)t * H + h) * dd;
            f32 *Pt       = Ptilde + ((size_t)t * H + h) * dd;
            f32 *Pm       = P_mid  + ((size_t)t * H + h) * dd;
            f32 *Pc       = P      + ((size_t)(t + 1) * H + h) * dd;
            f32 *ut       = u_vec  + (size_t)t * D + h * d;
            f32 *pv3      = p_v3   + (size_t)t * D + h * d;
            f32 *qst      = qS_vec + (size_t)t * D + h * d;
            f32 *zt       = z_vec  + (size_t)t * D + h * d;

            f32 alpha = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *pp_r = Pp + i * d, *sp_r = Sp + i * d; f32 *pt_r = Pt + i * d;
                f32 ua = 0, pa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 ptv = lt * pp_r[j] + (i == j ? ((f32)1.0 - lt) : (f32)0.0);
                    pt_r[j] = ptv; ua += ptv * kt[j]; pa += sp_r[j] * kt[j];
                }
                ut[i] = ua; pv3[i] = pa; alpha += kt[i] * ua;
            }
            f32 sd = (f32)1.0 + wt * alpha, et = wt / sd;
            s_den[(size_t)t * H + h] = sd; eta_sc[(size_t)t * H + h] = et;
            for (int i = 0; i < d; ++i) {
                f32 e_et = (vt[i] - gv * pv3[i]) * et, u_et = ut[i] * et;
                const f32 *sp_r = Sp + i * d, *pt_r = Pt + i * d; f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 qsa = 0, za = 0;
                for (int j = 0; j < d; ++j) {
                    f32 smv = gv * sp_r[j] + e_et * ut[j], pmv = pt_r[j] - u_et * ut[j];
                    sm_r[j] = smv; pm_r[j] = pmv; qsa += smv * kt[j]; za += pmv * kt[j];
                }
                qst[i] = qsa; zt[i] = za;
            }
            f32 zeta = 0;
            for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
            zeta_sv[(size_t)t * H + h] = zeta;
            f32 t2_zeta = tt * tt * zeta;
            f32 ok_loc[64];
            for (int i = 0; i < d; ++i) {
                const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d; f32 *sc_r = Sc + i * d, *pc_r = Pc + i * d;
                f32 oa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                    f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j]) + t2_zeta * kt[i] * kt[j];
                    sc_r[j] = scv; pc_r[j] = pcv; oa += scv * qt[j];
                }
                ok_loc[i] = oa;
            }

            /* --- Stage B: Parallel Spectral-Laplace (M=64) recurrence + Additive Residual --- */
            f32 bsp = beta_sp[(size_t)t * H + h], gsp = gam_sp[(size_t)t * H + h];
            const f32 *Ssp_p = S_sp + ((size_t)t * H + h) * dM;
            f32 *Ssp_c       = S_sp + ((size_t)(t + 1) * H + h) * dM;
            f32 *psp = p_sp + (size_t)t * D + h * d;
            f32 *osp = o_sp + (size_t)t * D + h * d;
            f32 *out = o_seq + (size_t)t * D + h * d;
            f32 *pq  = phi_q + ((size_t)t * H + h) * M;
            f32 *pk  = phi_k + ((size_t)t * H + h) * M;

            for (int f = 0; f < F; ++f) {
                const f32 *of = Om + f * d;
                f32 dq_v = 0, dk_v = 0;
                for (int i = 0; i < d; ++i) { dq_v += of[i] * qt[i]; dk_v += of[i] * kt[i]; }
                f32 thq = bw * dq_v + ph[f], thk = bw * dk_v + ph[f];
                pq[2 * f] = inv_sf * cosf(thq); pq[2 * f + 1] = inv_sf * sinf(thq);
                pk[2 * f] = inv_sf * cosf(thk); pk[2 * f + 1] = inv_sf * sinf(thk);
            }
            for (int i = 0; i < d; ++i) {
                const f32 *sp_r = Ssp_p + i * M; f32 *sc_r = Ssp_c + i * M;
                f32 pa = 0;
                for (int j = 0; j < M; ++j) pa += sp_r[j] * pk[j];
                psp[i] = pa;
                f32 bei = bsp * (vt[i] - gsp * pa), oa = 0;
                for (int j = 0; j < M; ++j) {
                    f32 sv = gsp * sp_r[j] + bei * pk[j];
                    sc_r[j] = sv;
                    oa += sv * pq[j];
                }
                osp[i] = oa;
                out[i] = ok_loc[i] + sp_m * oa;
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D; const f32 *os = o_seq + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C, *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = os[2 * ci]     + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = os[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v3_specadd_seq_bwd(const P5Model *mod, const P5Layer *ly, const f32 *X,
                                   const f32 *dY, f32 *dX, int L, int D, int H, const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d, C = D / 2;
    int M = P5_SPEC_M, F = M / 2, dM = d * M;

    const f32 *c       = ws;
    const f32 *m       = c       + (size_t)(L + 1) * D;
    const f32 *q0      = m       + (size_t)L * D;
    const f32 *k0      = q0      + (size_t)L * D;
    const f32 *q_tilde = k0      + (size_t)L * D;
    const f32 *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q       = k_tilde + (size_t)L * D;
    const f32 *k       = q       + (size_t)L * D;
    const f32 *v       = k       + (size_t)L * D;
    const f32 *u_vec   = v       + (size_t)L * D;
    const f32 *p_v3    = u_vec   + (size_t)L * D;
    const f32 *qS_vec  = p_v3    + (size_t)L * D;
    const f32 *z_vec   = qS_vec  + (size_t)L * D;
    const f32 *p_sp    = z_vec   + (size_t)L * D;
    const f32 *o_sp    = p_sp    + (size_t)L * D;
    const f32 *o_seq   = o_sp    + (size_t)L * D;
    const f32 *o_tot   = o_seq   + (size_t)L * D;

    const f32 *q_invn  = o_tot   + (size_t)L * D;
    const f32 *k_invn  = q_invn  + (size_t)L * H;
    const f32 *lam     = k_invn  + (size_t)L * H;
    const f32 *w_gate  = lam     + (size_t)L * H;
    const f32 *gam_v3  = w_gate  + (size_t)L * H;
    const f32 *tau     = gam_v3  + (size_t)L * H;
    const f32 *beta_sp = tau     + (size_t)L * H;
    const f32 *gam_sp  = beta_sp + (size_t)L * H;
    const f32 *eta_sc  = gam_sp  + (size_t)L * H;
    const f32 *s_den   = eta_sc  + (size_t)L * H;
    const f32 *zeta_sv = s_den   + (size_t)L * H;

    const f32 *S_v3    = zeta_sv + (size_t)L * H;
    const f32 *S_mid   = S_v3    + (size_t)(L + 1) * H * dd;
    const f32 *P       = S_mid   + (size_t)L * H * dd;
    const f32 *Ptilde  = P       + (size_t)(L + 1) * H * dd;
    const f32 *P_mid   = Ptilde  + (size_t)L * H * dd;

    const f32 *phi_q   = P_mid   + (size_t)L * H * dd;
    const f32 *phi_k   = phi_q   + (size_t)L * H * M;
    const f32 *S_sp    = phi_k   + (size_t)L * H * M;

    const f32 *lap_re  = S_sp    + (size_t)(L + 1) * H * dM;
    const f32 *lap_im  = lap_re  + (size_t)(L + 1) * C;

    f32 *do_t     = gbuf;
    f32 *dq       = do_t     + (size_t)L * D;
    f32 *dk       = dq       + (size_t)L * D;
    f32 *dv       = dk       + (size_t)L * D;
    f32 *dq0      = dv       + (size_t)L * D;
    f32 *dk0      = dq0      + (size_t)L * D;
    f32 *dm_raw   = dk0      + (size_t)L * D;
    f32 *dc_in    = dm_raw   + (size_t)L * D;
    f32 *draw_l   = dc_in    + (size_t)L * D;
    f32 *draw_w   = draw_l   + (size_t)L * H;
    f32 *draw_gv  = draw_w   + (size_t)L * H;
    f32 *draw_t   = draw_gv  + (size_t)L * H;
    f32 *draw_bsp = draw_t   + (size_t)L * H;
    f32 *draw_gsp = draw_bsp + (size_t)L * H;
    f32 *dSP_v3   = draw_gsp + (size_t)L * H;
    f32 *dS_sp    = dSP_v3   + (size_t)(2 * H) * dd;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    const f32 *bw_raw_all = ly->scalars + 1 + H + 3 * C;
    const f32 *sp_mix_all = ly->scalars + 1 + 2 * H + 3 * C;
    f32 *dlap_a = dsc + 1 + H, *dlap_w = dlap_a + C, *dlap_m = dlap_w + C;

    /* 1. 100% Untouched 1D Laplace Context Bank Backward */
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]), a_re = r * cw, a_im = r * sw, b_sc = (f32)1.0 - r;
        f32 dhr = 0, dhi = 0, da_re = 0, da_im = 0, db_sc = 0, dmix = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D, *xt = X + (size_t)t * D; f32 *dxt = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci], li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci], gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p; da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci] += gr * b_sc; dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi; dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    const f32 *Om_all = ly->W_aux;
    f32 *dOm_all = gptr(mod, ly->W_aux);
    f32 *dph_all = dOm_all + (size_t)H * F * d;

    #pragma omp parallel for schedule(dynamic, 1) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        /* A. EXACT KHL-v3 BACKWARD FOR HEAD h (writes initial dq, dk, dv for head h) */
        {
            f32 *dS = dSP_v3 + (size_t)(2 * h) * dd, *dP = dSP_v3 + (size_t)(2 * h + 1) * dd;
            memset(dS, 0, (size_t)dd * sizeof(f32)); memset(dP, 0, (size_t)dd * sizeof(f32));
            f32 dS_mid_loc[1024], dP_mid_loc[1024], dqS[64], dz[64], du[64], dp_v[64], e_v[64], dP_kt[64];

            for (int t = L - 1; t >= 0; --t) {
                f32 lt = lam[(size_t)t * H + h],    wt = w_gate[(size_t)t * H + h];
                f32 gv = gam_v3[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
                f32 et = eta_sc[(size_t)t * H + h], sd = s_den[(size_t)t * H + h], zt_sc = zeta_sv[(size_t)t * H + h];
                const f32 *Sp = S_v3   + ((size_t)t * H + h) * dd, *Sm = S_mid  + ((size_t)t * H + h) * dd;
                const f32 *Sc = S_v3   + ((size_t)(t + 1) * H + h) * dd, *Pp = P + ((size_t)t * H + h) * dd;
                const f32 *Pt = Ptilde + ((size_t)t * H + h) * dd, *Pm = P_mid  + ((size_t)t * H + h) * dd;
                const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
                const f32 *ut = u_vec + (size_t)t * D + h * d, *pt = p_v3 + (size_t)t * D + h * d;
                const f32 *qst = qS_vec + (size_t)t * D + h * d, *zv = z_vec + (size_t)t * D + h * d;
                const f32 *otg = do_t + (size_t)t * D + h * d;
                f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

                for (int j = 0; j < d; ++j) dqt[j] = 0;
                for (int i = 0; i < d; ++i) {
                    f32 gi = otg[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dS + i * d;
                    for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
                }
                f32 dtau = 0, dzeta = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                    f32 acc_s = 0, acc_p1 = 0;
                    for (int j = 0; j < d; ++j) { acc_s += ds_r[j] * kt[j]; acc_p1 += dp_r[j] * kt[j]; }
                    dqS[i] = -tt * acc_s; dtau -= qst[i] * acc_s; dP_kt[i] = acc_p1;
                }
                f32 kt_dP_kt = 0, kt_dP_z = 0, z_dP_kt = 0;
                for (int i = 0; i < d; ++i) {
                    kt_dP_kt += kt[i] * dP_kt[i]; z_dP_kt += zv[i] * dP_kt[i];
                    f32 col_dp_kt = 0;
                    for (int r = 0; r < d; ++r) col_dp_kt += dP[r * d + i] * kt[r];
                    dz[i] = -tt * (dP_kt[i] + col_dp_kt); kt_dP_z += col_dp_kt * zv[i];
                }
                dtau += -(z_dP_kt + kt_dP_z) + (f32)2.0 * tt * zt_sc * kt_dP_kt;
                dzeta = tt * tt * kt_dP_kt;
                draw_t[(size_t)t * H + h] = dtau * tt * ((f32)1.0 - (f32)0.5 * tt);

                for (int j = 0; j < d; ++j) dkt[j] = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                    f32 qsi = qst[i], zi = zv[i], ki = kt[i];
                    for (int j = 0; j < d; ++j) {
                        f32 dp_ij = dp_r[j];
                        dkt[j] += -tt * qsi * ds_r[j] + (-tt * zi + tt * tt * zt_sc * ki) * dp_ij;
                        dkt[i] += (-tt * zv[j] + tt * tt * zt_sc * kt[j]) * dp_ij;
                    }
                }
                for (int i = 0; i < d; ++i) { dkt[i] += dzeta * zv[i]; dz[i] += dzeta * kt[i]; }
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dS + i * d, *dp_r = dP + i * d, *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                    f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, dqsi = dqS[i], dzi = dz[i];
                    for (int j = 0; j < d; ++j) {
                        dsm_r[j] = ds_r[j] + dqsi * kt[j]; dpm_r[j] = dp_r[j] + dzi * kt[j];
                        dkt[j] += dqsi * sm_r[j] + dzi * pm_r[j];
                    }
                }
                f32 deta = 0, dgam = 0;
                for (int i = 0; i < d; ++i) { du[i] = 0; dp_v[i] = 0; e_v[i] = vt[i] - gv * pt[i]; }
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, *sp_r = Sp + i * d;
                    f32 acc_su = 0, acc_pu = 0;
                    for (int j = 0; j < d; ++j) {
                        acc_su += dsm_r[j] * ut[j]; acc_pu += dpm_r[j] * ut[j]; dgam += dsm_r[j] * sp_r[j];
                    }
                    deta += e_v[i] * acc_su - ut[i] * acc_pu;
                    dvt[i] = et * acc_su; dp_v[i] = -gv * et * acc_su;
                    dgam -= pt[i] * et * acc_su; du[i] -= et * acc_pu;
                }
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                    f32 e_et = et * e_v[i], u_et = et * ut[i];
                    for (int j = 0; j < d; ++j) du[j] += e_et * dsm_r[j] - u_et * dpm_r[j];
                }
                draw_gv[(size_t)t * H + h] = dgam * gv * ((f32)1.0 - gv);
                f32 dw_val = deta / (sd * sd), dalpha = -deta * et * et;
                draw_w[(size_t)t * H + h] = dw_val * wt * ((f32)1.0 - wt);
                for (int i = 0; i < d; ++i) { dkt[i] += dalpha * ut[i]; du[i] += dalpha * kt[i]; }
                f32 dlam_val = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                    const f32 *sp_r = Sp + i * d, *pp_r = Pp + i * d, *pt_r = Pt + i * d;
                    f32 *ds_r = dS + i * d, *dp_r = dP + i * d, dpi = dp_v[i], dui = du[i];
                    for (int j = 0; j < d; ++j) {
                        dkt[j] += dpi * sp_r[j] + dui * pt_r[j];
                        f32 dpt_ij = dpm_r[j] + dui * kt[j];
                        dlam_val += dpt_ij * (pp_r[j] - (i == j ? (f32)1.0 : (f32)0.0));
                        ds_r[j] = gv * dsm_r[j] + dpi * kt[j];
                        dp_r[j] = lt * dpt_ij;
                    }
                }
                draw_l[(size_t)t * H + h] = dlam_val * lt * ((f32)1.0 - lt);
            }
            f32 tr = 0;
            for (int i = 0; i < d; ++i) tr += dS[i * d + i];
            dsc[1 + h] += tr;
        }

        /* B. PARALLEL SPECTRAL-LAPLACE (M=64) BACKWARD FOR HEAD h (accumulates += onto dq, dk, dv) */
        {
            const f32 *Om = Om_all + (size_t)h * F * d;
            f32 *dOm = dOm_all + (size_t)h * F * d, *dph = dph_all + (size_t)h * F;
            f32 bw   = softplus_f32(bw_raw_all[h]) + (f32)0.5, dbw = 0;
            f32 sp_m = sp_mix_all[h], dsp_m = 0;
            f32 *dSh = dS_sp + (size_t)h * dM;
            memset(dSh, 0, (size_t)dM * sizeof(f32));
            f32 dp_v[64], e_v[64], dphi_q[P5_SPEC_M], dphi_k[P5_SPEC_M];

            for (int t = L - 1; t >= 0; --t) {
                f32 bt = beta_sp[(size_t)t * H + h], gt = gam_sp[(size_t)t * H + h];
                const f32 *Sp  = S_sp  + ((size_t)t * H + h) * dM;
                const f32 *Sc  = S_sp  + ((size_t)(t + 1) * H + h) * dM;
                const f32 *kt  = k     + (size_t)t * D + h * d;
                const f32 *qt  = q     + (size_t)t * D + h * d;
                const f32 *vt  = v     + (size_t)t * D + h * d;
                const f32 *pt  = p_sp  + (size_t)t * D + h * d;
                const f32 *osp = o_sp  + (size_t)t * D + h * d;
                const f32 *otg = do_t  + (size_t)t * D + h * d;
                const f32 *pq  = phi_q + ((size_t)t * H + h) * M;
                const f32 *pk  = phi_k + ((size_t)t * H + h) * M;
                f32 *dqt = dq + (size_t)t * D + h * d;
                f32 *dkt = dk + (size_t)t * D + h * d;
                f32 *dvt = dv + (size_t)t * D + h * d;

                for (int j = 0; j < M; ++j) { dphi_q[j] = 0; dphi_k[j] = 0; }
                for (int i = 0; i < d; ++i) {
                    dsp_m += otg[i] * osp[i];
                    f32 gi = sp_m * otg[i];
                    const f32 *sc_r = Sc + i * M; f32 *ds_r = dSh + i * M;
                    for (int j = 0; j < M; ++j) { dphi_q[j] += sc_r[j] * gi; ds_r[j] += gi * pq[j]; }
                }
                f32 dbeta = 0, dgam_p = 0;
                for (int i = 0; i < d; ++i) {
                    const f32 *ds_r = dSh + i * M;
                    f32 acc = 0;
                    for (int j = 0; j < M; ++j) acc += ds_r[j] * pk[j];
                    e_v[i]  = vt[i] - gt * pt[i];
                    dbeta  += e_v[i] * acc;
                    dgam_p += pt[i] * acc;
                    dvt[i] += bt * acc;
                    dp_v[i] = -bt * gt * acc;
                }
                f32 tr_ds_sp = 0;
                for (int i = 0; i < d; ++i) {
                    f32 bei = bt * e_v[i], dpi = dp_v[i];
                    const f32 *ds_r = dSh + i * M, *sp_r = Sp + i * M;
                    for (int j = 0; j < M; ++j) {
                        dphi_k[j] += bei * ds_r[j] + dpi * sp_r[j];
                        tr_ds_sp  += ds_r[j] * sp_r[j];
                    }
                }
                draw_bsp[(size_t)t * H + h] = dbeta * bt * ((f32)1.0 - (f32)0.5 * bt);
                draw_gsp[(size_t)t * H + h] = (tr_ds_sp - bt * dgam_p) * gt * ((f32)1.0 - gt);

                for (int i = 0; i < d; ++i) {
                    f32 dpi = dp_v[i]; f32 *ds_r = dSh + i * M;
                    for (int j = 0; j < M; ++j) ds_r[j] = gt * ds_r[j] + dpi * pk[j];
                }
                for (int f = 0; f < F; ++f) {
                    f32 dthq = -dphi_q[2 * f] * pq[2 * f + 1] + dphi_q[2 * f + 1] * pq[2 * f];
                    f32 dthk = -dphi_k[2 * f] * pk[2 * f + 1] + dphi_k[2 * f + 1] * pk[2 * f];
                    dph[f] += dthq + dthk;
                    const f32 *of = Om + f * d; f32 *dof = dOm + f * d;
                    f32 oq = 0, ok_v = 0;
                    for (int i = 0; i < d; ++i) {
                        f32 ofi = of[i];
                        oq += ofi * qt[i]; ok_v += ofi * kt[i];
                        dqt[i] += bw * dthq * ofi;
                        dkt[i] += bw * dthk * ofi;
                        dof[i] += bw * (dthq * qt[i] + dthk * kt[i]);
                    }
                    dbw += dthq * oq + dthk * ok_v;
                }
            }
            dsc[1 + H + 3 * C + h]     += dbw * sig_f32(bw_raw_all[h]);
            dsc[1 + 2 * H + 3 * C + h] += dsp_m;
        }
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_l,   dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_w,   dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    gemm_nt_bwd(X, ly->W_g3, draw_gv,  dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    gemm_nt_bwd(X, ly->W_g4, draw_t,   dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);
    gemm_nt_bwd(X, ly->W_g5, draw_bsp, dX, gptr(mod, ly->W_g5), gptr(mod, ly->b_g5), L, H, D);
    gemm_nt_bwd(X, ly->W_g6, draw_gsp, dX, gptr(mod, ly->W_g6), gptr(mod, ly->b_g6), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- Full Model Forward / Backward / AdamW ---------- */

typedef struct {
    f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2, *ff_g, *ff_u, *ff_h;
} P5Acts;

static P5Acts get_acts(P5Model *m, int l, int L) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff;
    size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    f32 *p = m->act_buf + (size_t)l * per_l;
    P5Acts a;
    a.x_in = p; p += (size_t)L * D; a.x_n1 = p; p += (size_t)L * D; a.inv1 = p; p += (size_t)L;
    a.seq_out = p; p += (size_t)L * D; a.x_mid = p; p += (size_t)L * D;
    a.x_n2 = p; p += (size_t)L * D; a.inv2 = p; p += (size_t)L;
    a.ff_g = p; p += (size_t)L * D_ff; a.ff_u = p; p += (size_t)L * D_ff; a.ff_h = p;
    return a;
}

double p5_forward(P5Model *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    P5Acts a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t)
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P5Layer *ly = &m->layers[l];
        P5Acts a = get_acts(m, l, L);
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in
                                                 : (m->act_buf + (size_t)m->cfg.n_layers * per_l_act);

        rmsnorm_fwd_batch(a.x_in, ly->gamma1, a.x_n1, a.inv1, L, D);
        switch (m->cfg.arch) {
            case P5_ROPE_TRANSFORMER: rope_seq_fwd(m, ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_KHL_V3:           khl_v3_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_COMB_SET_DELTA:   comb_set_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_SPECTRAL_LAPLACE: spec_laplace_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_THERMO_METRIC:    thermo_metric_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_KHL_V4_SPECTRAL:  khl_v4_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_GATED_DELTANET:   gated_deltanet_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_KHL_HYBRID:       khl_hybrid_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            case P5_KHL_V3_SPECADD:   khl_v3_specadd_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws); break;
            default: break;
        }
        for (size_t i = 0; i < (size_t)L * D; ++i) a.x_mid[i] = a.x_in[i] + a.seq_out[i];
        rmsnorm_fwd_batch(a.x_mid, ly->gamma2, a.x_n2, a.inv2, L, D);
        gemm_nt_fwd(a.x_n2, ly->W_gate, NULL, a.ff_g, L, D_ff, D);
        gemm_nt_fwd(a.x_n2, ly->W_up,   NULL, a.ff_u, L, D_ff, D);
        for (size_t i = 0; i < (size_t)L * D_ff; ++i) a.ff_h[i] = silu_f32(a.ff_g[i]) * a.ff_u[i];
        gemm_nt_fwd(a.ff_h, ly->W_down, NULL, x_next, L, D, D_ff);
        for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
    }

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    rmsnorm_fwd_batch(x_final, m->gamma_final, x_fn, inv_f, L, D);
    gemm_nt_fwd(x_fn, m->W_head, m->b_head, logits, L, V, D);
    if (logits_out) memcpy(logits_out, logits, (size_t)L * V * sizeof(f32));

    if (!targets) return 0.0;
    double loss = 0.0; int n_valid = 0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] < 0) continue;
        const f32 *lt = logits + (size_t)t * V;
        f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += exp((double)(lt[i] - mx));
        loss += (double)(mx - lt[targets[t]]) + log(sum);
        n_valid++;
    }
    return n_valid > 0 ? loss / (double)n_valid : 0.0;
}

double p5_forward_backward(P5Model *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    p5_forward(m, tokens, NULL, L, NULL);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    int n_valid = 0;
    for (int t = 0; t < L; ++t) if (targets[t] >= 0) n_valid++;
    f32 loss_scale = n_valid > 0 ? ((f32)1.0 / (f32)n_valid) : (f32)0.0;

    f32 *dX = m->grad_buf, *dTmp1 = dX + (size_t)L * D, *dTmp2 = dTmp1 + (size_t)L * D;
    f32 *dLogits = dTmp2 + (size_t)L * D, *dFF_h = dLogits + (size_t)L * V;
    f32 *dFF_g = dFF_h + (size_t)L * D_ff, *dFF_u = dFF_g + (size_t)L * D_ff;
    f32 *sub_gb = dFF_u + (size_t)L * D_ff;

    double ce_loss = 0.0;
    for (int t = 0; t < L; ++t) {
        f32 *dlt = dLogits + (size_t)t * V;
        if (targets[t] < 0) { memset(dlt, 0, (size_t)V * sizeof(f32)); continue; }
        const f32 *lt = logits + (size_t)t * V;
        f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) { f32 e = expf(lt[i] - mx); dlt[i] = e; sum += (double)e; }
        f32 inv_s = (f32)(1.0 / sum);
        double ptgt = (double)dlt[targets[t]] * (double)inv_s;
        ce_loss += -log(ptgt > 1e-15 ? ptgt : 1e-15) * (double)loss_scale;
        for (int i = 0; i < V; ++i) {
            f32 p = dlt[i] * inv_s;
            dlt[i] = (p - (i == targets[t] ? (f32)1.0 : (f32)0.0)) * loss_scale;
        }
    }

    memset(dX, 0, (size_t)L * D * sizeof(f32));
    memset(dTmp1, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(x_fn, m->W_head, dLogits, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
    rmsnorm_bwd_batch(x_final, m->gamma_final, inv_f, dTmp1, dX, gptr(m, m->gamma_final), L, D);

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P5Layer *ly = &m->layers[l];
        P5Acts a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;

        memcpy(dTmp1, dX, (size_t)L * D * sizeof(f32));
        memset(dFF_h, 0, (size_t)L * D_ff * sizeof(f32));
        gemm_nt_bwd(a.ff_h, ly->W_down, dX, dFF_h, gptr(m, ly->W_down), NULL, L, D, D_ff);

        for (size_t i = 0; i < (size_t)L * D_ff; ++i) {
            f32 fg = a.ff_g[i], fu = a.ff_u[i], df = dFF_h[i];
            f32 sg = sig_f32(fg), sl = fg * sg;
            f32 dsilu = sg * ((f32)1.0 + fg * ((f32)1.0 - sg));
            dFF_g[i] = df * fu * dsilu;
            dFF_u[i] = df * sl;
        }
        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        gemm_nt_bwd(a.x_n2, ly->W_gate, dFF_g, dTmp2, gptr(m, ly->W_gate), NULL, L, D_ff, D);
        gemm_nt_bwd(a.x_n2, ly->W_up,   dFF_u, dTmp2, gptr(m, ly->W_up),   NULL, L, D_ff, D);
        rmsnorm_bwd_batch(a.x_mid, ly->gamma2, a.inv2, dTmp2, dTmp1, gptr(m, ly->gamma2), L, D);

        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        switch (m->cfg.arch) {
            case P5_ROPE_TRANSFORMER: rope_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_KHL_V3:           khl_v3_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_COMB_SET_DELTA:   comb_set_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_SPECTRAL_LAPLACE: spec_laplace_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_THERMO_METRIC:    thermo_metric_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_KHL_V4_SPECTRAL:  khl_v4_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_GATED_DELTANET:   gated_deltanet_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_KHL_HYBRID:       khl_hybrid_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            case P5_KHL_V3_SPECADD:   khl_v3_specadd_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb); break;
            default: break;
        }
        memcpy(dX, dTmp1, (size_t)L * D * sizeof(f32));
        rmsnorm_bwd_batch(a.x_in, ly->gamma1, a.inv1, dTmp2, dX, gptr(m, ly->gamma1), L, D);
    }

    f32 *demb = gptr(m, m->emb);
    for (int t = 0; t < L; ++t) {
        f32 *de = demb + (size_t)tokens[t] * D;
        const f32 *dx = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) de[i] += dx[i];
    }
    return ce_loss;
}

void p5_adamw_step(P5Model *m, float lr, float weight_decay, float clip_norm) {
    double gnorm2 = 0.0;
    #pragma omp parallel for reduction(+:gnorm2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0;
        gnorm2 += (double)g * (double)g;
    }
    f32 gnorm = (f32)sqrt(gnorm2);
    f32 scale = (clip_norm > 0.0f && gnorm > (f32)clip_norm) ? ((f32)clip_norm / (gnorm + (f32)1e-8)) : (f32)1.0;

    m->adam_step++;
    const f32 b1 = (f32)0.9, b2 = (f32)0.999, eps = (f32)1e-8;
    f32 bc1 = (f32)1.0 - powf(b1, (f32)m->adam_step);
    f32 bc2 = (f32)1.0 - powf(b2, (f32)m->adam_step);
    f32 inv_bc1 = (f32)1.0 / bc1, inv_bc2 = (f32)1.0 / bc2;

    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0;
        g *= scale;
        f32 mt = b1 * m->m_adam[i] + ((f32)1.0 - b1) * g;
        f32 vt = b2 * m->v_adam[i] + ((f32)1.0 - b2) * g * g;
        m->m_adam[i] = mt; m->v_adam[i] = vt;
        f32 p = m->params[i];
        p -= (f32)lr * ((mt * inv_bc1) / (sqrtf(vt * inv_bc2) + eps) + (f32)weight_decay * p);
        m->params[i] = p;
    }
}
