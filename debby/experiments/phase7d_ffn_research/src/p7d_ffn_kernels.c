#include "p7d_ffn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* =========================================================================
 *  PHASE 7D: CLEAN-ROOM FFN KERNELS (ALL 13 VARIANTS, FP32 + FP64 GRADCHECK)
 * ========================================================================= */

const char *p7d_ffn_name(P7dFfnType type) {
    switch (type) {
        case P7D_FFN_SWIGLU:                  return "Anchor A: SwiGLU";
        case P7D_FFN_SLOANE_GIVENS_CRF:       return "Anchor B: Sloane Givens-CRF";
        case P7D_FFN_F1_SPARSE_HOPFIELD:      return "F1: Sparse-Hopfield";
        case P7D_FFN_F2_STATE_GATED_BILINEAR: return "F2: State-Gated Bilinear";
        case P7D_FFN_F3_LISTA_CLEANUP:        return "F3: LISTA-Cleanup";
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:   return "F4: Product-Key Hybrid";
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:    return "F5: Polar-Householder";
        case P7D_FFN_F6_WAVELET_SHRINK:       return "F6: Wavelet-Shrink";
        case P7D_FFN_F7_PADE_SPECTRAL:        return "F7: Pade-Spectral";
        case P7D_FFN_F8_POTTS_ATTRACTOR:      return "F8: Potts-Attractor";
        case P7D_FFN_F9_GINZBURG_LANDAU:      return "F9: Ginzburg-Landau";
        case P7D_FFN_F10_TROPICAL_POLY:       return "F10: Tropical-Poly";
        case P7D_FFN_F11_CLIFFORD_CL3:        return "F11: Clifford-Cl(3,0)";
        default:                              return "Unknown";
    }
}

const char *p7d_ffn_cli_name(P7dFfnType type) {
    switch (type) {
        case P7D_FFN_SWIGLU:                  return "swiglu";
        case P7D_FFN_SLOANE_GIVENS_CRF:       return "sloane_givens_crf";
        case P7D_FFN_F1_SPARSE_HOPFIELD:      return "f1_sparse_hopfield";
        case P7D_FFN_F2_STATE_GATED_BILINEAR: return "f2_state_gated_bilinear";
        case P7D_FFN_F3_LISTA_CLEANUP:        return "f3_lista_cleanup";
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:   return "f4_product_key_hybrid";
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:    return "f5_polar_householder";
        case P7D_FFN_F6_WAVELET_SHRINK:       return "f6_wavelet_shrink";
        case P7D_FFN_F7_PADE_SPECTRAL:        return "f7_pade_spectral";
        case P7D_FFN_F8_POTTS_ATTRACTOR:      return "f8_potts_attractor";
        case P7D_FFN_F9_GINZBURG_LANDAU:      return "f9_ginzburg_landau";
        case P7D_FFN_F10_TROPICAL_POLY:       return "f10_tropical_poly";
        case P7D_FFN_F11_CLIFFORD_CL3:        return "f11_clifford_cl3";
        default:                              return "unknown";
    }
}

const char *p7d_ffn_group(P7dFfnType type) {
    switch (type) {
        case P7D_FFN_SWIGLU:                  return "Anchor-A";
        case P7D_FFN_SLOANE_GIVENS_CRF:       return "Anchor-B (Sloane)";
        case P7D_FFN_F1_SPARSE_HOPFIELD:
        case P7D_FFN_F2_STATE_GATED_BILINEAR:
        case P7D_FFN_F3_LISTA_CLEANUP:
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:    return "Wave-1A";
        default:                              return "Wave-1B";
    }
}

int p7d_ffn_from_name(const char *name, P7dFfnType *out) {
    if (!name || !out) return 0;
    for (int i = 0; i < P7D_FFN_COUNT; ++i) {
        if (strcmp(name, p7d_ffn_cli_name((P7dFfnType)i)) == 0) {
            *out = (P7dFfnType)i;
            return 1;
        }
    }
    /* Convenience aliases */
    if (strcmp(name, "f1") == 0)  { *out = P7D_FFN_F1_SPARSE_HOPFIELD;      return 1; }
    if (strcmp(name, "f2") == 0)  { *out = P7D_FFN_F2_STATE_GATED_BILINEAR; return 1; }
    if (strcmp(name, "f3") == 0)  { *out = P7D_FFN_F3_LISTA_CLEANUP;        return 1; }
    if (strcmp(name, "f4") == 0)  { *out = P7D_FFN_F4_PRODUCT_KEY_HYBRID;   return 1; }
    if (strcmp(name, "f5") == 0)  { *out = P7D_FFN_F5_POLAR_HOUSEHOLDER;    return 1; }
    if (strcmp(name, "f6") == 0)  { *out = P7D_FFN_F6_WAVELET_SHRINK;       return 1; }
    if (strcmp(name, "f7") == 0)  { *out = P7D_FFN_F7_PADE_SPECTRAL;        return 1; }
    if (strcmp(name, "f8") == 0)  { *out = P7D_FFN_F8_POTTS_ATTRACTOR;      return 1; }
    if (strcmp(name, "f9") == 0)  { *out = P7D_FFN_F9_GINZBURG_LANDAU;      return 1; }
    if (strcmp(name, "f10") == 0) { *out = P7D_FFN_F10_TROPICAL_POLY;       return 1; }
    if (strcmp(name, "f11") == 0) { *out = P7D_FFN_F11_CLIFFORD_CL3;        return 1; }
    if (strcmp(name, "givens") == 0 || strcmp(name, "sloane") == 0) {
        *out = P7D_FFN_SLOANE_GIVENS_CRF;
        return 1;
    }
    return 0;
}

/* ---------- Deterministic PRNG & Scalar Activations ---------- */

static uint64_t p7d_xorshift(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

double p7d_randu(uint64_t *rng) {
    return (double)(p7d_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
}

f32 p7d_randn(uint64_t *rng) {
    double u1 = p7d_randu(rng);
    double u2 = p7d_randu(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    return (f32)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

void p7d_init_mat(f32 *W, size_t n, uint64_t *rng, f32 scale) {
    for (size_t i = 0; i < n; ++i) W[i] = p7d_randn(rng) * scale;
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

static inline f32 dsilu_f32(f32 x) {
    f32 s = sig_f32(x);
    return s * ((f32)1.0 + x * ((f32)1.0 - s));
}

/* Smooth C^infinity soft-thresholding shrinkage:
 * S_th(u) = (1/beta) * (softplus(beta*(u - th)) - softplus(beta*(-u - th)))
 * Odd, S_th(0) == 0, dS/du in (0, 1), dead-zone for |u| < th. */
#define P7D_SHRINK_BETA ((f32)4.0)

static inline f32 smooth_shrink_fwd(f32 u, f32 th) {
    f32 a = P7D_SHRINK_BETA * (u - th);
    f32 b = P7D_SHRINK_BETA * (-u - th);
    return (softplus_f32(a) - softplus_f32(b)) / P7D_SHRINK_BETA;
}

static inline void smooth_shrink_deriv(f32 u, f32 th, f32 *du, f32 *dth) {
    f32 sa = sig_f32(P7D_SHRINK_BETA * (u - th));
    f32 sb = sig_f32(P7D_SHRINK_BETA * (-u - th));
    *du  = sa + sb;
    *dth = -sa + sb;
}

/* ---------- Shared 4-Token Blocked GEMM (AVX-512 + OpenMP) ---------- */

void p7d_gemm_nt_fwd(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT W,
                     const f32 *P7D_RESTRICT b, f32 *P7D_RESTRICT Y,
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

void p7d_gemm_nt_bwd(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT W,
                     const f32 *P7D_RESTRICT dY, f32 *P7D_RESTRICT dX,
                     f32 *P7D_RESTRICT dW, f32 *P7D_RESTRICT db,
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

/* ---------- Exact Cl(3,0) Multiplication Tables ---------- */
/* Basis order: 0:1, 1:e1, 2:e2, 3:e3, 4:e12, 5:e13, 6:e23, 7:e123 */
static const int CL3_IDX[8][8] = {
    { 0, 1, 2, 3, 4, 5, 6, 7 }, /* 1    * b */
    { 1, 0, 4, 5, 2, 3, 7, 6 }, /* e1   * b */
    { 2, 4, 0, 6, 1, 7, 3, 5 }, /* e2   * b */
    { 3, 5, 6, 0, 7, 1, 2, 4 }, /* e3   * b */
    { 4, 2, 1, 7, 0, 6, 5, 3 }, /* e12  * b */
    { 5, 3, 7, 1, 6, 0, 4, 2 }, /* e13  * b */
    { 6, 7, 3, 2, 5, 4, 0, 1 }, /* e23  * b */
    { 7, 6, 5, 4, 3, 2, 1, 0 }  /* e123 * b */
};

/* Signs computed from bitmask swap parity: (-1)^{#{i>j : bit i in ma, bit j in mb}} */
static const int CL3_SIGN[8][8] = {
    {  1,  1,  1,  1,  1,  1,  1,  1 }, /* 1    (000) */
    {  1,  1,  1,  1,  1,  1,  1,  1 }, /* e1   (001) */
    {  1, -1,  1,  1, -1, -1,  1, -1 }, /* e2   (010) */
    {  1, -1, -1,  1,  1, -1, -1,  1 }, /* e3   (100) */
    {  1, -1,  1,  1, -1, -1,  1, -1 }, /* e12  (011) */
    {  1, -1, -1,  1,  1, -1, -1,  1 }, /* e13  (101) */
    {  1,  1, -1,  1, -1,  1, -1, -1 }, /* e23  (110) */
    {  1,  1, -1,  1, -1,  1, -1, -1 }  /* e123 (111) */
};

/* Fast self-adjoint orthogonal Walsh-Hadamard Transform (n must be power of 2) */
static void wht_ortho_inplace(f32 *v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                f32 a = v[i + j];
                f32 b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    f32 inv_sn = (f32)1.0 / sqrtf((f32)n);
    for (int i = 0; i < n; ++i) v[i] *= inv_sn;
}

/* ---------- Calibrated 1M and Mini Config Constructors ---------- */

P7dFfnConfig p7d_ffn_config_1m(P7dFfnType type, int D, int H) {
    P7dFfnConfig c;
    memset(&c, 0, sizeof(c));
    c.type = type;
    c.D = D;
    c.H = H;
    c.state_dim = 3 * H;
    c.tau = 0.25;

    /* Calibrated for D=128, H=8 (target = 98,304 FFN params/layer -> 1,080,891 total KHL-v3 params) */
    switch (type) {
        case P7D_FFN_SWIGLU:
            c.M = 256; /* 3*256*128 = 98,304 (0.00%) */
            break;
        case P7D_FFN_SLOANE_GIVENS_CRF:
            c.M = 380; /* e_atoms=380 -> 4*128 + 380*257 = 98,172 (-0.04%) */
            c.K = 64;  /* k_res=64 (matches Sloane's default k_res=64) */
            break;
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            c.M = 382; /* 382*257 + 128 = 98,302 (0.00%) */
            c.K = 32;  /* top-32 active associative slots */
            break;
        case P7D_FFN_F2_STATE_GATED_BILINEAR:
            c.M = 8;   /* B=8 experts */
            c.K = 32;  /* r=32 rank -> 8*(128+24+1) + 3*8*32*128 = 99,528 (+0.34%) */
            break;
        case P7D_FFN_F3_LISTA_CLEANUP:
            c.M = 378; /* 378*(256+4) + 128 = 98,408 (+0.03%) */
            break;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:
            c.M    = 82; /* D_core=82 (~32% dense SwiGLU FLOPs) */
            c.K    = 22; /* m=22 -> 484 virtual product-key value slots */
            c.aux1 = 16; /* dk=16 sub-query dim */
            c.aux2 = 6;  /* top-r=6 per sub-key (36 candidates) */
            c.aux3 = 16; /* top-k=16 active composite slots -> 98,240 (-0.02%) */
            break;
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
            c.M = 4;   /* R=4 Householder reflections + stretch + Wo -> 98,944 (+0.18%) */
            break;
        case P7D_FFN_F6_WAVELET_SHRINK:
            c.M = 384; /* D_w=384 (divisible by 8, 3 scales) -> 99,090 (+0.22%) */
            break;
        case P7D_FFN_F7_PADE_SPECTRAL:
            c.M = 3;   /* K_ch=3 parallel WHT(D=128) banks + Pade[2/2] -> 100,224 (+0.53%) */
            break;
        case P7D_FFN_F8_POTTS_ATTRACTOR:
            c.M    = 44; /* G=44 groups */
            c.K    = 8;  /* Q=8 states/group (N=352 spins) */
            c.aux1 = 20; /* R_J=20 lateral coupling rank -> 97,900 (-0.11%) */
            break;
        case P7D_FFN_F9_GINZBURG_LANDAU:
            c.M = 376; /* M=376 reaction-diffusion field -> 98,136 (-0.05%) */
            break;
        case P7D_FFN_F10_TROPICAL_POLY:
            c.M   = 256; /* M=256 tropical polynomial units -> 98,304 (0.00%) */
            c.tau = 0.25;
            break;
        case P7D_FFN_F11_CLIFFORD_CL3:
            c.M = 32;  /* G=32 multivectors (N=256) -> 98,560 (+0.07%) */
            break;
        default:
            break;
    }
    return c;
}

P7dFfnConfig p7d_ffn_config_passcode(P7dFfnType type, int D, int H) {
    P7dFfnConfig c;
    memset(&c, 0, sizeof(c));
    c.type = type;
    c.D = D;
    c.H = H;
    c.state_dim = 3 * H;
    c.tau = 0.25;

    /* Calibrated for Phase 7B 126K passcode scale: V=260, D=64, H=4 [d=16], L=2
     * Anchor A (SwiGLU D_ff=128): 24,576 FFN params/layer -> 126,254 total KHL-v3 params */
    switch (type) {
        case P7D_FFN_SWIGLU:
            c.M = 128; /* 3*128*64 = 24,576 (0.00%) */
            break;
        case P7D_FFN_SLOANE_GIVENS_CRF:
            c.M = 188; /* e_atoms=188 -> 256 + 188*129 = 24,508 (-0.11%) */
            c.K = 32;  /* k_res=32 active atoms */
            break;
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            c.M = 190; /* 190*129 + 64 = 24,574 (-0.00%) */
            c.K = 24;  /* top-24 active slots */
            break;
        case P7D_FFN_F2_STATE_GATED_BILINEAR:
            c.M = 8;   /* B=8 experts */
            c.K = 16;  /* r=16 rank -> 8*77 + 3*8*16*64 = 25,192 (+0.98%) */
            break;
        case P7D_FFN_F3_LISTA_CLEANUP:
            c.M = 186; /* 186*132 + 64 = 24,616 (+0.06%) */
            break;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:
            c.M    = 42; /* D_core=42 (~33% dense SwiGLU FLOPs) */
            c.K    = 15; /* m=15 -> 225 virtual slots */
            c.aux1 = 12; /* dk=12 */
            c.aux2 = 5;  /* top-r=5 */
            c.aux3 = 12; /* top-k=12 -> 24,360 (-0.34%) */
            break;
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
            c.M = 4;   /* R=4 reflections + stretch + Wo -> 24,896 (+0.51%) */
            break;
        case P7D_FFN_F6_WAVELET_SHRINK:
            c.M = 192; /* D_w=192 (divisible by 8) -> 24,978 (+0.64%) */
            break;
        case P7D_FFN_F7_PADE_SPECTRAL:
            c.M = 23;  /* 23 blocks x 8-pt WHT (Ms=184) -> 24,472 (-0.16%) */
            c.K = 8;   /* WHT block length = 8 (power of 2) */
            break;
        case P7D_FFN_F8_POTTS_ATTRACTOR:
            c.M    = 22; /* G=22 groups */
            c.K    = 8;  /* Q=8 states (N=176 spins) */
            c.aux1 = 10; /* R_J=10 -> 24,662 (+0.14%) */
            break;
        case P7D_FFN_F9_GINZBURG_LANDAU:
            c.M = 185; /* M=185 -> 24,605 (+0.05%) */
            break;
        case P7D_FFN_F10_TROPICAL_POLY:
            c.M   = 128; /* M=128 -> 24,576 (0.00%) */
            c.tau = 0.25;
            break;
        case P7D_FFN_F11_CLIFFORD_CL3:
            c.M = 16;  /* G=16 multivectors (N=128) -> 24,704 (+0.20%) */
            break;
        default:
            break;
    }
    return c;
}

P7dFfnConfig p7d_ffn_config_mini(P7dFfnType type, int D, int H) {
    P7dFfnConfig c;
    memset(&c, 0, sizeof(c));
    c.type = type;
    c.D = D;
    c.H = H;
    c.state_dim = 3 * H;
    c.tau = 0.35;

    /* Compact dims for fast 100%-parameter FP64 gradcheck (D=16, H=2) */
    switch (type) {
        case P7D_FFN_SWIGLU:                  c.M = 20; break;
        case P7D_FFN_SLOANE_GIVENS_CRF:       c.M = 20; c.K = 5; break;
        case P7D_FFN_F1_SPARSE_HOPFIELD:      c.M = 20; c.K = 5; break;
        case P7D_FFN_F2_STATE_GATED_BILINEAR: c.M = 4;  c.K = 4; break;
        case P7D_FFN_F3_LISTA_CLEANUP:        c.M = 20; break;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:   c.M = 6;  c.K = 5; c.aux1 = 4; c.aux2 = 3; c.aux3 = 4; break;
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:    c.M = 3;  break;
        case P7D_FFN_F6_WAVELET_SHRINK:       c.M = 24; break;
        case P7D_FFN_F7_PADE_SPECTRAL:        c.M = 2;  break;
        case P7D_FFN_F8_POTTS_ATTRACTOR:      c.M = 4;  c.K = 4; c.aux1 = 4; break;
        case P7D_FFN_F9_GINZBURG_LANDAU:      c.M = 20; break;
        case P7D_FFN_F10_TROPICAL_POLY:       c.M = 16; c.tau = 0.35; break;
        case P7D_FFN_F11_CLIFFORD_CL3:        c.M = 2;  break;
        default: break;
    }
    return c;
}

static inline int p7d_max_i(int a, int b) { return a > b ? a : b; }
static inline int p7d_min_i(int a, int b) { return a < b ? a : b; }
static inline int p7d_round_i(double x)   { return (int)(x >= 0.0 ? (x + 0.5) : (x - 0.5)); }

P7dFfnConfig p7d_ffn_scale_config(P7dFfnConfig base, int scale_pct) {
    if (scale_pct >= 100) return base;
    P7dFfnConfig c = base;
    if (scale_pct <= 0) { c.M = 0; c.K = 0; return c; }
    double s = (double)scale_pct / 100.0;
    switch (base.type) {
        case P7D_FFN_SWIGLU:
            c.M = p7d_max_i(8, p7d_round_i((double)base.M * s));
            break;
        case P7D_FFN_SLOANE_GIVENS_CRF:
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            c.M = p7d_max_i(16, p7d_round_i((double)base.M * s));
            c.K = p7d_max_i(4, p7d_min_i(c.M, p7d_round_i((double)base.K * s)));
            break;
        case P7D_FFN_F2_STATE_GATED_BILINEAR:
            /* Keep B experts so state routing stays intact; scale per-expert rank r */
            c.K = p7d_max_i(4, p7d_round_i((double)base.K * s));
            break;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID:
            c.M    = p7d_max_i(8, p7d_round_i((double)base.M * s));
            c.K    = p7d_max_i(4, p7d_round_i((double)base.K * sqrt(s)));
            c.aux2 = p7d_min_i(c.K, base.aux2);
            c.aux3 = p7d_min_i(c.aux2 * c.aux2, p7d_max_i(4, p7d_round_i((double)base.aux3 * sqrt(s))));
            break;
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
        case P7D_FFN_F7_PADE_SPECTRAL:
            c.M = p7d_max_i(1, p7d_round_i((double)base.M * s));
            break;
        case P7D_FFN_F6_WAVELET_SHRINK:
            c.M = p7d_max_i(16, (p7d_round_i((double)base.M * s) / 8) * 8);
            break;
        case P7D_FFN_F8_POTTS_ATTRACTOR:
            c.M    = p7d_max_i(4, p7d_round_i((double)base.M * s));
            c.aux1 = p7d_max_i(4, p7d_round_i((double)base.aux1 * s));
            break;
        case P7D_FFN_F11_CLIFFORD_CL3:
            c.M = p7d_max_i(2, p7d_round_i((double)base.M * s));
            break;
        default: /* f3, f9, f10 */
            c.M = p7d_max_i(16, p7d_round_i((double)base.M * s));
            break;
    }
    return c;
}

/* ---------- Parameter Counting ---------- */

size_t p7d_ffn_param_count(P7dFfnConfig cfg) {
    size_t D = (size_t)cfg.D;
    size_t M = (size_t)cfg.M;
    size_t K = (size_t)cfg.K;
    switch (cfg.type) {
        case P7D_FFN_SWIGLU:
            return (cfg.M <= 0) ? 0ULL : (3ULL * M * D);
        case P7D_FFN_SLOANE_GIVENS_CRF: {
            size_t P = D / 2;
            /* theta0[2*P], gu[2*P], gv[2*P], gsc[D], U[E*D], b[E], V[E*D] */
            return 6ULL * P + D + M * (2ULL * D + 1ULL);
        }
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            /* K_s[M*D], V_s[M*D], b_k[M], scale[D] */
            return M * (2ULL * D + 1ULL) + D;
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            size_t B = M, r = K, S = (size_t)cfg.state_dim;
            /* W_rx[B*D], W_rs[B*S], b_r[B], V[B*r*D], G[B*r*D], U[D*B*r] */
            return B * (D + S + 1ULL) + 3ULL * B * r * D;
        }
        case P7D_FFN_F3_LISTA_CLEANUP:
            /* W_enc[M*D], W_dec[D*M], b_enc[M], th1[M], th2[M], eta[M], scale[D] */
            return M * (2ULL * D + 4ULL) + D;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            size_t Dc = M, m = K, dk = (size_t)cfg.aux1;
            /* Core SwiGLU + W_q1, W_q2, K1, K2, V_pk[m*m*D] */
            return 3ULL * Dc * D + 2ULL * dk * D + 2ULL * m * dk + m * m * D;
        }
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
            /* R*(W_u[D*D] + b_u[D]) + W_s[D*D] + b_s[D] + W_out[D*D] */
            return (M + 2ULL) * D * D + (M + 1ULL) * D;
        case P7D_FFN_F6_WAVELET_SHRINK:
            /* W_in[Dw*D], b_in[Dw], W_out[D*Dw], P[9], U[9], tau[Dw] */
            return M * (2ULL * D + 2ULL) + 18ULL;
        case P7D_FFN_F7_PADE_SPECTRAL: {
            size_t wblk = (K > 0) ? K : D;
            size_t Ms = M * wblk;
            /* W_in[Ms*D], W_out[D*Ms], a0,a1,a2,b1,b2 [5*Ms] */
            return Ms * (2ULL * D + 5ULL);
        }
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            size_t G = M, Q = K, N = G * Q, RJ = (size_t)cfg.aux1;
            /* W_in[N*D], b_in[N], B[RJ*N], beta_raw[N], gam_raw[G], W_out[D*N] */
            return N * (2ULL * D + RJ + 2ULL) + G;
        }
        case P7D_FFN_F9_GINZBURG_LANDAU:
            /* W_in[M*D], b_in[M], W_out[D*M], kap_raw[M], a_raw[M], b_raw[M], c_drv[M] */
            return M * (2ULL * D + 5ULL);
        case P7D_FFN_F10_TROPICAL_POLY:
            /* A[M*D], B[M*D], W_out[D*M] */
            return 3ULL * M * D;
        case P7D_FFN_F11_CLIFFORD_CL3: {
            size_t N = 8ULL * M;
            /* W_L[N*D], W_R[N*D], b_R[N], W_out[D*N] */
            return N * (3ULL * D + 1ULL);
        }
        default:
            return 0ULL;
    }
}

/* ---------- Workspace Sizing ---------- */

size_t p7d_ffn_ws_floats(P7dFfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D, M = (size_t)cfg.M, K = (size_t)cfg.K;
    switch (cfg.type) {
        case P7D_FFN_SWIGLU:
            return (cfg.M <= 0) ? 16ULL : (3ULL * L * M + 32ULL);
        case P7D_FFN_SLOANE_GIVENS_CRF: {
            size_t P = D / 2;
            /* h1[L*D], h2[L*D], co/si/th_t for 2 layers [6*L*P], raw[L*M], idx[L*K], act[L*K] */
            return 2ULL * L * D + 6ULL * L * P + L * M + 2ULL * L * K + 64ULL;
        }
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            /* Z[L*M], idx[L*(K+1)], df[L*K], a[L*K], invn[L], raw_y[L*D] */
            return L * M + L * (3ULL * K + 2ULL) + L * D + 64ULL;
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            size_t B = M, BR = M * K;
            /* ell[L*B], alpha[L*B], V_out[L*BR], G_out[L*BR], h_raw[L*BR], h_w[L*BR] */
            return 2ULL * L * B + 4ULL * L * BR + 64ULL;
        }
        case P7D_FFN_F3_LISTA_CLEANUP:
            /* u1,a1,enc_r1,u2,a2 [5*L*M] + r1,raw_y [2*L*D] */
            return 5ULL * L * M + 2ULL * L * D + 64ULL;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            size_t Dc = M, dk = (size_t)cfg.aux1, tk = (size_t)cfg.aux3;
            /* Core [3*L*Dc] + Q1,Q2 [2*L*dk] + ci,cj,w [3*L*tk] */
            return 3ULL * L * Dc + 2ULL * L * dk + 3ULL * L * tk + 64ULL;
        }
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
            /* U_all[R*L*D], S_pre[L*D], H_states[(R+1)*L*D], Z[L*D], nu[R*L], dot_uh[R*L] */
            return (2ULL * M + 3ULL) * L * D + 2ULL * M * L + 64ULL;
        case P7D_FFN_F6_WAVELET_SHRINK:
            /* u0[L*Dw], e_fwd[L*Dw], d_fwd[L*Dw], d_shrunk[L*Dw], e_rec[L*Dw], a_rec[L*Dw], c_fin[L*(Dw/8)] */
            return 7ULL * L * M + 64ULL;
        case P7D_FFN_F7_PADE_SPECTRAL: {
            size_t wblk = (K > 0) ? K : D;
            size_t Ms = M * wblk;
            /* U_hat[L*Ms], H[L*Ms] */
            return 2ULL * L * Ms + 64ULL;
        }
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            size_t N = M * K, RJ = (size_t)cfg.aux1;
            /* F, S1, E2, S2 [4*L*N] + M_lat[L*RJ] */
            return 4ULL * L * N + L * RJ + 64ULL;
        }
        case P7D_FFN_F9_GINZBURG_LANDAU:
            /* u0, u1, u2 [3*L*M] */
            return 3ULL * L * M + 64ULL;
        case P7D_FFN_F10_TROPICAL_POLY:
            /* H[L*M], mx_a, invs_a, mx_b, invs_b [4*L*M] */
            return 5ULL * L * M + 64ULL;
        case P7D_FFN_F11_CLIFFORD_CL3: {
            size_t N = 8ULL * M;
            /* L_pre, psi, R_pre, phi, H [5*L*N] + inv_r[L*M] */
            return 5ULL * L * N + L * M + 64ULL;
        }
        default:
            return 64ULL;
    }
}

size_t p7d_ffn_grad_ws_floats(P7dFfnConfig cfg, int max_L) {
    size_t L = (size_t)max_L, D = (size_t)cfg.D, M = (size_t)cfg.M, K = (size_t)cfg.K;
    switch (cfg.type) {
        case P7D_FFN_SWIGLU:
            return (cfg.M <= 0) ? 16ULL : (3ULL * L * M + 64ULL);
        case P7D_FFN_SLOANE_GIVENS_CRF:
            return 4ULL * D + 64ULL;
        case P7D_FFN_F1_SPARSE_HOPFIELD:
            return 2ULL * D + 2ULL * K + 64ULL;
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            size_t B = M, BR = M * K;
            return L * B + 3ULL * L * BR + 64ULL;
        }
        case P7D_FFN_F3_LISTA_CLEANUP:
            return 4ULL * L * M + 3ULL * L * D + 64ULL;
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            size_t Dc = M, dk = (size_t)cfg.aux1;
            return 3ULL * L * Dc + 2ULL * L * dk + 64ULL;
        }
        case P7D_FFN_F5_POLAR_HOUSEHOLDER:
            return 4ULL * L * D + 64ULL;
        case P7D_FFN_F6_WAVELET_SHRINK:
            return 6ULL * L * M + 4ULL * M + 64ULL;
        case P7D_FFN_F7_PADE_SPECTRAL: {
            size_t wblk = (K > 0) ? K : D;
            return 2ULL * L * M * wblk + 64ULL;
        }
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            size_t N = M * K, RJ = (size_t)cfg.aux1;
            return 4ULL * L * N + L * RJ + 64ULL;
        }
        case P7D_FFN_F9_GINZBURG_LANDAU:
            return 4ULL * L * M + 64ULL;
        case P7D_FFN_F10_TROPICAL_POLY:
            return L * M + 64ULL;
        case P7D_FFN_F11_CLIFFORD_CL3:
            return 3ULL * L * 8ULL * M + 64ULL;
        default:
            return 64ULL;
    }
}

/* ---------- Parameter Initialization ---------- */

void p7d_ffn_init(P7dFfnConfig cfg, f32 *params, uint64_t *rng, int n_layers) {
    size_t D = (size_t)cfg.D, M = (size_t)cfg.M, K = (size_t)cfg.K;
    f32 s_d = (f32)1.0 / sqrtf((f32)D);
    f32 res_fac = (f32)1.0 / sqrtf((f32)2.0 * (f32)(n_layers > 0 ? n_layers : 1));

    switch (cfg.type) {
        case P7D_FFN_SWIGLU: {
            if (cfg.M <= 0) return;
            f32 s_ff = (f32)1.0 / sqrtf((f32)M);
            f32 *Wg = params;
            f32 *Wu = Wg + M * D;
            f32 *Wd = Wu + M * D;
            p7d_init_mat(Wg, M * D, rng, s_d);
            p7d_init_mat(Wu, M * D, rng, s_d);
            p7d_init_mat(Wd, D * M, rng, s_ff * res_fac);
            break;
        }
        case P7D_FFN_SLOANE_GIVENS_CRF: {
            /* Verbatim initialization from colab_harboria_debby_fair_10m.py:639-645 */
            size_t P = D / 2, E = M;
            f32 *theta0 = params;
            f32 *gu     = theta0 + 2 * P;
            f32 *gv     = gu + 2 * P;
            f32 *gsc    = gv + 2 * P;
            f32 *U      = gsc + D;
            f32 *b      = U + E * D;
            f32 *V      = b + E;
            for (size_t i = 0; i < 2 * P; ++i) {
                theta0[i] = (f32)(0.3 * (2.0 * p7d_randu(rng) - 1.0));
                gu[i]     = (f32)(0.2 * (2.0 * p7d_randu(rng) - 1.0));
                gv[i]     = (f32)(0.2 * (2.0 * p7d_randu(rng) - 1.0));
            }
            for (size_t i = 0; i < D; ++i) gsc[i] = (f32)0.05;
            p7d_init_mat(U, E * D, rng, (f32)0.02);
            memset(b, 0, E * sizeof(f32));
            f32 v_sc = (f32)0.02 / sqrtf((f32)(K > 0 ? K : 1));
            p7d_init_mat(V, E * D, rng, v_sc);
            break;
        }
        case P7D_FFN_F1_SPARSE_HOPFIELD: {
            f32 *Ks = params;
            f32 *Vs = Ks + M * D;
            f32 *bk = Vs + M * D;
            f32 *sc = bk + M;
            p7d_init_mat(Ks, M * D, rng, s_d);
            p7d_init_mat(Vs, M * D, rng, ((f32)1.0 / sqrtf((f32)(K > 0 ? K : 1))) * res_fac);
            memset(bk, 0, M * sizeof(f32));
            for (size_t i = 0; i < D; ++i) sc[i] = (f32)1.0;
            break;
        }
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            size_t B = M, r = K, S = (size_t)cfg.state_dim, BR = B * r;
            f32 *Wrx = params;
            f32 *Wrs = Wrx + B * D;
            f32 *br  = Wrs + B * S;
            f32 *V   = br + B;
            f32 *G   = V + BR * D;
            f32 *U   = G + BR * D;
            p7d_init_mat(Wrx, B * D, rng, s_d * (f32)0.5);
            if (S > 0) p7d_init_mat(Wrs, B * S, rng, ((f32)0.5 / sqrtf((f32)S)));
            memset(br, 0, B * sizeof(f32));
            p7d_init_mat(V, BR * D, rng, s_d);
            p7d_init_mat(G, BR * D, rng, s_d);
            p7d_init_mat(U, D * BR, rng, ((f32)1.0 / sqrtf((f32)r)) * res_fac);
            break;
        }
        case P7D_FFN_F3_LISTA_CLEANUP: {
            f32 *W_enc = params;
            f32 *W_dec = W_enc + M * D;
            f32 *b_enc = W_dec + D * M;
            f32 *th1   = b_enc + M;
            f32 *th2   = th1 + M;
            f32 *eta   = th2 + M;
            f32 *sc    = eta + M;
            f32 s_m = (f32)1.0 / sqrtf((f32)M);
            p7d_init_mat(W_enc, M * D, rng, s_d);
            p7d_init_mat(W_dec, D * M, rng, s_m * res_fac);
            memset(b_enc, 0, M * sizeof(f32));
            for (size_t i = 0; i < M; ++i) {
                th1[i] = (f32)-0.6; /* softplus(-0.6) ~ 0.44 */
                th2[i] = (f32)-0.6;
                eta[i] = (f32)0.35;
            }
            for (size_t i = 0; i < D; ++i) sc[i] = (f32)1.0;
            break;
        }
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            size_t Dc = M, m = K, dk = (size_t)cfg.aux1, tk = (size_t)cfg.aux3;
            f32 *Wcg = params;
            f32 *Wcu = Wcg + Dc * D;
            f32 *Wcd = Wcu + Dc * D;
            f32 *Wq1 = Wcd + D * Dc;
            f32 *Wq2 = Wq1 + dk * D;
            f32 *K1  = Wq2 + dk * D;
            f32 *K2  = K1 + m * dk;
            f32 *Vpk = K2 + m * dk;
            f32 s_dc = (f32)1.0 / sqrtf((f32)(Dc > 0 ? Dc : 1));
            f32 s_dk = (f32)1.0 / sqrtf((f32)(dk > 0 ? dk : 1));
            p7d_init_mat(Wcg, Dc * D, rng, s_d);
            p7d_init_mat(Wcu, Dc * D, rng, s_d);
            p7d_init_mat(Wcd, D * Dc, rng, s_dc * res_fac);
            p7d_init_mat(Wq1, dk * D, rng, s_d);
            p7d_init_mat(Wq2, dk * D, rng, s_d);
            p7d_init_mat(K1, m * dk, rng, s_dk);
            p7d_init_mat(K2, m * dk, rng, s_dk);
            p7d_init_mat(Vpk, m * m * D, rng, ((f32)0.5 / sqrtf((f32)(tk > 0 ? tk : 1))) * res_fac);
            break;
        }
        case P7D_FFN_F5_POLAR_HOUSEHOLDER: {
            size_t R = M;
            f32 *Wu   = params;
            f32 *bu   = Wu + R * D * D;
            f32 *Ws   = bu + R * D;
            f32 *bs   = Ws + D * D;
            f32 *Wout = bs + D;
            p7d_init_mat(Wu, R * D * D, rng, s_d * (f32)0.5);
            p7d_init_mat(bu, R * D, rng, (f32)0.25); /* non-zero init away from u=0 */
            p7d_init_mat(Ws, D * D, rng, s_d);
            for (size_t i = 0; i < D; ++i) bs[i] = (f32)0.5;
            p7d_init_mat(Wout, D * D, rng, s_d * res_fac);
            break;
        }
        case P7D_FFN_F6_WAVELET_SHRINK: {
            size_t Dw = M;
            f32 *Win  = params;
            f32 *bin  = Win + Dw * D;
            f32 *Wout = bin + Dw;
            f32 *P    = Wout + D * Dw;
            f32 *U    = P + 9;
            f32 *tau  = U + 9;
            f32 s_w = (f32)1.0 / sqrtf((f32)Dw);
            p7d_init_mat(Win, Dw * D, rng, s_d);
            memset(bin, 0, Dw * sizeof(f32));
            p7d_init_mat(Wout, D * Dw, rng, s_w * res_fac);
            /* Initialize lifting filters near CDF 5/3 biorthogonal wavelet: P=[0.5, 0.5, 0], U=[0.25, 0.25, 0] */
            for (int s = 0; s < 3; ++s) {
                P[3 * s + 0] = (f32)0.25; P[3 * s + 1] = (f32)0.50; P[3 * s + 2] = (f32)0.25;
                U[3 * s + 0] = (f32)0.125; U[3 * s + 1] = (f32)0.25; U[3 * s + 2] = (f32)0.125;
            }
            size_t c_len = Dw / 8;
            for (size_t i = 0; i < c_len; ++i) tau[i] = (f32)1.0;  /* coarse gain */
            for (size_t i = c_len; i < Dw; ++i) tau[i] = (f32)-1.0; /* detail threshold softplus(-1) ~ 0.31 */
            break;
        }
        case P7D_FFN_F7_PADE_SPECTRAL: {
            size_t wblk = (K > 0) ? K : D;
            size_t Ms = M * wblk;
            f32 *Win  = params;
            f32 *Wout = Win + Ms * D;
            f32 *a0   = Wout + D * Ms;
            f32 *a1   = a0 + Ms;
            f32 *a2   = a1 + Ms;
            f32 *b1   = a2 + Ms;
            f32 *b2   = b1 + Ms;
            f32 s_m = (f32)1.0 / sqrtf((f32)Ms);
            p7d_init_mat(Win, Ms * D, rng, s_d);
            p7d_init_mat(Wout, D * Ms, rng, s_m * res_fac);
            for (size_t i = 0; i < Ms; ++i) {
                a0[i] = (f32)0.0;
                a1[i] = (f32)1.0;
                a2[i] = (f32)0.1 * p7d_randn(rng);
                b1[i] = (f32)-1.0; /* softplus(-1) ~ 0.31 */
                b2[i] = (f32)-2.0; /* softplus(-2) ~ 0.13 */
            }
            break;
        }
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            size_t G = M, Q = K, N = G * Q, RJ = (size_t)cfg.aux1;
            f32 *Win  = params;
            f32 *bin  = Win + N * D;
            f32 *B    = bin + N;
            f32 *beta = B + RJ * N;
            f32 *gam  = beta + N;
            f32 *Wout = gam + G;
            f32 s_n = (f32)1.0 / sqrtf((f32)N);
            p7d_init_mat(Win, N * D, rng, s_d);
            memset(bin, 0, N * sizeof(f32));
            p7d_init_mat(B, RJ * N, rng, (f32)0.5 / sqrtf((f32)N));
            for (size_t i = 0; i < N; ++i) beta[i] = (f32)-1.5; /* softplus(-1.5) ~ 0.20 */
            for (size_t g = 0; g < G; ++g) gam[g]  = (f32)0.5;  /* softplus(0.5)+0.25 ~ 1.22 */
            p7d_init_mat(Wout, D * N, rng, s_n * (f32)2.0 * res_fac);
            break;
        }
        case P7D_FFN_F9_GINZBURG_LANDAU: {
            f32 *Win  = params;
            f32 *bin  = Win + M * D;
            f32 *Wout = bin + M;
            f32 *kap  = Wout + D * M;
            f32 *ar   = kap + M;
            f32 *br   = ar + M;
            f32 *cd   = br + M;
            f32 s_m = (f32)1.0 / sqrtf((f32)M);
            p7d_init_mat(Win, M * D, rng, s_d);
            memset(bin, 0, M * sizeof(f32));
            p7d_init_mat(Wout, D * M, rng, s_m * res_fac);
            for (size_t i = 0; i < M; ++i) {
                kap[i] = (f32)0.0;   /* 0.25 * sig(0) = 0.125 */
                ar[i]  = (f32)0.3;   /* 2 * tanh(0.3) ~ 0.58 */
                br[i]  = (f32)-0.5;  /* softplus(-0.5) ~ 0.47 */
                cd[i]  = (f32)0.25;
            }
            break;
        }
        case P7D_FFN_F10_TROPICAL_POLY: {
            f32 *A    = params;
            f32 *B    = A + M * D;
            f32 *Wout = B + M * D;
            f32 s_m = (f32)1.0 / sqrtf((f32)M);
            p7d_init_mat(A, M * D, rng, (f32)0.35);
            p7d_init_mat(B, M * D, rng, (f32)0.35);
            p7d_init_mat(Wout, D * M, rng, s_m * res_fac);
            break;
        }
        case P7D_FFN_F11_CLIFFORD_CL3: {
            size_t N = 8ULL * M;
            f32 *WL   = params;
            f32 *WR   = WL + N * D;
            f32 *bR   = WR + N * D;
            f32 *Wout = bR + N;
            f32 s_n = (f32)1.0 / sqrtf((f32)N);
            p7d_init_mat(WL, N * D, rng, s_d);
            p7d_init_mat(WR, N * D, rng, s_d);
            memset(bR, 0, N * sizeof(f32));
            p7d_init_mat(Wout, D * N, rng, s_n * res_fac);
            break;
        }
        default:
            break;
    }
}

/* =========================================================================
 *  FORWARD PASS FOR ALL 13 FFN VARIANTS
 * ========================================================================= */

void p7d_ffn_fwd(P7dFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 f32 *Y, int L, f32 *ws) {
    int D = cfg.D, M = cfg.M, K = cfg.K;
    (void)state_feat;

    switch (cfg.type) {
        /* 0. Anchor A: SwiGLU (supports M=0 for Stage 0 0% ablation) */
        case P7D_FFN_SWIGLU: {
            if (M <= 0) {
                memset(Y, 0, (size_t)L * (size_t)D * sizeof(f32));
                return;
            }
            const f32 *Wg = params;
            const f32 *Wu = Wg + (size_t)M * D;
            const f32 *Wd = Wu + (size_t)M * D;
            f32 *fg = ws;
            f32 *fu = fg + (size_t)L * M;
            f32 *fh = fu + (size_t)L * M;
            p7d_gemm_nt_fwd(X, Wg, NULL, fg, L, M, D);
            p7d_gemm_nt_fwd(X, Wu, NULL, fu, L, M, D);
            size_t tot = (size_t)L * (size_t)M;
            for (size_t i = 0; i < tot; ++i) fh[i] = silu_f32(fg[i]) * fu[i];
            p7d_gemm_nt_fwd(fh, Wd, NULL, Y, L, D, M);
            break;
        }

        /* 1. Anchor B (External — Sloane): Givens-CRF FFN */
        case P7D_FFN_SLOANE_GIVENS_CRF: {
            int P = D / 2, E = M, k_res = K;
            const f32 *theta0 = params;
            const f32 *gu     = theta0 + 2 * P;
            const f32 *gv     = gu + 2 * P;
            const f32 *gsc    = gv + 2 * P;
            const f32 *U      = gsc + D;
            const f32 *b      = U + (size_t)E * D;
            const f32 *V      = b + E;

            f32 *h1  = ws;
            f32 *h2  = h1  + (size_t)L * D;
            f32 *co0 = h2  + (size_t)L * D;
            f32 *si0 = co0 + (size_t)L * P;
            f32 *tt0 = si0 + (size_t)L * P;
            f32 *co1 = tt0 + (size_t)L * P;
            f32 *si1 = co1 + (size_t)L * P;
            f32 *tt1 = si1 + (size_t)L * P;
            f32 *raw = tt1 + (size_t)L * P;
            f32 *idx = raw + (size_t)L * E;
            f32 *act = idx + (size_t)L * k_res;

            p7d_gemm_nt_fwd(X, U, NULL, raw, L, E, D);

            for (int t = 0; t < L; ++t) {
                const f32 *xt  = X + (size_t)t * D;
                f32 *h1t = h1 + (size_t)t * D;
                f32 *h2t = h2 + (size_t)t * D;
                f32 *yt  = Y  + (size_t)t * D;
                f32 *c0  = co0 + (size_t)t * P, *s0 = si0 + (size_t)t * P, *t0 = tt0 + (size_t)t * P;
                f32 *c1  = co1 + (size_t)t * P, *s1 = si1 + (size_t)t * P, *t1 = tt1 + (size_t)t * P;

                /* Givens layer 0: adjacent pairs (2p, 2p+1) */
                for (int p = 0; p < P; ++p) {
                    f32 u = xt[2 * p], v = xt[2 * p + 1];
                    f32 th_t = tanhf(gu[p] * u + gv[p] * v);
                    f32 th   = theta0[p] + th_t;
                    f32 co = cosf(th), si = sinf(th);
                    c0[p] = co; s0[p] = si; t0[p] = th_t;
                    h1t[2 * p]     = co * u - si * v;
                    h1t[2 * p + 1] = si * u + co * v;
                }
                /* Givens layer 1: half-split pairs (p, p + P) */
                for (int p = 0; p < P; ++p) {
                    f32 u = h1t[p], v = h1t[p + P];
                    f32 th_t = tanhf(gu[P + p] * u + gv[P + p] * v);
                    f32 th   = theta0[P + p] + th_t;
                    f32 co = cosf(th), si = sinf(th);
                    c1[p] = co; s1[p] = si; t1[p] = th_t;
                    h2t[p]     = co * u - si * v;
                    h2t[p + P] = si * u + co * v;
                }
                for (int i = 0; i < D; ++i) yt[i] = gsc[i] * h2t[i];

                /* Detached Top-k |X U^T| selection + tanh(X U^T + b) * mask @ V */
                const f32 *rt = raw + (size_t)t * E;
                int top_i[128];
                f32 top_v[128];
                for (int j = 0; j < k_res; ++j) { top_i[j] = -1; top_v[j] = (f32)-1.0; }
                for (int e = 0; e < E; ++e) {
                    f32 sc = fabsf(rt[e]);
                    if (sc > top_v[k_res - 1]) {
                        int pos = k_res - 1;
                        while (pos > 0 && sc > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            pos--;
                        }
                        top_v[pos] = sc;
                        top_i[pos] = e;
                    }
                }
                f32 *idx_t = idx + (size_t)t * k_res;
                f32 *act_t = act + (size_t)t * k_res;
                for (int j = 0; j < k_res; ++j) {
                    int e = top_i[j];
                    f32 a = tanhf(rt[e] + b[e]);
                    idx_t[j] = (f32)e;
                    act_t[j] = a;
                    const f32 *ve = V + (size_t)e * D;
                    for (int i = 0; i < D; ++i) yt[i] += a * ve[i];
                }
            }
            break;
        }

        /* 2. Wave 1A F1: Sparse-Hopfield (Top-k ReLU^2 soft-boundary associative dict) */
        case P7D_FFN_F1_SPARSE_HOPFIELD: {
            const f32 *Ks = params;
            const f32 *Vs = Ks + (size_t)M * D;
            const f32 *bk = Vs + (size_t)M * D;
            const f32 *sc = bk + M;

            f32 *Z     = ws;
            f32 *idx_b = Z     + (size_t)L * M;
            f32 *df_b  = idx_b + (size_t)L * (K + 1);
            f32 *a_b   = df_b  + (size_t)L * K;
            f32 *inv_b = a_b   + (size_t)L * K;
            f32 *ry_b  = inv_b + (size_t)L;

            p7d_gemm_nt_fwd(X, Ks, bk, Z, L, M, D);

            for (int t = 0; t < L; ++t) {
                const f32 *zt = Z + (size_t)t * M;
                int top_i[129];
                f32 top_v[129];
                for (int j = 0; j <= K; ++j) { top_i[j] = -1; top_v[j] = (f32)-1e30; }
                for (int m = 0; m < M; ++m) {
                    f32 v = zt[m];
                    if (v > top_v[K]) {
                        int pos = K;
                        while (pos > 0 && v > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            pos--;
                        }
                        top_v[pos] = v;
                        top_i[pos] = m;
                    }
                }
                f32 tau = top_v[K];
                f32 *it = idx_b + (size_t)t * (K + 1);
                f32 *dt = df_b  + (size_t)t * K;
                f32 *at = a_b   + (size_t)t * K;
                f32 *ry = ry_b  + (size_t)t * D;
                f32 *yt = Y     + (size_t)t * D;
                f32 g[128], ss = (f32)1e-6;
                for (int j = 0; j < K; ++j) {
                    f32 df = top_v[j] - tau;
                    if (df < (f32)0.0) df = (f32)0.0;
                    it[j] = (f32)top_i[j];
                    dt[j] = df;
                    g[j] = df * df;
                    ss += g[j] * g[j];
                }
                it[K] = (f32)top_i[K];
                f32 invn = (f32)1.0 / sqrtf(ss);
                inv_b[t] = invn;
                memset(ry, 0, (size_t)D * sizeof(f32));
                for (int j = 0; j < K; ++j) {
                    f32 aj = g[j] * invn;
                    at[j] = aj;
                    const f32 *vm = Vs + (size_t)top_i[j] * D;
                    for (int i = 0; i < D; ++i) ry[i] += aj * vm[i];
                }
                for (int i = 0; i < D; ++i) yt[i] = sc[i] * ry[i];
            }
            break;
        }

        /* 3. Wave 1A F2: State-Gated Bilinear (KHL state-conditioned low-rank experts) */
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            int B = M, r = K, S = cfg.state_dim, BR = B * r;
            const f32 *Wrx = params;
            const f32 *Wrs = Wrx + (size_t)B * D;
            const f32 *br  = Wrs + (size_t)B * S;
            const f32 *V   = br  + B;
            const f32 *G   = V   + (size_t)BR * D;
            const f32 *U   = G   + (size_t)BR * D;

            f32 *ell   = ws;
            f32 *alpha = ell   + (size_t)L * B;
            f32 *V_out = alpha + (size_t)L * B;
            f32 *G_out = V_out + (size_t)L * BR;
            f32 *h_raw = G_out + (size_t)L * BR;
            f32 *h_w   = h_raw + (size_t)L * BR;

            p7d_gemm_nt_fwd(X, Wrx, br, ell, L, B, D);
            if (state_feat && S > 0) {
                for (int t = 0; t < L; ++t) {
                    const f32 *st = state_feat + (size_t)t * S;
                    f32 *et = ell + (size_t)t * B;
                    for (int b = 0; b < B; ++b) {
                        const f32 *wr = Wrs + (size_t)b * S;
                        f32 acc = (f32)0.0;
                        for (int s = 0; s < S; ++s) acc += st[s] * wr[s];
                        et[b] += acc;
                    }
                }
            }
            for (int t = 0; t < L; ++t) {
                const f32 *et = ell + (size_t)t * B;
                f32 *at = alpha + (size_t)t * B;
                f32 mx = et[0];
                for (int b = 1; b < B; ++b) if (et[b] > mx) mx = et[b];
                f32 sum = (f32)0.0;
                for (int b = 0; b < B; ++b) { at[b] = expf(et[b] - mx); sum += at[b]; }
                f32 inv = (f32)1.0 / sum;
                for (int b = 0; b < B; ++b) at[b] *= inv;
            }
            p7d_gemm_nt_fwd(X, V, NULL, V_out, L, BR, D);
            p7d_gemm_nt_fwd(X, G, NULL, G_out, L, BR, D);
            for (int t = 0; t < L; ++t) {
                const f32 *at = alpha + (size_t)t * B;
                const f32 *vt = V_out + (size_t)t * BR;
                const f32 *gt = G_out + (size_t)t * BR;
                f32 *hr = h_raw + (size_t)t * BR;
                f32 *hw = h_w   + (size_t)t * BR;
                for (int b = 0; b < B; ++b) {
                    f32 ab = at[b];
                    int base = b * r;
                    for (int j = 0; j < r; ++j) {
                        f32 h = silu_f32(gt[base + j]) * vt[base + j];
                        hr[base + j] = h;
                        hw[base + j] = ab * h;
                    }
                }
            }
            p7d_gemm_nt_fwd(h_w, U, NULL, Y, L, D, BR);
            break;
        }

        /* 4. Wave 1A F3: 2-Step Unrolled LISTA Cleanup */
        case P7D_FFN_F3_LISTA_CLEANUP: {
            const f32 *W_enc = params;
            const f32 *W_dec = W_enc + (size_t)M * D;
            const f32 *b_enc = W_dec + (size_t)D * M;
            const f32 *th1_r = b_enc + M;
            const f32 *th2_r = th1_r + M;
            const f32 *eta   = th2_r + M;
            const f32 *sc    = eta   + M;

            f32 *u1     = ws;
            f32 *a1     = u1     + (size_t)L * M;
            f32 *enc_r1 = a1     + (size_t)L * M;
            f32 *u2     = enc_r1 + (size_t)L * M;
            f32 *a2     = u2     + (size_t)L * M;
            f32 *r1     = a2     + (size_t)L * M;
            f32 *raw_y  = r1     + (size_t)L * D;

            p7d_gemm_nt_fwd(X, W_enc, b_enc, u1, L, M, D);
            for (int t = 0; t < L; ++t) {
                const f32 *u1t = u1 + (size_t)t * M;
                f32 *a1t = a1 + (size_t)t * M;
                for (int m = 0; m < M; ++m) a1t[m] = smooth_shrink_fwd(u1t[m], softplus_f32(th1_r[m]));
            }
            p7d_gemm_nt_fwd(a1, W_dec, NULL, r1, L, D, M);
            size_t LD = (size_t)L * (size_t)D;
            for (size_t i = 0; i < LD; ++i) r1[i] = X[i] - r1[i];
            p7d_gemm_nt_fwd(r1, W_enc, NULL, enc_r1, L, M, D);
            for (int t = 0; t < L; ++t) {
                const f32 *a1t = a1 + (size_t)t * M;
                const f32 *ert = enc_r1 + (size_t)t * M;
                f32 *u2t = u2 + (size_t)t * M;
                f32 *a2t = a2 + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    f32 uv = a1t[m] + eta[m] * ert[m];
                    u2t[m] = uv;
                    a2t[m] = smooth_shrink_fwd(uv, softplus_f32(th2_r[m]));
                }
            }
            p7d_gemm_nt_fwd(a2, W_dec, NULL, raw_y, L, D, M);
            for (int t = 0; t < L; ++t) {
                const f32 *ry = raw_y + (size_t)t * D;
                f32 *yt = Y + (size_t)t * D;
                for (int i = 0; i < D; ++i) yt[i] = sc[i] * ry[i];
            }
            break;
        }

        /* 5. Wave 1A F4: 2D Product-Key Sparse Lookup + Small Dense SwiGLU Core */
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            int Dc = M, m = K, dk = cfg.aux1, top_r = cfg.aux2, top_k = cfg.aux3;
            const f32 *Wcg = params;
            const f32 *Wcu = Wcg + (size_t)Dc * D;
            const f32 *Wcd = Wcu + (size_t)Dc * D;
            const f32 *Wq1 = Wcd + (size_t)D * Dc;
            const f32 *Wq2 = Wq1 + (size_t)dk * D;
            const f32 *K1  = Wq2 + (size_t)dk * D;
            const f32 *K2  = K1  + (size_t)m * dk;
            const f32 *Vpk = K2  + (size_t)m * dk;

            f32 *fg = ws;
            f32 *fu = fg + (size_t)L * Dc;
            f32 *fh = fu + (size_t)L * Dc;
            f32 *Q1 = fh + (size_t)L * Dc;
            f32 *Q2 = Q1 + (size_t)L * dk;
            f32 *ci_b = Q2   + (size_t)L * dk;
            f32 *cj_b = ci_b + (size_t)L * top_k;
            f32 *w_b  = cj_b + (size_t)L * top_k;

            /* Dense core SwiGLU */
            p7d_gemm_nt_fwd(X, Wcg, NULL, fg, L, Dc, D);
            p7d_gemm_nt_fwd(X, Wcu, NULL, fu, L, Dc, D);
            for (size_t i = 0; i < (size_t)L * (size_t)Dc; ++i) fh[i] = silu_f32(fg[i]) * fu[i];
            p7d_gemm_nt_fwd(fh, Wcd, NULL, Y, L, D, Dc);

            /* 2D Product-Key sparse lookup */
            p7d_gemm_nt_fwd(X, Wq1, NULL, Q1, L, dk, D);
            p7d_gemm_nt_fwd(X, Wq2, NULL, Q2, L, dk, D);
            f32 sc = (f32)1.0 / sqrtf((f32)dk);

            for (int t = 0; t < L; ++t) {
                const f32 *q1t = Q1 + (size_t)t * dk;
                const f32 *q2t = Q2 + (size_t)t * dk;
                f32 s1[64], s2[64];
                for (int i = 0; i < m; ++i) {
                    const f32 *k1i = K1 + (size_t)i * dk;
                    const f32 *k2i = K2 + (size_t)i * dk;
                    f32 d1 = (f32)0.0, d2 = (f32)0.0;
                    for (int u = 0; u < dk; ++u) { d1 += k1i[u] * q1t[u]; d2 += k2i[u] * q2t[u]; }
                    s1[i] = d1 * sc;
                    s2[i] = d2 * sc;
                }
                int i1[16], i2[16];
                f32 v1[16], v2[16];
                for (int a = 0; a < top_r; ++a) { i1[a] = -1; v1[a] = (f32)-1e30; i2[a] = -1; v2[a] = (f32)-1e30; }
                for (int i = 0; i < m; ++i) {
                    if (s1[i] > v1[top_r - 1]) {
                        int pos = top_r - 1;
                        while (pos > 0 && s1[i] > v1[pos - 1]) { v1[pos] = v1[pos - 1]; i1[pos] = i1[pos - 1]; pos--; }
                        v1[pos] = s1[i]; i1[pos] = i;
                    }
                    if (s2[i] > v2[top_r - 1]) {
                        int pos = top_r - 1;
                        while (pos > 0 && s2[i] > v2[pos - 1]) { v2[pos] = v2[pos - 1]; i2[pos] = i2[pos - 1]; pos--; }
                        v2[pos] = s2[i]; i2[pos] = i;
                    }
                }
                int ki[32], kj[32];
                f32 ks[32];
                for (int p = 0; p < top_k; ++p) { ki[p] = 0; kj[p] = 0; ks[p] = (f32)-1e30; }
                for (int a = 0; a < top_r; ++a) {
                    for (int b = 0; b < top_r; ++b) {
                        f32 cs = v1[a] + v2[b];
                        if (cs > ks[top_k - 1]) {
                            int pos = top_k - 1;
                            while (pos > 0 && cs > ks[pos - 1]) {
                                ks[pos] = ks[pos - 1]; ki[pos] = ki[pos - 1]; kj[pos] = kj[pos - 1]; pos--;
                            }
                            ks[pos] = cs; ki[pos] = i1[a]; kj[pos] = i2[b];
                        }
                    }
                }
                f32 mx = ks[0], sum = (f32)0.0;
                f32 *cit = ci_b + (size_t)t * top_k;
                f32 *cjt = cj_b + (size_t)t * top_k;
                f32 *wt  = w_b  + (size_t)t * top_k;
                for (int p = 0; p < top_k; ++p) { wt[p] = expf(ks[p] - mx); sum += wt[p]; }
                f32 inv = (f32)1.0 / sum;
                f32 *yt = Y + (size_t)t * D;
                for (int p = 0; p < top_k; ++p) {
                    wt[p] *= inv;
                    cit[p] = (f32)ki[p];
                    cjt[p] = (f32)kj[p];
                    const f32 *vp = Vpk + (size_t)(ki[p] * m + kj[p]) * D;
                    f32 wp = wt[p];
                    for (int i = 0; i < D; ++i) yt[i] += wp * vp[i];
                }
            }
            break;
        }

        /* 6. Wave 1A F5: Polar-Householder (Reflection Cascade + Diagonal Stretch + Readout) */
        case P7D_FFN_F5_POLAR_HOUSEHOLDER: {
            int R = M;
            const f32 *Wu   = params;
            const f32 *bu   = Wu + (size_t)R * D * D;
            const f32 *Ws   = bu + (size_t)R * D;
            const f32 *bs   = Ws + (size_t)D * D;
            const f32 *Wout = bs + D;

            f32 *U_all  = ws;
            f32 *S_pre  = U_all  + (size_t)R * L * D;
            f32 *H_st   = S_pre  + (size_t)L * D;
            f32 *Z      = H_st   + (size_t)(R + 1) * L * D;
            f32 *nu_sv  = Z      + (size_t)L * D;
            f32 *duh_sv = nu_sv  + (size_t)R * L;

            for (int r = 0; r < R; ++r) {
                p7d_gemm_nt_fwd(X, Wu + (size_t)r * D * D, bu + (size_t)r * D,
                                U_all + (size_t)r * L * D, L, D, D);
            }
            p7d_gemm_nt_fwd(X, Ws, bs, S_pre, L, D, D);
            memcpy(H_st, X, (size_t)L * D * sizeof(f32));

            for (int r = 0; r < R; ++r) {
                const f32 *Ur = U_all + (size_t)r * L * D;
                const f32 *Hp = H_st  + (size_t)r * L * D;
                f32 *Hn       = H_st  + (size_t)(r + 1) * L * D;
                f32 *nur      = nu_sv + (size_t)r * L;
                f32 *duhr     = duh_sv + (size_t)r * L;
                for (int t = 0; t < L; ++t) {
                    const f32 *ut = Ur + (size_t)t * D;
                    const f32 *ht = Hp + (size_t)t * D;
                    f32 *hnt      = Hn + (size_t)t * D;
                    f32 nu = (f32)1e-5, duh = (f32)0.0;
                    for (int i = 0; i < D; ++i) { nu += ut[i] * ut[i]; duh += ut[i] * ht[i]; }
                    nur[t] = nu; duhr[t] = duh;
                    f32 c = ((f32)2.0 * duh) / nu;
                    for (int i = 0; i < D; ++i) hnt[i] = ht[i] - c * ut[i];
                }
            }
            const f32 *HR = H_st + (size_t)R * L * D;
            size_t LD = (size_t)L * (size_t)D;
            for (size_t i = 0; i < LD; ++i) Z[i] = silu_f32(S_pre[i]) * HR[i];
            p7d_gemm_nt_fwd(Z, Wout, NULL, Y, L, D, D);
            break;
        }

        /* 7. Wave 1B F6: 3-Scale Lifting-Scheme Wavelet Transform + Soft Shrinkage */
        case P7D_FFN_F6_WAVELET_SHRINK: {
            int Dw = M;
            const f32 *Win  = params;
            const f32 *bin  = Win + (size_t)Dw * D;
            const f32 *Wout = bin + Dw;
            const f32 *P    = Wout + (size_t)D * Dw;
            const f32 *U    = P + 9;
            const f32 *tau  = U + 9;

            f32 *u0       = ws;
            f32 *e_fwd    = u0       + (size_t)L * Dw;
            f32 *d_fwd    = e_fwd    + (size_t)L * Dw;
            f32 *d_shrunk = d_fwd    + (size_t)L * Dw;
            f32 *e_rec    = d_shrunk + (size_t)L * Dw;
            f32 *a_rec    = e_rec    + (size_t)L * Dw;
            f32 *c_fin    = a_rec    + (size_t)L * Dw;

            p7d_gemm_nt_fwd(X, Win, bin, u0, L, Dw, D);

            int c_len = Dw / 8;
            int ms[3]  = { Dw / 2, Dw / 4, Dw / 8 };
            int off[3] = { Dw / 2, Dw / 4, Dw / 8 };

            for (int t = 0; t < L; ++t) {
                f32 bufA[512], bufB[512];
                memcpy(bufA, u0 + (size_t)t * Dw, (size_t)Dw * sizeof(f32));
                f32 *ef = e_fwd    + (size_t)t * Dw;
                f32 *df = d_fwd    + (size_t)t * Dw;
                f32 *ds = d_shrunk + (size_t)t * Dw;
                f32 *er = e_rec    + (size_t)t * Dw;
                f32 *ar = a_rec    + (size_t)t * Dw;
                f32 *cf = c_fin    + (size_t)t * c_len;

                /* 3-scale Forward Lifting */
                for (int s = 0; s < 3; ++s) {
                    int n = ms[s], o = off[s];
                    f32 p0 = P[3 * s + 0], p1 = P[3 * s + 1], p2 = P[3 * s + 2];
                    f32 u_0 = U[3 * s + 0], u_1 = U[3 * s + 1], u_2 = U[3 * s + 2];
                    f32 *es = ef + o, *ds_f = df + o;
                    for (int i = 0; i < n; ++i) es[i] = bufA[2 * i];
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        ds_f[i] = bufA[2 * i + 1] - (p0 * es[im1] + p1 * es[i] + p2 * es[ip1]);
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        bufB[i] = es[i] + (u_0 * ds_f[im1] + u_1 * ds_f[i] + u_2 * ds_f[ip1]);
                    }
                    memcpy(bufA, bufB, (size_t)n * sizeof(f32));
                }
                memcpy(cf, bufA, (size_t)c_len * sizeof(f32));

                /* Shrinkage on detail bands + learned gain on coarse band */
                for (int i = 0; i < c_len; ++i) bufA[i] = tau[i] * cf[i];
                for (int s = 0; s < 3; ++s) {
                    int n = ms[s], o = off[s];
                    for (int i = 0; i < n; ++i) {
                        f32 th = softplus_f32(tau[o + i]);
                        ds[o + i] = smooth_shrink_fwd(df[o + i], th);
                    }
                }

                /* Exact Inverse Lifting (scales 2 -> 1 -> 0) */
                for (int s = 2; s >= 0; --s) {
                    int n = ms[s], o = off[s];
                    f32 p0 = P[3 * s + 0], p1 = P[3 * s + 1], p2 = P[3 * s + 2];
                    f32 u_0 = U[3 * s + 0], u_1 = U[3 * s + 1], u_2 = U[3 * s + 2];
                    const f32 *ds_s = ds + o;
                    f32 *er_s = er + o;
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        er_s[i] = bufA[i] - (u_0 * ds_s[im1] + u_1 * ds_s[i] + u_2 * ds_s[ip1]);
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        bufB[2 * i]     = er_s[i];
                        bufB[2 * i + 1] = ds_s[i] + (p0 * er_s[im1] + p1 * er_s[i] + p2 * er_s[ip1]);
                    }
                    memcpy(bufA, bufB, (size_t)(2 * n) * sizeof(f32));
                }
                memcpy(ar, bufA, (size_t)Dw * sizeof(f32));
            }
            p7d_gemm_nt_fwd(a_rec, Wout, NULL, Y, L, D, Dw);
            break;
        }

        /* 8. Wave 1B F7: Fast WHT + Stable Rational Pade [2/2] Pole-Zero Filter */
        case P7D_FFN_F7_PADE_SPECTRAL: {
            int wblk = (K > 0) ? K : D;
            int Kch = M, Ms = Kch * wblk;
            const f32 *Win  = params;
            const f32 *Wout = Win  + (size_t)Ms * D;
            const f32 *a0   = Wout + (size_t)D * Ms;
            const f32 *a1   = a0 + Ms;
            const f32 *a2   = a1 + Ms;
            const f32 *b1   = a2 + Ms;
            const f32 *b2   = b1 + Ms;

            f32 *U_hat = ws;
            f32 *H     = U_hat + (size_t)L * Ms;

            p7d_gemm_nt_fwd(X, Win, NULL, U_hat, L, Ms, D);
            for (int t = 0; t < L; ++t) {
                f32 *ut = U_hat + (size_t)t * Ms;
                f32 *ht = H     + (size_t)t * Ms;
                for (int c = 0; c < Kch; ++c) wht_ortho_inplace(ut + (size_t)c * wblk, wblk);
                for (int j = 0; j < Ms; ++j) {
                    f32 u  = ut[j], u2 = u * u, u4 = u2 * u2;
                    f32 p1 = softplus_f32(b1[j]), p2 = softplus_f32(b2[j]);
                    f32 num = a0[j] + a1[j] * u + a2[j] * u2;
                    f32 den = (f32)1.0 + p1 * u2 + p2 * u4;
                    ht[j] = num / den;
                }
                for (int c = 0; c < Kch; ++c) wht_ortho_inplace(ht + (size_t)c * wblk, wblk);
            }
            p7d_gemm_nt_fwd(H, Wout, NULL, Y, L, D, Ms);
            break;
        }

        /* 9. Wave 1B F8: Grouped Potts Spin-Glass Attractor + Lateral Coupling */
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            int G = M, Q = K, N = G * Q, RJ = cfg.aux1;
            const f32 *Win  = params;
            const f32 *bin  = Win  + (size_t)N * D;
            const f32 *B    = bin  + N;
            const f32 *beta = B    + (size_t)RJ * N;
            const f32 *gam  = beta + N;
            const f32 *Wout = gam  + G;

            f32 *F     = ws;
            f32 *S1    = F     + (size_t)L * N;
            f32 *E2    = S1    + (size_t)L * N;
            f32 *S2    = E2    + (size_t)L * N;
            f32 *M_lat = S2    + (size_t)L * N;

            p7d_gemm_nt_fwd(X, Win, bin, F, L, N, D);
            f32 g_val[128];
            for (int g = 0; g < G; ++g) g_val[g] = softplus_f32(gam[g]) + (f32)0.25;

            /* Step 1 competitive Potts softmax */
            for (int t = 0; t < L; ++t) {
                const f32 *ft = F + (size_t)t * N;
                f32 *s1t = S1 + (size_t)t * N;
                for (int g = 0; g < G; ++g) {
                    f32 gv = g_val[g];
                    const f32 *fg = ft + g * Q;
                    f32 *sg = s1t + g * Q;
                    f32 mx = gv * fg[0];
                    for (int q = 1; q < Q; ++q) { f32 v = gv * fg[q]; if (v > mx) mx = v; }
                    f32 sum = (f32)0.0;
                    for (int q = 0; q < Q; ++q) { sg[q] = expf(gv * fg[q] - mx); sum += sg[q]; }
                    f32 inv = (f32)1.0 / sum;
                    for (int q = 0; q < Q; ++q) sg[q] *= inv;
                }
            }
            /* Low-rank lateral spin-glass coupling: M_lat = S1 @ B^T, H_lat = M_lat @ B - beta * S1 */
            p7d_gemm_nt_fwd(S1, B, NULL, M_lat, L, RJ, N);
            for (int t = 0; t < L; ++t) {
                const f32 *ft  = F     + (size_t)t * N;
                const f32 *s1t = S1    + (size_t)t * N;
                const f32 *mt  = M_lat + (size_t)t * RJ;
                f32 *e2t       = E2    + (size_t)t * N;
                f32 *s2t       = S2    + (size_t)t * N;
                for (int i = 0; i < N; ++i) e2t[i] = ft[i] - softplus_f32(beta[i]) * s1t[i];
                for (int r = 0; r < RJ; ++r) {
                    f32 mr = mt[r];
                    const f32 *br = B + (size_t)r * N;
                    for (int i = 0; i < N; ++i) e2t[i] += mr * br[i];
                }
                for (int g = 0; g < G; ++g) {
                    f32 gv = g_val[g];
                    const f32 *eg = e2t + g * Q;
                    f32 *sg = s2t + g * Q;
                    f32 mx = gv * eg[0];
                    for (int q = 1; q < Q; ++q) { f32 v = gv * eg[q]; if (v > mx) mx = v; }
                    f32 sum = (f32)0.0;
                    for (int q = 0; q < Q; ++q) { sg[q] = expf(gv * eg[q] - mx); sum += sg[q]; }
                    f32 inv = (f32)1.0 / sum;
                    for (int q = 0; q < Q; ++q) sg[q] *= inv;
                }
            }
            p7d_gemm_nt_fwd(S2, Wout, NULL, Y, L, D, N);
            break;
        }

        /* 10. Wave 1B F9: 2-Step Bounded Reaction-Diffusion Ginzburg-Landau PDE */
        case P7D_FFN_F9_GINZBURG_LANDAU: {
            const f32 *Win  = params;
            const f32 *bin  = Win  + (size_t)M * D;
            const f32 *Wout = bin  + M;
            const f32 *kap_r = Wout + (size_t)D * M;
            const f32 *a_r   = kap_r + M;
            const f32 *b_r   = a_r   + M;
            const f32 *c_drv = b_r   + M;

            f32 *u0 = ws;
            f32 *u1 = u0 + (size_t)L * M;
            f32 *u2 = u1 + (size_t)L * M;

            p7d_gemm_nt_fwd(X, Win, bin, u0, L, M, D);

            f32 kap[512], a_v[512], b_v[512];
            for (int i = 0; i < M; ++i) {
                kap[i] = (f32)0.25 * sig_f32(kap_r[i]);
                a_v[i] = (f32)2.0 * tanhf(a_r[i]);
                b_v[i] = softplus_f32(b_r[i]);
            }
            const f32 dt = (f32)0.35, eta = (f32)0.25;

            for (int t = 0; t < L; ++t) {
                const f32 *p0 = u0 + (size_t)t * M;
                f32 *p1 = u1 + (size_t)t * M;
                f32 *p2 = u2 + (size_t)t * M;
                /* Step 0: u0 -> u1 */
                for (int i = 0; i < M; ++i) {
                    int im1 = (i == 0) ? (M - 1) : (i - 1);
                    int ip1 = (i + 1 == M) ? 0 : (i + 1);
                    f32 u = p0[i], u2v = u * u;
                    f32 lap = p0[im1] - (f32)2.0 * u + p0[ip1];
                    f32 cub = (u * u2v) / ((f32)1.0 + eta * u2v);
                    p1[i] = u + dt * (kap[i] * lap + a_v[i] * u - b_v[i] * cub + c_drv[i] * p0[i]);
                }
                /* Step 1: u1 -> u2 */
                for (int i = 0; i < M; ++i) {
                    int im1 = (i == 0) ? (M - 1) : (i - 1);
                    int ip1 = (i + 1 == M) ? 0 : (i + 1);
                    f32 u = p1[i], u2v = u * u;
                    f32 lap = p1[im1] - (f32)2.0 * u + p1[ip1];
                    f32 cub = (u * u2v) / ((f32)1.0 + eta * u2v);
                    p2[i] = u + dt * (kap[i] * lap + a_v[i] * u - b_v[i] * cub + c_drv[i] * p0[i]);
                }
            }
            p7d_gemm_nt_fwd(u2, Wout, NULL, Y, L, D, M);
            break;
        }

        /* 11. Wave 1B F10: Smooth-LSE / Exact (max, +) Tropical Polynomial Network */
        case P7D_FFN_F10_TROPICAL_POLY: {
            const f32 *A    = params;
            const f32 *B    = A + (size_t)M * D;
            const f32 *Wout = B + (size_t)M * D;
            f32 tau = (f32)cfg.tau;

            f32 *H      = ws;
            f32 *mx_a   = H      + (size_t)L * M;
            f32 *invs_a = mx_a   + (size_t)L * M;
            f32 *mx_b   = invs_a + (size_t)L * M;
            f32 *invs_b = mx_b   + (size_t)L * M;

            int use_omp = ((size_t)L * (size_t)M * (size_t)D >= 65536ULL);
            if (tau > (f32)0.0) {
                f32 inv_tau = (f32)1.0 / tau;
                #pragma omp parallel for schedule(static) if(use_omp)
                for (int m = 0; m < M; ++m) {
                    const f32 *am = A + (size_t)m * D;
                    const f32 *bm = B + (size_t)m * D;
                    for (int t = 0; t < L; ++t) {
                        const f32 *xt = X + (size_t)t * D;
                        f32 ma = am[0] + xt[0], mb = bm[0] + xt[0];
                        for (int j = 1; j < D; ++j) {
                            f32 va = am[j] + xt[j], vb = bm[j] + xt[j];
                            if (va > ma) ma = va;
                            if (vb > mb) mb = vb;
                        }
                        f32 sa = (f32)0.0, sb = (f32)0.0;
                        for (int j = 0; j < D; ++j) {
                            sa += expf((am[j] + xt[j] - ma) * inv_tau);
                            sb += expf((bm[j] + xt[j] - mb) * inv_tau);
                        }
                        size_t idx = (size_t)t * M + m;
                        mx_a[idx]   = ma;
                        invs_a[idx] = (f32)1.0 / sa;
                        mx_b[idx]   = mb;
                        invs_b[idx] = (f32)1.0 / sb;
                        H[idx] = (ma + tau * logf(sa)) - (mb + tau * logf(sb));
                    }
                }
            } else {
                /* Exact zero-multiplication tropical (max, +) forward! */
                #pragma omp parallel for schedule(static) if(use_omp)
                for (int m = 0; m < M; ++m) {
                    const f32 *am = A + (size_t)m * D;
                    const f32 *bm = B + (size_t)m * D;
                    for (int t = 0; t < L; ++t) {
                        const f32 *xt = X + (size_t)t * D;
                        f32 ma = am[0] + xt[0], mb = bm[0] + xt[0];
                        int ja = 0, jb = 0;
                        for (int j = 1; j < D; ++j) {
                            f32 va = am[j] + xt[j], vb = bm[j] + xt[j];
                            if (va > ma) { ma = va; ja = j; }
                            if (vb > mb) { mb = vb; jb = j; }
                        }
                        size_t idx = (size_t)t * M + m;
                        mx_a[idx] = (f32)ja;
                        mx_b[idx] = (f32)jb;
                        H[idx]    = ma - mb;
                    }
                }
            }
            p7d_gemm_nt_fwd(H, Wout, NULL, Y, L, D, M);
            break;
        }

        /* 12. Wave 1B F11: Block-Wise 8D Clifford Cl(3,0) Multivector Geometric Product */
        case P7D_FFN_F11_CLIFFORD_CL3: {
            int G = M, N = 8 * G;
            const f32 *WL   = params;
            const f32 *WR   = WL + (size_t)N * D;
            const f32 *bR   = WR + (size_t)N * D;
            const f32 *Wout = bR + N;

            f32 *L_pre = ws;
            f32 *psi   = L_pre + (size_t)L * N;
            f32 *R_pre = psi   + (size_t)L * N;
            f32 *phi   = R_pre + (size_t)L * N;
            f32 *H     = phi   + (size_t)L * N;
            f32 *inv_r = H     + (size_t)L * N;

            p7d_gemm_nt_fwd(X, WL, NULL, L_pre, L, N, D);
            p7d_gemm_nt_fwd(X, WR, bR,   R_pre, L, N, D);

            for (int t = 0; t < L; ++t) {
                const f32 *lpt = L_pre + (size_t)t * N;
                const f32 *rpt = R_pre + (size_t)t * N;
                f32 *psit = psi   + (size_t)t * N;
                f32 *phit = phi   + (size_t)t * N;
                f32 *ht   = H     + (size_t)t * N;
                f32 *irt  = inv_r + (size_t)t * G;
                for (int g = 0; g < G; ++g) {
                    const f32 *lp = lpt + g * 8;
                    const f32 *rp = rpt + g * 8;
                    f32 *ps = psit + g * 8;
                    f32 *ph = phit + g * 8;
                    f32 *hg = ht   + g * 8;
                    f32 ss = (f32)0.0;
                    for (int p = 0; p < 8; ++p) ss += lp[p] * lp[p];
                    f32 ir = (f32)1.0 / sqrtf(ss * (f32)0.125 + (f32)1.0);
                    irt[g] = ir;
                    for (int p = 0; p < 8; ++p) {
                        ps[p] = lp[p] * ir;
                        ph[p] = silu_f32(rp[p]);
                        hg[p] = (f32)0.0;
                    }
                    for (int p = 0; p < 8; ++p) {
                        f32 ap = ps[p];
                        for (int q = 0; q < 8; ++q) {
                            hg[CL3_IDX[p][q]] += (f32)CL3_SIGN[p][q] * ap * ph[q];
                        }
                    }
                }
            }
            p7d_gemm_nt_fwd(H, Wout, NULL, Y, L, D, N);
            break;
        }

        default:
            memset(Y, 0, (size_t)L * (size_t)D * sizeof(f32));
            break;
    }
}

/* =========================================================================
 *  EXACT ANALYTIC BACKWARD PASS FOR ALL 13 FFN VARIANTS
 *  (Accumulates into dX, d_state_feat, and d_params!)
 * ========================================================================= */

void p7d_ffn_bwd(P7dFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 const f32 *dY, f32 *dX, f32 *d_state_feat,
                 f32 *d_params, int L, const f32 *ws, f32 *gws) {
    int D = cfg.D, M = cfg.M, K = cfg.K;
    (void)state_feat; (void)d_state_feat;

    switch (cfg.type) {
        /* 0. Anchor A: SwiGLU */
        case P7D_FFN_SWIGLU: {
            if (M <= 0) return;
            const f32 *Wg = params;
            const f32 *Wu = Wg + (size_t)M * D;
            const f32 *Wd = Wu + (size_t)M * D;
            f32 *dWg = d_params;
            f32 *dWu = dWg + (size_t)M * D;
            f32 *dWd = dWu + (size_t)M * D;

            const f32 *fg = ws;
            const f32 *fu = fg + (size_t)L * M;
            const f32 *fh = fu + (size_t)L * M;

            f32 *dfh = gws;
            f32 *dfg = dfh + (size_t)L * M;
            f32 *dfu = dfg + (size_t)L * M;

            memset(dfh, 0, (size_t)L * M * sizeof(f32));
            p7d_gemm_nt_bwd(fh, Wd, dY, dfh, dWd, NULL, L, D, M);
            size_t tot = (size_t)L * (size_t)M;
            for (size_t i = 0; i < tot; ++i) {
                f32 g = fg[i], u = fu[i], df = dfh[i];
                dfg[i] = df * u * dsilu_f32(g);
                dfu[i] = df * silu_f32(g);
            }
            p7d_gemm_nt_bwd(X, Wg, dfg, dX, dWg, NULL, L, M, D);
            p7d_gemm_nt_bwd(X, Wu, dfu, dX, dWu, NULL, L, M, D);
            break;
        }

        /* 1. Anchor B (External — Sloane): Givens-CRF FFN */
        case P7D_FFN_SLOANE_GIVENS_CRF: {
            int P = D / 2, E = M, k_res = K;
            const f32 *theta0 = params;
            const f32 *gu     = theta0 + 2 * P;
            const f32 *gv     = gu + 2 * P;
            const f32 *gsc    = gv + 2 * P;
            const f32 *U      = gsc + D;
            const f32 *b      = U + (size_t)E * D;
            const f32 *V      = b + E;

            f32 *dtheta0 = d_params;
            f32 *dgu     = dtheta0 + 2 * P;
            f32 *dgv     = dgu + 2 * P;
            f32 *dgsc    = dgv + 2 * P;
            f32 *dU      = dgsc + D;
            f32 *db      = dU + (size_t)E * D;
            f32 *dV      = db + E;

            const f32 *h1  = ws;
            const f32 *h2  = h1  + (size_t)L * D;
            const f32 *co0 = h2  + (size_t)L * D;
            const f32 *si0 = co0 + (size_t)L * P;
            const f32 *tt0 = si0 + (size_t)L * P;
            const f32 *co1 = tt0 + (size_t)L * P;
            const f32 *si1 = co1 + (size_t)L * P;
            const f32 *tt1 = si1 + (size_t)L * P;
            const f32 *raw = tt1 + (size_t)L * P;
            const f32 *idx = raw + (size_t)L * E;
            const f32 *act = idx + (size_t)L * k_res;

            f32 *dh2 = gws;
            f32 *dh1 = dh2 + D;

            for (int t = 0; t < L; ++t) {
                const f32 *xt   = X  + (size_t)t * D;
                const f32 *dyt  = dY + (size_t)t * D;
                f32 *dxt        = dX + (size_t)t * D;
                const f32 *h1t  = h1 + (size_t)t * D;
                const f32 *h2t  = h2 + (size_t)t * D;
                const f32 *idx_t = idx + (size_t)t * k_res;
                const f32 *act_t = act + (size_t)t * k_res;

                /* Dictionary residual backward (over fixed Top-k support) */
                for (int j = 0; j < k_res; ++j) {
                    int e = (int)(idx_t[j] + (f32)0.5);
                    f32 a = act_t[j];
                    const f32 *ve = V  + (size_t)e * D;
                    f32 *dve      = dV + (size_t)e * D;
                    const f32 *ue = U  + (size_t)e * D;
                    f32 *due      = dU + (size_t)e * D;
                    f32 da = (f32)0.0;
                    for (int i = 0; i < D; ++i) {
                        da += dyt[i] * ve[i];
                        dve[i] += a * dyt[i];
                    }
                    f32 dpre = da * ((f32)1.0 - a * a);
                    db[e] += dpre;
                    for (int i = 0; i < D; ++i) {
                        due[i] += dpre * xt[i];
                        dxt[i] += dpre * ue[i];
                    }
                }

                /* gsc * h2 */
                for (int i = 0; i < D; ++i) {
                    dgsc[i] += dyt[i] * h2t[i];
                    dh2[i]   = dyt[i] * gsc[i];
                }

                /* Givens layer 1 backward */
                const f32 *c1 = co1 + (size_t)t * P, *s1 = si1 + (size_t)t * P, *t1 = tt1 + (size_t)t * P;
                for (int p = 0; p < P; ++p) {
                    f32 u = h1t[p], v = h1t[p + P];
                    f32 du_n = dh2[p], dv_n = dh2[p + P];
                    f32 dth = -du_n * h2t[p + P] + dv_n * h2t[p];
                    dtheta0[P + p] += dth;
                    f32 dz = dth * ((f32)1.0 - t1[p] * t1[p]);
                    dgu[P + p] += dz * u;
                    dgv[P + p] += dz * v;
                    dh1[p]     =  c1[p] * du_n + s1[p] * dv_n + dz * gu[P + p];
                    dh1[p + P] = -s1[p] * du_n + c1[p] * dv_n + dz * gv[P + p];
                }

                /* Givens layer 0 backward */
                const f32 *c0 = co0 + (size_t)t * P, *s0 = si0 + (size_t)t * P, *t0 = tt0 + (size_t)t * P;
                for (int p = 0; p < P; ++p) {
                    f32 u = xt[2 * p], v = xt[2 * p + 1];
                    f32 du_n = dh1[2 * p], dv_n = dh1[2 * p + 1];
                    f32 dth = -du_n * h1t[2 * p + 1] + dv_n * h1t[2 * p];
                    dtheta0[p] += dth;
                    f32 dz = dth * ((f32)1.0 - t0[p] * t0[p]);
                    dgu[p] += dz * u;
                    dgv[p] += dz * v;
                    dxt[2 * p]     +=  c0[p] * du_n + s0[p] * dv_n + dz * gu[p];
                    dxt[2 * p + 1] += -s0[p] * du_n + c0[p] * dv_n + dz * gv[p];
                }
            }
            break;
        }

        /* 2. Wave 1A F1: Sparse-Hopfield */
        case P7D_FFN_F1_SPARSE_HOPFIELD: {
            const f32 *Ks = params;
            const f32 *Vs = Ks + (size_t)M * D;
            const f32 *bk = Vs + (size_t)M * D;
            const f32 *sc = bk + M;
            f32 *dKs = d_params;
            f32 *dVs = dKs + (size_t)M * D;
            f32 *dbk = dVs + (size_t)M * D;
            f32 *dsc = dbk + M;

            const f32 *Z     = ws;
            const f32 *idx_b = Z     + (size_t)L * M;
            const f32 *df_b  = idx_b + (size_t)L * (K + 1);
            const f32 *a_b   = df_b  + (size_t)L * K;
            const f32 *inv_b = a_b   + (size_t)L * K;
            const f32 *ry_b  = inv_b + (size_t)L;

            f32 *dy = gws;
            f32 *da = dy + D;

            for (int t = 0; t < L; ++t) {
                const f32 *xt  = X  + (size_t)t * D;
                const f32 *dyt = dY + (size_t)t * D;
                f32 *dxt       = dX + (size_t)t * D;
                const f32 *it  = idx_b + (size_t)t * (K + 1);
                const f32 *dt  = df_b  + (size_t)t * K;
                const f32 *at  = a_b   + (size_t)t * K;
                const f32 *ry  = ry_b  + (size_t)t * D;
                f32 invn = inv_b[t];

                for (int i = 0; i < D; ++i) {
                    dsc[i] += dyt[i] * ry[i];
                    dy[i]   = dyt[i] * sc[i];
                }
                f32 dot_da = (f32)0.0;
                for (int j = 0; j < K; ++j) {
                    int m = (int)(it[j] + (f32)0.5);
                    const f32 *vm = Vs  + (size_t)m * D;
                    f32 *dvm      = dVs + (size_t)m * D;
                    f32 aj = at[j], acc = (f32)0.0;
                    for (int i = 0; i < D; ++i) {
                        acc += dy[i] * vm[i];
                        dvm[i] += aj * dy[i];
                    }
                    da[j] = acc;
                    dot_da += acc * aj;
                }
                f32 sum_dz = (f32)0.0;
                for (int j = 0; j < K; ++j) {
                    int m = (int)(it[j] + (f32)0.5);
                    f32 dg = invn * (da[j] - at[j] * dot_da);
                    f32 dz = dg * (f32)2.0 * dt[j];
                    sum_dz += dz;
                    dbk[m] += dz;
                    const f32 *km = Ks  + (size_t)m * D;
                    f32 *dkm      = dKs + (size_t)m * D;
                    for (int i = 0; i < D; ++i) {
                        dkm[i] += dz * xt[i];
                        dxt[i] += dz * km[i];
                    }
                }
                /* Exact C^1 boundary derivative wrt (k+1)-th threshold */
                int m_tau = (int)(it[K] + (f32)0.5);
                f32 dz_t = -sum_dz;
                dbk[m_tau] += dz_t;
                const f32 *kt = Ks  + (size_t)m_tau * D;
                f32 *dkt      = dKs + (size_t)m_tau * D;
                for (int i = 0; i < D; ++i) {
                    dkt[i] += dz_t * xt[i];
                    dxt[i] += dz_t * kt[i];
                }
            }
            break;
        }

        /* 3. Wave 1A F2: State-Gated Bilinear */
        case P7D_FFN_F2_STATE_GATED_BILINEAR: {
            int B = M, r = K, S = cfg.state_dim, BR = B * r;
            const f32 *Wrx = params;
            const f32 *Wrs = Wrx + (size_t)B * D;
            const f32 *br  = Wrs + (size_t)B * S;
            const f32 *V   = br  + B;
            const f32 *G   = V   + (size_t)BR * D;
            const f32 *U   = G   + (size_t)BR * D;

            f32 *dWrx = d_params;
            f32 *dWrs = dWrx + (size_t)B * D;
            f32 *dbr  = dWrs + (size_t)B * S;
            f32 *dV   = dbr  + B;
            f32 *dG   = dV   + (size_t)BR * D;
            f32 *dU   = dG   + (size_t)BR * D;

            const f32 *ell   = ws;
            const f32 *alpha = ell   + (size_t)L * B;
            const f32 *V_out = alpha + (size_t)L * B;
            const f32 *G_out = V_out + (size_t)L * BR;
            const f32 *h_raw = G_out + (size_t)L * BR;
            const f32 *h_w   = h_raw + (size_t)L * BR;

            f32 *dell = gws;
            f32 *dh_w = dell + (size_t)L * B;
            f32 *dVo  = dh_w + (size_t)L * BR;
            f32 *dGo  = dVo  + (size_t)L * BR;

            memset(dh_w, 0, (size_t)L * BR * sizeof(f32));
            p7d_gemm_nt_bwd(h_w, U, dY, dh_w, dU, NULL, L, D, BR);

            for (int t = 0; t < L; ++t) {
                const f32 *at  = alpha + (size_t)t * B;
                const f32 *vt  = V_out + (size_t)t * BR;
                const f32 *gt  = G_out + (size_t)t * BR;
                const f32 *hr  = h_raw + (size_t)t * BR;
                const f32 *dhw = dh_w  + (size_t)t * BR;
                f32 *dvt       = dVo   + (size_t)t * BR;
                f32 *dgt       = dGo   + (size_t)t * BR;
                f32 *det       = dell  + (size_t)t * B;

                f32 da[64], s_da = (f32)0.0;
                for (int b = 0; b < B; ++b) {
                    f32 ab = at[b], acc = (f32)0.0;
                    int base = b * r;
                    for (int j = 0; j < r; ++j) {
                        f32 dw = dhw[base + j];
                        acc += dw * hr[base + j];
                        f32 dh = dw * ab;
                        dgt[base + j] = dh * vt[base + j] * dsilu_f32(gt[base + j]);
                        dvt[base + j] = dh * silu_f32(gt[base + j]);
                    }
                    da[b] = acc;
                    s_da += ab * acc;
                }
                for (int b = 0; b < B; ++b) det[b] = at[b] * (da[b] - s_da);
            }
            p7d_gemm_nt_bwd(X, V, dVo, dX, dV, NULL, L, BR, D);
            p7d_gemm_nt_bwd(X, G, dGo, dX, dG, NULL, L, BR, D);
            p7d_gemm_nt_bwd(X, Wrx, dell, dX, dWrx, dbr, L, B, D);
            if (state_feat && S > 0) {
                if (d_state_feat) {
                    p7d_gemm_nt_bwd(state_feat, Wrs, dell, d_state_feat, dWrs, NULL, L, B, S);
                } else {
                    for (int b = 0; b < B; ++b) {
                        f32 *dw = dWrs + (size_t)b * S;
                        for (int t = 0; t < L; ++t) {
                            f32 g = dell[(size_t)t * B + b];
                            const f32 *st = state_feat + (size_t)t * S;
                            for (int s = 0; s < S; ++s) dw[s] += g * st[s];
                        }
                    }
                }
            }
            break;
        }

        /* 4. Wave 1A F3: 2-Step Unrolled LISTA Cleanup */
        case P7D_FFN_F3_LISTA_CLEANUP: {
            const f32 *W_enc = params;
            const f32 *W_dec = W_enc + (size_t)M * D;
            const f32 *b_enc = W_dec + (size_t)D * M;
            const f32 *th1_r = b_enc + M;
            const f32 *th2_r = th1_r + M;
            const f32 *eta   = th2_r + M;
            const f32 *sc    = eta   + M;

            f32 *dW_enc = d_params;
            f32 *dW_dec = dW_enc + (size_t)M * D;
            f32 *db_enc = dW_dec + (size_t)D * M;
            f32 *dth1_r = db_enc + M;
            f32 *dth2_r = dth1_r + M;
            f32 *deta   = dth2_r + M;
            f32 *dsc    = deta   + M;

            const f32 *u1     = ws;
            const f32 *a1     = u1     + (size_t)L * M;
            const f32 *enc_r1 = a1     + (size_t)L * M;
            const f32 *u2     = enc_r1 + (size_t)L * M;
            const f32 *a2     = u2     + (size_t)L * M;
            const f32 *r1     = a2     + (size_t)L * M;
            const f32 *raw_y  = r1     + (size_t)L * D;

            f32 *da2      = gws;
            f32 *da1      = da2      + (size_t)L * M;
            f32 *d_enc_r1 = da1      + (size_t)L * M;
            f32 *du1      = d_enc_r1 + (size_t)L * M;
            f32 *dy       = du1      + (size_t)L * M;
            f32 *dr1      = dy       + (size_t)L * D;
            f32 *d_dec1   = dr1      + (size_t)L * D;

            for (int t = 0; t < L; ++t) {
                const f32 *dyt = dY    + (size_t)t * D;
                const f32 *ry  = raw_y + (size_t)t * D;
                f32 *d_yt      = dy    + (size_t)t * D;
                for (int i = 0; i < D; ++i) {
                    dsc[i]  += dyt[i] * ry[i];
                    d_yt[i]  = dyt[i] * sc[i];
                }
            }
            memset(da2, 0, (size_t)L * M * sizeof(f32));
            p7d_gemm_nt_bwd(a2, W_dec, dy, da2, dW_dec, NULL, L, D, M);

            for (int t = 0; t < L; ++t) {
                const f32 *u2t  = u2     + (size_t)t * M;
                const f32 *da2t = da2    + (size_t)t * M;
                const f32 *ert  = enc_r1 + (size_t)t * M;
                f32 *da1t       = da1    + (size_t)t * M;
                f32 *dert       = d_enc_r1 + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    f32 th2 = softplus_f32(th2_r[m]);
                    f32 dsu, dsth;
                    smooth_shrink_deriv(u2t[m], th2, &dsu, &dsth);
                    f32 du2 = da2t[m] * dsu;
                    dth2_r[m] += da2t[m] * dsth * sig_f32(th2_r[m]);
                    da1t[m]    = du2;
                    deta[m]   += du2 * ert[m];
                    dert[m]    = du2 * eta[m];
                }
            }
            memset(dr1, 0, (size_t)L * D * sizeof(f32));
            p7d_gemm_nt_bwd(r1, W_enc, d_enc_r1, dr1, dW_enc, NULL, L, M, D);
            size_t LD = (size_t)L * (size_t)D;
            for (size_t i = 0; i < LD; ++i) {
                dX[i]    += dr1[i];
                d_dec1[i] = -dr1[i];
            }
            p7d_gemm_nt_bwd(a1, W_dec, d_dec1, da1, dW_dec, NULL, L, D, M);
            for (int t = 0; t < L; ++t) {
                const f32 *u1t  = u1  + (size_t)t * M;
                const f32 *da1t = da1 + (size_t)t * M;
                f32 *du1t       = du1 + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    f32 th1 = softplus_f32(th1_r[m]);
                    f32 dsu, dsth;
                    smooth_shrink_deriv(u1t[m], th1, &dsu, &dsth);
                    du1t[m]    = da1t[m] * dsu;
                    dth1_r[m] += da1t[m] * dsth * sig_f32(th1_r[m]);
                }
            }
            p7d_gemm_nt_bwd(X, W_enc, du1, dX, dW_enc, db_enc, L, M, D);
            break;
        }

        /* 5. Wave 1A F4: 2D Product-Key Hybrid */
        case P7D_FFN_F4_PRODUCT_KEY_HYBRID: {
            int Dc = M, m = K, dk = cfg.aux1, top_k = cfg.aux3;
            const f32 *Wcg = params;
            const f32 *Wcu = Wcg + (size_t)Dc * D;
            const f32 *Wcd = Wcu + (size_t)Dc * D;
            const f32 *Wq1 = Wcd + (size_t)D * Dc;
            const f32 *Wq2 = Wq1 + (size_t)dk * D;
            const f32 *K1  = Wq2 + (size_t)dk * D;
            const f32 *K2  = K1  + (size_t)m * dk;
            const f32 *Vpk = K2  + (size_t)m * dk;

            f32 *dWcg = d_params;
            f32 *dWcu = dWcg + (size_t)Dc * D;
            f32 *dWcd = dWcu + (size_t)Dc * D;
            f32 *dWq1 = dWcd + (size_t)D * Dc;
            f32 *dWq2 = dWq1 + (size_t)dk * D;
            f32 *dK1  = dWq2 + (size_t)dk * D;
            f32 *dK2  = dK1  + (size_t)m * dk;
            f32 *dVpk = dK2  + (size_t)m * dk;

            const f32 *fg   = ws;
            const f32 *fu   = fg   + (size_t)L * Dc;
            const f32 *fh   = fu   + (size_t)L * Dc;
            const f32 *Q1   = fh   + (size_t)L * Dc;
            const f32 *Q2   = Q1   + (size_t)L * dk;
            const f32 *ci_b = Q2   + (size_t)L * dk;
            const f32 *cj_b = ci_b + (size_t)L * top_k;
            const f32 *w_b  = cj_b + (size_t)L * top_k;

            f32 *dfh = gws;
            f32 *dfg = dfh + (size_t)L * Dc;
            f32 *dfu = dfg + (size_t)L * Dc;
            f32 *dQ1 = dfu + (size_t)L * Dc;
            f32 *dQ2 = dQ1 + (size_t)L * dk;

            /* Core SwiGLU backward */
            memset(dfh, 0, (size_t)L * Dc * sizeof(f32));
            p7d_gemm_nt_bwd(fh, Wcd, dY, dfh, dWcd, NULL, L, D, Dc);
            for (size_t i = 0; i < (size_t)L * (size_t)Dc; ++i) {
                dfg[i] = dfh[i] * fu[i] * dsilu_f32(fg[i]);
                dfu[i] = dfh[i] * silu_f32(fg[i]);
            }
            p7d_gemm_nt_bwd(X, Wcg, dfg, dX, dWcg, NULL, L, Dc, D);
            p7d_gemm_nt_bwd(X, Wcu, dfu, dX, dWcu, NULL, L, Dc, D);

            /* Product-Key sparse backward */
            memset(dQ1, 0, (size_t)L * dk * sizeof(f32));
            memset(dQ2, 0, (size_t)L * dk * sizeof(f32));
            f32 sc = (f32)1.0 / sqrtf((f32)dk);

            for (int t = 0; t < L; ++t) {
                const f32 *dyt = dY   + (size_t)t * D;
                const f32 *q1t = Q1   + (size_t)t * dk;
                const f32 *q2t = Q2   + (size_t)t * dk;
                f32 *dq1t      = dQ1  + (size_t)t * dk;
                f32 *dq2t      = dQ2  + (size_t)t * dk;
                const f32 *cit = ci_b + (size_t)t * top_k;
                const f32 *cjt = cj_b + (size_t)t * top_k;
                const f32 *wt  = w_b  + (size_t)t * top_k;

                f32 dw[32], s_dw = (f32)0.0;
                for (int p = 0; p < top_k; ++p) {
                    int ii = (int)(cit[p] + (f32)0.5), jj = (int)(cjt[p] + (f32)0.5);
                    size_t slot = (size_t)(ii * m + jj);
                    const f32 *vp = Vpk  + slot * D;
                    f32 *dvp      = dVpk + slot * D;
                    f32 wp = wt[p], acc = (f32)0.0;
                    for (int i = 0; i < D; ++i) {
                        acc    += dyt[i] * vp[i];
                        dvp[i] += wp * dyt[i];
                    }
                    dw[p] = acc;
                    s_dw += wp * acc;
                }
                for (int p = 0; p < top_k; ++p) {
                    f32 dcs = wt[p] * (dw[p] - s_dw) * sc;
                    int ii = (int)(cit[p] + (f32)0.5), jj = (int)(cjt[p] + (f32)0.5);
                    const f32 *k1 = K1  + (size_t)ii * dk, *k2 = K2  + (size_t)jj * dk;
                    f32 *dk1      = dK1 + (size_t)ii * dk, *dk2 = dK2 + (size_t)jj * dk;
                    for (int u = 0; u < dk; ++u) {
                        dq1t[u] += dcs * k1[u];
                        dk1[u]  += dcs * q1t[u];
                        dq2t[u] += dcs * k2[u];
                        dk2[u]  += dcs * q2t[u];
                    }
                }
            }
            p7d_gemm_nt_bwd(X, Wq1, dQ1, dX, dWq1, NULL, L, dk, D);
            p7d_gemm_nt_bwd(X, Wq2, dQ2, dX, dWq2, NULL, L, dk, D);
            break;
        }

        /* 6. Wave 1A F5: Polar-Householder */
        case P7D_FFN_F5_POLAR_HOUSEHOLDER: {
            int R = M;
            const f32 *Wu   = params;
            const f32 *bu   = Wu + (size_t)R * D * D;
            const f32 *Ws   = bu + (size_t)R * D;
            const f32 *bs   = Ws + (size_t)D * D;
            const f32 *Wout = bs + D;

            f32 *dWu   = d_params;
            f32 *dbu   = dWu + (size_t)R * D * D;
            f32 *dWs   = dbu + (size_t)R * D;
            f32 *dbs   = dWs + (size_t)D * D;
            f32 *dWout = dbs + D;

            const f32 *U_all  = ws;
            const f32 *S_pre  = U_all  + (size_t)R * L * D;
            const f32 *H_st   = S_pre  + (size_t)L * D;
            const f32 *Z      = H_st   + (size_t)(R + 1) * L * D;
            const f32 *nu_sv  = Z      + (size_t)L * D;
            const f32 *duh_sv = nu_sv  + (size_t)R * L;

            f32 *dZ     = gws;
            f32 *dS_pre = dZ     + (size_t)L * D;
            f32 *dh     = dS_pre + (size_t)L * D;
            f32 *dU_r   = dh     + (size_t)L * D;

            memset(dZ, 0, (size_t)L * D * sizeof(f32));
            p7d_gemm_nt_bwd(Z, Wout, dY, dZ, dWout, NULL, L, D, D);

            const f32 *HR = H_st + (size_t)R * L * D;
            size_t LD = (size_t)L * (size_t)D;
            for (size_t i = 0; i < LD; ++i) {
                dS_pre[i] = dZ[i] * HR[i] * dsilu_f32(S_pre[i]);
                dh[i]     = dZ[i] * silu_f32(S_pre[i]);
            }
            p7d_gemm_nt_bwd(X, Ws, dS_pre, dX, dWs, dbs, L, D, D);

            for (int r = R - 1; r >= 0; --r) {
                const f32 *Ur   = U_all  + (size_t)r * L * D;
                const f32 *Hn   = H_st   + (size_t)(r + 1) * L * D;
                const f32 *nur  = nu_sv  + (size_t)r * L;
                const f32 *duhr = duh_sv + (size_t)r * L;
                for (int t = 0; t < L; ++t) {
                    const f32 *ut  = Ur + (size_t)t * D;
                    const f32 *hnt = Hn + (size_t)t * D;
                    f32 *gt        = dh + (size_t)t * D;
                    f32 *dut       = dU_r + (size_t)t * D;
                    f32 nu = nur[t], duh = duhr[t];
                    f32 c = ((f32)2.0 * duh) / nu;
                    f32 dgu = (f32)0.0;
                    for (int i = 0; i < D; ++i) dgu += gt[i] * ut[i];
                    f32 c2 = ((f32)2.0 * dgu) / nu;
                    for (int i = 0; i < D; ++i) {
                        dut[i] = -c * gt[i] - c2 * hnt[i];
                        gt[i]  = gt[i] - c2 * ut[i];
                    }
                }
                p7d_gemm_nt_bwd(X, Wu + (size_t)r * D * D, dU_r, dX,
                                dWu + (size_t)r * D * D, dbu + (size_t)r * D, L, D, D);
            }
            for (size_t i = 0; i < LD; ++i) dX[i] += dh[i];
            break;
        }

        /* 7. Wave 1B F6: 3-Scale Lifting-Scheme Wavelets + Soft Shrinkage */
        case P7D_FFN_F6_WAVELET_SHRINK: {
            int Dw = M;
            const f32 *Win  = params;
            const f32 *bin  = Win  + (size_t)Dw * D;
            const f32 *Wout = bin  + Dw;
            const f32 *P    = Wout + (size_t)D * Dw;
            const f32 *U    = P + 9;
            const f32 *tau  = U + 9;

            f32 *dWin  = d_params;
            f32 *dbin  = dWin  + (size_t)Dw * D;
            f32 *dWout = dbin  + Dw;
            f32 *dP    = dWout + (size_t)D * Dw;
            f32 *dU    = dP + 9;
            f32 *dtau  = dU + 9;

            const f32 *u0       = ws;
            const f32 *e_fwd    = u0       + (size_t)L * Dw;
            const f32 *d_fwd    = e_fwd    + (size_t)L * Dw;
            const f32 *d_shrunk = d_fwd    + (size_t)L * Dw;
            const f32 *e_rec    = d_shrunk + (size_t)L * Dw;
            const f32 *a_rec    = e_rec    + (size_t)L * Dw;
            const f32 *c_fin    = a_rec    + (size_t)L * Dw;

            f32 *da_rec = gws;
            f32 *du0    = da_rec + (size_t)L * Dw;

            memset(da_rec, 0, (size_t)L * Dw * sizeof(f32));
            p7d_gemm_nt_bwd(a_rec, Wout, dY, da_rec, dWout, NULL, L, D, Dw);

            int c_len = Dw / 8;
            int ms[3]  = { Dw / 2, Dw / 4, Dw / 8 };
            int off[3] = { Dw / 2, Dw / 4, Dw / 8 };

            for (int t = 0; t < L; ++t) {
                const f32 *ef = e_fwd    + (size_t)t * Dw;
                const f32 *df = d_fwd    + (size_t)t * Dw;
                const f32 *ds = d_shrunk + (size_t)t * Dw;
                const f32 *er = e_rec    + (size_t)t * Dw;
                const f32 *cf = c_fin    + (size_t)t * c_len;

                f32 da[512], dds_all[512], de[512], do_v[512], dd[512];
                memcpy(da, da_rec + (size_t)t * Dw, (size_t)Dw * sizeof(f32));

                /* Reverse of Inverse Lifting (scales 0 -> 1 -> 2) */
                for (int s = 0; s < 3; ++s) {
                    int n = ms[s], o = off[s];
                    f32 p0 = P[3 * s + 0], p1 = P[3 * s + 1], p2 = P[3 * s + 2];
                    f32 u_0 = U[3 * s + 0], u_1 = U[3 * s + 1], u_2 = U[3 * s + 2];
                    const f32 *er_s = er + o, *ds_s = ds + o;
                    f32 *dds_s = dds_all + o;
                    for (int i = 0; i < n; ++i) {
                        de[i]   = da[2 * i];
                        do_v[i] = da[2 * i + 1];
                        dds_s[i] = do_v[i];
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        f32 g = do_v[i];
                        dP[3 * s + 0] += g * er_s[im1];
                        dP[3 * s + 1] += g * er_s[i];
                        dP[3 * s + 2] += g * er_s[ip1];
                        de[im1] += p0 * g;
                        de[i]   += p1 * g;
                        de[ip1] += p2 * g;
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        f32 g = de[i];
                        da[i] = g;
                        dU[3 * s + 0] -= g * ds_s[im1];
                        dU[3 * s + 1] -= g * ds_s[i];
                        dU[3 * s + 2] -= g * ds_s[ip1];
                        dds_s[im1] -= u_0 * g;
                        dds_s[i]   -= u_1 * g;
                        dds_s[ip1] -= u_2 * g;
                    }
                }

                /* Shrinkage & coarse gain backward */
                for (int i = 0; i < c_len; ++i) {
                    dtau[i] += da[i] * cf[i];
                    da[i]    = da[i] * tau[i];
                }
                for (int s = 0; s < 3; ++s) {
                    int n = ms[s], o = off[s];
                    for (int i = 0; i < n; ++i) {
                        f32 th = softplus_f32(tau[o + i]);
                        f32 dsu, dsth;
                        smooth_shrink_deriv(df[o + i], th, &dsu, &dsth);
                        f32 g = dds_all[o + i];
                        dtau[o + i]  += g * dsth * sig_f32(tau[o + i]);
                        dds_all[o + i] = g * dsu;
                    }
                }

                /* Reverse of Forward Lifting (scales 2 -> 1 -> 0) */
                for (int s = 2; s >= 0; --s) {
                    int n = ms[s], o = off[s];
                    f32 p0 = P[3 * s + 0], p1 = P[3 * s + 1], p2 = P[3 * s + 2];
                    f32 u_0 = U[3 * s + 0], u_1 = U[3 * s + 1], u_2 = U[3 * s + 2];
                    const f32 *es = ef + o, *ds_f = df + o;
                    for (int i = 0; i < n; ++i) {
                        de[i] = da[i];
                        dd[i] = dds_all[o + i];
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        f32 g = da[i];
                        dU[3 * s + 0] += g * ds_f[im1];
                        dU[3 * s + 1] += g * ds_f[i];
                        dU[3 * s + 2] += g * ds_f[ip1];
                        dd[im1] += u_0 * g;
                        dd[i]   += u_1 * g;
                        dd[ip1] += u_2 * g;
                    }
                    for (int i = 0; i < n; ++i) {
                        int im1 = (i == 0) ? (n - 1) : (i - 1);
                        int ip1 = (i + 1 == n) ? 0 : (i + 1);
                        f32 g = dd[i];
                        do_v[i] = g;
                        dP[3 * s + 0] -= g * es[im1];
                        dP[3 * s + 1] -= g * es[i];
                        dP[3 * s + 2] -= g * es[ip1];
                        de[im1] -= p0 * g;
                        de[i]   -= p1 * g;
                        de[ip1] -= p2 * g;
                    }
                    for (int i = 0; i < n; ++i) {
                        da[2 * i]     = de[i];
                        da[2 * i + 1] = do_v[i];
                    }
                }
                memcpy(du0 + (size_t)t * Dw, da, (size_t)Dw * sizeof(f32));
            }
            p7d_gemm_nt_bwd(X, Win, du0, dX, dWin, dbin, L, Dw, D);
            break;
        }

        /* 8. Wave 1B F7: Fast WHT + Stable Rational Pade [2/2] */
        case P7D_FFN_F7_PADE_SPECTRAL: {
            int wblk = (K > 0) ? K : D;
            int Kch = M, Ms = Kch * wblk;
            const f32 *Win  = params;
            const f32 *Wout = Win  + (size_t)Ms * D;
            const f32 *a0   = Wout + (size_t)D * Ms;
            const f32 *a1   = a0 + Ms;
            const f32 *a2   = a1 + Ms;
            const f32 *b1   = a2 + Ms;
            const f32 *b2   = b1 + Ms;

            f32 *dWin  = d_params;
            f32 *dWout = dWin  + (size_t)Ms * D;
            f32 *da0   = dWout + (size_t)D * Ms;
            f32 *da1   = da0 + Ms;
            f32 *da2   = da1 + Ms;
            f32 *db1   = da2 + Ms;
            f32 *db2   = db1 + Ms;

            const f32 *U_hat = ws;
            const f32 *H     = U_hat + (size_t)L * Ms;

            f32 *dH = gws;
            f32 *dU = dH + (size_t)L * Ms;

            memset(dH, 0, (size_t)L * Ms * sizeof(f32));
            p7d_gemm_nt_bwd(H, Wout, dY, dH, dWout, NULL, L, D, Ms);

            for (int t = 0; t < L; ++t) {
                f32 *dht = dH + (size_t)t * Ms;
                f32 *dut = dU + (size_t)t * Ms;
                const f32 *ut = U_hat + (size_t)t * Ms;
                for (int c = 0; c < Kch; ++c) wht_ortho_inplace(dht + (size_t)c * wblk, wblk);
                for (int j = 0; j < Ms; ++j) {
                    f32 u = ut[j], u2 = u * u, u4 = u2 * u2;
                    f32 p1 = softplus_f32(b1[j]), p2 = softplus_f32(b2[j]);
                    f32 num = a0[j] + a1[j] * u + a2[j] * u2;
                    f32 den = (f32)1.0 + p1 * u2 + p2 * u4;
                    f32 inv_d = (f32)1.0 / den;
                    f32 h_val = num * inv_d;
                    f32 g = dht[j];
                    f32 dnum = g * inv_d;
                    f32 dden = -g * h_val * inv_d;
                    da0[j] += dnum;
                    da1[j] += dnum * u;
                    da2[j] += dnum * u2;
                    db1[j] += dden * u2 * sig_f32(b1[j]);
                    db2[j] += dden * u4 * sig_f32(b2[j]);
                    dut[j]  = dnum * (a1[j] + (f32)2.0 * a2[j] * u)
                            + dden * ((f32)2.0 * p1 * u + (f32)4.0 * p2 * u2 * u);
                }
                for (int c = 0; c < Kch; ++c) wht_ortho_inplace(dut + (size_t)c * wblk, wblk);
            }
            p7d_gemm_nt_bwd(X, Win, dU, dX, dWin, NULL, L, Ms, D);
            break;
        }

        /* 9. Wave 1B F8: Grouped Potts Spin-Glass Attractor */
        case P7D_FFN_F8_POTTS_ATTRACTOR: {
            int G = M, Q = K, N = G * Q, RJ = cfg.aux1;
            const f32 *Win  = params;
            const f32 *bin  = Win  + (size_t)N * D;
            const f32 *B    = bin  + N;
            const f32 *beta = B    + (size_t)RJ * N;
            const f32 *gam  = beta + N;
            const f32 *Wout = gam  + G;

            f32 *dWin  = d_params;
            f32 *dbin  = dWin  + (size_t)N * D;
            f32 *dB    = dbin  + N;
            f32 *dbeta = dB    + (size_t)RJ * N;
            f32 *dgam  = dbeta + N;
            f32 *dWout = dgam  + G;

            const f32 *F     = ws;
            const f32 *S1    = F     + (size_t)L * N;
            const f32 *E2    = S1    + (size_t)L * N;
            const f32 *S2    = E2    + (size_t)L * N;
            const f32 *M_lat = S2    + (size_t)L * N;

            f32 *dS2    = gws;
            f32 *dE2    = dS2 + (size_t)L * N;
            f32 *dS1    = dE2 + (size_t)L * N;
            f32 *dF     = dS1 + (size_t)L * N;
            f32 *dM_lat = dF  + (size_t)L * N;

            memset(dS2, 0, (size_t)L * N * sizeof(f32));
            p7d_gemm_nt_bwd(S2, Wout, dY, dS2, dWout, NULL, L, D, N);

            f32 g_val[128], g_sig[128];
            for (int g = 0; g < G; ++g) {
                g_val[g] = softplus_f32(gam[g]) + (f32)0.25;
                g_sig[g] = sig_f32(gam[g]);
            }

            /* Step 2 softmax backward */
            for (int t = 0; t < L; ++t) {
                const f32 *s2t  = S2  + (size_t)t * N;
                const f32 *e2t  = E2  + (size_t)t * N;
                const f32 *ds2t = dS2 + (size_t)t * N;
                f32 *de2t       = dE2 + (size_t)t * N;
                f32 *dft        = dF  + (size_t)t * N;
                for (int g = 0; g < G; ++g) {
                    f32 gv = g_val[g], gs = g_sig[g];
                    const f32 *sg = s2t + g * Q, *eg = e2t + g * Q, *dsg = ds2t + g * Q;
                    f32 *deg = de2t + g * Q, *dfg = dft + g * Q;
                    f32 dot = (f32)0.0;
                    for (int q = 0; q < Q; ++q) dot += sg[q] * dsg[q];
                    f32 dg_acc = (f32)0.0;
                    for (int q = 0; q < Q; ++q) {
                        f32 dz = sg[q] * (dsg[q] - dot);
                        dg_acc += dz * eg[q];
                        f32 de = gv * dz;
                        deg[q] = de;
                        dfg[q] = de;
                    }
                    dgam[g] += dg_acc * gs;
                }
            }

            /* Lateral coupling backward */
            for (int t = 0; t < L; ++t) {
                const f32 *s1t  = S1    + (size_t)t * N;
                const f32 *mt   = M_lat + (size_t)t * RJ;
                const f32 *de2t = dE2   + (size_t)t * N;
                f32 *ds1t       = dS1   + (size_t)t * N;
                f32 *dmt        = dM_lat + (size_t)t * RJ;
                for (int i = 0; i < N; ++i) {
                    f32 b_val = softplus_f32(beta[i]);
                    ds1t[i]   = -b_val * de2t[i];
                    dbeta[i] += (-s1t[i] * de2t[i]) * sig_f32(beta[i]);
                }
                for (int r = 0; r < RJ; ++r) {
                    const f32 *br = B  + (size_t)r * N;
                    f32 *dbr      = dB + (size_t)r * N;
                    f32 mr = mt[r], acc = (f32)0.0;
                    for (int i = 0; i < N; ++i) {
                        f32 g = de2t[i];
                        acc    += g * br[i];
                        dbr[i] += mr * g;
                    }
                    dmt[r] = acc;
                }
            }
            p7d_gemm_nt_bwd(S1, B, dM_lat, dS1, dB, NULL, L, RJ, N);

            /* Step 1 softmax backward */
            for (int t = 0; t < L; ++t) {
                const f32 *s1t  = S1  + (size_t)t * N;
                const f32 *ft   = F   + (size_t)t * N;
                const f32 *ds1t = dS1 + (size_t)t * N;
                f32 *dft        = dF  + (size_t)t * N;
                for (int g = 0; g < G; ++g) {
                    f32 gv = g_val[g], gs = g_sig[g];
                    const f32 *sg = s1t + g * Q, *fg = ft + g * Q, *dsg = ds1t + g * Q;
                    f32 *dfg = dft + g * Q;
                    f32 dot = (f32)0.0;
                    for (int q = 0; q < Q; ++q) dot += sg[q] * dsg[q];
                    f32 dg_acc = (f32)0.0;
                    for (int q = 0; q < Q; ++q) {
                        f32 dz = sg[q] * (dsg[q] - dot);
                        dg_acc += dz * fg[q];
                        dfg[q] += gv * dz;
                    }
                    dgam[g] += dg_acc * gs;
                }
            }
            p7d_gemm_nt_bwd(X, Win, dF, dX, dWin, dbin, L, N, D);
            break;
        }

        /* 10. Wave 1B F9: 2-Step Bounded Reaction-Diffusion Ginzburg-Landau PDE */
        case P7D_FFN_F9_GINZBURG_LANDAU: {
            const f32 *Win   = params;
            const f32 *bin   = Win   + (size_t)M * D;
            const f32 *Wout  = bin   + M;
            const f32 *kap_r = Wout  + (size_t)D * M;
            const f32 *a_r   = kap_r + M;
            const f32 *b_r   = a_r   + M;
            const f32 *c_drv = b_r   + M;

            f32 *dWin   = d_params;
            f32 *dbin   = dWin   + (size_t)M * D;
            f32 *dWout  = dbin   + M;
            f32 *dkap_r = dWout  + (size_t)D * M;
            f32 *da_r   = dkap_r + M;
            f32 *db_r   = da_r   + M;
            f32 *dc_drv = db_r   + M;

            const f32 *u0 = ws;
            const f32 *u1 = u0 + (size_t)L * M;
            const f32 *u2 = u1 + (size_t)L * M;

            f32 *du2 = gws;
            f32 *du1 = du2 + (size_t)L * M;
            f32 *du0 = du1 + (size_t)L * M;

            memset(du2, 0, (size_t)L * M * sizeof(f32));
            p7d_gemm_nt_bwd(u2, Wout, dY, du2, dWout, NULL, L, D, M);

            f32 kap[512], dkap_d[512], a_v[512], da_d[512], b_v[512], db_d[512];
            for (int i = 0; i < M; ++i) {
                f32 sk = sig_f32(kap_r[i]);
                kap[i]    = (f32)0.25 * sk;
                dkap_d[i] = (f32)0.25 * sk * ((f32)1.0 - sk);
                f32 ta = tanhf(a_r[i]);
                a_v[i] = (f32)2.0 * ta;
                da_d[i] = (f32)2.0 * ((f32)1.0 - ta * ta);
                b_v[i] = softplus_f32(b_r[i]);
                db_d[i] = sig_f32(b_r[i]);
            }
            const f32 dt = (f32)0.35, eta = (f32)0.25;

            for (int t = 0; t < L; ++t) {
                const f32 *p0  = u0  + (size_t)t * M;
                const f32 *p1  = u1  + (size_t)t * M;
                const f32 *g2  = du2 + (size_t)t * M;
                f32 *g1        = du1 + (size_t)t * M;
                f32 *g0        = du0 + (size_t)t * M;

                memset(g1, 0, (size_t)M * sizeof(f32));
                memset(g0, 0, (size_t)M * sizeof(f32));

                /* Backward Step 1: u1 -> u2 */
                for (int i = 0; i < M; ++i) {
                    int im1 = (i == 0) ? (M - 1) : (i - 1);
                    int ip1 = (i + 1 == M) ? 0 : (i + 1);
                    f32 u = p1[i], u2v = u * u, den = (f32)1.0 + eta * u2v;
                    f32 lap = p1[im1] - (f32)2.0 * u + p1[ip1];
                    f32 cub = (u * u2v) / den;
                    f32 dcub = (u2v * ((f32)3.0 + eta * u2v)) / (den * den);
                    f32 g = g2[i], gdt = g * dt;
                    dkap_r[i] += gdt * lap * dkap_d[i];
                    da_r[i]   += gdt * u   * da_d[i];
                    db_r[i]   -= gdt * cub * db_d[i];
                    dc_drv[i] += gdt * p0[i];
                    g0[i]     += gdt * c_drv[i];
                    g1[i]     += g + gdt * (-(f32)2.0 * kap[i] + a_v[i] - b_v[i] * dcub);
                    g1[im1]   += gdt * kap[i];
                    g1[ip1]   += gdt * kap[i];
                }
                /* Backward Step 0: u0 -> u1 */
                for (int i = 0; i < M; ++i) {
                    int im1 = (i == 0) ? (M - 1) : (i - 1);
                    int ip1 = (i + 1 == M) ? 0 : (i + 1);
                    f32 u = p0[i], u2v = u * u, den = (f32)1.0 + eta * u2v;
                    f32 lap = p0[im1] - (f32)2.0 * u + p0[ip1];
                    f32 cub = (u * u2v) / den;
                    f32 dcub = (u2v * ((f32)3.0 + eta * u2v)) / (den * den);
                    f32 g = g1[i], gdt = g * dt;
                    dkap_r[i] += gdt * lap * dkap_d[i];
                    da_r[i]   += gdt * u   * da_d[i];
                    db_r[i]   -= gdt * cub * db_d[i];
                    dc_drv[i] += gdt * p0[i];
                    g0[i]     += g + gdt * (-(f32)2.0 * kap[i] + a_v[i] - b_v[i] * dcub + c_drv[i]);
                    g0[im1]   += gdt * kap[i];
                    g0[ip1]   += gdt * kap[i];
                }
            }
            p7d_gemm_nt_bwd(X, Win, du0, dX, dWin, dbin, L, M, D);
            break;
        }

        /* 11. Wave 1B F10: Tropical Polynomial Network */
        case P7D_FFN_F10_TROPICAL_POLY: {
            const f32 *A    = params;
            const f32 *B    = A + (size_t)M * D;
            const f32 *Wout = B + (size_t)M * D;
            f32 *dA    = d_params;
            f32 *dB    = dA + (size_t)M * D;
            f32 *dWout = dB + (size_t)M * D;
            f32 tau = (f32)cfg.tau;

            const f32 *H      = ws;
            const f32 *mx_a   = H      + (size_t)L * M;
            const f32 *invs_a = mx_a   + (size_t)L * M;
            const f32 *mx_b   = invs_a + (size_t)L * M;
            const f32 *invs_b = mx_b   + (size_t)L * M;

            f32 *dH = gws;
            memset(dH, 0, (size_t)L * M * sizeof(f32));
            p7d_gemm_nt_bwd(H, Wout, dY, dH, dWout, NULL, L, D, M);

            if (tau > (f32)0.0) {
                f32 inv_tau = (f32)1.0 / tau;
                for (int t = 0; t < L; ++t) {
                    const f32 *xt = X + (size_t)t * D;
                    f32 *dxt = dX + (size_t)t * D;
                    for (int m = 0; m < M; ++m) {
                        size_t idx = (size_t)t * M + m;
                        f32 g = dH[idx];
                        f32 ma = mx_a[idx], isa = invs_a[idx];
                        f32 mb = mx_b[idx], isb = invs_b[idx];
                        const f32 *am = A + (size_t)m * D, *bm = B + (size_t)m * D;
                        f32 *dam = dA + (size_t)m * D, *dbm = dB + (size_t)m * D;
                        for (int j = 0; j < D; ++j) {
                            f32 wa = expf((am[j] + xt[j] - ma) * inv_tau) * isa;
                            f32 wb = expf((bm[j] + xt[j] - mb) * inv_tau) * isb;
                            dam[j] += g * wa;
                            dbm[j] -= g * wb;
                            dxt[j] += g * (wa - wb);
                        }
                    }
                }
            } else {
                for (int t = 0; t < L; ++t) {
                    f32 *dxt = dX + (size_t)t * D;
                    for (int m = 0; m < M; ++m) {
                        size_t idx = (size_t)t * M + m;
                        f32 g = dH[idx];
                        int ja = (int)(mx_a[idx] + (f32)0.5);
                        int jb = (int)(mx_b[idx] + (f32)0.5);
                        dA[(size_t)m * D + ja] += g;
                        dB[(size_t)m * D + jb] -= g;
                        dxt[ja] += g;
                        dxt[jb] -= g;
                    }
                }
            }
            break;
        }

        /* 12. Wave 1B F11: Block-Wise 8D Clifford Cl(3,0) */
        case P7D_FFN_F11_CLIFFORD_CL3: {
            int G = M, N = 8 * G;
            const f32 *WL   = params;
            const f32 *WR   = WL + (size_t)N * D;
            const f32 *bR   = WR + (size_t)N * D;
            const f32 *Wout = bR + N;

            f32 *dWL   = d_params;
            f32 *dWR   = dWL + (size_t)N * D;
            f32 *dbR   = dWR + (size_t)N * D;
            f32 *dWout = dbR + N;

            const f32 *L_pre = ws;
            const f32 *psi   = L_pre + (size_t)L * N;
            const f32 *R_pre = psi   + (size_t)L * N;
            const f32 *phi   = R_pre + (size_t)L * N;
            const f32 *H     = phi   + (size_t)L * N;
            const f32 *inv_r = H     + (size_t)L * N;

            f32 *dH     = gws;
            f32 *dL_pre = dH     + (size_t)L * N;
            f32 *dR_pre = dL_pre + (size_t)L * N;

            memset(dH, 0, (size_t)L * N * sizeof(f32));
            p7d_gemm_nt_bwd(H, Wout, dY, dH, dWout, NULL, L, D, N);

            for (int t = 0; t < L; ++t) {
                const f32 *psit = psi   + (size_t)t * N;
                const f32 *rpt  = R_pre + (size_t)t * N;
                const f32 *phit = phi   + (size_t)t * N;
                const f32 *dht  = dH    + (size_t)t * N;
                const f32 *irt  = inv_r + (size_t)t * G;
                f32 *dlpt       = dL_pre + (size_t)t * N;
                f32 *drpt       = dR_pre + (size_t)t * N;

                for (int g = 0; g < G; ++g) {
                    const f32 *ps = psit + g * 8;
                    const f32 *rp = rpt  + g * 8;
                    const f32 *ph = phit + g * 8;
                    const f32 *dhg = dht + g * 8;
                    f32 *dlp = dlpt + g * 8;
                    f32 *drp = drpt + g * 8;
                    f32 dpsi[8] = {0}, dphi[8] = {0};

                    for (int p = 0; p < 8; ++p) {
                        for (int q = 0; q < 8; ++q) {
                            f32 s = (f32)CL3_SIGN[p][q] * dhg[CL3_IDX[p][q]];
                            dpsi[p] += s * ph[q];
                            dphi[q] += s * ps[p];
                        }
                    }
                    f32 ir = irt[g], dot = (f32)0.0;
                    for (int p = 0; p < 8; ++p) dot += dpsi[p] * ps[p];
                    f32 c = dot * (f32)0.125;
                    for (int p = 0; p < 8; ++p) {
                        dlp[p] = ir * (dpsi[p] - ps[p] * c);
                        drp[p] = dphi[p] * dsilu_f32(rp[p]);
                    }
                }
            }
            p7d_gemm_nt_bwd(X, WL, dL_pre, dX, dWL, NULL, L, N, D);
            p7d_gemm_nt_bwd(X, WR, dR_pre, dX, dWR, dbR,  L, N, D);
            break;
        }

        default:
            break;
    }
}
