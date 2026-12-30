#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Phase 8 Systems Benchmark: Custom AVX-512 C11 Kernels for KHL-v3 + RSLN
 *
 * Kernels verified & benchmarked:
 *   1. Register-blocked AVX-512 FP32 GEMV (8x16) & GEMM fwd/bwd (8x32)
 *      + Symmetric Row-Wise INT8 GEMV (Q8)
 *      + Nibble-Packed Block-32 INT4 GEMV (Q4_0, FP16 scales via F16C)
 *   2. Register-resident AVX-512 Fused (S_t, P_t) KHL-v3 Step (d=16, 2.0 KB/head)
 *      (single-token decode & multi-token L=512 sequence scan)
 *   3. AVX-512 Rational Soft-L1 Norm (RSLN / N2: zero sqrt) vs AVX-512 RMSNorm (N0)
 *   4. End-to-end L=512 autoregressive CPU decode (1T & 4T) for:
 *      - 1M  KHL-v3 (V=2048, D=128, H=8,  L=3, D_ff=256)
 *      - 10M KHL-v3 (V=8192, D=384, H=24, L=6, D_ff=768)
 *      - 10M KHL-v3 50%-FFN (V=8192, D=384, H=24, L=6, D_ff=384)
 * ============================================================================ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *alloc64(size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes + 63u) & ~63u;
    if (sz == 0) sz = 64u;
    if (posix_memalign(&ptr, 64, sz) != 0) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        abort();
    }
    memset(ptr, 0, sz);
    return ptr;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rand_uniform(uint64_t *s) {
    return (float)((xorshift64(s) >> 11) * (1.0 / 9007199254740992.0));
}

static void fill_rand(float *a, size_t n, uint64_t *s, float scale) {
    for (size_t i = 0; i < n; ++i) {
        float u = rand_uniform(s) * 2.0f - 1.0f;
        float v = rand_uniform(s) * 2.0f - 1.0f;
        a[i] = (u + v) * 0.5f * scale;
    }
}

static inline float sig_f(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

static inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

static void vec_error_stats(const float *ref, const float *got, size_t n,
                            double *out_max_abs, double *out_rel_l2) {
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double ad = fabs(d);
        if (ad > max_abs) max_abs = ad;
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    *out_max_abs = max_abs;
    *out_rel_l2 = sqrt(num / (den + 1e-30));
}

/* ============================================================================
 * 0. Exact Reference Baselines (verbatim from p7d_ffn_kernels.c & p8n_engine.c)
 * ============================================================================ */

static void p7d_gemm_nt_fwd_ref(const float *restrict X, const float *restrict W,
                                const float *restrict b, float *restrict Y,
                                int T, int M, int K, int nth) {
    int use_omp = (nth > 1) && ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) num_threads(nth) if(use_omp)
    for (int m = 0; m < M; ++m) {
        const float *w_row = W + (size_t)m * K;
        float bias = b ? b[m] : 0.0f;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const float *x0 = X + (size_t)(t + 0) * K;
            const float *x1 = X + (size_t)(t + 1) * K;
            const float *x2 = X + (size_t)(t + 2) * K;
            const float *x3 = X + (size_t)(t + 3) * K;
            float a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int k = 0; k < K; ++k) {
                float wk = w_row[k];
                a0 += x0[k] * wk; a1 += x1[k] * wk;
                a2 += x2[k] * wk; a3 += x3[k] * wk;
            }
            Y[(size_t)(t + 0) * M + m] = a0;
            Y[(size_t)(t + 1) * M + m] = a1;
            Y[(size_t)(t + 2) * M + m] = a2;
            Y[(size_t)(t + 3) * M + m] = a3;
        }
        for (; t < T; ++t) {
            const float *xt = X + (size_t)t * K;
            float acc = bias;
            for (int k = 0; k < K; ++k) acc += xt[k] * w_row[k];
            Y[(size_t)t * M + m] = acc;
        }
    }
}

static void p7d_gemm_nt_bwd_ref(const float *restrict X, const float *restrict W,
                                const float *restrict dY, float *restrict dX,
                                float *restrict dW, float *restrict db,
                                int T, int M, int K, int nth) {
    int use_omp = (nth > 1) && ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) num_threads(nth) if(use_omp)
    for (int m = 0; m < M; ++m) {
        float *dw_row = dW + (size_t)m * K;
        float bs = 0.0f;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            float g0 = dY[(size_t)(t + 0) * M + m];
            float g1 = dY[(size_t)(t + 1) * M + m];
            float g2 = dY[(size_t)(t + 2) * M + m];
            float g3 = dY[(size_t)(t + 3) * M + m];
            bs += g0 + g1 + g2 + g3;
            const float *x0 = X + (size_t)(t + 0) * K;
            const float *x1 = X + (size_t)(t + 1) * K;
            const float *x2 = X + (size_t)(t + 2) * K;
            const float *x3 = X + (size_t)(t + 3) * K;
            for (int k = 0; k < K; ++k)
                dw_row[k] += g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        }
        for (; t < T; ++t) {
            float g = dY[(size_t)t * M + m];
            bs += g;
            const float *xt = X + (size_t)t * K;
            for (int k = 0; k < K; ++k) dw_row[k] += g * xt[k];
        }
        if (db) db[m] += bs;
    }
    int n_blk = (T + 3) / 4;
    #pragma omp parallel for schedule(static) num_threads(nth) if(use_omp)
    for (int blk = 0; blk < n_blk; ++blk) {
        int t0 = blk * 4;
        if (t0 + 3 < T) {
            float *dx0 = dX + (size_t)(t0 + 0) * K, *dx1 = dX + (size_t)(t0 + 1) * K;
            float *dx2 = dX + (size_t)(t0 + 2) * K, *dx3 = dX + (size_t)(t0 + 3) * K;
            const float *dy0 = dY + (size_t)(t0 + 0) * M, *dy1 = dY + (size_t)(t0 + 1) * M;
            const float *dy2 = dY + (size_t)(t0 + 2) * M, *dy3 = dY + (size_t)(t0 + 3) * M;
            for (int m = 0; m < M; ++m) {
                float g0 = dy0[m], g1 = dy1[m], g2 = dy2[m], g3 = dy3[m];
                const float *w_row = W + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    float wk = w_row[k];
                    dx0[k] += g0 * wk; dx1[k] += g1 * wk;
                    dx2[k] += g2 * wk; dx3[k] += g3 * wk;
                }
            }
        } else {
            for (int t = t0; t < T; ++t) {
                float *dxt = dX + (size_t)t * K;
                const float *dyt = dY + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    float g = dyt[m];
                    const float *w_row = W + (size_t)m * K;
                    for (int k = 0; k < K; ++k) dxt[k] += g * w_row[k];
                }
            }
        }
    }
}

static void khl_step_scalar_ref(float *S, float *P,
                                const float *q, const float *k, const float *v,
                                float lt, float wt, float gt, float tt,
                                float *o_out) {
    const int d = 16;
    float Pt[16 * 16], Sm[16 * 16], Pm[16 * 16];
    float u[16], p[16], qS[16], z[16];

    float alpha = 0.0f;
    for (int i = 0; i < d; ++i) {
        float ua = 0.0f, pa = 0.0f;
        for (int j = 0; j < d; ++j) {
            float ptv = lt * P[i * d + j] + ((i == j) ? (1.0f - lt) : 0.0f);
            Pt[i * d + j] = ptv;
            ua += ptv * k[j];
            pa += S[i * d + j] * k[j];
        }
        u[i] = ua;
        p[i] = pa;
        alpha += k[i] * ua;
    }
    float sdv = 1.0f + wt * alpha;
    float et = wt / sdv;
    for (int i = 0; i < d; ++i) {
        float eet = (v[i] - gt * p[i]) * et;
        float uet = u[i] * et;
        float qsa = 0.0f, za = 0.0f;
        for (int j = 0; j < d; ++j) {
            float smv = gt * S[i * d + j] + eet * u[j];
            float pmv = Pt[i * d + j] - uet * u[j];
            Sm[i * d + j] = smv;
            Pm[i * d + j] = pmv;
            qsa += smv * k[j];
            za += pmv * k[j];
        }
        qS[i] = qsa;
        z[i] = za;
    }
    float zeta = 0.0f;
    for (int i = 0; i < d; ++i) zeta += k[i] * z[i];
    float t2z = tt * tt * zeta;
    for (int i = 0; i < d; ++i) {
        float oa = 0.0f;
        for (int j = 0; j < d; ++j) {
            float scv = Sm[i * d + j] - tt * qS[i] * k[j];
            S[i * d + j] = scv;
            P[i * d + j] = Pm[i * d + j] - tt * (z[i] * k[j] + k[i] * z[j]) + t2z * k[i] * k[j];
            oa += scv * q[j];
        }
        o_out[i] = oa;
    }
}

static void rmsnorm_scalar_ref(const float *x, const float *g, float *y, int D) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float ir = 1.0f / sqrtf(ss / (float)D + 1e-5f);
    for (int i = 0; i < D; ++i) y[i] = x[i] * ir * g[i];
}

static void rsln_scalar_ref(const float *x, float g, float delta, float *y, int D) {
    float sa = 0.0f;
    for (int i = 0; i < D; ++i) sa += fabsf(x[i]);
    float sc = g / (delta + sa / (float)D);
    for (int i = 0; i < D; ++i) y[i] = x[i] * sc;
}

/* ============================================================================
 * 1. KERNEL 1: AVX-512 FP32 GEMV (8x16), GEMM fwd/bwd (8x32), Q8, Q4_0
 * ============================================================================ */

static void gemv_fp32_avx512_range(const float *restrict x, const float *restrict W,
                                   const float *restrict b, float *restrict y,
                                   int m_start, int m_end, int K) {
    int m = m_start;
    int k16 = K & ~15;
    __mmask16 kmask = (K & 15) ? (uint16_t)((1u << (K & 15)) - 1u) : 0u;

    for (; m + 7 < m_end; m += 8) {
        const float *w0 = W + (size_t)(m + 0) * K;
        const float *w1 = W + (size_t)(m + 1) * K;
        const float *w2 = W + (size_t)(m + 2) * K;
        const float *w3 = W + (size_t)(m + 3) * K;
        const float *w4 = W + (size_t)(m + 4) * K;
        const float *w5 = W + (size_t)(m + 5) * K;
        const float *w6 = W + (size_t)(m + 6) * K;
        const float *w7 = W + (size_t)(m + 7) * K;

        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
        __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();

        for (int k = 0; k < k16; k += 16) {
            __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0 + k), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1 + k), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w2 + k), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w3 + k), a3);
            a4 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w4 + k), a4);
            a5 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w5 + k), a5);
            a6 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w6 + k), a6);
            a7 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w7 + k), a7);
        }
        if (kmask) {
            __m512 vx = _mm512_maskz_loadu_ps(kmask, x + k16);
            a0 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w0 + k16), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w1 + k16), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w2 + k16), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w3 + k16), a3);
            a4 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w4 + k16), a4);
            a5 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w5 + k16), a5);
            a6 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w6 + k16), a6);
            a7 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w7 + k16), a7);
        }
        y[m + 0] = _mm512_reduce_add_ps(a0) + (b ? b[m + 0] : 0.0f);
        y[m + 1] = _mm512_reduce_add_ps(a1) + (b ? b[m + 1] : 0.0f);
        y[m + 2] = _mm512_reduce_add_ps(a2) + (b ? b[m + 2] : 0.0f);
        y[m + 3] = _mm512_reduce_add_ps(a3) + (b ? b[m + 3] : 0.0f);
        y[m + 4] = _mm512_reduce_add_ps(a4) + (b ? b[m + 4] : 0.0f);
        y[m + 5] = _mm512_reduce_add_ps(a5) + (b ? b[m + 5] : 0.0f);
        y[m + 6] = _mm512_reduce_add_ps(a6) + (b ? b[m + 6] : 0.0f);
        y[m + 7] = _mm512_reduce_add_ps(a7) + (b ? b[m + 7] : 0.0f);
    }
    for (; m + 3 < m_end; m += 4) {
        const float *w0 = W + (size_t)(m + 0) * K;
        const float *w1 = W + (size_t)(m + 1) * K;
        const float *w2 = W + (size_t)(m + 2) * K;
        const float *w3 = W + (size_t)(m + 3) * K;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (int k = 0; k < k16; k += 16) {
            __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0 + k), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1 + k), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w2 + k), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w3 + k), a3);
        }
        if (kmask) {
            __m512 vx = _mm512_maskz_loadu_ps(kmask, x + k16);
            a0 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w0 + k16), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w1 + k16), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w2 + k16), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(kmask, w3 + k16), a3);
        }
        y[m + 0] = _mm512_reduce_add_ps(a0) + (b ? b[m + 0] : 0.0f);
        y[m + 1] = _mm512_reduce_add_ps(a1) + (b ? b[m + 1] : 0.0f);
        y[m + 2] = _mm512_reduce_add_ps(a2) + (b ? b[m + 2] : 0.0f);
        y[m + 3] = _mm512_reduce_add_ps(a3) + (b ? b[m + 3] : 0.0f);
    }
    for (; m < m_end; ++m) {
        const float *w0 = W + (size_t)m * K;
        __m512 a0 = _mm512_setzero_ps();
        for (int k = 0; k < k16; k += 16)
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + k), _mm512_loadu_ps(w0 + k), a0);
        if (kmask)
            a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(kmask, x + k16),
                                 _mm512_maskz_loadu_ps(kmask, w0 + k16), a0);
        y[m] = _mm512_reduce_add_ps(a0) + (b ? b[m] : 0.0f);
    }
}

static void gemv_fp32_avx512(const float *restrict x, const float *restrict W,
                             const float *restrict b, float *restrict y,
                             int M, int K, int nth) {
    if (nth <= 1 || (size_t)M * (size_t)K < 16384ULL) {
        gemv_fp32_avx512_range(x, W, b, y, 0, M, K);
        return;
    }
    int n_blk = (M + 7) / 8;
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (int blk = 0; blk < n_blk; ++blk) {
        int ms = blk * 8;
        int me = ms + 8;
        if (me > M) me = M;
        gemv_fp32_avx512_range(x, W, b, y, ms, me, K);
    }
}

/* --- Quantized INT8 Symmetric Row-Wise (Q8) --- */
typedef struct {
    int M, K;
    int8_t *qs;   /* [M * K] */
    float *scale; /* [M] */
} Q8Mat;

static Q8Mat q8_quantize(const float *W, int M, int K) {
    Q8Mat q;
    q.M = M; q.K = K;
    q.qs = (int8_t *)alloc64((size_t)M * (size_t)K);
    q.scale = (float *)alloc64((size_t)M * sizeof(float));
    for (int m = 0; m < M; ++m) {
        const float *row = W + (size_t)m * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = fabsf(row[k]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        q.scale[m] = sc;
        int8_t *dst = q.qs + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            int v = (int)lrintf(row[k] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[k] = (int8_t)v;
        }
    }
    return q;
}

static void q8_free(Q8Mat *q) {
    free(q->qs); free(q->scale);
    memset(q, 0, sizeof(*q));
}

static void gemv_q8_avx512_range(const float *restrict x, const Q8Mat *Q,
                                 const float *restrict b, float *restrict y,
                                 int m_start, int m_end) {
    const int K = Q->K;
    int m = m_start;
    for (; m + 7 < m_end; m += 8) {
        const int8_t *w0 = Q->qs + (size_t)(m + 0) * K;
        const int8_t *w1 = Q->qs + (size_t)(m + 1) * K;
        const int8_t *w2 = Q->qs + (size_t)(m + 2) * K;
        const int8_t *w3 = Q->qs + (size_t)(m + 3) * K;
        const int8_t *w4 = Q->qs + (size_t)(m + 4) * K;
        const int8_t *w5 = Q->qs + (size_t)(m + 5) * K;
        const int8_t *w6 = Q->qs + (size_t)(m + 6) * K;
        const int8_t *w7 = Q->qs + (size_t)(m + 7) * K;

        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
        __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();

        for (int k = 0; k < K; k += 16) {
            __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w0 + k)))), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w1 + k)))), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w2 + k)))), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w3 + k)))), a3);
            a4 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w4 + k)))), a4);
            a5 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w5 + k)))), a5);
            a6 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w6 + k)))), a6);
            a7 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w7 + k)))), a7);
        }
        y[m + 0] = _mm512_reduce_add_ps(a0) * Q->scale[m + 0] + (b ? b[m + 0] : 0.0f);
        y[m + 1] = _mm512_reduce_add_ps(a1) * Q->scale[m + 1] + (b ? b[m + 1] : 0.0f);
        y[m + 2] = _mm512_reduce_add_ps(a2) * Q->scale[m + 2] + (b ? b[m + 2] : 0.0f);
        y[m + 3] = _mm512_reduce_add_ps(a3) * Q->scale[m + 3] + (b ? b[m + 3] : 0.0f);
        y[m + 4] = _mm512_reduce_add_ps(a4) * Q->scale[m + 4] + (b ? b[m + 4] : 0.0f);
        y[m + 5] = _mm512_reduce_add_ps(a5) * Q->scale[m + 5] + (b ? b[m + 5] : 0.0f);
        y[m + 6] = _mm512_reduce_add_ps(a6) * Q->scale[m + 6] + (b ? b[m + 6] : 0.0f);
        y[m + 7] = _mm512_reduce_add_ps(a7) * Q->scale[m + 7] + (b ? b[m + 7] : 0.0f);
    }
    for (; m < m_end; ++m) {
        const int8_t *w0 = Q->qs + (size_t)m * K;
        __m512 a0 = _mm512_setzero_ps();
        for (int k = 0; k < K; k += 16) {
            __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w0 + k)))), a0);
        }
        y[m] = _mm512_reduce_add_ps(a0) * Q->scale[m] + (b ? b[m] : 0.0f);
    }
}

static void gemv_q8_avx512(const float *restrict x, const Q8Mat *Q,
                           const float *restrict b, float *restrict y, int nth) {
    if (nth <= 1 || (size_t)Q->M * (size_t)Q->K < 16384ULL) {
        gemv_q8_avx512_range(x, Q, b, y, 0, Q->M);
        return;
    }
    int n_blk = (Q->M + 7) / 8;
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (int blk = 0; blk < n_blk; ++blk) {
        int ms = blk * 8;
        int me = ms + 8;
        if (me > Q->M) me = Q->M;
        gemv_q8_avx512_range(x, Q, b, y, ms, me);
    }
}

/* --- Quantized INT4 Nibble-Packed Block-32 (Q4_0, FP16 scales via F16C) --- */
/* Storage: 18 bytes / 32 weights = 0.5625 B/param (4.5 bits/param) */
typedef struct {
    int M, K, nb; /* nb = K / 32 */
    uint8_t *qs;      /* [M * (K / 2)] */
    uint16_t *scales; /* [M * nb] FP16 */
} Q4Mat;

static Q4Mat q4_quantize(const float *W, int M, int K) {
    Q4Mat q;
    q.M = M; q.K = K; q.nb = K / 32;
    q.qs = (uint8_t *)alloc64((size_t)M * (size_t)(K / 2));
    q.scales = (uint16_t *)alloc64((size_t)M * (size_t)q.nb * sizeof(uint16_t));
    for (int m = 0; m < M; ++m) {
        const float *row = W + (size_t)m * K;
        uint8_t *qrow = q.qs + (size_t)m * (size_t)(K / 2);
        uint16_t *srow = q.scales + (size_t)m * (size_t)q.nb;
        for (int b = 0; b < q.nb; ++b) {
            const float *blk = row + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(blk[j]);
                if (a > amax) amax = a;
            }
            float d = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
            uint16_t dh = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
            srow[b] = dh;
            float d_eff = _cvtsh_ss(dh);
            float inv = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;
            uint8_t *dst = qrow + b * 16;
            for (int j = 0; j < 16; ++j) {
                int qlo = (int)lrintf(blk[j] * inv) + 8;
                int qhi = (int)lrintf(blk[j + 16] * inv) + 8;
                if (qlo < 0) qlo = 0; else if (qlo > 15) qlo = 15;
                if (qhi < 0) qhi = 0; else if (qhi > 15) qhi = 15;
                dst[j] = (uint8_t)(qlo | (qhi << 4));
            }
        }
    }
    return q;
}

static void q4_free(Q4Mat *q) {
    free(q->qs); free(q->scales);
    memset(q, 0, sizeof(*q));
}

#define Q4_ROW_ACC(r, a_var, qptr, sptr) do { \
    __m128i raw_ = _mm_loadu_si128((const __m128i *)((qptr) + b * 16)); \
    __m128i lo8_ = _mm_and_si128(raw_, v0f); \
    __m128i hi8_ = _mm_and_si128(_mm_srli_epi16(raw_, 4), v0f); \
    __m512 wlo_ = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo8_), v8)); \
    __m512 whi_ = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi8_), v8)); \
    __m512 vs_ = _mm512_set1_ps(_cvtsh_ss((sptr)[b])); \
    __m512 prod_ = _mm512_fmadd_ps(vx_lo, wlo_, _mm512_mul_ps(vx_hi, whi_)); \
    (a_var) = _mm512_fmadd_ps(vs_, prod_, (a_var)); \
} while (0)

static void gemv_q4_avx512_range(const float *restrict x, const Q4Mat *Q,
                                 const float *restrict b_vec, float *restrict y,
                                 int m_start, int m_end) {
    const int nb = Q->nb;
    const size_t qstride = (size_t)(Q->K / 2);
    const __m128i v0f = _mm_set1_epi8(0x0F);
    const __m512i v8 = _mm512_set1_epi32(8);

    int m = m_start;
    for (; m + 7 < m_end; m += 8) {
        const uint8_t *q0 = Q->qs + (size_t)(m + 0) * qstride;
        const uint8_t *q1 = Q->qs + (size_t)(m + 1) * qstride;
        const uint8_t *q2 = Q->qs + (size_t)(m + 2) * qstride;
        const uint8_t *q3 = Q->qs + (size_t)(m + 3) * qstride;
        const uint8_t *q4 = Q->qs + (size_t)(m + 4) * qstride;
        const uint8_t *q5 = Q->qs + (size_t)(m + 5) * qstride;
        const uint8_t *q6 = Q->qs + (size_t)(m + 6) * qstride;
        const uint8_t *q7 = Q->qs + (size_t)(m + 7) * qstride;

        const uint16_t *s0 = Q->scales + (size_t)(m + 0) * nb;
        const uint16_t *s1 = Q->scales + (size_t)(m + 1) * nb;
        const uint16_t *s2 = Q->scales + (size_t)(m + 2) * nb;
        const uint16_t *s3 = Q->scales + (size_t)(m + 3) * nb;
        const uint16_t *s4 = Q->scales + (size_t)(m + 4) * nb;
        const uint16_t *s5 = Q->scales + (size_t)(m + 5) * nb;
        const uint16_t *s6 = Q->scales + (size_t)(m + 6) * nb;
        const uint16_t *s7 = Q->scales + (size_t)(m + 7) * nb;

        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
        __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            __m512 vx_lo = _mm512_loadu_ps(x + b * 32);
            __m512 vx_hi = _mm512_loadu_ps(x + b * 32 + 16);
            Q4_ROW_ACC(0, a0, q0, s0);
            Q4_ROW_ACC(1, a1, q1, s1);
            Q4_ROW_ACC(2, a2, q2, s2);
            Q4_ROW_ACC(3, a3, q3, s3);
            Q4_ROW_ACC(4, a4, q4, s4);
            Q4_ROW_ACC(5, a5, q5, s5);
            Q4_ROW_ACC(6, a6, q6, s6);
            Q4_ROW_ACC(7, a7, q7, s7);
        }
        y[m + 0] = _mm512_reduce_add_ps(a0) + (b_vec ? b_vec[m + 0] : 0.0f);
        y[m + 1] = _mm512_reduce_add_ps(a1) + (b_vec ? b_vec[m + 1] : 0.0f);
        y[m + 2] = _mm512_reduce_add_ps(a2) + (b_vec ? b_vec[m + 2] : 0.0f);
        y[m + 3] = _mm512_reduce_add_ps(a3) + (b_vec ? b_vec[m + 3] : 0.0f);
        y[m + 4] = _mm512_reduce_add_ps(a4) + (b_vec ? b_vec[m + 4] : 0.0f);
        y[m + 5] = _mm512_reduce_add_ps(a5) + (b_vec ? b_vec[m + 5] : 0.0f);
        y[m + 6] = _mm512_reduce_add_ps(a6) + (b_vec ? b_vec[m + 6] : 0.0f);
        y[m + 7] = _mm512_reduce_add_ps(a7) + (b_vec ? b_vec[m + 7] : 0.0f);
    }
    for (; m < m_end; ++m) {
        const uint8_t *q0 = Q->qs + (size_t)m * qstride;
        const uint16_t *s0 = Q->scales + (size_t)m * nb;
        __m512 a0 = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m512 vx_lo = _mm512_loadu_ps(x + b * 32);
            __m512 vx_hi = _mm512_loadu_ps(x + b * 32 + 16);
            Q4_ROW_ACC(0, a0, q0, s0);
        }
        y[m] = _mm512_reduce_add_ps(a0) + (b_vec ? b_vec[m] : 0.0f);
    }
}
#undef Q4_ROW_ACC

static void gemv_q4_avx512(const float *restrict x, const Q4Mat *Q,
                           const float *restrict b_vec, float *restrict y, int nth) {
    if (nth <= 1 || (size_t)Q->M * (size_t)Q->K < 16384ULL) {
        gemv_q4_avx512_range(x, Q, b_vec, y, 0, Q->M);
        return;
    }
    int n_blk = (Q->M + 7) / 8;
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (int blk = 0; blk < n_blk; ++blk) {
        int ms = blk * 8;
        int me = ms + 8;
        if (me > Q->M) me = Q->M;
        gemv_q4_avx512_range(x, Q, b_vec, y, ms, me);
    }
}

/* --- Register-Blocked AVX-512 FP32 GEMM (8x32 Outer-Product Micro-Kernel) --- */

static void khl_gemm_nt_fwd_avx512(const float *restrict X, const float *restrict W,
                                   const float *restrict b, float *restrict Y,
                                   int T, int M, int K, int nth) {
    enum { KC = 128 };
    int n_mblk = (M + 31) / 32;
    int use_omp = (nth > 1) && ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);

    #pragma omp parallel for schedule(static) num_threads(nth) if(use_omp)
    for (int mb = 0; mb < n_mblk; ++mb) {
        int m0 = mb * 32;
        int m_rem = M - m0;
        if (m_rem > 32) m_rem = 32;
        int m_lo = m_rem > 16 ? 16 : m_rem;
        int m_hi = m_rem > 16 ? (m_rem - 16) : 0;
        __mmask16 mask_lo = (m_lo == 16) ? 0xFFFFu : (uint16_t)((1u << m_lo) - 1u);
        __mmask16 mask_hi = (m_hi == 16) ? 0xFFFFu : (m_hi ? (uint16_t)((1u << m_hi) - 1u) : 0u);

        __attribute__((aligned(64))) float Bp[KC * 32];

        for (int k0 = 0; k0 < K; k0 += KC) {
            int k_blk = K - k0;
            if (k_blk > KC) k_blk = KC;

            /* Pack W[m0..m0+m_rem-1, k0..k0+k_blk-1] transposed into L1-resident Bp[k_blk x 32] */
            for (int kk = 0; kk < k_blk; ++kk) {
                float *dst = Bp + kk * 32;
                for (int j = 0; j < m_rem; ++j) {
                    dst[j] = W[(size_t)(m0 + j) * K + (k0 + kk)];
                }
                for (int j = m_rem; j < 32; ++j) dst[j] = 0.0f;
            }

            __m512 vb0 = b ? _mm512_maskz_loadu_ps(mask_lo, b + m0) : _mm512_setzero_ps();
            __m512 vb1 = (b && mask_hi) ? _mm512_maskz_loadu_ps(mask_hi, b + m0 + 16) : _mm512_setzero_ps();

            int t = 0;
            for (; t + 7 < T; t += 8) {
                __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                if (k0 == 0) {
                    c00 = vb0; c01 = vb1; c10 = vb0; c11 = vb1;
                    c20 = vb0; c21 = vb1; c30 = vb0; c31 = vb1;
                    c40 = vb0; c41 = vb1; c50 = vb0; c51 = vb1;
                    c60 = vb0; c61 = vb1; c70 = vb0; c71 = vb1;
                } else {
                    c00 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 0) * M + m0);
                    c10 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 1) * M + m0);
                    c20 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 2) * M + m0);
                    c30 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 3) * M + m0);
                    c40 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 4) * M + m0);
                    c50 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 5) * M + m0);
                    c60 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 6) * M + m0);
                    c70 = _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)(t + 7) * M + m0);
                    if (mask_hi) {
                        c01 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 0) * M + m0 + 16);
                        c11 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 1) * M + m0 + 16);
                        c21 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 2) * M + m0 + 16);
                        c31 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 3) * M + m0 + 16);
                        c41 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 4) * M + m0 + 16);
                        c51 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 5) * M + m0 + 16);
                        c61 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 6) * M + m0 + 16);
                        c71 = _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)(t + 7) * M + m0 + 16);
                    } else {
                        c01 = c11 = c21 = c31 = c41 = c51 = c61 = c71 = _mm512_setzero_ps();
                    }
                }

                const float *x0 = X + (size_t)(t + 0) * K + k0;
                const float *x1 = X + (size_t)(t + 1) * K + k0;
                const float *x2 = X + (size_t)(t + 2) * K + k0;
                const float *x3 = X + (size_t)(t + 3) * K + k0;
                const float *x4 = X + (size_t)(t + 4) * K + k0;
                const float *x5 = X + (size_t)(t + 5) * K + k0;
                const float *x6 = X + (size_t)(t + 6) * K + k0;
                const float *x7 = X + (size_t)(t + 7) * K + k0;

                for (int kk = 0; kk < k_blk; ++kk) {
                    __m512 bw0 = _mm512_load_ps(Bp + kk * 32);
                    __m512 bw1 = _mm512_load_ps(Bp + kk * 32 + 16);
                    __m512 vx;
                    vx = _mm512_set1_ps(x0[kk]); c00 = _mm512_fmadd_ps(vx, bw0, c00); c01 = _mm512_fmadd_ps(vx, bw1, c01);
                    vx = _mm512_set1_ps(x1[kk]); c10 = _mm512_fmadd_ps(vx, bw0, c10); c11 = _mm512_fmadd_ps(vx, bw1, c11);
                    vx = _mm512_set1_ps(x2[kk]); c20 = _mm512_fmadd_ps(vx, bw0, c20); c21 = _mm512_fmadd_ps(vx, bw1, c21);
                    vx = _mm512_set1_ps(x3[kk]); c30 = _mm512_fmadd_ps(vx, bw0, c30); c31 = _mm512_fmadd_ps(vx, bw1, c31);
                    vx = _mm512_set1_ps(x4[kk]); c40 = _mm512_fmadd_ps(vx, bw0, c40); c41 = _mm512_fmadd_ps(vx, bw1, c41);
                    vx = _mm512_set1_ps(x5[kk]); c50 = _mm512_fmadd_ps(vx, bw0, c50); c51 = _mm512_fmadd_ps(vx, bw1, c51);
                    vx = _mm512_set1_ps(x6[kk]); c60 = _mm512_fmadd_ps(vx, bw0, c60); c61 = _mm512_fmadd_ps(vx, bw1, c61);
                    vx = _mm512_set1_ps(x7[kk]); c70 = _mm512_fmadd_ps(vx, bw0, c70); c71 = _mm512_fmadd_ps(vx, bw1, c71);
                }

                _mm512_mask_storeu_ps(Y + (size_t)(t + 0) * M + m0, mask_lo, c00);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 1) * M + m0, mask_lo, c10);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 2) * M + m0, mask_lo, c20);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 3) * M + m0, mask_lo, c30);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 4) * M + m0, mask_lo, c40);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 5) * M + m0, mask_lo, c50);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 6) * M + m0, mask_lo, c60);
                _mm512_mask_storeu_ps(Y + (size_t)(t + 7) * M + m0, mask_lo, c70);
                if (mask_hi) {
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 0) * M + m0 + 16, mask_hi, c01);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 1) * M + m0 + 16, mask_hi, c11);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 2) * M + m0 + 16, mask_hi, c21);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 3) * M + m0 + 16, mask_hi, c31);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 4) * M + m0 + 16, mask_hi, c41);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 5) * M + m0 + 16, mask_hi, c51);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 6) * M + m0 + 16, mask_hi, c61);
                    _mm512_mask_storeu_ps(Y + (size_t)(t + 7) * M + m0 + 16, mask_hi, c71);
                }
            }
            for (; t < T; ++t) {
                __m512 c0 = (k0 == 0) ? vb0 : _mm512_maskz_loadu_ps(mask_lo, Y + (size_t)t * M + m0);
                __m512 c1 = (k0 == 0) ? vb1 : (mask_hi ? _mm512_maskz_loadu_ps(mask_hi, Y + (size_t)t * M + m0 + 16) : _mm512_setzero_ps());
                const float *xt = X + (size_t)t * K + k0;
                for (int kk = 0; kk < k_blk; ++kk) {
                    __m512 vx = _mm512_set1_ps(xt[kk]);
                    c0 = _mm512_fmadd_ps(vx, _mm512_load_ps(Bp + kk * 32), c0);
                    c1 = _mm512_fmadd_ps(vx, _mm512_load_ps(Bp + kk * 32 + 16), c1);
                }
                _mm512_mask_storeu_ps(Y + (size_t)t * M + m0, mask_lo, c0);
                if (mask_hi) _mm512_mask_storeu_ps(Y + (size_t)t * M + m0 + 16, mask_hi, c1);
            }
        }
    }
}

static void khl_gemm_nt_bwd_avx512(const float *restrict X, const float *restrict W,
                                   const float *restrict dY, float *restrict dX,
                                   float *restrict dW, float *restrict db,
                                   int T, int M, int K, int nth) {
    int use_omp = (nth > 1) && ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    int n_mblk = (M + 7) / 8;
    int n_tblk = (T + 7) / 8;

    #pragma omp parallel num_threads(nth) if(use_omp)
    {
        /* Part 1: dW[M x K] += dY^T * X, db[M] += sum_t dY (8x32 FMA micro-kernel) */
        #pragma omp for schedule(static)
        for (int mb = 0; mb < n_mblk; ++mb) {
            int m0 = mb * 8;
            int m_rem = M - m0;
            if (m_rem > 8) m_rem = 8;

            if (db) {
                for (int r = 0; r < m_rem; ++r) {
                    float bs = 0.0f;
                    for (int t = 0; t < T; ++t) bs += dY[(size_t)t * M + (m0 + r)];
                    db[m0 + r] += bs;
                }
            }

            if (m_rem == 8) {
                for (int k0 = 0; k0 < K; k0 += 32) {
                    int k_rem = K - k0;
                    if (k_rem > 32) k_rem = 32;
                    int k_lo = k_rem > 16 ? 16 : k_rem;
                    int k_hi = k_rem > 16 ? (k_rem - 16) : 0;
                    __mmask16 ml = (k_lo == 16) ? 0xFFFFu : (uint16_t)((1u << k_lo) - 1u);
                    __mmask16 mh = (k_hi == 16) ? 0xFFFFu : (k_hi ? (uint16_t)((1u << k_hi) - 1u) : 0u);

                    __m512 c00 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 0) * K + k0);
                    __m512 c10 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 1) * K + k0);
                    __m512 c20 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 2) * K + k0);
                    __m512 c30 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 3) * K + k0);
                    __m512 c40 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 4) * K + k0);
                    __m512 c50 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 5) * K + k0);
                    __m512 c60 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 6) * K + k0);
                    __m512 c70 = _mm512_maskz_loadu_ps(ml, dW + (size_t)(m0 + 7) * K + k0);

                    __m512 c01 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 0) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c11 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 1) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c21 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 2) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c31 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 3) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c41 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 4) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c51 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 5) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c61 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 6) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c71 = mh ? _mm512_maskz_loadu_ps(mh, dW + (size_t)(m0 + 7) * K + k0 + 16) : _mm512_setzero_ps();

                    for (int t = 0; t < T; ++t) {
                        const float *dy = dY + (size_t)t * M + m0;
                        __m512 x0 = _mm512_maskz_loadu_ps(ml, X + (size_t)t * K + k0);
                        __m512 x1 = mh ? _mm512_maskz_loadu_ps(mh, X + (size_t)t * K + k0 + 16) : _mm512_setzero_ps();
                        __m512 g;
                        g = _mm512_set1_ps(dy[0]); c00 = _mm512_fmadd_ps(g, x0, c00); c01 = _mm512_fmadd_ps(g, x1, c01);
                        g = _mm512_set1_ps(dy[1]); c10 = _mm512_fmadd_ps(g, x0, c10); c11 = _mm512_fmadd_ps(g, x1, c11);
                        g = _mm512_set1_ps(dy[2]); c20 = _mm512_fmadd_ps(g, x0, c20); c21 = _mm512_fmadd_ps(g, x1, c21);
                        g = _mm512_set1_ps(dy[3]); c30 = _mm512_fmadd_ps(g, x0, c30); c31 = _mm512_fmadd_ps(g, x1, c31);
                        g = _mm512_set1_ps(dy[4]); c40 = _mm512_fmadd_ps(g, x0, c40); c41 = _mm512_fmadd_ps(g, x1, c41);
                        g = _mm512_set1_ps(dy[5]); c50 = _mm512_fmadd_ps(g, x0, c50); c51 = _mm512_fmadd_ps(g, x1, c51);
                        g = _mm512_set1_ps(dy[6]); c60 = _mm512_fmadd_ps(g, x0, c60); c61 = _mm512_fmadd_ps(g, x1, c61);
                        g = _mm512_set1_ps(dy[7]); c70 = _mm512_fmadd_ps(g, x0, c70); c71 = _mm512_fmadd_ps(g, x1, c71);
                    }

                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 0) * K + k0, ml, c00);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 1) * K + k0, ml, c10);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 2) * K + k0, ml, c20);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 3) * K + k0, ml, c30);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 4) * K + k0, ml, c40);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 5) * K + k0, ml, c50);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 6) * K + k0, ml, c60);
                    _mm512_mask_storeu_ps(dW + (size_t)(m0 + 7) * K + k0, ml, c70);
                    if (mh) {
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 0) * K + k0 + 16, mh, c01);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 1) * K + k0 + 16, mh, c11);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 2) * K + k0 + 16, mh, c21);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 3) * K + k0 + 16, mh, c31);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 4) * K + k0 + 16, mh, c41);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 5) * K + k0 + 16, mh, c51);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 6) * K + k0 + 16, mh, c61);
                        _mm512_mask_storeu_ps(dW + (size_t)(m0 + 7) * K + k0 + 16, mh, c71);
                    }
                }
            } else {
                for (int r = 0; r < m_rem; ++r) {
                    float *dw_r = dW + (size_t)(m0 + r) * K;
                    for (int t = 0; t < T; ++t) {
                        float g = dY[(size_t)t * M + (m0 + r)];
                        const float *xt = X + (size_t)t * K;
                        for (int k = 0; k < K; ++k) dw_r[k] += g * xt[k];
                    }
                }
            }
        }

        /* Part 2: dX[T x K] += dY * W (8x32 FMA micro-kernel) */
        #pragma omp for schedule(static)
        for (int tb = 0; tb < n_tblk; ++tb) {
            int t0 = tb * 8;
            int t_rem = T - t0;
            if (t_rem > 8) t_rem = 8;

            if (t_rem == 8) {
                for (int k0 = 0; k0 < K; k0 += 32) {
                    int k_rem = K - k0;
                    if (k_rem > 32) k_rem = 32;
                    int k_lo = k_rem > 16 ? 16 : k_rem;
                    int k_hi = k_rem > 16 ? (k_rem - 16) : 0;
                    __mmask16 ml = (k_lo == 16) ? 0xFFFFu : (uint16_t)((1u << k_lo) - 1u);
                    __mmask16 mh = (k_hi == 16) ? 0xFFFFu : (k_hi ? (uint16_t)((1u << k_hi) - 1u) : 0u);

                    __m512 c00 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 0) * K + k0);
                    __m512 c10 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 1) * K + k0);
                    __m512 c20 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 2) * K + k0);
                    __m512 c30 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 3) * K + k0);
                    __m512 c40 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 4) * K + k0);
                    __m512 c50 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 5) * K + k0);
                    __m512 c60 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 6) * K + k0);
                    __m512 c70 = _mm512_maskz_loadu_ps(ml, dX + (size_t)(t0 + 7) * K + k0);

                    __m512 c01 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 0) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c11 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 1) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c21 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 2) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c31 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 3) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c41 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 4) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c51 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 5) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c61 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 6) * K + k0 + 16) : _mm512_setzero_ps();
                    __m512 c71 = mh ? _mm512_maskz_loadu_ps(mh, dX + (size_t)(t0 + 7) * K + k0 + 16) : _mm512_setzero_ps();

                    const float *dy0 = dY + (size_t)(t0 + 0) * M;
                    const float *dy1 = dY + (size_t)(t0 + 1) * M;
                    const float *dy2 = dY + (size_t)(t0 + 2) * M;
                    const float *dy3 = dY + (size_t)(t0 + 3) * M;
                    const float *dy4 = dY + (size_t)(t0 + 4) * M;
                    const float *dy5 = dY + (size_t)(t0 + 5) * M;
                    const float *dy6 = dY + (size_t)(t0 + 6) * M;
                    const float *dy7 = dY + (size_t)(t0 + 7) * M;

                    for (int m = 0; m < M; ++m) {
                        __m512 w0 = _mm512_maskz_loadu_ps(ml, W + (size_t)m * K + k0);
                        __m512 w1 = mh ? _mm512_maskz_loadu_ps(mh, W + (size_t)m * K + k0 + 16) : _mm512_setzero_ps();
                        __m512 g;
                        g = _mm512_set1_ps(dy0[m]); c00 = _mm512_fmadd_ps(g, w0, c00); c01 = _mm512_fmadd_ps(g, w1, c01);
                        g = _mm512_set1_ps(dy1[m]); c10 = _mm512_fmadd_ps(g, w0, c10); c11 = _mm512_fmadd_ps(g, w1, c11);
                        g = _mm512_set1_ps(dy2[m]); c20 = _mm512_fmadd_ps(g, w0, c20); c21 = _mm512_fmadd_ps(g, w1, c21);
                        g = _mm512_set1_ps(dy3[m]); c30 = _mm512_fmadd_ps(g, w0, c30); c31 = _mm512_fmadd_ps(g, w1, c31);
                        g = _mm512_set1_ps(dy4[m]); c40 = _mm512_fmadd_ps(g, w0, c40); c41 = _mm512_fmadd_ps(g, w1, c41);
                        g = _mm512_set1_ps(dy5[m]); c50 = _mm512_fmadd_ps(g, w0, c50); c51 = _mm512_fmadd_ps(g, w1, c51);
                        g = _mm512_set1_ps(dy6[m]); c60 = _mm512_fmadd_ps(g, w0, c60); c61 = _mm512_fmadd_ps(g, w1, c61);
                        g = _mm512_set1_ps(dy7[m]); c70 = _mm512_fmadd_ps(g, w0, c70); c71 = _mm512_fmadd_ps(g, w1, c71);
                    }

                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 0) * K + k0, ml, c00);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 1) * K + k0, ml, c10);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 2) * K + k0, ml, c20);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 3) * K + k0, ml, c30);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 4) * K + k0, ml, c40);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 5) * K + k0, ml, c50);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 6) * K + k0, ml, c60);
                    _mm512_mask_storeu_ps(dX + (size_t)(t0 + 7) * K + k0, ml, c70);
                    if (mh) {
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 0) * K + k0 + 16, mh, c01);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 1) * K + k0 + 16, mh, c11);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 2) * K + k0 + 16, mh, c21);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 3) * K + k0 + 16, mh, c31);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 4) * K + k0 + 16, mh, c41);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 5) * K + k0 + 16, mh, c51);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 6) * K + k0 + 16, mh, c61);
                        _mm512_mask_storeu_ps(dX + (size_t)(t0 + 7) * K + k0 + 16, mh, c71);
                    }
                }
            } else {
                for (int r = 0; r < t_rem; ++r) {
                    float *dxt = dX + (size_t)(t0 + r) * K;
                    const float *dyt = dY + (size_t)(t0 + r) * M;
                    for (int m = 0; m < M; ++m) {
                        float g = dyt[m];
                        const float *w_row = W + (size_t)m * K;
                        for (int k = 0; k < K; ++k) dxt[k] += g * w_row[k];
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * 2. KERNEL 2: Register-Resident AVX-512 Fused (S_t, P_t) KHL-v3 Step (d=16)
 *
 * State layout (2.0 KB/head, 64-byte aligned):
 *   P_rows[16][16]: symmetric P_t (row j == col j), fits in 16 ZMM registers!
 *   S_cols[16][16]: column-major S_t (vec j holds column j: S[:, j]), fits in 16 ZMMs!
 *
 * Key algebraic decoupling:
 *   Phase A updates P in 16 ZMMs (0 spills, 0 horizontal matvec reductions!) -> outputs u, eta.
 *   Phase B updates S in 16 ZMMs (0 spills, 0 horizontal matvec reductions!) -> outputs o = S'q.
 * ============================================================================ */

static void khl_step_avx512_d16(float *restrict S_cols, float *restrict P_rows,
                                const float *restrict q, const float *restrict k,
                                const float *restrict v,
                                float lt, float wt, float gt, float tt,
                                float *restrict o_out) {
    __m512 vk = _mm512_loadu_ps(k);
    __m512 vlt = _mm512_set1_ps(lt);
    __m512 v1mlt = _mm512_set1_ps(1.0f - lt);

    /* --- Phase A: P_t in 16 ZMM registers --- */
    __m512 p[16];
    for (int j = 0; j < 16; ++j) {
        __m512 pj = _mm512_mul_ps(vlt, _mm512_load_ps(P_rows + j * 16));
        p[j] = _mm512_mask_add_ps(pj, (__mmask16)(1u << j), pj, v1mlt);
    }

    /* u = P_tilde * k (using symmetry: col j == row j -> 16 vertical FMAs!) */
    __m512 vu = _mm512_mul_ps(_mm512_set1_ps(k[0]), p[0]);
    for (int j = 1; j < 16; ++j) {
        vu = _mm512_fmadd_ps(_mm512_set1_ps(k[j]), p[j], vu);
    }
    float alpha = _mm512_reduce_add_ps(_mm512_mul_ps(vk, vu));
    float eta = wt / (1.0f + wt * alpha);

    __attribute__((aligned(64))) float u_arr[16];
    _mm512_store_ps(u_arr, vu);

    /* Pm = P_tilde - eta * u * u^T */
    for (int j = 0; j < 16; ++j) {
        p[j] = _mm512_fnmadd_ps(_mm512_set1_ps(u_arr[j] * eta), vu, p[j]);
    }

    /* z = Pm * k (16 vertical FMAs!) */
    __m512 vz = _mm512_mul_ps(_mm512_set1_ps(k[0]), p[0]);
    for (int j = 1; j < 16; ++j) {
        vz = _mm512_fmadd_ps(_mm512_set1_ps(k[j]), p[j], vz);
    }
    float zeta = _mm512_reduce_add_ps(_mm512_mul_ps(vk, vz));
    float t2z = tt * tt * zeta;

    __attribute__((aligned(64))) float z_arr[16];
    _mm512_store_ps(z_arr, vz);

    /* P' = Pm - tt*(z k^T + k z^T) + t2z * k k^T */
    for (int j = 0; j < 16; ++j) {
        __m512 pj = _mm512_fnmadd_ps(_mm512_set1_ps(tt * k[j]), vz, p[j]);
        pj = _mm512_fmadd_ps(_mm512_set1_ps(t2z * k[j] - tt * z_arr[j]), vk, pj);
        _mm512_store_ps(P_rows + j * 16, pj);
    }

    /* --- Phase B: S_t (column-major) in 16 ZMM registers --- */
    __m512 s[16];
    for (int j = 0; j < 16; ++j) {
        s[j] = _mm512_load_ps(S_cols + j * 16);
    }

    /* p_vec = S * k = sum_j k[j] * S[:, j] (16 vertical FMAs!) */
    __m512 vp = _mm512_mul_ps(_mm512_set1_ps(k[0]), s[0]);
    for (int j = 1; j < 16; ++j) {
        vp = _mm512_fmadd_ps(_mm512_set1_ps(k[j]), s[j], vp);
    }

    __m512 vgt = _mm512_set1_ps(gt);
    __m512 vv = _mm512_loadu_ps(v);
    __m512 ve_eta = _mm512_mul_ps(_mm512_fnmadd_ps(vgt, vp, vv), _mm512_set1_ps(eta));

    /* Sm[:, j] = gt * S[:, j] + u[j] * e_eta, and qS = Sm * k simultaneously */
    __m512 vqs = _mm512_setzero_ps();
    for (int j = 0; j < 16; ++j) {
        s[j] = _mm512_fmadd_ps(_mm512_set1_ps(u_arr[j]), ve_eta, _mm512_mul_ps(vgt, s[j]));
        vqs = _mm512_fmadd_ps(_mm512_set1_ps(k[j]), s[j], vqs);
    }

    /* S'[:, j] = Sm[:, j] - (tt * k[j]) * qS, and o = S' * q simultaneously */
    __m512 vo = _mm512_setzero_ps();
    for (int j = 0; j < 16; ++j) {
        s[j] = _mm512_fnmadd_ps(_mm512_set1_ps(tt * k[j]), vqs, s[j]);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(q[j]), s[j], vo);
        _mm512_store_ps(S_cols + j * 16, s[j]);
    }
    _mm512_storeu_ps(o_out, vo);
}

/* Sequence-level L-token fused scan: P stays in ZMM0..15 across ALL L steps,
 * then S stays in ZMM0..15 across ALL L steps (ZERO S/P memory traffic inside t loop!) */
static void khl_seq_avx512_d16(float *restrict S_cols, float *restrict P_rows,
                               const float *restrict Q, const float *restrict K,
                               const float *restrict V,
                               const float *restrict lam, const float *restrict wg,
                               const float *restrict gam, const float *restrict tau,
                               float *restrict O, int L, int stride_v, int stride_g) {
    __attribute__((aligned(64))) float u_hist[512 * 16];
    float eta_hist[512];

    /* Pass 1: P_t held in 16 ZMM registers across all L tokens */
    __m512 p[16];
    for (int j = 0; j < 16; ++j) p[j] = _mm512_load_ps(P_rows + j * 16);

    for (int t = 0; t < L; ++t) {
        const float *kt = K + (size_t)t * stride_v;
        float lt = lam[(size_t)t * stride_g];
        float wt = wg[(size_t)t * stride_g];
        float tt = tau[(size_t)t * stride_g];
        __m512 vk = _mm512_loadu_ps(kt);
        __m512 vlt = _mm512_set1_ps(lt);
        __m512 v1mlt = _mm512_set1_ps(1.0f - lt);

        __m512 vu = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            __m512 pj = _mm512_mul_ps(vlt, p[j]);
            p[j] = _mm512_mask_add_ps(pj, (__mmask16)(1u << j), pj, v1mlt);
            vu = _mm512_fmadd_ps(_mm512_set1_ps(kt[j]), p[j], vu);
        }
        float alpha = _mm512_reduce_add_ps(_mm512_mul_ps(vk, vu));
        float eta = wt / (1.0f + wt * alpha);
        eta_hist[t] = eta;
        float *ut = u_hist + (size_t)t * 16;
        _mm512_store_ps(ut, vu);

        __m512 vz = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            p[j] = _mm512_fnmadd_ps(_mm512_set1_ps(ut[j] * eta), vu, p[j]);
            vz = _mm512_fmadd_ps(_mm512_set1_ps(kt[j]), p[j], vz);
        }
        float zeta = _mm512_reduce_add_ps(_mm512_mul_ps(vk, vz));
        float t2z = tt * tt * zeta;
        __attribute__((aligned(64))) float z_arr[16];
        _mm512_store_ps(z_arr, vz);

        for (int j = 0; j < 16; ++j) {
            __m512 pj = _mm512_fnmadd_ps(_mm512_set1_ps(tt * kt[j]), vz, p[j]);
            p[j] = _mm512_fmadd_ps(_mm512_set1_ps(t2z * kt[j] - tt * z_arr[j]), vk, pj);
        }
    }
    for (int j = 0; j < 16; ++j) _mm512_store_ps(P_rows + j * 16, p[j]);

    /* Pass 2: S_t held in 16 ZMM registers across all L tokens */
    __m512 s[16];
    for (int j = 0; j < 16; ++j) s[j] = _mm512_load_ps(S_cols + j * 16);

    for (int t = 0; t < L; ++t) {
        const float *kt = K + (size_t)t * stride_v;
        const float *qt = Q + (size_t)t * stride_v;
        const float *vt = V + (size_t)t * stride_v;
        const float *ut = u_hist + (size_t)t * 16;
        float gt = gam[(size_t)t * stride_g];
        float tt = tau[(size_t)t * stride_g];
        float eta = eta_hist[t];

        __m512 vp = _mm512_mul_ps(_mm512_set1_ps(kt[0]), s[0]);
        for (int j = 1; j < 16; ++j) vp = _mm512_fmadd_ps(_mm512_set1_ps(kt[j]), s[j], vp);

        __m512 vgt = _mm512_set1_ps(gt);
        __m512 ve_eta = _mm512_mul_ps(_mm512_fnmadd_ps(vgt, vp, _mm512_loadu_ps(vt)), _mm512_set1_ps(eta));

        __m512 vqs = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            s[j] = _mm512_fmadd_ps(_mm512_set1_ps(ut[j]), ve_eta, _mm512_mul_ps(vgt, s[j]));
            vqs = _mm512_fmadd_ps(_mm512_set1_ps(kt[j]), s[j], vqs);
        }

        __m512 vo = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            s[j] = _mm512_fnmadd_ps(_mm512_set1_ps(tt * kt[j]), vqs, s[j]);
            vo = _mm512_fmadd_ps(_mm512_set1_ps(qt[j]), s[j], vo);
        }
        _mm512_storeu_ps(O + (size_t)t * stride_v, vo);
    }
    for (int j = 0; j < 16; ++j) _mm512_store_ps(S_cols + j * 16, s[j]);
}

/* ============================================================================
 * 3. KERNEL 3: AVX-512 Rational Soft-L1 Norm (RSLN / N2) vs AVX-512 RMSNorm (N0)
 * ============================================================================ */

static inline void rsln_avx512_fwd(const float *restrict x, float g, float delta,
                                   float *restrict y, int D) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    if (D == 128) {
        /* Single-pass register-resident D=128 (8 ZMM vectors!) */
        __m512 x0 = _mm512_loadu_ps(x + 0),   x1 = _mm512_loadu_ps(x + 16);
        __m512 x2 = _mm512_loadu_ps(x + 32),  x3 = _mm512_loadu_ps(x + 48);
        __m512 x4 = _mm512_loadu_ps(x + 64),  x5 = _mm512_loadu_ps(x + 80);
        __m512 x6 = _mm512_loadu_ps(x + 96),  x7 = _mm512_loadu_ps(x + 112);

        __m512 s0 = _mm512_add_ps(_mm512_andnot_ps(sign_mask, x0), _mm512_andnot_ps(sign_mask, x1));
        __m512 s1 = _mm512_add_ps(_mm512_andnot_ps(sign_mask, x2), _mm512_andnot_ps(sign_mask, x3));
        __m512 s2 = _mm512_add_ps(_mm512_andnot_ps(sign_mask, x4), _mm512_andnot_ps(sign_mask, x5));
        __m512 s3 = _mm512_add_ps(_mm512_andnot_ps(sign_mask, x6), _mm512_andnot_ps(sign_mask, x7));
        float sa = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
        __m512 vsc = _mm512_set1_ps(g / (delta + sa * (1.0f / 128.0f)));

        _mm512_storeu_ps(y + 0,   _mm512_mul_ps(x0, vsc));
        _mm512_storeu_ps(y + 16,  _mm512_mul_ps(x1, vsc));
        _mm512_storeu_ps(y + 32,  _mm512_mul_ps(x2, vsc));
        _mm512_storeu_ps(y + 48,  _mm512_mul_ps(x3, vsc));
        _mm512_storeu_ps(y + 64,  _mm512_mul_ps(x4, vsc));
        _mm512_storeu_ps(y + 80,  _mm512_mul_ps(x5, vsc));
        _mm512_storeu_ps(y + 96,  _mm512_mul_ps(x6, vsc));
        _mm512_storeu_ps(y + 112, _mm512_mul_ps(x7, vsc));
        return;
    }
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < D; i += 32) {
        s0 = _mm512_add_ps(s0, _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(x + i)));
        s1 = _mm512_add_ps(s1, _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(x + i + 16)));
    }
    for (; i < D; i += 16) {
        s0 = _mm512_add_ps(s0, _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(x + i)));
    }
    float sa = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    __m512 vsc = _mm512_set1_ps(g / (delta + sa / (float)D));
    for (i = 0; i < D; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vsc));
    }
}

static inline void rmsnorm_avx512_fwd(const float *restrict x, const float *restrict g,
                                      float *restrict y, int D) {
    if (D == 128) {
        __m512 x0 = _mm512_loadu_ps(x + 0),   x1 = _mm512_loadu_ps(x + 16);
        __m512 x2 = _mm512_loadu_ps(x + 32),  x3 = _mm512_loadu_ps(x + 48);
        __m512 x4 = _mm512_loadu_ps(x + 64),  x5 = _mm512_loadu_ps(x + 80);
        __m512 x6 = _mm512_loadu_ps(x + 96),  x7 = _mm512_loadu_ps(x + 112);

        __m512 s0 = _mm512_fmadd_ps(x0, x0, _mm512_mul_ps(x1, x1));
        __m512 s1 = _mm512_fmadd_ps(x2, x2, _mm512_mul_ps(x3, x3));
        __m512 s2 = _mm512_fmadd_ps(x4, x4, _mm512_mul_ps(x5, x5));
        __m512 s3 = _mm512_fmadd_ps(x6, x6, _mm512_mul_ps(x7, x7));
        float ss = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
        __m512 vir = _mm512_set1_ps(1.0f / sqrtf(ss * (1.0f / 128.0f) + 1e-5f));

        _mm512_storeu_ps(y + 0,   _mm512_mul_ps(_mm512_mul_ps(x0, vir), _mm512_loadu_ps(g + 0)));
        _mm512_storeu_ps(y + 16,  _mm512_mul_ps(_mm512_mul_ps(x1, vir), _mm512_loadu_ps(g + 16)));
        _mm512_storeu_ps(y + 32,  _mm512_mul_ps(_mm512_mul_ps(x2, vir), _mm512_loadu_ps(g + 32)));
        _mm512_storeu_ps(y + 48,  _mm512_mul_ps(_mm512_mul_ps(x3, vir), _mm512_loadu_ps(g + 48)));
        _mm512_storeu_ps(y + 64,  _mm512_mul_ps(_mm512_mul_ps(x4, vir), _mm512_loadu_ps(g + 64)));
        _mm512_storeu_ps(y + 80,  _mm512_mul_ps(_mm512_mul_ps(x5, vir), _mm512_loadu_ps(g + 80)));
        _mm512_storeu_ps(y + 96,  _mm512_mul_ps(_mm512_mul_ps(x6, vir), _mm512_loadu_ps(g + 96)));
        _mm512_storeu_ps(y + 112, _mm512_mul_ps(_mm512_mul_ps(x7, vir), _mm512_loadu_ps(g + 112)));
        return;
    }
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < D; i += 32) {
        __m512 a = _mm512_loadu_ps(x + i);
        __m512 b = _mm512_loadu_ps(x + i + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    for (; i < D; i += 16) {
        __m512 a = _mm512_loadu_ps(x + i);
        s0 = _mm512_fmadd_ps(a, a, s0);
    }
    float ss = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    __m512 vir = _mm512_set1_ps(1.0f / sqrtf(ss / (float)D + 1e-5f));
    for (i = 0; i < D; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vir), _mm512_loadu_ps(g + i)));
    }
}

/* ============================================================================
 * 4. End-to-End KHL-v3 Decode Model & Benchmarks (1M, 10M, 10M 50%-FFN)
 * ============================================================================ */

static void bind_within_scalar(const float *v0, const float *m, float *vo, int H) {
    for (int h = 0; h < H; ++h) {
        int base = h * 16;
        float tmp[16], ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int i = base + j, ip = base + ((j + 1 == 16) ? 0 : (j + 1));
            float val = v0[i] * (1.0f + m[i]) + v0[ip] * m[i];
            tmp[j] = val;
            ss += val * val;
        }
        float inv = 1.0f / sqrtf(ss + 1e-5f);
        for (int j = 0; j < 16; ++j) vo[base + j] = tmp[j] * inv;
    }
}

static void bind_within_avx512(const float *v0, const float *m, float *vo, int H) {
    const __m512i rot1 = _mm512_setr_epi32(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0);
    const __m512 vone = _mm512_set1_ps(1.0f);
    for (int h = 0; h < H; ++h) {
        int base = h * 16;
        __m512 vv = _mm512_loadu_ps(v0 + base);
        __m512 vm = _mm512_loadu_ps(m + base);
        __m512 vrot = _mm512_permutexvar_ps(rot1, vv);
        __m512 vt = _mm512_fmadd_ps(vv, _mm512_add_ps(vone, vm), _mm512_mul_ps(vrot, vm));
        float ss = _mm512_reduce_add_ps(_mm512_mul_ps(vt, vt));
        _mm512_storeu_ps(vo + base, _mm512_mul_ps(vt, _mm512_set1_ps(1.0f / sqrtf(ss + 1e-5f))));
    }
}

typedef struct {
    int V, D, H, n_layers, D_ff, K_sieve;
} ModelCfg;

typedef struct {
    /* FP32 weights */
    float n1_g, n1_delta, n2_g, n2_delta;
    float *W_bind;  /* [D x D] */
    float *W_qkv;   /* [3D x D] packed [Wq; Wk; Wv] */
    float *W_gates; /* [4H x D] packed [Wg1..Wg4] */
    float *b_gates; /* [4H] */
    float *Wo;      /* [D x D] */
    float *W_13;    /* [2*D_ff x D] packed [W1; W3] */
    float *W2;      /* [D x D_ff] */
    float rho_c;
    float *s_init;  /* [H] */
    float *lap_ar, *lap_ai, *lap_bs, *lap_m; /* [D/2] */

    /* Quantized Q8 */
    Q8Mat W_bind_q8, W_qkv_q8, W_gates_q8, Wo_q8, W_13_q8, W2_q8;
    /* Quantized Q4_0 */
    Q4Mat W_bind_q4, W_qkv_q4, W_gates_q4, Wo_q4, W_13_q4, W2_q4;
} DecodeLayer;

typedef struct {
    ModelCfg cfg;
    size_t total_params, block_params;
    float *emb;      /* [V x D] */
    float nf_g, nf_delta;
    float *W_head;   /* [V x D] */
    float *b_head;   /* [V] */
    Q8Mat W_head_q8;
    Q4Mat W_head_q4;
    DecodeLayer *layers;
} DecodeModel;

typedef struct {
    float *c;    /* [n_layers x D] */
    float *lr;   /* [n_layers x D/2] */
    float *li;   /* [n_layers x D/2] */
    float *S;    /* [n_layers x H x 256] (row-major for scalar, col-major for AVX-512) */
    float *P;    /* [n_layers x H x 256] */
    /* Per-step scratch */
    float *x, *xn, *m, *qkv, *q, *k, *gates, *okhl, *otot, *yseq, *h13, *hact, *yffn, *logits;
} DecodeState;

static DecodeModel model_create(ModelCfg cfg, uint64_t seed) {
    DecodeModel mod;
    memset(&mod, 0, sizeof(mod));
    mod.cfg = cfg;
    int V = cfg.V, D = cfg.D, H = cfg.H, F = cfg.D_ff, C = D / 2;
    size_t per_layer = 4 + (size_t)5 * D * D + (size_t)4 * H * D + (size_t)4 * H + (size_t)(1 + H + 3 * C) + (size_t)3 * F * D;
    mod.block_params = (size_t)cfg.n_layers * per_layer;
    mod.total_params = (size_t)V * D + mod.block_params + 2 + (size_t)V * D + (size_t)V;

    mod.emb = (float *)alloc64((size_t)V * D * sizeof(float));
    mod.W_head = (float *)alloc64((size_t)V * D * sizeof(float));
    mod.b_head = (float *)alloc64((size_t)V * sizeof(float));
    mod.layers = (DecodeLayer *)calloc((size_t)cfg.n_layers, sizeof(DecodeLayer));

    float sd = 1.0f / sqrtf((float)D);
    float sf = 1.0f / sqrtf((float)F);
    float sr = sd / sqrtf(2.0f * (float)cfg.n_layers);
    float srf = sf / sqrtf(2.0f * (float)cfg.n_layers);

    fill_rand(mod.emb, (size_t)V * D, &seed, 0.25f);
    fill_rand(mod.W_head, (size_t)V * D, &seed, sd * 0.5f);
    mod.nf_g = 1.0f;
    mod.nf_delta = softplus_f(-2.0f) + 1e-7f;

    mod.W_head_q8 = q8_quantize(mod.W_head, V, D);
    mod.W_head_q4 = q4_quantize(mod.W_head, V, D);

    for (int l = 0; l < cfg.n_layers; ++l) {
        DecodeLayer *ly = &mod.layers[l];
        ly->n1_g = 1.0f; ly->n1_delta = softplus_f(-2.0f) + 1e-7f;
        ly->n2_g = 1.0f; ly->n2_delta = softplus_f(-2.0f) + 1e-7f;
        ly->W_bind  = (float *)alloc64((size_t)D * D * sizeof(float));
        ly->W_qkv   = (float *)alloc64((size_t)3 * D * D * sizeof(float));
        ly->W_gates = (float *)alloc64((size_t)4 * H * D * sizeof(float));
        ly->b_gates = (float *)alloc64((size_t)4 * H * sizeof(float));
        ly->Wo      = (float *)alloc64((size_t)D * D * sizeof(float));
        ly->W_13    = (float *)alloc64((size_t)2 * F * D * sizeof(float));
        ly->W2      = (float *)alloc64((size_t)D * F * sizeof(float));
        ly->s_init  = (float *)alloc64((size_t)H * sizeof(float));
        ly->lap_ar  = (float *)alloc64((size_t)C * sizeof(float));
        ly->lap_ai  = (float *)alloc64((size_t)C * sizeof(float));
        ly->lap_bs  = (float *)alloc64((size_t)C * sizeof(float));
        ly->lap_m   = (float *)alloc64((size_t)C * sizeof(float));

        fill_rand(ly->W_bind,  (size_t)D * D,     &seed, sd * 0.5f);
        fill_rand(ly->W_qkv,   (size_t)3 * D * D, &seed, sd);
        fill_rand(ly->W_gates, (size_t)4 * H * D, &seed, sd * 0.5f);
        fill_rand(ly->Wo,      (size_t)D * D,     &seed, sr);
        fill_rand(ly->W_13,    (size_t)2 * F * D, &seed, sd);
        fill_rand(ly->W2,      (size_t)D * F,     &seed, srf);

        for (int h = 0; h < H; ++h) {
            ly->b_gates[0 * H + h] = 2.5f;
            ly->b_gates[1 * H + h] = 0.0f;
            ly->b_gates[2 * H + h] = 3.0f;
            ly->b_gates[3 * H + h] = 0.0f;
            ly->s_init[h] = 0.2f;
        }
        ly->rho_c = sig_f(0.0f);
        for (int ci = 0; ci < C; ++ci) {
            float frac = (float)ci / (float)(C > 1 ? C - 1 : 1);
            float la = -3.0f + 3.5f * frac;
            float lw = 0.1f + 1.2f * frac;
            float r = expf(-(softplus_f(la) + 1e-4f));
            ly->lap_ar[ci] = r * cosf(lw);
            ly->lap_ai[ci] = r * sinf(lw);
            ly->lap_bs[ci] = 1.0f - r;
            ly->lap_m[ci] = 0.25f;
        }

        ly->W_bind_q8  = q8_quantize(ly->W_bind,  D, D);
        ly->W_qkv_q8   = q8_quantize(ly->W_qkv,   3 * D, D);
        ly->W_gates_q8 = q8_quantize(ly->W_gates, 4 * H, D);
        ly->Wo_q8      = q8_quantize(ly->Wo,      D, D);
        ly->W_13_q8    = q8_quantize(ly->W_13,    2 * F, D);
        ly->W2_q8      = q8_quantize(ly->W2,      D, F);

        ly->W_bind_q4  = q4_quantize(ly->W_bind,  D, D);
        ly->W_qkv_q4   = q4_quantize(ly->W_qkv,   3 * D, D);
        ly->W_gates_q4 = q4_quantize(ly->W_gates, 4 * H, D);
        ly->Wo_q4      = q4_quantize(ly->Wo,      D, D);
        ly->W_13_q4    = q4_quantize(ly->W_13,    2 * F, D);
        ly->W2_q4      = q4_quantize(ly->W2,      D, F);
    }
    return mod;
}

static void model_free(DecodeModel *mod) {
    free(mod->emb); free(mod->W_head); free(mod->b_head);
    q8_free(&mod->W_head_q8); q4_free(&mod->W_head_q4);
    for (int l = 0; l < mod->cfg.n_layers; ++l) {
        DecodeLayer *ly = &mod->layers[l];
        free(ly->W_bind); free(ly->W_qkv); free(ly->W_gates); free(ly->b_gates);
        free(ly->Wo); free(ly->W_13); free(ly->W2); free(ly->s_init);
        free(ly->lap_ar); free(ly->lap_ai); free(ly->lap_bs); free(ly->lap_m);
        q8_free(&ly->W_bind_q8); q8_free(&ly->W_qkv_q8); q8_free(&ly->W_gates_q8);
        q8_free(&ly->Wo_q8); q8_free(&ly->W_13_q8); q8_free(&ly->W2_q8);
        q4_free(&ly->W_bind_q4); q4_free(&ly->W_qkv_q4); q4_free(&ly->W_gates_q4);
        q4_free(&ly->Wo_q4); q4_free(&ly->W_13_q4); q4_free(&ly->W2_q4);
    }
    free(mod->layers);
    memset(mod, 0, sizeof(*mod));
}

static DecodeState state_create(ModelCfg cfg) {
    DecodeState st;
    int L = cfg.n_layers, D = cfg.D, H = cfg.H, F = cfg.D_ff, V = cfg.V;
    st.c      = (float *)alloc64((size_t)L * D * sizeof(float));
    st.lr     = (float *)alloc64((size_t)L * (D / 2) * sizeof(float));
    st.li     = (float *)alloc64((size_t)L * (D / 2) * sizeof(float));
    st.S      = (float *)alloc64((size_t)L * H * 256 * sizeof(float));
    st.P      = (float *)alloc64((size_t)L * H * 256 * sizeof(float));
    st.x      = (float *)alloc64((size_t)D * sizeof(float));
    st.xn     = (float *)alloc64((size_t)D * sizeof(float));
    st.m      = (float *)alloc64((size_t)D * sizeof(float));
    st.qkv    = (float *)alloc64((size_t)3 * D * sizeof(float));
    st.q      = (float *)alloc64((size_t)D * sizeof(float));
    st.k      = (float *)alloc64((size_t)D * sizeof(float));
    st.gates  = (float *)alloc64((size_t)4 * H * sizeof(float));
    st.okhl   = (float *)alloc64((size_t)D * sizeof(float));
    st.otot   = (float *)alloc64((size_t)D * sizeof(float));
    st.yseq   = (float *)alloc64((size_t)D * sizeof(float));
    st.h13    = (float *)alloc64((size_t)2 * F * sizeof(float));
    st.hact   = (float *)alloc64((size_t)F * sizeof(float));
    st.yffn   = (float *)alloc64((size_t)D * sizeof(float));
    st.logits = (float *)alloc64((size_t)V * sizeof(float));
    return st;
}

static void state_reset(DecodeState *st, const DecodeModel *mod) {
    int L = mod->cfg.n_layers, D = mod->cfg.D, H = mod->cfg.H;
    memset(st->c,  0, (size_t)L * D * sizeof(float));
    memset(st->lr, 0, (size_t)L * (D / 2) * sizeof(float));
    memset(st->li, 0, (size_t)L * (D / 2) * sizeof(float));
    memset(st->S,  0, (size_t)L * H * 256 * sizeof(float));
    memset(st->P,  0, (size_t)L * H * 256 * sizeof(float));
    for (int l = 0; l < L; ++l) {
        for (int h = 0; h < H; ++h) {
            float *Sh = st->S + ((size_t)l * H + h) * 256;
            float *Ph = st->P + ((size_t)l * H + h) * 256;
            float s0 = mod->layers[l].s_init[h];
            for (int i = 0; i < 16; ++i) {
                Sh[i * 16 + i] = s0;
                Ph[i * 16 + i] = 1.0f;
            }
        }
    }
}

static void state_free(DecodeState *st) {
    free(st->c); free(st->lr); free(st->li); free(st->S); free(st->P);
    free(st->x); free(st->xn); free(st->m); free(st->qkv); free(st->q); free(st->k);
    free(st->gates); free(st->okhl); free(st->otot); free(st->yseq);
    free(st->h13); free(st->hact); free(st->yffn); free(st->logits);
    memset(st, 0, sizeof(*st));
}

typedef enum {
    DEC_SCALAR_FP32 = 0,
    DEC_AVX512_FP32 = 1,
    DEC_AVX512_Q8   = 2,
    DEC_AVX512_Q4   = 3
} DecodeMode;

static const char *decode_mode_name(DecodeMode m) {
    switch (m) {
        case DEC_SCALAR_FP32: return "scalar_fp32";
        case DEC_AVX512_FP32: return "avx512_fp32";
        case DEC_AVX512_Q8:   return "avx512_q8";
        case DEC_AVX512_Q4:   return "avx512_q4";
        default: return "unknown";
    }
}

typedef struct {
    double total_us;
    double norm_us;
    double seq_us;
    double ffn_us;
    double head_us;
    int last_tok;
} DecodeTiming;

static void decode_step_scalar(const DecodeModel *mod, DecodeState *st, int tok,
                               int nth, int use_sieve, DecodeTiming *acc_t) {
    const int D = mod->cfg.D, H = mod->cfg.H, F = mod->cfg.D_ff, C = D / 2;
    const int V_eff = use_sieve ? mod->cfg.K_sieve : mod->cfg.V;
    memcpy(st->x, mod->emb + (size_t)tok * D, (size_t)D * sizeof(float));

    for (int l = 0; l < mod->cfg.n_layers; ++l) {
        const DecodeLayer *ly = &mod->layers[l];
        double t0 = acc_t ? now_sec() : 0.0;
        rsln_scalar_ref(st->x, ly->n1_g, ly->n1_delta, st->xn, D);
        double t1 = acc_t ? now_sec() : 0.0;

        float *cl = st->c + (size_t)l * D;
        float rho = ly->rho_c, omr = 1.0f - rho;
        for (int i = 0; i < D; ++i) cl[i] = rho * cl[i] + omr * st->xn[i];

        p7d_gemm_nt_fwd_ref(cl, ly->W_bind, NULL, st->m, 1, D, D, nth);
        for (int i = 0; i < D; ++i) st->m[i] = tanhf(st->m[i]);

        /* Separate Wq, Wk, Wv & Wg1..4 (matching p8n_engine.c layout) */
        p7d_gemm_nt_fwd_ref(st->xn, ly->W_qkv + (size_t)0 * D * D, NULL, st->qkv + 0 * D, 1, D, D, nth);
        p7d_gemm_nt_fwd_ref(st->xn, ly->W_qkv + (size_t)1 * D * D, NULL, st->qkv + 1 * D, 1, D, D, nth);
        p7d_gemm_nt_fwd_ref(st->xn, ly->W_qkv + (size_t)2 * D * D, NULL, st->qkv + 2 * D, 1, D, D, nth);

        for (int g = 0; g < 4; ++g) {
            p7d_gemm_nt_fwd_ref(st->xn, ly->W_gates + (size_t)g * H * D, ly->b_gates + g * H,
                                st->gates + g * H, 1, H, D, nth);
        }
        for (int h = 0; h < H; ++h) {
            st->gates[0 * H + h] = sig_f(st->gates[0 * H + h]);
            st->gates[1 * H + h] = sig_f(st->gates[1 * H + h]);
            st->gates[2 * H + h] = sig_f(st->gates[2 * H + h]);
            st->gates[3 * H + h] = 2.0f * sig_f(st->gates[3 * H + h]);
        }
        bind_within_scalar(st->qkv + 0 * D, st->m, st->q, H);
        bind_within_scalar(st->qkv + 1 * D, st->m, st->k, H);

        float *lrl = st->lr + (size_t)l * C;
        float *lil = st->li + (size_t)l * C;
        for (int ci = 0; ci < C; ++ci) {
            float nr = ly->lap_ar[ci] * lrl[ci] - ly->lap_ai[ci] * lil[ci] + ly->lap_bs[ci] * st->xn[2 * ci];
            float ni = ly->lap_ai[ci] * lrl[ci] + ly->lap_ar[ci] * lil[ci] + ly->lap_bs[ci] * st->xn[2 * ci + 1];
            lrl[ci] = nr; lil[ci] = ni;
        }

        const float *v_ptr = st->qkv + 2 * D;
        #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
        for (int h = 0; h < H; ++h) {
            khl_step_scalar_ref(st->S + ((size_t)l * H + h) * 256,
                                st->P + ((size_t)l * H + h) * 256,
                                st->q + h * 16, st->k + h * 16, v_ptr + h * 16,
                                st->gates[0 * H + h], st->gates[1 * H + h],
                                st->gates[2 * H + h], st->gates[3 * H + h],
                                st->okhl + h * 16);
        }

        for (int ci = 0; ci < C; ++ci) {
            st->otot[2 * ci]     = st->okhl[2 * ci]     + ly->lap_m[ci] * lrl[ci];
            st->otot[2 * ci + 1] = st->okhl[2 * ci + 1] + ly->lap_m[ci] * lil[ci];
        }
        p7d_gemm_nt_fwd_ref(st->otot, ly->Wo, NULL, st->yseq, 1, D, D, nth);
        for (int i = 0; i < D; ++i) st->x[i] += st->yseq[i];

        double t2 = acc_t ? now_sec() : 0.0;
        rsln_scalar_ref(st->x, ly->n2_g, ly->n2_delta, st->xn, D);
        double t3 = acc_t ? now_sec() : 0.0;

        p7d_gemm_nt_fwd_ref(st->xn, ly->W_13 + (size_t)0 * F * D, NULL, st->h13 + 0 * F, 1, F, D, nth);
        p7d_gemm_nt_fwd_ref(st->xn, ly->W_13 + (size_t)1 * F * D, NULL, st->h13 + 1 * F, 1, F, D, nth);
        for (int i = 0; i < F; ++i) {
            float u = st->h13[i];
            st->hact[i] = (u * sig_f(u)) * st->h13[F + i];
        }
        p7d_gemm_nt_fwd_ref(st->hact, ly->W2, NULL, st->yffn, 1, D, F, nth);
        for (int i = 0; i < D; ++i) st->x[i] += st->yffn[i];
        double t4 = acc_t ? now_sec() : 0.0;

        if (acc_t) {
            acc_t->norm_us += ((t1 - t0) + (t3 - t2)) * 1e6;
            acc_t->seq_us  += (t2 - t1) * 1e6;
            acc_t->ffn_us  += (t4 - t3) * 1e6;
        }
    }

    double t5 = acc_t ? now_sec() : 0.0;
    rsln_scalar_ref(st->x, mod->nf_g, mod->nf_delta, st->xn, D);
    double t6 = acc_t ? now_sec() : 0.0;
    p7d_gemm_nt_fwd_ref(st->xn, mod->W_head, mod->b_head, st->logits, 1, V_eff, D, nth);
    double t7 = acc_t ? now_sec() : 0.0;
    if (acc_t) {
        acc_t->norm_us += (t6 - t5) * 1e6;
        acc_t->head_us += (t7 - t6) * 1e6;
    }
}

/* Helper to dispatch GEMV inside a persistent OpenMP team (zero fork/join per op!) */
static inline void team_gemv(DecodeMode mode, const float *x,
                             const float *W_fp32, const Q8Mat *W_q8, const Q4Mat *W_q4,
                             const float *b, float *y, int M, int K, int tid, int nth) {
    int n_blk = (M + 7) / 8;
    int b0 = (n_blk * tid) / nth;
    int b1 = (n_blk * (tid + 1)) / nth;
    int ms = b0 * 8;
    int me = b1 * 8;
    if (me > M) me = M;
    if (ms >= me) return;
    if (mode == DEC_AVX512_FP32)      gemv_fp32_avx512_range(x, W_fp32, b, y, ms, me, K);
    else if (mode == DEC_AVX512_Q8)   gemv_q8_avx512_range(x, W_q8, b, y, ms, me);
    else                              gemv_q4_avx512_range(x, W_q4, b, y, ms, me);
}

/* Persistent-team AVX-512 autoregressive decode over L tokens */
static DecodeTiming run_decode_bench(const DecodeModel *mod, DecodeState *st,
                                     DecodeMode mode, int nth, int L_tok,
                                     int use_sieve, int measure_breakdown) {
    DecodeTiming res;
    memset(&res, 0, sizeof(res));
    state_reset(st, mod);
    const int D = mod->cfg.D, H = mod->cfg.H, F = mod->cfg.D_ff, C = D / 2;
    const int V_eff = use_sieve ? mod->cfg.K_sieve : mod->cfg.V;

    int cur_tok = 7 % mod->cfg.V;
    double t_start = now_sec();

    if (mode == DEC_SCALAR_FP32) {
        DecodeTiming *bd = measure_breakdown ? &res : NULL;
        for (int t = 0; t < L_tok; ++t) {
            decode_step_scalar(mod, st, cur_tok, nth, use_sieve, bd);
            int best = 0; float bv = st->logits[0];
            for (int v = 1; v < V_eff; ++v) {
                if (st->logits[v] > bv) { bv = st->logits[v]; best = v; }
            }
            cur_tok = best % mod->cfg.V;
        }
    } else {
        #pragma omp parallel num_threads(nth) if(nth > 1)
        {
#ifdef _OPENMP
            int tid = (nth > 1) ? omp_get_thread_num() : 0;
#else
            int tid = 0;
#endif
            for (int t = 0; t < L_tok; ++t) {
                if (tid == 0) {
                    memcpy(st->x, mod->emb + (size_t)cur_tok * D, (size_t)D * sizeof(float));
                }
                for (int l = 0; l < mod->cfg.n_layers; ++l) {
                    const DecodeLayer *ly = &mod->layers[l];
                    double t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
                    if (tid == 0) {
                        if (measure_breakdown) t0 = now_sec();
                        rsln_avx512_fwd(st->x, ly->n1_g, ly->n1_delta, st->xn, D);
                        if (measure_breakdown) t1 = now_sec();
                        float *cl = st->c + (size_t)l * D;
                        __m512 vrho = _mm512_set1_ps(ly->rho_c);
                        __m512 vomr = _mm512_set1_ps(1.0f - ly->rho_c);
                        for (int i = 0; i < D; i += 16) {
                            __m512 vc = _mm512_fmadd_ps(vrho, _mm512_loadu_ps(cl + i),
                                                        _mm512_mul_ps(vomr, _mm512_loadu_ps(st->xn + i)));
                            _mm512_storeu_ps(cl + i, vc);
                        }
                    }
                    #pragma omp barrier

                    /* Packed W_bind, W_qkv [3D x D], W_gates [4H x D] across persistent team */
                    team_gemv(mode, st->c + (size_t)l * D, ly->W_bind, &ly->W_bind_q8, &ly->W_bind_q4,
                              NULL, st->m, D, D, tid, nth);
                    team_gemv(mode, st->xn, ly->W_qkv, &ly->W_qkv_q8, &ly->W_qkv_q4,
                              NULL, st->qkv, 3 * D, D, tid, nth);
                    team_gemv(mode, st->xn, ly->W_gates, &ly->W_gates_q8, &ly->W_gates_q4,
                              ly->b_gates, st->gates, 4 * H, D, tid, nth);
                    #pragma omp barrier

                    if (tid == 0) {
                        for (int i = 0; i < D; ++i) st->m[i] = tanhf(st->m[i]);
                        for (int h = 0; h < H; ++h) {
                            st->gates[0 * H + h] = sig_f(st->gates[0 * H + h]);
                            st->gates[1 * H + h] = sig_f(st->gates[1 * H + h]);
                            st->gates[2 * H + h] = sig_f(st->gates[2 * H + h]);
                            st->gates[3 * H + h] = 2.0f * sig_f(st->gates[3 * H + h]);
                        }
                        bind_within_avx512(st->qkv + 0 * D, st->m, st->q, H);
                        bind_within_avx512(st->qkv + 1 * D, st->m, st->k, H);
                        float *lrl = st->lr + (size_t)l * C;
                        float *lil = st->li + (size_t)l * C;
                        for (int ci = 0; ci < C; ++ci) {
                            float nr = ly->lap_ar[ci] * lrl[ci] - ly->lap_ai[ci] * lil[ci] + ly->lap_bs[ci] * st->xn[2 * ci];
                            float ni = ly->lap_ai[ci] * lrl[ci] + ly->lap_ar[ci] * lil[ci] + ly->lap_bs[ci] * st->xn[2 * ci + 1];
                            lrl[ci] = nr; lil[ci] = ni;
                        }
                    }
                    #pragma omp barrier

                    /* Parallel across H heads: Register-resident AVX-512 KHL-v3 (S_t, P_t) */
                    {
                        int h0 = (H * tid) / nth;
                        int h1 = (H * (tid + 1)) / nth;
                        const float *v_ptr = st->qkv + 2 * D;
                        for (int h = h0; h < h1; ++h) {
                            khl_step_avx512_d16(st->S + ((size_t)l * H + h) * 256,
                                                st->P + ((size_t)l * H + h) * 256,
                                                st->q + h * 16, st->k + h * 16, v_ptr + h * 16,
                                                st->gates[0 * H + h], st->gates[1 * H + h],
                                                st->gates[2 * H + h], st->gates[3 * H + h],
                                                st->okhl + h * 16);
                        }
                    }
                    #pragma omp barrier

                    if (tid == 0) {
                        const float *lrl = st->lr + (size_t)l * C;
                        const float *lil = st->li + (size_t)l * C;
                        for (int ci = 0; ci < C; ++ci) {
                            st->otot[2 * ci]     = st->okhl[2 * ci]     + ly->lap_m[ci] * lrl[ci];
                            st->otot[2 * ci + 1] = st->okhl[2 * ci + 1] + ly->lap_m[ci] * lil[ci];
                        }
                    }
                    #pragma omp barrier

                    team_gemv(mode, st->otot, ly->Wo, &ly->Wo_q8, &ly->Wo_q4,
                              NULL, st->yseq, D, D, tid, nth);
                    #pragma omp barrier

                    if (tid == 0) {
                        for (int i = 0; i < D; i += 16) {
                            _mm512_storeu_ps(st->x + i, _mm512_add_ps(_mm512_loadu_ps(st->x + i), _mm512_loadu_ps(st->yseq + i)));
                        }
                        if (measure_breakdown) t2 = now_sec();
                        rsln_avx512_fwd(st->x, ly->n2_g, ly->n2_delta, st->xn, D);
                        if (measure_breakdown) t3 = now_sec();
                    }
                    #pragma omp barrier

                    /* Packed SwiGLU up+gate [2*F x D] */
                    team_gemv(mode, st->xn, ly->W_13, &ly->W_13_q8, &ly->W_13_q4,
                              NULL, st->h13, 2 * F, D, tid, nth);
                    #pragma omp barrier

                    {
                        int f0 = (F * tid) / nth;
                        int f1 = (F * (tid + 1)) / nth;
                        for (int i = f0; i < f1; ++i) {
                            float u = st->h13[i];
                            st->hact[i] = (u * sig_f(u)) * st->h13[F + i];
                        }
                    }
                    #pragma omp barrier

                    team_gemv(mode, st->hact, ly->W2, &ly->W2_q8, &ly->W2_q4,
                              NULL, st->yffn, D, F, tid, nth);
                    #pragma omp barrier

                    if (tid == 0) {
                        for (int i = 0; i < D; i += 16) {
                            _mm512_storeu_ps(st->x + i, _mm512_add_ps(_mm512_loadu_ps(st->x + i), _mm512_loadu_ps(st->yffn + i)));
                        }
                        if (measure_breakdown) {
                            t4 = now_sec();
                            res.norm_us += ((t1 - t0) + (t3 - t2)) * 1e6;
                            res.seq_us  += (t2 - t1) * 1e6;
                            res.ffn_us  += (t4 - t3) * 1e6;
                        }
                    }
                }

                double t5 = 0, t6 = 0;
                if (tid == 0) {
                    if (measure_breakdown) t5 = now_sec();
                    rsln_avx512_fwd(st->x, mod->nf_g, mod->nf_delta, st->xn, D);
                    if (measure_breakdown) t6 = now_sec();
                }
                #pragma omp barrier

                team_gemv(mode, st->xn, mod->W_head, &mod->W_head_q8, &mod->W_head_q4,
                          mod->b_head, st->logits, V_eff, D, tid, nth);
                #pragma omp barrier

                if (tid == 0) {
                    if (measure_breakdown) {
                        double t7 = now_sec();
                        res.norm_us += (t6 - t5) * 1e6;
                        res.head_us += (t7 - t6) * 1e6;
                    }
                    int best = 0; float bv = st->logits[0];
                    for (int v = 1; v < V_eff; ++v) {
                        if (st->logits[v] > bv) { bv = st->logits[v]; best = v; }
                    }
                    cur_tok = best % mod->cfg.V;
                }
                #pragma omp barrier
            }
        }
    }

    double t_end = now_sec();
    res.total_us = (t_end - t_start) * 1e6 / (double)L_tok;
    if (measure_breakdown) {
        res.norm_us /= (double)L_tok;
        res.seq_us  /= (double)L_tok;
        res.ffn_us  /= (double)L_tok;
        res.head_us /= (double)L_tok;
    }
    res.last_tok = cur_tok;
    return res;
}

/* ============================================================================
 * Main: Verification Suite + Microbenchmarks + End-to-End Decode & GEMM Train
 * ============================================================================ */

int main(int argc, char **argv) {
    const char *csv_path = (argc > 1) ? argv[1] : "results/avx512_kernel_bench.csv";
    FILE *csv = fopen(csv_path, "w");
    if (!csv) {
        perror("fopen csv");
        return 1;
    }
    fprintf(csv, "section,name,variant,threads,shape,metric_name,metric_val,unit,speedup_vs_ref,max_abs_err,rel_l2_err,notes\n");

    uint64_t rng = 123456789ULL;
    int all_pass = 1;

    printf("=== Phase 8 Systems Benchmark: Custom AVX-512 C11 Kernels ===\n\n");

    /* ------------------------------------------------------------------------
     * PART A: Numerical Accuracy Verification (ALL Kernels)
     * ------------------------------------------------------------------------ */
    printf("[1/5] Verifying numerical accuracy of all AVX-512 kernels...\n");

    /* A1: GEMV FP32, Q8, Q4_0 */
    {
        int M = 768, K = 384;
        float *x = (float *)alloc64((size_t)K * sizeof(float));
        float *W = (float *)alloc64((size_t)M * K * sizeof(float));
        float *b = (float *)alloc64((size_t)M * sizeof(float));
        float *y_ref = (float *)alloc64((size_t)M * sizeof(float));
        float *y_avx = (float *)alloc64((size_t)M * sizeof(float));
        float *y_q8  = (float *)alloc64((size_t)M * sizeof(float));
        float *y_q4  = (float *)alloc64((size_t)M * sizeof(float));
        fill_rand(x, K, &rng, 1.0f);
        fill_rand(W, (size_t)M * K, &rng, 1.0f / sqrtf((float)K));
        fill_rand(b, M, &rng, 0.1f);

        Q8Mat q8 = q8_quantize(W, M, K);
        Q4Mat q4 = q4_quantize(W, M, K);

        p7d_gemm_nt_fwd_ref(x, W, b, y_ref, 1, M, K, 1);
        gemv_fp32_avx512(x, W, b, y_avx, M, K, 1);
        gemv_q8_avx512(x, &q8, b, y_q8, 1);
        gemv_q4_avx512(x, &q4, b, y_q4, 1);

        double ma_fp32, rl_fp32, ma_q8, rl_q8, ma_q4, rl_q4;
        vec_error_stats(y_ref, y_avx, M, &ma_fp32, &rl_fp32);
        vec_error_stats(y_ref, y_q8,  M, &ma_q8,  &rl_q8);
        vec_error_stats(y_ref, y_q4,  M, &ma_q4,  &rl_q4);
        printf("  GEMV 768x384 FP32 AVX-512 vs p7d: max_abs=%.3e rel_l2=%.3e [%s]\n",
               ma_fp32, rl_fp32, (ma_fp32 < 1e-5) ? "PASS" : "FAIL");
        printf("  GEMV 768x384 Q8   AVX-512 vs p7d: max_abs=%.3e rel_l2=%.3e (1.01 B/param)\n", ma_q8, rl_q8);
        printf("  GEMV 768x384 Q4_0 AVX-512 vs p7d: max_abs=%.3e rel_l2=%.3e (0.5625 B/param)\n", ma_q4, rl_q4);
        if (ma_fp32 >= 1e-5) all_pass = 0;

        fprintf(csv, "verify,gemv_768x384,avx512_fp32,1,768x384,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_fp32, ma_fp32, rl_fp32, (ma_fp32 < 1e-5) ? "PASS" : "FAIL");
        fprintf(csv, "verify,gemv_768x384,avx512_q8,1,768x384,rel_l2_err,%.6e,rel,1.0,%.6e,%.6e,1.01B_per_param\n",
                rl_q8, ma_q8, rl_q8);
        fprintf(csv, "verify,gemv_768x384,avx512_q4_0,1,768x384,rel_l2_err,%.6e,rel,1.0,%.6e,%.6e,0.5625B_per_param\n",
                rl_q4, ma_q4, rl_q4);

        q8_free(&q8); q4_free(&q4);
        free(x); free(W); free(b); free(y_ref); free(y_avx); free(y_q8); free(y_q4);
    }

    /* A2: GEMM Fwd + Bwd FP32 */
    {
        int T = 128, M = 384, K = 384;
        float *X  = (float *)alloc64((size_t)T * K * sizeof(float));
        float *W  = (float *)alloc64((size_t)M * K * sizeof(float));
        float *b  = (float *)alloc64((size_t)M * sizeof(float));
        float *dY = (float *)alloc64((size_t)T * M * sizeof(float));
        float *Y_ref = (float *)alloc64((size_t)T * M * sizeof(float));
        float *Y_avx = (float *)alloc64((size_t)T * M * sizeof(float));
        float *dX_ref = (float *)alloc64((size_t)T * K * sizeof(float));
        float *dX_avx = (float *)alloc64((size_t)T * K * sizeof(float));
        float *dW_ref = (float *)alloc64((size_t)M * K * sizeof(float));
        float *dW_avx = (float *)alloc64((size_t)M * K * sizeof(float));
        float *db_ref = (float *)alloc64((size_t)M * sizeof(float));
        float *db_avx = (float *)alloc64((size_t)M * sizeof(float));

        fill_rand(X,  (size_t)T * K, &rng, 0.5f);
        fill_rand(W,  (size_t)M * K, &rng, 1.0f / sqrtf((float)K));
        fill_rand(b,  M, &rng, 0.1f);
        fill_rand(dY, (size_t)T * M, &rng, 0.5f);

        p7d_gemm_nt_fwd_ref(X, W, b, Y_ref, T, M, K, 4);
        khl_gemm_nt_fwd_avx512(X, W, b, Y_avx, T, M, K, 4);
        p7d_gemm_nt_bwd_ref(X, W, dY, dX_ref, dW_ref, db_ref, T, M, K, 4);
        khl_gemm_nt_bwd_avx512(X, W, dY, dX_avx, dW_avx, db_avx, T, M, K, 4);

        double ma_y, rl_y, ma_dx, rl_dx, ma_dw, rl_dw, ma_db, rl_db;
        vec_error_stats(Y_ref,  Y_avx,  (size_t)T * M, &ma_y,  &rl_y);
        vec_error_stats(dX_ref, dX_avx, (size_t)T * K, &ma_dx, &rl_dx);
        vec_error_stats(dW_ref, dW_avx, (size_t)M * K, &ma_dw, &rl_dw);
        vec_error_stats(db_ref, db_avx, (size_t)M,     &ma_db, &rl_db);
        int ok = (ma_y < 1e-5 && ma_dx < 1e-5 && ma_dw < 1e-5 && ma_db < 1e-5);
        printf("  GEMM 128x384x384 fwd/bwd vs p7d: Y=%.2e dX=%.2e dW=%.2e db=%.2e [%s]\n",
               ma_y, ma_dx, ma_dw, ma_db, ok ? "PASS" : "FAIL");
        if (!ok) all_pass = 0;

        fprintf(csv, "verify,gemm_fwd_128x384x384,avx512_fp32,4,128x384x384,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_y, ma_y, rl_y, (ma_y < 1e-5) ? "PASS" : "FAIL");
        fprintf(csv, "verify,gemm_bwd_dX_128x384x384,avx512_fp32,4,128x384x384,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_dx, ma_dx, rl_dx, (ma_dx < 1e-5) ? "PASS" : "FAIL");
        fprintf(csv, "verify,gemm_bwd_dW_128x384x384,avx512_fp32,4,128x384x384,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_dw, ma_dw, rl_dw, (ma_dw < 1e-5) ? "PASS" : "FAIL");

        free(X); free(W); free(b); free(dY); free(Y_ref); free(Y_avx);
        free(dX_ref); free(dX_avx); free(dW_ref); free(dW_avx); free(db_ref); free(db_avx);
    }

    /* A3: KHL-v3 (S_t, P_t) Register-Resident AVX-512 vs Exact Scalar over L=512 */
    {
        const int L = 512, d = 16;
        float *Q = (float *)alloc64((size_t)L * d * sizeof(float));
        float *K = (float *)alloc64((size_t)L * d * sizeof(float));
        float *V = (float *)alloc64((size_t)L * d * sizeof(float));
        float *lam = (float *)alloc64((size_t)L * sizeof(float));
        float *wg  = (float *)alloc64((size_t)L * sizeof(float));
        float *gam = (float *)alloc64((size_t)L * sizeof(float));
        float *tau = (float *)alloc64((size_t)L * sizeof(float));
        float *O_ref = (float *)alloc64((size_t)L * d * sizeof(float));
        float *O_step = (float *)alloc64((size_t)L * d * sizeof(float));
        float *O_seq  = (float *)alloc64((size_t)L * d * sizeof(float));

        fill_rand(Q, (size_t)L * d, &rng, 1.0f);
        fill_rand(K, (size_t)L * d, &rng, 1.0f);
        fill_rand(V, (size_t)L * d, &rng, 0.5f);
        for (int t = 0; t < L; ++t) {
            /* Normalize Q, K to unit norm like bind_within_fwd */
            float sq = 0.0f, sk = 0.0f;
            for (int j = 0; j < d; ++j) { sq += Q[t*d+j]*Q[t*d+j]; sk += K[t*d+j]*K[t*d+j]; }
            float iq = 1.0f / sqrtf(sq + 1e-5f), ik = 1.0f / sqrtf(sk + 1e-5f);
            for (int j = 0; j < d; ++j) { Q[t*d+j] *= iq; K[t*d+j] *= ik; }
            lam[t] = 0.90f + 0.08f * rand_uniform(&rng);
            wg[t]  = 0.25f + 0.65f * rand_uniform(&rng);
            gam[t] = 0.95f + 0.045f * rand_uniform(&rng);
            tau[t] = 0.05f + 0.20f * rand_uniform(&rng);
        }

        __attribute__((aligned(64))) float S_ref[256] = {0}, P_ref[256] = {0};
        __attribute__((aligned(64))) float S_st[256]  = {0}, P_st[256]  = {0};
        __attribute__((aligned(64))) float S_sq[256]  = {0}, P_sq[256]  = {0};
        for (int i = 0; i < 16; ++i) {
            S_ref[i*16+i] = S_st[i*16+i] = S_sq[i*16+i] = 0.2f;
            P_ref[i*16+i] = P_st[i*16+i] = P_sq[i*16+i] = 1.0f;
        }

        for (int t = 0; t < L; ++t) {
            khl_step_scalar_ref(S_ref, P_ref, Q + t*d, K + t*d, V + t*d, lam[t], wg[t], gam[t], tau[t], O_ref + t*d);
            khl_step_avx512_d16(S_st, P_st, Q + t*d, K + t*d, V + t*d, lam[t], wg[t], gam[t], tau[t], O_step + t*d);
        }
        khl_seq_avx512_d16(S_sq, P_sq, Q, K, V, lam, wg, gam, tau, O_seq, L, 16, 1);

        /* Also compare final S (transpose S_st col-major -> row-major) and P */
        float S_st_rm[256];
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) S_st_rm[i*16+j] = S_st[j*16+i];
        double ma_o1, rl_o1, ma_o2, rl_o2, ma_s, rl_s, ma_p, rl_p;
        vec_error_stats(O_ref, O_step, (size_t)L * d, &ma_o1, &rl_o1);
        vec_error_stats(O_ref, O_seq,  (size_t)L * d, &ma_o2, &rl_o2);
        vec_error_stats(S_ref, S_st_rm, 256, &ma_s, &rl_s);
        vec_error_stats(P_ref, P_st,    256, &ma_p, &rl_p);
        int ok = (ma_o1 < 1e-5 && ma_o2 < 1e-5 && ma_s < 1e-5 && ma_p < 1e-5);
        printf("  KHL-v3 (S,P) d=16 L=512 AVX-512 vs scalar: O_step=%.2e O_seq=%.2e S=%.2e P=%.2e [%s]\n",
               ma_o1, ma_o2, ma_s, ma_p, ok ? "PASS" : "FAIL");
        if (!ok) all_pass = 0;

        fprintf(csv, "verify,khl_sp_step_L512,avx512_regres,1,d16_L512,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_o1, ma_o1, rl_o1, ok ? "PASS" : "FAIL");
        fprintf(csv, "verify,khl_sp_seq_L512,avx512_regres,1,d16_L512,max_abs_err,%.6e,abs,1.0,%.6e,%.6e,%s\n",
                ma_o2, ma_o2, rl_o2, ok ? "PASS" : "FAIL");

        /* Microbenchmark KHL-v3 (S, P) single-head L=512 */
        int reps = 400;
        double t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            for (int t = 0; t < L; ++t)
                khl_step_scalar_ref(S_ref, P_ref, Q + t*d, K + t*d, V + t*d, lam[t], wg[t], gam[t], tau[t], O_ref + t*d);
        }
        double t_sc = (now_sec() - t0) * 1e9 / ((double)reps * L);

        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            for (int t = 0; t < L; ++t)
                khl_step_avx512_d16(S_st, P_st, Q + t*d, K + t*d, V + t*d, lam[t], wg[t], gam[t], tau[t], O_step + t*d);
        }
        double t_st = (now_sec() - t0) * 1e9 / ((double)reps * L);

        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            khl_seq_avx512_d16(S_sq, P_sq, Q, K, V, lam, wg, gam, tau, O_seq, L, 16, 1);
        }
        double t_sq = (now_sec() - t0) * 1e9 / ((double)reps * L);

        printf("\n[2/5] KHL-v3 (S_t, P_t) d=16 Microbenchmark (1T, per head-step):\n");
        printf("  Scalar exact        : %7.1f ns/head-step (1.00x)\n", t_sc);
        printf("  AVX-512 step (dec)  : %7.1f ns/head-step (%.2fx)\n", t_st, t_sc / t_st);
        printf("  AVX-512 seq  (L=512): %7.1f ns/head-step (%.2fx) [sink=%.4f]\n",
               t_sq, t_sc / t_sq, (double)(O_ref[0] + O_step[0] + O_seq[0]));

        fprintf(csv, "micro_khl,khl_sp_d16,scalar_fp32,1,d16_L512,ns_per_head_step,%.3f,ns,1.00,0.0,0.0,exact_scalar\n", t_sc);
        fprintf(csv, "micro_khl,khl_sp_d16,avx512_step_decode,1,d16_L512,ns_per_head_step,%.3f,ns,%.3f,%.6e,%.6e,2KB_reg_resident\n",
                t_st, t_sc / t_st, ma_o1, rl_o1);
        fprintf(csv, "micro_khl,khl_sp_d16,avx512_seq_L512,1,d16_L512,ns_per_head_step,%.3f,ns,%.3f,%.6e,%.6e,zero_SP_mem_in_loop\n",
                t_sq, t_sc / t_sq, ma_o2, rl_o2);

        free(Q); free(K); free(V); free(lam); free(wg); free(gam); free(tau);
        free(O_ref); free(O_step); free(O_seq);
    }

    /* A4: Norm Kernels Verification & Microbenchmark (RSLN vs RMSNorm) */
    printf("\n[3/5] Norm Kernels Verification & Microbenchmark (RSLN / N2 vs RMSNorm / N0, 1T):\n");
    {
        const int dims[3] = {128, 384, 1024};
        for (int di = 0; di < 3; ++di) {
            int D = dims[di];
            int N = 512;
            float *X = (float *)alloc64((size_t)N * D * sizeof(float));
            float *g = (float *)alloc64((size_t)D * sizeof(float));
            float *Y_rms_ref = (float *)alloc64((size_t)N * D * sizeof(float));
            float *Y_rms_avx = (float *)alloc64((size_t)N * D * sizeof(float));
            float *Y_rs_ref  = (float *)alloc64((size_t)N * D * sizeof(float));
            float *Y_rs_avx  = (float *)alloc64((size_t)N * D * sizeof(float));
            fill_rand(X, (size_t)N * D, &rng, 1.5f);
            for (int i = 0; i < D; ++i) g[i] = 0.8f + 0.4f * rand_uniform(&rng);
            float gs = 1.05f, delta = softplus_f(-2.0f) + 1e-7f;

            for (int t = 0; t < N; ++t) {
                rmsnorm_scalar_ref(X + t*D, g, Y_rms_ref + t*D, D);
                rmsnorm_avx512_fwd(X + t*D, g, Y_rms_avx + t*D, D);
                rsln_scalar_ref(X + t*D, gs, delta, Y_rs_ref + t*D, D);
                rsln_avx512_fwd(X + t*D, gs, delta, Y_rs_avx + t*D, D);
            }
            double ma_rms, rl_rms, ma_rs, rl_rs;
            vec_error_stats(Y_rms_ref, Y_rms_avx, (size_t)N * D, &ma_rms, &rl_rms);
            vec_error_stats(Y_rs_ref,  Y_rs_avx,  (size_t)N * D, &ma_rs,  &rl_rs);
            if (ma_rms >= 1e-5 || ma_rs >= 1e-5) all_pass = 0;

            int reps = (D == 128) ? 2000 : (D == 384 ? 1000 : 400);
            double t0, ns_rms_sc, ns_rms_avx, ns_rs_sc, ns_rs_avx;

            t0 = now_sec();
            for (int r = 0; r < reps; ++r)
                for (int t = 0; t < N; ++t) rmsnorm_scalar_ref(X + t*D, g, Y_rms_ref + t*D, D);
            ns_rms_sc = (now_sec() - t0) * 1e9 / ((double)reps * N);

            t0 = now_sec();
            for (int r = 0; r < reps; ++r)
                for (int t = 0; t < N; ++t) rmsnorm_avx512_fwd(X + t*D, g, Y_rms_avx + t*D, D);
            ns_rms_avx = (now_sec() - t0) * 1e9 / ((double)reps * N);

            t0 = now_sec();
            for (int r = 0; r < reps; ++r)
                for (int t = 0; t < N; ++t) rsln_scalar_ref(X + t*D, gs, delta, Y_rs_ref + t*D, D);
            ns_rs_sc = (now_sec() - t0) * 1e9 / ((double)reps * N);

            t0 = now_sec();
            for (int r = 0; r < reps; ++r)
                for (int t = 0; t < N; ++t) rsln_avx512_fwd(X + t*D, gs, delta, Y_rs_avx + t*D, D);
            ns_rs_avx = (now_sec() - t0) * 1e9 / ((double)reps * N);

            printf("  D=%4d | RMSNorm: sc=%6.1fns avx512=%5.1fns (%.2fx) | RSLN(N2): sc=%6.1fns avx512=%5.1fns (%.2fx vs sc, %.2fx vs AVX-RMS) [err %.1e/%.1e]\n",
                   D, ns_rms_sc, ns_rms_avx, ns_rms_sc / ns_rms_avx,
                   ns_rs_sc, ns_rs_avx, ns_rs_sc / ns_rs_avx, ns_rms_avx / ns_rs_avx, ma_rms, ma_rs);

            char shp[32];
            snprintf(shp, sizeof(shp), "D%d", D);
            fprintf(csv, "micro_norm,rmsnorm_N0,scalar_fp32,1,%s,ns_per_tok,%.3f,ns,1.00,0.0,0.0,baseline\n", shp, ns_rms_sc);
            fprintf(csv, "micro_norm,rmsnorm_N0,avx512_fp32,1,%s,ns_per_tok,%.3f,ns,%.3f,%.6e,%.6e,with_sqrt_and_g_vec\n",
                    shp, ns_rms_avx, ns_rms_sc / ns_rms_avx, ma_rms, rl_rms);
            fprintf(csv, "micro_norm,rsln_N2,scalar_fp32,1,%s,ns_per_tok,%.3f,ns,%.3f,0.0,0.0,zero_sqrt_scalar\n",
                    shp, ns_rs_sc, ns_rms_sc / ns_rs_sc);
            fprintf(csv, "micro_norm,rsln_N2,avx512_fp32,1,%s,ns_per_tok,%.3f,ns,%.3f,%.6e,%.6e,zero_sqrt_vs_avx_rms=%.3fx\n",
                    shp, ns_rs_avx, ns_rms_sc / ns_rs_avx, ma_rs, rl_rs, ns_rms_avx / ns_rs_avx);

            free(X); free(g); free(Y_rms_ref); free(Y_rms_avx); free(Y_rs_ref); free(Y_rs_avx);
        }
    }

    if (!all_pass) {
        fprintf(stderr, "FATAL: One or more AVX-512 accuracy verifications FAILED!\n");
        fclose(csv);
        return 1;
    }

    /* ------------------------------------------------------------------------
     * PART B: Training Forward+Backward GEMM Speedup (p7d vs AVX-512 8x32)
     * ------------------------------------------------------------------------ */
    printf("\n[4/5] Training Forward+Backward GEMM Benchmark (AVX-512 8x32 vs p7d_gemm_nt):\n");
    {
        typedef struct { const char *tag; int T, M, K, reps; } GemmCase;
        const GemmCase cases[] = {
            {"1M_proj_L128",    128, 128, 128, 80},
            {"1M_ffn_L128",     128, 256, 128, 50},
            {"1M_proj_B4L128",  512, 128, 128, 30},
            {"10M_proj_L128",   128, 384, 384, 25},
            {"10M_ffn_L128",    128, 768, 384, 15},
            {"10M_proj_B4L128", 512, 384, 384, 10},
        };
        const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
        const int threads[2] = {1, 4};

        for (int ci = 0; ci < n_cases; ++ci) {
            int T = cases[ci].T, M = cases[ci].M, K = cases[ci].K, reps = cases[ci].reps;
            float *X  = (float *)alloc64((size_t)T * K * sizeof(float));
            float *W  = (float *)alloc64((size_t)M * K * sizeof(float));
            float *b  = (float *)alloc64((size_t)M * sizeof(float));
            float *Y  = (float *)alloc64((size_t)T * M * sizeof(float));
            float *dY = (float *)alloc64((size_t)T * M * sizeof(float));
            float *dX = (float *)alloc64((size_t)T * K * sizeof(float));
            float *dW = (float *)alloc64((size_t)M * K * sizeof(float));
            float *db = (float *)alloc64((size_t)M * sizeof(float));
            fill_rand(X,  (size_t)T * K, &rng, 0.5f);
            fill_rand(W,  (size_t)M * K, &rng, 0.1f);
            fill_rand(b,  M, &rng, 0.1f);
            fill_rand(dY, (size_t)T * M, &rng, 0.5f);

            /* 6*T*M*K FLOPs for fwd (2TMK) + bwd_dX (2TMK) + bwd_dW (2TMK) */
            double flops_fb = 6.0 * (double)T * (double)M * (double)K;
            char shp[48];
            snprintf(shp, sizeof(shp), "T%d_M%d_K%d", T, M, K);

            for (int ti = 0; ti < 2; ++ti) {
                int nth = threads[ti];
                /* Warmup */
                p7d_gemm_nt_fwd_ref(X, W, b, Y, T, M, K, nth);
                p7d_gemm_nt_bwd_ref(X, W, dY, dX, dW, db, T, M, K, nth);
                khl_gemm_nt_fwd_avx512(X, W, b, Y, T, M, K, nth);
                khl_gemm_nt_bwd_avx512(X, W, dY, dX, dW, db, T, M, K, nth);

                double t0 = now_sec();
                for (int r = 0; r < reps; ++r) {
                    p7d_gemm_nt_fwd_ref(X, W, b, Y, T, M, K, nth);
                    p7d_gemm_nt_bwd_ref(X, W, dY, dX, dW, db, T, M, K, nth);
                }
                double s_ref = (now_sec() - t0) / (double)reps;

                t0 = now_sec();
                for (int r = 0; r < reps; ++r) {
                    khl_gemm_nt_fwd_avx512(X, W, b, Y, T, M, K, nth);
                    khl_gemm_nt_bwd_avx512(X, W, dY, dX, dW, db, T, M, K, nth);
                }
                double s_avx = (now_sec() - t0) / (double)reps;

                double gf_ref = (flops_fb / s_ref) * 1e-9;
                double gf_avx = (flops_fb / s_avx) * 1e-9;
                double spd = s_ref / s_avx;

                printf("  %-16s (%dT): p7d=%6.2f GFLOP/s (%7.1f us) -> AVX-512=%6.2f GFLOP/s (%7.1f us) | %.2fx\n",
                       cases[ci].tag, nth, gf_ref, s_ref * 1e6, gf_avx, s_avx * 1e6, spd);

                fprintf(csv, "train_gemm,%s,p7d_ref,%d,%s,gflops,%.3f,GFLOP/s,1.00,0.0,0.0,us=%.2f\n",
                        cases[ci].tag, nth, shp, gf_ref, s_ref * 1e6);
                fprintf(csv, "train_gemm,%s,avx512_8x32,%d,%s,gflops,%.3f,GFLOP/s,%.3f,0.0,0.0,us=%.2f\n",
                        cases[ci].tag, nth, shp, gf_avx, spd, s_avx * 1e6);
            }
            free(X); free(W); free(b); free(Y); free(dY); free(dX); free(dW); free(db);
        }
    }

    /* ------------------------------------------------------------------------
     * PART C: End-to-End Measured CPU Decode Benchmark (1T & 4T, L=512)
     * ------------------------------------------------------------------------ */
    printf("\n[5/5] End-to-End Measured CPU Decode Benchmark (L=512 autoregressive tokens):\n");
    {
        typedef struct { const char *name; ModelCfg cfg; } ModelBench;
        const ModelBench models[] = {
            {"1M_khl_v3",        {2048, 128,  8, 3, 256, 256}},
            {"10M_khl_v3",       {8192, 384, 24, 6, 768, 512}},
            {"10M_khl_v3_ffn50", {8192, 384, 24, 6, 384, 512}},
        };
        const int n_models = (int)(sizeof(models) / sizeof(models[0]));
        const int threads[2] = {1, 4};

        for (int mi = 0; mi < n_models; ++mi) {
            ModelCfg cfg = models[mi].cfg;
            DecodeModel mod = model_create(cfg, 20261230ULL + (uint64_t)mi * 997ULL);
            DecodeState st = state_create(cfg);

            /* Verify exact end-to-end 1-step logit match between scalar FP32 and AVX-512 FP32 */
            float *logits_sc = (float *)alloc64((size_t)cfg.V * sizeof(float));
            run_decode_bench(&mod, &st, DEC_SCALAR_FP32, 1, 4, 0, 0);
            memcpy(logits_sc, st.logits, (size_t)cfg.V * sizeof(float));
            run_decode_bench(&mod, &st, DEC_AVX512_FP32, 1, 4, 0, 0);
            double e2e_ma, e2e_rl;
            vec_error_stats(logits_sc, st.logits, (size_t)cfg.V, &e2e_ma, &e2e_rl);
            free(logits_sc);

            printf("\n--- Model: %s (V=%d D=%d H=%d L=%d D_ff=%d | total=%.2fM block=%.2fM | 4-step e2e FP32 err=%.2e) ---\n",
                   models[mi].name, cfg.V, cfg.D, cfg.H, cfg.n_layers, cfg.D_ff,
                   (double)mod.total_params * 1e-6, (double)mod.block_params * 1e-6, e2e_ma);

            /* Test both dense lm_head (use_sieve=0) and sieved lm_head (use_sieve=1) */
            for (int sieve = 0; sieve <= 1; ++sieve) {
                const char *head_tag = sieve ? "sieve_head" : "dense_head";
                for (int ti = 0; ti < 2; ++ti) {
                    int nth = threads[ti];
                    double ref_us = 0.0;
                    for (int mode_i = 0; mode_i < 4; ++mode_i) {
                        DecodeMode mode = (DecodeMode)mode_i;
                        /* Short warmup (16 tokens) */
                        run_decode_bench(&mod, &st, mode, nth, 16, sieve, 0);
                        /* Clean un-instrumented L=512 decode run */
                        DecodeTiming clean = run_decode_bench(&mod, &st, mode, nth, 512, sieve, 0);
                        /* Short L=128 breakdown run to measure exact stage split */
                        DecodeTiming bd = run_decode_bench(&mod, &st, mode, nth, 128, sieve, 1);

                        if (mode == DEC_SCALAR_FP32) ref_us = clean.total_us;
                        double tok_s = 1e6 / clean.total_us;
                        double spd = ref_us / clean.total_us;
                        double bd_sum = bd.norm_us + bd.seq_us + bd.ffn_us + bd.head_us + 1e-9;
                        double p_norm = 100.0 * bd.norm_us / bd_sum;
                        double p_seq  = 100.0 * bd.seq_us  / bd_sum;
                        double p_ffn  = 100.0 * bd.ffn_us  / bd_sum;
                        double p_head = 100.0 * bd.head_us / bd_sum;

                        printf("  %-10s %dT %-11s: %8.1f tok/s | %8.1f us/tok (%5.2fx) | split: Seq %4.1f%% FFN %4.1f%% Head %4.1f%% Norm %4.1f%%\n",
                               head_tag, nth, decode_mode_name(mode), tok_s, clean.total_us, spd,
                               p_seq, p_ffn, p_head, p_norm);

                        char shape_s[64], note_s[160];
                        snprintf(shape_s, sizeof(shape_s), "%s_L512", head_tag);
                        snprintf(note_s, sizeof(note_s),
                                 "us=%.2f;seq_us=%.2f(%.1f%%);ffn_us=%.2f(%.1f%%);head_us=%.2f(%.1f%%);norm_us=%.2f(%.1f%%)",
                                 clean.total_us,
                                 clean.total_us * (bd.seq_us / bd_sum),  p_seq,
                                 clean.total_us * (bd.ffn_us / bd_sum),  p_ffn,
                                 clean.total_us * (bd.head_us / bd_sum), p_head,
                                 clean.total_us * (bd.norm_us / bd_sum), p_norm);
                        fprintf(csv, "e2e_decode,%s,%s,%d,%s,tok_s,%.2f,tok/s,%.3f,%.3e,0.0,%s\n",
                                models[mi].name, decode_mode_name(mode), nth, shape_s,
                                tok_s, spd, (mode == DEC_AVX512_FP32) ? e2e_ma : 0.0, note_s);
                    }
                }
            }
            state_free(&st);
            model_free(&mod);
        }
    }

    fclose(csv);
    printf("\nSaved AVX-512 benchmark CSV to: %s\n", csv_path);
    return 0;
}
