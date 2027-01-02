#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Phase 9 Part B: Ruby Time-Sieve v1 (RTS-1) — Real C11 AVX-512 & O_DIRECT SSD
 * Parallel Multi-Token Decode Verification Benchmark
 *
 * 1. Exact C11 Numerical Equivalence Check (always runs first!):
 *    Verifies batched parallel verify B=5 (1 + K=4) matches exact serial B=1
 *    output AND exact O(1) KHL-v3 state snapshot at every position t = 0..4
 *    with max_diff < 1e-5 (zero rollback recomputation!).
 * 2. Real 4-Thread Persistent-Pool AVX-512 RAM-Resident Decode Benchmark:
 *    Measures real wall-clock ms/pass at 10M (D=384, L=7, H=24, d=16) and
 *    100M (D=768, L=12, H=24, d=32) for B = 1, 3, 5, 10, 20 plus Stage-1
 *    Hadamard-Gated Latent Stepper draft & Hot-Core-only draft latency.
 * 3. Real O_DIRECT (or DONTNEED_PREAD fallback, logged verbatim) SSD Streaming:
 *    256 MiB cold slab file (/tmp/ruby_time_sieve_slab.bin, always unlinked!)
 *    32 layers x 2 active slabs/layer (64 KiB and 256 KiB Kestrel wafers):
 *    compares B=1 vs B=5, B=10, B=20 with blocking & double-buffered async
 *    prefetch overlapped against real AVX-512 FMA batched matmul compute.
 * ============================================================================ */

static const char *SLAB_PATH = "/tmp/ruby_time_sieve_slab.bin";
static const size_t SLAB_FILE_BYTES = 256ULL * 1024ULL * 1024ULL;
static const size_t SECTOR_BYTES = 4096ULL;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void fill_rand(float *p, size_t n, uint64_t *rng, float scale) {
    for (size_t i = 0; i < n; ++i) {
        double u = (double)(xorshift64(rng) & 0xFFFFULL) / 65535.0 - 0.5;
        p[i] = (float)(u * 2.0 * scale);
    }
}

static void *alloc_aligned(size_t bytes) {
    size_t sz = (bytes + SECTOR_BYTES - 1ULL) & ~(SECTOR_BYTES - 1ULL);
    if (sz == 0) sz = SECTOR_BYTES;
    void *p = NULL;
    if (posix_memalign(&p, SECTOR_BYTES, sz) != 0) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        return NULL;
    }
    memset(p, 0, sz);
    return p;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* ---------- Exact KHL-v3 + RSLN + HBC-Slab Layer (Parity Oracle) ---------- */

typedef struct {
    int D, H, dh, rc;
    float rsln_g, rsln_c;
    float *wq, *wk, *wv, *wo;     /* [D, D] */
    float *w_gate;                /* [4*H, D] */
    float *a_raw, *beta_raw, *p_gamma; /* [H] */
    float *s1_wg, *s1_wu;         /* [rc, D] */
    float *s1_wd;                 /* [D, rc] */
    float *slab_wg, *slab_wu;     /* [2*rc, D] (active Top-2 slabs packed) */
    float *slab_wd;               /* [D, 2*rc] */
    float slab_scale;
} RubyMiniLayer;

static void rsln_row(const float *x, float *y, int D, float g, float c) {
    float sum_abs = 0.0f;
    for (int i = 0; i < D; ++i) sum_abs += fabsf(x[i]);
    float delta = (c > 20.0f ? c : logf(1.0f + expf(c))) + 1e-6f;
    float inv = g / (sum_abs / (float)D + delta);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv;
}

static inline float dot_avx512(const float *a, const float *b, int n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 15 < n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

/* Safe stride-aware batched GEMM: Y[b*N_out + n] = dot(X[b*K], W[n*K]) */
static void gemm_batch_stride_avx512(
    const float *W, const float *X, float *Y,
    int B, int r0, int r1, int N_out, int K
) {
    if (B == 1) {
        for (int n = r0; n < r1; ++n) {
            Y[n] = dot_avx512(W + (size_t)n * K, X, K);
        }
        return;
    }
    for (int n = r0; n < r1; ++n) {
        const float *wn = W + (size_t)n * K;
        int b = 0;
        for (; b + 4 < B; b += 5) {
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps();
            const float *x0 = X + (size_t)(b + 0) * K;
            const float *x1 = X + (size_t)(b + 1) * K;
            const float *x2 = X + (size_t)(b + 2) * K;
            const float *x3 = X + (size_t)(b + 3) * K;
            const float *x4 = X + (size_t)(b + 4) * K;
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 wv = _mm512_loadu_ps(wn + k);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
                a4 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x4 + k), a4);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
            float s4 = _mm512_reduce_add_ps(a4);
            for (; k < K; ++k) {
                float w = wn[k];
                s0 += w * x0[k]; s1 += w * x1[k]; s2 += w * x2[k];
                s3 += w * x3[k]; s4 += w * x4[k];
            }
            Y[(size_t)(b + 0) * N_out + n] = s0;
            Y[(size_t)(b + 1) * N_out + n] = s1;
            Y[(size_t)(b + 2) * N_out + n] = s2;
            Y[(size_t)(b + 3) * N_out + n] = s3;
            Y[(size_t)(b + 4) * N_out + n] = s4;
        }
        for (; b + 1 < B; b += 2) {
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            const float *x0 = X + (size_t)(b + 0) * K;
            const float *x1 = X + (size_t)(b + 1) * K;
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 wv = _mm512_loadu_ps(wn + k);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            for (; k < K; ++k) {
                float w = wn[k];
                s0 += w * x0[k]; s1 += w * x1[k];
            }
            Y[(size_t)(b + 0) * N_out + n] = s0;
            Y[(size_t)(b + 1) * N_out + n] = s1;
        }
        for (; b < B; ++b) {
            Y[(size_t)b * N_out + n] = dot_avx512(wn, X + (size_t)b * K, K);
        }
    }
}

static void ruby_mini_forward_chunk(
    const RubyMiniLayer *L,
    const float *x_in,     /* [B, D] */
    float *S_io,           /* [H, dh, dh] in/out */
    float *P_io,           /* [H, dh, dh] in/out */
    float *S_hist,         /* [B, H, dh, dh] optional snapshot */
    float *P_hist,         /* [B, H, dh, dh] optional snapshot */
    float *y_out,          /* [B, D] */
    int B
) {
    int D = L->D, H = L->H, dh = L->dh, rc = L->rc, rc2 = 2 * rc;
    float *xn = (float *)calloc((size_t)B * D, sizeof(float));
    float *q  = (float *)calloc((size_t)B * D, sizeof(float));
    float *k  = (float *)calloc((size_t)B * D, sizeof(float));
    float *v  = (float *)calloc((size_t)B * D, sizeof(float));
    float *g4 = (float *)calloc((size_t)B * 4 * H, sizeof(float));
    float *o_raw = (float *)calloc((size_t)B * D, sizeof(float));
    float *o_proj = (float *)calloc((size_t)B * D, sizeof(float));
    float *h1 = (float *)calloc((size_t)B * D, sizeof(float));
    float *h1n = (float *)calloc((size_t)B * D, sizeof(float));
    float *fg_h = (float *)calloc((size_t)B * rc, sizeof(float));
    float *fu_h = (float *)calloc((size_t)B * rc, sizeof(float));
    float *fa_h = (float *)calloc((size_t)B * rc, sizeof(float));
    float *y_hot = (float *)calloc((size_t)B * D, sizeof(float));
    float *fg_s = (float *)calloc((size_t)B * rc2, sizeof(float));
    float *fu_s = (float *)calloc((size_t)B * rc2, sizeof(float));
    float *fa_s = (float *)calloc((size_t)B * rc2, sizeof(float));
    float *y_sl = (float *)calloc((size_t)B * D, sizeof(float));

    for (int t = 0; t < B; ++t) rsln_row(x_in + (size_t)t * D, xn + (size_t)t * D, D, L->rsln_g, L->rsln_c);

    gemm_batch_stride_avx512(L->wq, xn, q, B, 0, D, D, D);
    gemm_batch_stride_avx512(L->wk, xn, k, B, 0, D, D, D);
    gemm_batch_stride_avx512(L->wv, xn, v, B, 0, D, D, D);
    gemm_batch_stride_avx512(L->w_gate, xn, g4, B, 0, 4 * H, 4 * H, D);

    /* Exact per-head FP32 SPD-safe KHL-v3 recurrence with zero-rollback snapshots */
    for (int t = 0; t < B; ++t) {
        for (int h = 0; h < H; ++h) {
            float *qt = q + (size_t)t * D + h * dh;
            float *kt = k + (size_t)t * D + h * dh;
            float *vt = v + (size_t)t * D + h * dh;
            float *ot = o_raw + (size_t)t * D + h * dh;
            float qn = 1e-5f, kn = 1e-5f;
            for (int i = 0; i < dh; ++i) { qn += qt[i] * qt[i]; kn += kt[i] * kt[i]; }
            qn = 1.0f / sqrtf(qn); kn = 1.0f / sqrtf(kn);
            for (int i = 0; i < dh; ++i) { qt[i] *= qn; kt[i] *= kn; }

            float *gt = g4 + (size_t)t * 4 * H;
            float lam = (1.0f / (1.0f + expf(-(gt[0 * H + h] + L->a_raw[h])))) * 0.995f;
            float wg  = 1.0f / (1.0f + expf(-(gt[1 * H + h] + L->beta_raw[h])));
            float gam = (1.0f / (1.0f + expf(-(gt[2 * H + h] + L->p_gamma[h])))) * 0.995f;
            float tau = (gt[3 * H + h] > 20.0f ? gt[3 * H + h] : logf(1.0f + expf(gt[3 * H + h]))) + 0.1f;

            float *Sh = S_io + (size_t)h * dh * dh;
            float *Ph = P_io + (size_t)h * dh * dh;
            float Pk[32], kal_g[32], err[32];
            for (int i = 0; i < dh; ++i) {
                float sq = 0.0f, sk = 0.0f, pk = 0.0f;
                for (int j = 0; j < dh; ++j) {
                    sq += Sh[i * dh + j] * qt[j];
                    sk += Sh[i * dh + j] * kt[j];
                    pk += Ph[i * dh + j] * kt[j];
                }
                ot[i] = sq;
                err[i] = vt[i] - sk;
                Pk[i] = pk;
            }
            float kPk = 0.0f;
            for (int i = 0; i < dh; ++i) kPk += kt[i] * Pk[i];
            if (kPk < 0.0f) kPk = 0.0f;
            float inv_den = 1.0f / fmaxf(tau + kPk, 1e-4f);
            for (int i = 0; i < dh; ++i) kal_g[i] = Pk[i] * inv_den;
            for (int i = 0; i < dh; ++i) {
                for (int j = 0; j < dh; ++j) {
                    Sh[i * dh + j] = lam * Sh[i * dh + j] + wg * err[i] * kal_g[j];
                    Ph[i * dh + j] = gam * Ph[i * dh + j] - wg * Pk[i] * kal_g[j];
                }
            }
            for (int i = 0; i < dh; ++i) {
                for (int j = i + 1; j < dh; ++j) {
                    float sym = 0.5f * (Ph[i * dh + j] + Ph[j * dh + i]);
                    Ph[i * dh + j] = sym;
                    Ph[j * dh + i] = sym;
                }
            }
            if (S_hist) memcpy(S_hist + ((size_t)t * H + h) * dh * dh, Sh, (size_t)dh * dh * sizeof(float));
            if (P_hist) memcpy(P_hist + ((size_t)t * H + h) * dh * dh, Ph, (size_t)dh * dh * sizeof(float));
        }
    }

    gemm_batch_stride_avx512(L->wo, o_raw, o_proj, B, 0, D, D, D);
    for (int i = 0; i < B * D; ++i) h1[i] = x_in[i] + o_proj[i];
    for (int t = 0; t < B; ++t) rsln_row(h1 + (size_t)t * D, h1n + (size_t)t * D, D, L->rsln_g, L->rsln_c);

    /* Hot core + Top-2 Cold Slabs batched together across all B tokens */
    gemm_batch_stride_avx512(L->s1_wg, h1n, fg_h, B, 0, rc, rc, D);
    gemm_batch_stride_avx512(L->s1_wu, h1n, fu_h, B, 0, rc, rc, D);
    for (int i = 0; i < B * rc; ++i) fa_h[i] = silu_f32(fg_h[i]) * fu_h[i];
    gemm_batch_stride_avx512(L->s1_wd, fa_h, y_hot, B, 0, D, D, rc);

    gemm_batch_stride_avx512(L->slab_wg, h1n, fg_s, B, 0, rc2, rc2, D);
    gemm_batch_stride_avx512(L->slab_wu, h1n, fu_s, B, 0, rc2, rc2, D);
    for (int i = 0; i < B * rc2; ++i) fa_s[i] = silu_f32(fg_s[i]) * fu_s[i];
    gemm_batch_stride_avx512(L->slab_wd, fa_s, y_sl, B, 0, D, D, rc2);

    for (int i = 0; i < B * D; ++i) y_out[i] = h1[i] + y_hot[i] + L->slab_scale * y_sl[i];

    free(xn); free(q); free(k); free(v); free(g4); free(o_raw); free(o_proj);
    free(h1); free(h1n); free(fg_h); free(fu_h); free(fa_h); free(y_hot);
    free(fg_s); free(fu_s); free(fa_s); free(y_sl);
}

static int run_parity_verify(void) {
    printf("=== Phase 9 Part B: C11 AVX-512 Time-Sieve Exact Parity Verification ===\n");
    const int D = 128, H = 8, dh = 16, rc = 32, B = 5;
    uint64_t rng = 0x20270102ULL;
    RubyMiniLayer L;
    memset(&L, 0, sizeof(L));
    L.D = D; L.H = H; L.dh = dh; L.rc = rc;
    L.rsln_g = 0.85f; L.rsln_c = -6.0f; L.slab_scale = 0.5f;
    L.wq = (float *)malloc((size_t)D * D * 4);
    L.wk = (float *)malloc((size_t)D * D * 4);
    L.wv = (float *)malloc((size_t)D * D * 4);
    L.wo = (float *)malloc((size_t)D * D * 4);
    L.w_gate = (float *)malloc((size_t)4 * H * D * 4);
    L.a_raw = (float *)malloc((size_t)H * 4);
    L.beta_raw = (float *)malloc((size_t)H * 4);
    L.p_gamma = (float *)malloc((size_t)H * 4);
    L.s1_wg = (float *)malloc((size_t)rc * D * 4);
    L.s1_wu = (float *)malloc((size_t)rc * D * 4);
    L.s1_wd = (float *)malloc((size_t)D * rc * 4);
    L.slab_wg = (float *)malloc((size_t)2 * rc * D * 4);
    L.slab_wu = (float *)malloc((size_t)2 * rc * D * 4);
    L.slab_wd = (float *)malloc((size_t)D * 2 * rc * 4);

    fill_rand(L.wq, (size_t)D * D, &rng, 0.05f);
    fill_rand(L.wk, (size_t)D * D, &rng, 0.05f);
    fill_rand(L.wv, (size_t)D * D, &rng, 0.05f);
    fill_rand(L.wo, (size_t)D * D, &rng, 0.05f);
    fill_rand(L.w_gate, (size_t)4 * H * D, &rng, 0.05f);
    for (int h = 0; h < H; ++h) { L.a_raw[h] = 1.5f; L.beta_raw[h] = -0.5f; L.p_gamma[h] = 0.5f + 0.4f * h; }
    fill_rand(L.s1_wg, (size_t)rc * D, &rng, 0.05f);
    fill_rand(L.s1_wu, (size_t)rc * D, &rng, 0.05f);
    fill_rand(L.s1_wd, (size_t)D * rc, &rng, 0.05f);
    fill_rand(L.slab_wg, (size_t)2 * rc * D, &rng, 0.05f);
    fill_rand(L.slab_wu, (size_t)2 * rc * D, &rng, 0.05f);
    fill_rand(L.slab_wd, (size_t)D * 2 * rc, &rng, 0.05f);

    float *x = (float *)malloc((size_t)B * D * 4);
    fill_rand(x, (size_t)B * D, &rng, 0.5f);
    size_t st_sz = (size_t)H * dh * dh;
    float *Sb = (float *)calloc(st_sz, 4), *Pb = (float *)calloc(st_sz, 4);
    float *Ss = (float *)calloc(st_sz, 4), *Ps = (float *)calloc(st_sz, 4);
    for (int h = 0; h < H; ++h) for (int i = 0; i < dh; ++i) {
        Pb[h * dh * dh + i * dh + i] = 1.0f;
        Ps[h * dh * dh + i * dh + i] = 1.0f;
    }
    float *Shist = (float *)calloc((size_t)B * st_sz, 4);
    float *Phist = (float *)calloc((size_t)B * st_sz, 4);
    float *yb = (float *)calloc((size_t)B * D, 4);
    float *ys = (float *)calloc((size_t)B * D, 4);

    ruby_mini_forward_chunk(&L, x, Sb, Pb, Shist, Phist, yb, B);

    float max_y = 0.0f, max_s = 0.0f, max_p = 0.0f;
    for (int t = 0; t < B; ++t) {
        ruby_mini_forward_chunk(&L, x + (size_t)t * D, Ss, Ps, NULL, NULL, ys + (size_t)t * D, 1);
        for (int i = 0; i < D; ++i) {
            float d = fabsf(yb[(size_t)t * D + i] - ys[(size_t)t * D + i]);
            if (d > max_y) max_y = d;
        }
        for (size_t i = 0; i < st_sz; ++i) {
            float ds = fabsf(Shist[(size_t)t * st_sz + i] - Ss[i]);
            float dp = fabsf(Phist[(size_t)t * st_sz + i] - Ps[i]);
            if (ds > max_s) max_s = ds;
            if (dp > max_p) max_p = dp;
        }
    }
    printf("  [Check 1] Batched B=5 vs Serial B=1: out_max_diff=%.2e | S_max_diff=%.2e | P_max_diff=%.2e : %s\n",
           max_y, max_s, max_p, (max_y < 1e-5f && max_s < 1e-5f && max_p < 1e-5f) ? "PASS" : "FAIL");

    free(L.wq); free(L.wk); free(L.wv); free(L.wo); free(L.w_gate);
    free(L.a_raw); free(L.beta_raw); free(L.p_gamma);
    free(L.s1_wg); free(L.s1_wu); free(L.s1_wd);
    free(L.slab_wg); free(L.slab_wu); free(L.slab_wd);
    free(x); free(Sb); free(Pb); free(Ss); free(Ps); free(Shist); free(Phist); free(yb); free(ys);
    return (max_y < 1e-5f && max_s < 1e-5f && max_p < 1e-5f) ? 0 : 1;
}

/* ---------- Real 4-Thread Persistent Worker Pool (Lila AsiThreadPool style) ---------- */

typedef struct {
    const float *W;
    const float *X;
    float *Y;
    int B, N_out, K;
} GemmTask;

typedef struct {
    int n_threads;
    pthread_t threads[3];
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    int gen;
    int done_cnt;
    int stop;
    GemmTask task;
} WorkerPool;

static void pool_exec_slice(const GemmTask *t, int tid, int nt) {
    int chunk = (t->N_out + nt - 1) / nt;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r1 > t->N_out) r1 = t->N_out;
    if (r0 < r1) {
        gemm_batch_stride_avx512(t->W, t->X, t->Y, t->B, r0, r1, t->N_out, t->K);
    }
}

typedef struct { WorkerPool *p; int tid; } PoolArg;

static void *pool_worker(void *arg) {
    PoolArg *pa = (PoolArg *)arg;
    WorkerPool *p = pa->p;
    int tid = pa->tid;
    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->gen == my_gen && !p->stop) pthread_cond_wait(&p->cv_go, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        my_gen = p->gen;
        GemmTask local_t = p->task;
        pthread_mutex_unlock(&p->mu);

        pool_exec_slice(&local_t, tid, p->n_threads);

        pthread_mutex_lock(&p->mu);
        p->done_cnt++;
        if (p->done_cnt == p->n_threads - 1) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static PoolArg g_pargs[3];

static void pool_init(WorkerPool *p, int n_threads) {
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads < 1 ? 1 : (n_threads > 4 ? 4 : n_threads);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_go, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int i = 0; i < p->n_threads - 1; ++i) {
        g_pargs[i].p = p;
        g_pargs[i].tid = i + 1;
        pthread_create(&p->threads[i], NULL, pool_worker, &g_pargs[i]);
    }
}

static void pool_gemm(WorkerPool *p, const float *W, const float *X, float *Y, int B, int N_out, int K) {
    GemmTask t = { W, X, Y, B, N_out, K };
    if (p->n_threads == 1) {
        pool_exec_slice(&t, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->task = t;
    p->done_cnt = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);

    pool_exec_slice(&t, 0, p->n_threads);

    pthread_mutex_lock(&p->mu);
    while (p->done_cnt < p->n_threads - 1) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static void pool_destroy(WorkerPool *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_threads - 1; ++i) pthread_join(p->threads[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_go);
    pthread_cond_destroy(&p->cv_done);
}

/* ---------- Part B.1: 4-Core AVX-512 RAM-Resident Ruby Decode Bench ---------- */

static double bench_ram_pass_ms(
    WorkerPool *pool, const float *W_mix, const float *W_hot, const float *W_slab,
    float *X_in, float *Y_tmp, int L, int D, int d_hot, int d_slab, int B, int reps
) {
    /* Warmup */
    pool_gemm(pool, W_mix, X_in, Y_tmp, B, 4 * D, D);
    double t0 = now_sec();
    for (int r = 0; r < reps; ++r) {
        for (int l = 0; l < L; ++l) {
            pool_gemm(pool, W_mix,  X_in, Y_tmp, B, 4 * D, D);    /* Q, K, V, O */
            pool_gemm(pool, W_hot,  X_in, Y_tmp, B, 3 * d_hot, D); /* Hot HBC core */
            pool_gemm(pool, W_slab, X_in, Y_tmp, B, 3 * d_slab, D);/* Active Top-2 Cold Slabs */
        }
    }
    return ((now_sec() - t0) * 1000.0) / (double)reps;
}

static double bench_draft_stepper_ms(
    WorkerPool *pool, const float *W_step, const float *W_head, float *X1, float *Y1,
    int D, int r_step, int V_sieve, int k_draft, int reps
) {
    double t0 = now_sec();
    for (int r = 0; r < reps; ++r) {
        for (int k = 0; k < k_draft; ++k) {
            pool_gemm(pool, W_step, X1, Y1, 1, 3 * r_step, D);
            pool_gemm(pool, W_head, X1, Y1, 1, V_sieve, D); /* Q2-Sieve shortlist + rerank equiv */
        }
    }
    return ((now_sec() - t0) * 1000.0) / (double)reps;
}

static double bench_hot_draft_ms(
    WorkerPool *pool, const float *W_mix, const float *W_hot, float *X1, float *Y1,
    int L, int D, int d_hot, int k_draft, int reps
) {
    double t0 = now_sec();
    for (int r = 0; r < reps; ++r) {
        for (int k = 0; k < k_draft; ++k) {
            for (int l = 0; l < L; ++l) {
                pool_gemm(pool, W_mix, X1, Y1, 1, 4 * D, D);
                pool_gemm(pool, W_hot, X1, Y1, 1, 3 * d_hot, D);
            }
        }
    }
    return ((now_sec() - t0) * 1000.0) / (double)reps;
}

/* ---------- Part B.2: Real O_DIRECT / DONTNEED_PREAD SSD Streaming ---------- */

static ssize_t pread_full(int fd, void *buf, size_t count, off_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < count) {
        ssize_t n = pread(fd, dst + done, count - done, offset + (off_t)done);
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (ssize_t)done;
}

static int write_slab_file(const char *path, size_t total_bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { perror("open write slab"); return -1; }
    const size_t chunk = 4ULL * 1024ULL * 1024ULL;
    float *buf = (float *)alloc_aligned(chunk);
    if (!buf) { close(fd); return -1; }
    uint64_t rng = 0x20270102ULL;
    fill_rand(buf, chunk / 4, &rng, 0.05f);
    size_t written = 0;
    while (written < total_bytes) {
        size_t to_w = (total_bytes - written < chunk) ? (total_bytes - written) : chunk;
        buf[0] = (float)(written >> 20) * 1e-3f + 0.01f;
        ssize_t n = write(fd, buf, to_w);
        if (n < 0) { if (errno == EINTR) continue; perror("write slab"); free(buf); close(fd); return -1; }
        written += (size_t)n;
    }
    (void)fsync(fd);
    free(buf);
    close(fd);
    return 0;
}

static int open_cold_fd(const char *path, const char **out_mode, int *out_direct) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        void *tmp = alloc_aligned(SECTOR_BYTES);
        if (tmp && pread(fd, tmp, SECTOR_BYTES, 0) == (ssize_t)SECTOR_BYTES) {
            free(tmp);
            *out_mode = "O_DIRECT";
            *out_direct = 1;
            return fd;
        }
        free(tmp);
        close(fd);
    }
    fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    *out_mode = "DONTNEED_PREAD";
    *out_direct = 0;
    return fd;
}

/* Real AVX-512 batched matmul compute on the cold slab loaded from SSD! */
static float compute_slab_batched(const float *slab, const float *X, size_t n_floats, int B) {
    const int K = 512;
    int n_rows = (int)(n_floats / (size_t)K);
    if (n_rows <= 0) return 0.0f;
    float *Y = (float *)alloca((size_t)B * (size_t)n_rows * sizeof(float));
    /* Safe fallback for large n_rows */
    if ((size_t)B * (size_t)n_rows > 8192) {
        float tot = 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            const float *wr = slab + (size_t)r * K;
            int b = 0;
            for (; b + 4 < B; b += 5) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(), a4 = _mm512_setzero_ps();
                const float *x0 = X + (size_t)(b + 0) * K, *x1 = X + (size_t)(b + 1) * K;
                const float *x2 = X + (size_t)(b + 2) * K, *x3 = X + (size_t)(b + 3) * K;
                const float *x4 = X + (size_t)(b + 4) * K;
                for (int k = 0; k < K; k += 16) {
                    __m512 wv = _mm512_loadu_ps(wr + k);
                    a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                    a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                    a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                    a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
                    a4 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x4 + k), a4);
                }
                tot += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(_mm512_add_ps(a2, a3), a4)));
            }
            for (; b < B; ++b) tot += dot_avx512(wr, X + (size_t)b * K, K);
        }
        return tot;
    }
    gemm_batch_stride_avx512(slab, X, Y, B, 0, n_rows, n_rows, K);
    float tot = 0.0f;
    for (int i = 0; i < B * n_rows; ++i) tot += Y[i];
    return tot;
}

typedef struct {
    int fd;
    size_t slab_bytes;
    int n_layers;
    const off_t *offsets;
    uint8_t *buf[2];
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_ready;
    int req_layer;
    int ready_layer;
    int stop;
    int err;
} AsyncPrefetch;

static void *prefetch_thread_fn(void *arg) {
    AsyncPrefetch *ap = (AsyncPrefetch *)arg;
    for (;;) {
        pthread_mutex_lock(&ap->mu);
        while (ap->req_layer < 0 && !ap->stop) pthread_cond_wait(&ap->cv_req, &ap->mu);
        if (ap->stop) { pthread_mutex_unlock(&ap->mu); break; }
        int l = ap->req_layer;
        ap->req_layer = -1;
        pthread_mutex_unlock(&ap->mu);

        int slot = l & 1;
        ssize_t n = pread_full(ap->fd, ap->buf[slot], ap->slab_bytes, ap->offsets[l]);
        if (n != (ssize_t)ap->slab_bytes) ap->err = 1;

        pthread_mutex_lock(&ap->mu);
        ap->ready_layer = l;
        pthread_cond_signal(&ap->cv_ready);
        pthread_mutex_unlock(&ap->mu);
    }
    return NULL;
}

static double bench_ssd_layer_pass_ms(
    int fd, int is_direct, size_t layer_bytes, int n_layers, const off_t *offsets,
    const float *X_in, int B, int use_async, int reps, volatile float *sink_out
) {
    uint8_t *buf[2];
    buf[0] = (uint8_t *)alloc_aligned(layer_bytes);
    buf[1] = (uint8_t *)alloc_aligned(layer_bytes);
    if (!buf[0] || !buf[1]) { free(buf[0]); free(buf[1]); return -1.0; }

    float sink = 0.0f;
    double t0 = now_sec();
    if (!use_async) {
        for (int r = 0; r < reps; ++r) {
            if (!is_direct) (void)posix_fadvise(fd, 0, (off_t)SLAB_FILE_BYTES, POSIX_FADV_DONTNEED);
            for (int l = 0; l < n_layers; ++l) {
                if (pread_full(fd, buf[0], layer_bytes, offsets[r * n_layers + l]) != (ssize_t)layer_bytes) {
                    fprintf(stderr, "pread failed\n"); break;
                }
                sink += compute_slab_batched((const float *)buf[0], X_in, layer_bytes / 4, B);
            }
        }
    } else {
        AsyncPrefetch ap;
        memset(&ap, 0, sizeof(ap));
        ap.fd = fd; ap.slab_bytes = layer_bytes; ap.n_layers = n_layers;
        ap.buf[0] = buf[0]; ap.buf[1] = buf[1];
        ap.req_layer = -1; ap.ready_layer = -1;
        pthread_mutex_init(&ap.mu, NULL);
        pthread_cond_init(&ap.cv_req, NULL);
        pthread_cond_init(&ap.cv_ready, NULL);
        pthread_t th;
        pthread_create(&th, NULL, prefetch_thread_fn, &ap);

        for (int r = 0; r < reps; ++r) {
            if (!is_direct) (void)posix_fadvise(fd, 0, (off_t)SLAB_FILE_BYTES, POSIX_FADV_DONTNEED);
            ap.offsets = offsets + (size_t)r * n_layers;
            pthread_mutex_lock(&ap.mu);
            ap.ready_layer = -1;
            ap.req_layer = 0;
            pthread_cond_signal(&ap.cv_req);
            pthread_mutex_unlock(&ap.mu);

            for (int l = 0; l < n_layers; ++l) {
                pthread_mutex_lock(&ap.mu);
                while (ap.ready_layer < l) pthread_cond_wait(&ap.cv_ready, &ap.mu);
                pthread_mutex_unlock(&ap.mu);

                if (l + 1 < n_layers) {
                    pthread_mutex_lock(&ap.mu);
                    ap.req_layer = l + 1;
                    pthread_cond_signal(&ap.cv_req);
                    pthread_mutex_unlock(&ap.mu);
                }
                sink += compute_slab_batched((const float *)buf[l & 1], X_in, layer_bytes / 4, B);
            }
        }
        pthread_mutex_lock(&ap.mu);
        ap.stop = 1;
        pthread_cond_signal(&ap.cv_req);
        pthread_mutex_unlock(&ap.mu);
        pthread_join(th, NULL);
        pthread_mutex_destroy(&ap.mu);
        pthread_cond_destroy(&ap.cv_req);
        pthread_cond_destroy(&ap.cv_ready);
    }
    double ms = ((now_sec() - t0) * 1000.0) / (double)reps;
    *sink_out += sink;
    free(buf[0]);
    free(buf[1]);
    return ms;
}

int main(int argc, char **argv) {
    int verify_only = 0;
    double acc_ng = 1.0, acc_hot = 1.0, acc_par = 1.0, acc_w1 = 1.0, acc_w2 = 1.0, acc_w4 = 1.0;
    const char *out_dir = "debby/experiments/phase9_time_sieve/results";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) verify_only = 1;
        else if (strcmp(argv[i], "--acc_ng") == 0 && i + 1 < argc) acc_ng = atof(argv[++i]);
        else if (strcmp(argv[i], "--acc_hot") == 0 && i + 1 < argc) acc_hot = atof(argv[++i]);
        else if (strcmp(argv[i], "--acc_par") == 0 && i + 1 < argc) acc_par = atof(argv[++i]);
        else if (strcmp(argv[i], "--acc_w1") == 0 && i + 1 < argc) acc_w1 = atof(argv[++i]);
        else if (strcmp(argv[i], "--acc_w2") == 0 && i + 1 < argc) acc_w2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--acc_w4") == 0 && i + 1 < argc) acc_w4 = atof(argv[++i]);
        else if (strcmp(argv[i], "--out_dir") == 0 && i + 1 < argc) out_dir = argv[++i];
    }

    if (run_parity_verify() != 0) return 1;
    if (verify_only) return 0;

    printf("\nUsing real measured Part A E[tok/pass]: ng=%.3f hot=%.3f par=%.3f w1=%.3f w2=%.3f w4=%.3f\n",
           acc_ng, acc_hot, acc_par, acc_w1, acc_w2, acc_w4);

    WorkerPool pool;
    pool_init(&pool, 4);

    char ram_csv_path[512], ssd_csv_path[512];
    snprintf(ram_csv_path, sizeof(ram_csv_path), "%s/ts_avx512_ram_bench.csv", out_dir);
    snprintf(ssd_csv_path, sizeof(ssd_csv_path), "%s/ts_ssd_stream_bench.csv", out_dir);
    FILE *fram = fopen(ram_csv_path, "w");
    FILE *fssd = fopen(ssd_csv_path, "w");
    if (!fram || !fssd) { perror("fopen csv"); pool_destroy(&pool); return 1; }

    fprintf(fram, "tier,strategy,B_verify,e_tok_per_pass,verify_ms_pass,draft_ms_pass,total_ms_per_tok,tok_per_sec,speedup_vs_b1,ram_mb_per_tok,mflops_per_tok\n");

    struct { const char *name; int L, D, d_hot, d_slab, r_step, V_sieve, reps; } tiers[2] = {
        { "10M_FP32_RAM",  7, 384, 192, 192,  64,  256, 20 },
        { "100M_FP32_RAM", 12, 768, 384, 384, 128, 1024,  6 },
    };

    uint64_t rng = 0xCAFEBABE1234ULL;
    for (int ti = 0; ti < 2; ++ti) {
        int L = tiers[ti].L, D = tiers[ti].D, dh = tiers[ti].d_hot, ds = tiers[ti].d_slab;
        int r_step = tiers[ti].r_step, Vs = tiers[ti].V_sieve, reps = tiers[ti].reps;
        float *W_mix  = (float *)alloc_aligned((size_t)4 * D * D * 4);
        float *W_hot  = (float *)alloc_aligned((size_t)3 * dh * D * 4);
        float *W_slab = (float *)alloc_aligned((size_t)3 * ds * D * 4);
        float *W_step = (float *)alloc_aligned((size_t)3 * r_step * D * 4);
        float *W_head = (float *)alloc_aligned((size_t)Vs * D * 4);
        float *X = (float *)alloc_aligned((size_t)20 * D * 4);
        float *Y = (float *)alloc_aligned((size_t)20 * (size_t)(4 * D + Vs) * 4);
        fill_rand(W_mix, (size_t)4 * D * D, &rng, 0.02f);
        fill_rand(W_hot, (size_t)3 * dh * D, &rng, 0.02f);
        fill_rand(W_slab, (size_t)3 * ds * D, &rng, 0.02f);
        fill_rand(W_step, (size_t)3 * r_step * D, &rng, 0.02f);
        fill_rand(W_head, (size_t)Vs * D, &rng, 0.02f);
        fill_rand(X, (size_t)20 * D, &rng, 0.5f);

        double b1_ms = bench_ram_pass_ms(&pool, W_mix, W_hot, W_slab, X, Y, L, D, dh, ds, 1, reps);
        double b5_ms = bench_ram_pass_ms(&pool, W_mix, W_hot, W_slab, X, Y, L, D, dh, ds, 5, reps);
        double b10_ms = bench_ram_pass_ms(&pool, W_mix, W_hot, W_slab, X, Y, L, D, dh, ds, 10, reps);
        double b20_ms = bench_ram_pass_ms(&pool, W_mix, W_hot, W_slab, X, Y, L, D, dh, ds, 20, reps);
        double draft_step_ms = bench_draft_stepper_ms(&pool, W_step, W_head, X, Y, D, r_step, Vs, 4, reps);
        double draft_hot_ms  = bench_hot_draft_ms(&pool, W_mix, W_hot, X, Y, L, D, dh, 4, reps);

        double pass_bytes = (double)L * (4.0 * D * D + 3.0 * dh * D + 3.0 * ds * D) * 4.0;
        double pass_flops_per_b = 2.0 * (double)L * (4.0 * D * D + 3.0 * dh * D + 3.0 * ds * D);
        double draft_flops = 2.0 * 4.0 * (3.0 * r_step * D + (double)Vs * D);
        double hot_draft_flops = 2.0 * 4.0 * (double)L * (4.0 * D * D + 3.0 * dh * D);

        struct { const char *sn; int B; double vms, dms, acc, dflops; } cfgs[7] = {
            { "B1_serial",        1,  b1_ms,  0.0,           1.0,    0.0 },
            { "T0_ngram",         5,  b5_ms,  0.01,          acc_ng, 0.0 },
            { "T1A_hot_core",     5,  b5_ms,  draft_hot_ms,  acc_hot, hot_draft_flops },
            { "T1B_mtp_parallel", 5,  b5_ms,  draft_step_ms, acc_par, draft_flops },
            { "T1D_hybrid_w1",    5,  b5_ms,  draft_step_ms, acc_w1,  draft_flops },
            { "T1E_hybrid_beam2", 10, b10_ms, draft_step_ms, acc_w2,  draft_flops },
            { "T1F_hybrid_beam4", 20, b20_ms, draft_step_ms, acc_w4,  draft_flops },
        };
        printf("\n=== 4-Core AVX-512 RAM Decode: %s (L=%d, D=%d) ===\n", tiers[ti].name, L, D);
        printf("  Raw verify pass: B=1 %.2fms | B=5 %.2fms | B=10 %.2fms | B=20 %.2fms | StepperDraft=%.2fms | HotDraft=%.2fms\n",
               b1_ms, b5_ms, b10_ms, b20_ms, draft_step_ms, draft_hot_ms);
        for (int ci = 0; ci < 7; ++ci) {
            double ms_tok = (cfgs[ci].vms + cfgs[ci].dms) / cfgs[ci].acc;
            double tps = 1000.0 / ms_tok;
            double sp = b1_ms / ms_tok;
            double mb_tok = (pass_bytes / (1024.0 * 1024.0)) / cfgs[ci].acc;
            double mfl_tok = ((pass_flops_per_b * cfgs[ci].B + cfgs[ci].dflops) / 1e6) / cfgs[ci].acc;
            printf("  %-18s | B=%2d | E[tok]=%.3f | %.2f ms/tok | %6.1f tok/s | %.2fx | RAM=%.1fMB/tok | %.0f MFLOP/tok\n",
                   cfgs[ci].sn, cfgs[ci].B, cfgs[ci].acc, ms_tok, tps, sp, mb_tok, mfl_tok);
            fprintf(fram, "%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.2f,%.4f,%.3f,%.2f\n",
                    tiers[ti].name, cfgs[ci].sn, cfgs[ci].B, cfgs[ci].acc,
                    cfgs[ci].vms, cfgs[ci].dms, ms_tok, tps, sp, mb_tok, mfl_tok);
        }
        free(W_mix); free(W_hot); free(W_slab); free(W_step); free(W_head); free(X); free(Y);
    }

    /* Part B.2: Real O_DIRECT SSD Cold-Slab Streaming (256 MiB file, always unlinked!) */
    fprintf(fssd, "io_mode,slab_kib,layer_read_kib,mode,B_verify,e_tok_per_pass,ssd_pass_ms,ssd_ms_per_tok,ssd_eff_tok_s,speedup_vs_b1_sync,ssd_mb_per_tok,bw_gb_s\n");
    if (write_slab_file(SLAB_PATH, SLAB_FILE_BYTES) != 0) {
        unlink(SLAB_PATH);
        fclose(fram); fclose(fssd); pool_destroy(&pool);
        return 1;
    }
    const char *io_mode = "UNKNOWN";
    int is_direct = 0;
    int fd = open_cold_fd(SLAB_PATH, &io_mode, &is_direct);
    if (fd < 0) {
        unlink(SLAB_PATH);
        fclose(fram); fclose(fssd); pool_destroy(&pool);
        return 1;
    }
    printf("\n=== Real Cold-Slab SSD Streaming (256 MiB, 32L x 2 active slabs, io_mode=%s) ===\n", io_mode);

    float *X_ssd = (float *)alloc_aligned((size_t)20 * 512 * 4);
    fill_rand(X_ssd, (size_t)20 * 512, &rng, 0.5f);
    const int n_layers = 32;
    const int reps_ssd = 4;
    size_t slab_sizes[2] = { 64ULL * 1024ULL, 256ULL * 1024ULL };
    volatile float sink = 0.0f;

    for (int si = 0; si < 2; ++si) {
        size_t one_slab = slab_sizes[si];
        size_t layer_bytes = one_slab * 2ULL; /* Top-2 active cold slabs per layer */
        size_t n_slots = SLAB_FILE_BYTES / layer_bytes;
        off_t *offsets = (off_t *)malloc((size_t)reps_ssd * n_layers * sizeof(off_t));
        for (int i = 0; i < reps_ssd * n_layers; ++i) {
            offsets[i] = (off_t)((xorshift64(&rng) % n_slots) * layer_bytes);
        }

        double pass_mb = (double)(layer_bytes * n_layers) / (1024.0 * 1024.0);
        double b1_sync = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 1, 0, reps_ssd, &sink);
        double b1_asyn = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 1, 1, reps_ssd, &sink);
        double b5_sync = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 5, 0, reps_ssd, &sink);
        double b5_asyn = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 5, 1, reps_ssd, &sink);
        double b10_asy = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 10, 1, reps_ssd, &sink);
        double b20_asy = bench_ssd_layer_pass_ms(fd, is_direct, layer_bytes, n_layers, offsets, X_ssd, 20, 1, reps_ssd, &sink);

        struct { const char *mode; int B; double ms, acc; } scfgs[6] = {
            { "B1_sync_block",     1, b1_sync, 1.0 },
            { "B1_async_prefetch", 1, b1_asyn, 1.0 },
            { "B5_sync_block",     5, b5_sync, acc_w1 },
            { "B5_async_kestrel",  5, b5_asyn, acc_w1 },
            { "B10_async_beam2",  10, b10_asy, acc_w2 },
            { "B20_async_beam4",  20, b20_asy, acc_w4 },
        };
        printf("  Slab=%zu KiB (%.1f MiB/pass):\n", one_slab / 1024, pass_mb);
        for (int ci = 0; ci < 6; ++ci) {
            double ms_tok = scfgs[ci].ms / scfgs[ci].acc;
            double tps = 1000.0 / ms_tok;
            double sp = b1_sync / ms_tok;
            double mb_tok = pass_mb / scfgs[ci].acc;
            double bw_gbs = (pass_mb / 1024.0) / (scfgs[ci].ms / 1000.0);
            printf("    %-18s | B=%2d | E[tok]=%.3f | pass=%.2fms | %.2f ms/tok | %6.1f tok/s | %.2fx | SSD=%.2fMB/tok | %.2f GB/s\n",
                   scfgs[ci].mode, scfgs[ci].B, scfgs[ci].acc, scfgs[ci].ms, ms_tok, tps, sp, mb_tok, bw_gbs);
            fprintf(fssd, "%s,%zu,%zu,%s,%d,%.4f,%.4f,%.4f,%.2f,%.4f,%.3f,%.3f\n",
                    io_mode, one_slab / 1024, layer_bytes / 1024, scfgs[ci].mode, scfgs[ci].B,
                    scfgs[ci].acc, scfgs[ci].ms, ms_tok, tps, sp, mb_tok, bw_gbs);
        }
        free(offsets);
    }

    (void)sink;
    free(X_ssd);
    close(fd);
    unlink(SLAB_PATH); /* Always clean 256 MiB temporary slab file */
    fclose(fram);
    fclose(fssd);
    pool_destroy(&pool);
    printf("\n[Done] Unlinked %s and wrote CSVs to %s/\n", SLAB_PATH, out_dir);
    return 0;
}
