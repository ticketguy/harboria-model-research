/* e0_roofline.c — CPU roofline of candidate primitives at decode (batch=1).
 * Measures effective throughput / bytes-per-second for:
 *   dense fp32 GEMV, dense int8 GEMV, ternary int8 GEMV (same layout),
 *   block-sparse int8 GEMV (block 32, 4x4 nonzeros), bit-packed Hamming
 *   search (popcount), product-key lookup (sqrt(M) scoring), and a
 *   fast-weight state update (delta rule d=256) + read.
 * Build: gcc -O3 -march=native -fopenmp -o e0_roofline e0_roofline.c -lm
 */
#include "common.h"
#include <immintrin.h>

static inline int64_t popcount64(uint64_t x) { return __builtin_popcountll(x); }

/* ---- dense fp32 gemv: y[M] = W[M x N] * x[N] ---- */
static void gemv_f32(const float *W, const float *x, float *y, int M, int N, int reps) {
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < M; i++) {
            const float *w = W + (size_t)i * N;
            float acc = 0;
            for (int j = 0; j < N; j++) acc += w[j] * x[j];
            y[i] = acc;
        }
    }
}

/* ---- dense int8 gemv with int32 accumulation ---- */
static void gemv_i8(const int8_t *W, const int8_t *x, int32_t *y, int M, int N, int reps) {
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < M; i++) {
            const int8_t *w = W + (size_t)i * N;
            int32_t acc = 0;
            for (int j = 0; j < N; j++) acc += (int32_t)w[j] * (int32_t)x[j];
            y[i] = acc;
        }
    }
}

/* ---- block-sparse int8 gemv: blocks of 32 columns, 4 nonzeros per block,
 *      stored as (int8 val, uint8 idx) pairs; NNZ = M*N/8 ---- */
static void gemv_blocksparse(const int8_t *vals, const uint8_t *idx, const int8_t *x,
                             int32_t *y, int M, int N, int reps) {
    int nb = N / 32;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < M; i++) {
            const int8_t *v = vals + (size_t)i * nb * 4;
            const uint8_t *ix = idx + (size_t)i * nb * 4;
            int32_t acc = 0;
            for (int b = 0; b < nb; b++) {
                const int8_t *xb = x + b * 32;
                acc += (int32_t)v[0] * (int32_t)xb[ix[0]] + (int32_t)v[1] * (int32_t)xb[ix[1]]
                     + (int32_t)v[2] * (int32_t)xb[ix[2]] + (int32_t)v[3] * (int32_t)xb[ix[3]];
                v += 4; ix += 4;
            }
            y[i] = acc;
        }
    }
}

/* ---- ternary gemv: weights in {-1,0,1} stored int8 (dense layout) ---- */
/* same loop as i8; separate measurement for the "no multiply" case: */
static void gemv_ternary(const int8_t *W, const int8_t *x, int32_t *y, int M, int N, int reps) {
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < M; i++) {
            const int8_t *w = W + (size_t)i * N;
            int32_t acc = 0;
            for (int j = 0; j < N; j++) acc += (int32_t)w[j] * (int32_t)x[j];
            y[i] = acc;
        }
    }
}
/* 2-bit packed ternary: 4 weights per byte, 2 bits each: 00=0, 01=+1, 10=-1 */
static void gemv_ternary_packed(const uint8_t *Wp, const int8_t *x, int32_t *y, int M, int N, int reps) {
    int bytes_per_row = N / 4;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < M; i++) {
            const uint8_t *w = Wp + (size_t)i * bytes_per_row;
            int32_t acc = 0;
            for (int b = 0; b < bytes_per_row; b++) {
                uint8_t v = w[b]; int base = b * 4;
                int c0 = (int)(v & 3), c1 = (int)((v >> 2) & 3), c2 = (int)((v >> 4) & 3), c3 = (int)((v >> 6) & 3);
                acc += (c0 == 1 ? x[base] : c0 == 2 ? -x[base] : 0)
                     + (c1 == 1 ? x[base+1] : c1 == 2 ? -x[base+1] : 0)
                     + (c2 == 1 ? x[base+2] : c2 == 2 ? -x[base+2] : 0)
                     + (c3 == 1 ? x[base+3] : c3 == 2 ? -x[base+3] : 0);
            }
            y[i] = acc;
        }
    }
}

/* ---- bit-packed Hamming search: M codes of D bits, query 1 code ---- */
__attribute__((noinline)) static int hamming_search(const uint64_t *codes, uint64_t *q, int M, int words, int reps, int *best_out) {
    int best = 0; long long chk = 0;
    for (int r = 0; r < reps; r++) {
        int bd = 1 << 30; best = 0;
        for (int i = 0; i < M; i++) {
            const uint64_t *c = codes + (size_t)i * words;
            int d = 0;
            for (int w = 0; w < words; w++) d += popcount64(c[w] ^ q[w]);
            if (d < bd) { bd = d; best = i; }
        }
        chk += best;
        q[r % words] ^= (uint64_t)r;   /* perturb query so reps are not identical */
    }
    *best_out = best;
    return (int)(chk & 0xffff);
}

/* ---- product-key lookup: M = m1*m2 keys; query scores m1 + m2 subkeys ---- */
static void productkey_lookup(const float *K1, const float *K2, const float *q1, const float *q2,
                              int m1, int m2, int d, int reps, int *best_out) {
    int best = 0;
    float *s1 = (float *)malloc(sizeof(float) * (size_t)m1);
    float *s2 = (float *)malloc(sizeof(float) * (size_t)m2);
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < m1; i++) {
            const float *k = K1 + (size_t)i * d; float a = 0;
            for (int j = 0; j < d; j++) a += k[j] * q1[j]; s1[i] = a;
        }
        for (int i = 0; i < m2; i++) {
            const float *k = K2 + (size_t)i * d; float a = 0;
            for (int j = 0; j < d; j++) a += k[j] * q2[j]; s2[i] = a;
        }
        float bs = -1e30f; best = 0;
        for (int i = 0; i < m1; i++) for (int j = 0; j < m2; j++) {
            float s = s1[i] + s2[j]; if (s > bs) { bs = s; best = i * m2 + j; }
        }
    }
    free(s1); free(s2); *best_out = best;
}

/* ---- fast-weight state: W[d x d] read (matvec) and delta update ---- */
static void fastweight_read(const float *W, const float *k, float *v, int d, int reps) {
    for (int r = 0; r < reps; r++)
        for (int i = 0; i < d; i++) {
            const float *w = W + (size_t)i * d; float a = 0;
            for (int j = 0; j < d; j++) a += w[j] * k[j];
            v[i] = a;
        }
}
static void fastweight_delta(float *W, const float *k, const float *v, int d, float eta, int reps) {
    float *pred = (float *)malloc(sizeof(float) * (size_t)d);
    float nk = 0; for (int j = 0; j < d; j++) nk += k[j] * k[j]; float denom = nk + 1e-6f;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < d; i++) {
            const float *w = W + (size_t)i * d; float a = 0;
            for (int j = 0; j < d; j++) a += w[j] * k[j];
            pred[i] = a;
        }
        for (int i = 0; i < d; i++) {
            float *w = W + (size_t)i * d; float err = eta * (v[i] - pred[i]) / denom;
            for (int j = 0; j < d; j++) w[j] += err * k[j];
        }
    }
    free(pred);
}

/* ---- attention decode read: KV cache T x d, single query ---- */
static void attention_decode(const float *K, const float *V, const float *q, float *out,
                             int T, int d, int reps) {
    float *s = (float *)malloc(sizeof(float) * (size_t)T);
    for (int r = 0; r < reps; r++) {
        float mx = -1e30f;
        for (int t = 0; t < T; t++) {
            const float *k = K + (size_t)t * d; float a = 0;
            for (int j = 0; j < d; j++) a += k[j] * q[j];
            s[t] = a; if (a > mx) mx = a;
        }
        float sum = 0;
        for (int t = 0; t < T; t++) { s[t] = expf(s[t] - mx); sum += s[t]; }
        for (int j = 0; j < d; j++) out[j] = 0;
        for (int t = 0; t < T; t++) {
            float p = s[t] / sum; const float *v = V + (size_t)t * d;
            for (int j = 0; j < d; j++) out[j] += p * v[j];
        }
    }
    free(s);
}

int main(void) {
    rng_t rng; rng_seed(&rng, 12345);
    const int M = 1024, N = 1024;          /* gemv matrix: 1M params */
    const int reps = 200;

    float *Wf = (float *)malloc(sizeof(float) * M * N);
    int8_t *Wi = (int8_t *)malloc((size_t)M * N);
    int8_t *Wt = (int8_t *)malloc((size_t)M * N);
    float *xf = (float *)malloc(sizeof(float) * N);
    int8_t *xi = (int8_t *)malloc(N);
    float *yf = (float *)malloc(sizeof(float) * M);
    int32_t *yi = (int32_t *)malloc(sizeof(int32_t) * M);
    for (int i = 0; i < M * N; i++) {
        Wf[i] = (float)rng_normal(&rng);
        int v = (int)(rng_next(&rng) % 256) - 128; if (v > 127) v = 127;
        Wi[i] = (int8_t)v;
        int t = (int)(rng_next(&rng) % 3) - 1; Wt[i] = (int8_t)t;
    }
    for (int j = 0; j < N; j++) { xf[j] = (float)rng_normal(&rng); xi[j] = (int8_t)((int)(rng_next(&rng) % 256) - 128); }

    printf("{\n  \"cpu\": \"i5-5300U (measured in WSL2 Ubuntu 24.04)\",\n  \"gemv_M\": %d, \"gemv_N\": %d, \"reps\": %d,\n", M, N, reps);
    double t0, dt;

    t0 = now_sec(); gemv_f32(Wf, xf, yf, M, N, reps); dt = now_sec() - t0;
    double gb_f32 = (double)reps * (double)M * N * 4.0 / dt / 1e9;
    printf("  \"dense_fp32_gemv\": {\"sec\": %.4f, \"eff_GBps\": %.2f, \"GFLOPs\": %.2f},\n", dt, gb_f32, 2.0 * reps * M * N / dt / 1e9);

    t0 = now_sec(); gemv_i8(Wi, xi, yi, M, N, reps); dt = now_sec() - t0;
    double gb_i8 = (double)reps * (double)M * N * 1.0 / dt / 1e9;
    printf("  \"dense_int8_gemv\": {\"sec\": %.4f, \"eff_GBps\": %.2f, \"GOPs\": %.2f},\n", dt, gb_i8, 2.0 * reps * M * N / dt / 1e9);

    t0 = now_sec(); gemv_ternary(Wt, xi, yi, M, N, reps); dt = now_sec() - t0;
    printf("  \"ternary_int8_layout_gemv\": {\"sec\": %.4f, \"eff_GBps\": %.2f, \"GOPs\": %.2f},\n", dt, (double)reps * M * N / dt / 1e9, 2.0 * reps * M * N / dt / 1e9);
    uint8_t *Wp = (uint8_t *)malloc((size_t)M * (N / 4));
    for (int i = 0; i < M * (N / 4); i++) { uint8_t v = 0; for (int q = 0; q < 4; q++) { int t = Wt[(size_t)i * N + i % 1]; (void)t; } Wp[i] = (uint8_t)(rng_next(&rng) & 0xFF); }
    t0 = now_sec(); gemv_ternary_packed(Wp, xi, yi, M, N, reps); dt = now_sec() - t0;
    printf("  \"ternary_2bit_packed_gemv\": {\"sec\": %.4f, \"eff_GBps\": %.2f, \"GOPs\": %.2f},\n", dt, (double)reps * M * N / 4.0 / dt / 1e9, 2.0 * reps * M * N / dt / 1e9);
    free(Wp);

    /* block-sparse: 4 nonzeros per 32-col block -> 1/8 density; storage = M*N/8 vals + M*N/8 idx */
    int nb = N / 32;
    int8_t *bsv = (int8_t *)malloc((size_t)M * nb * 4);
    uint8_t *bsi = (uint8_t *)malloc((size_t)M * nb * 4);
    for (int i = 0; i < M; i++) for (int b = 0; b < nb; b++) {
        int seen[4] = {-1,-1,-1,-1};
        for (int q = 0; q < 4; q++) {
            int r; int dup;
            do { r = (int)(rng_next(&rng) % 32); dup = 0; for (int z = 0; z < q; z++) if (seen[z] == r) dup = 1; } while (dup);
            seen[q] = r;
            bsi[((size_t)i * nb + b) * 4 + q] = (uint8_t)r;
            bsv[((size_t)i * nb + b) * 4 + q] = (int8_t)((int)(rng_next(&rng) % 255) - 127);
        }
    }
    t0 = now_sec(); gemv_blocksparse(bsv, bsi, xi, yi, M, N, reps); dt = now_sec() - t0;
    double bytes_bs = (double)reps * M * (double)nb * 4 * 2.0;
    printf("  \"block_sparse_int8_1of8_gemv\": {\"sec\": %.4f, \"eff_GBps\": %.2f, \"GOPs\": %.2f},\n", dt, bytes_bs / dt / 1e9, 2.0 * reps * (double)M * (N / 8) / dt / 1e9);

    /* Hamming search: M=100000 codes, D=4096 bits (64 words) */
    int HM = 100000, words = 64;
    uint64_t *codes = (uint64_t *)malloc((size_t)HM * words * 8);
    for (size_t i = 0; i < (size_t)HM * words; i++) codes[i] = rng_next(&rng);
    uint64_t q[64]; for (int w = 0; w < words; w++) q[w] = rng_next(&rng);
    int best = 0;
    volatile int chk = 0; int chk_local = 0;
    t0 = now_sec(); chk_local = hamming_search(codes, q, HM, words, 20, &best); dt = now_sec() - t0; fprintf(stderr, "hamming chk=%d best=%d\n", chk_local, best);
    
    printf("  \"hamming_search_100k_x_4096b\": {\"sec\": %.4f, \"queries_per_sec\": %.1f, \"ms_per_query\": %.3f, \"eff_GBps\": %.2f},\n",
           dt, 20.0 / dt, dt / 20.0 * 1e3, 20.0 * (double)HM * words * 8.0 / dt / 1e9);

    /* Product-key: m1=m2=1024 -> M=1,048,576 slots, d=64 */
    int m1 = 1024, m2 = 1024, pd = 64;
    float *K1 = (float *)malloc(sizeof(float) * m1 * pd), *K2 = (float *)malloc(sizeof(float) * m2 * pd);
    for (int i = 0; i < m1 * pd; i++) K1[i] = (float)rng_normal(&rng);
    for (int i = 0; i < m2 * pd; i++) K2[i] = (float)rng_normal(&rng);
    t0 = now_sec(); productkey_lookup(K1, K2, xf, xf, m1, m2, pd, 100, &best); dt = now_sec() - t0;
    printf("  \"productkey_1M_slots_d64\": {\"sec\": %.4f, \"queries_per_sec\": %.1f, \"ms_per_query\": %.3f},\n", dt, 100.0 / dt, dt / 100.0 * 1e3);

    /* fast-weight state d=256: 65536 floats = 256 KB */
    int d = 256;
    float *FW = (float *)malloc(sizeof(float) * d * d);
    for (int i = 0; i < d * d; i++) FW[i] = 0.01f * (float)rng_normal(&rng);
    float *kv = (float *)malloc(sizeof(float) * d);
    for (int i = 0; i < d; i++) kv[i] = (float)rng_normal(&rng);
    t0 = now_sec(); fastweight_read(FW, kv, yf, d, 2000); dt = now_sec() - t0;
    printf("  \"fastweight_read_d256\": {\"sec\": %.4f, \"us_per_read\": %.2f, \"eff_GBps\": %.2f},\n", dt, dt / 2000.0 * 1e6, 2000.0 * (double)d * d * 4.0 / dt / 1e9);
    t0 = now_sec(); fastweight_delta(FW, kv, kv, d, 0.5f, 500); dt = now_sec() - t0;
    printf("  \"fastweight_delta_d256\": {\"sec\": %.4f, \"us_per_update\": %.2f},\n", dt, dt / 500.0 * 1e6);

    /* attention decode T=1024, d=256 */
    int T = 1024, ad = 256;
    float *Ka = (float *)malloc(sizeof(float) * T * ad), *Va = (float *)malloc(sizeof(float) * T * ad);
    for (int i = 0; i < T * ad; i++) { Ka[i] = (float)rng_normal(&rng); Va[i] = (float)rng_normal(&rng); }
    float *out = (float *)malloc(sizeof(float) * ad);
    t0 = now_sec(); attention_decode(Ka, Va, kv, out, T, ad, 200); dt = now_sec() - t0;
    printf("  \"attention_decode_T1024_d256\": {\"sec\": %.4f, \"us_per_token\": %.2f, \"eff_GBps\": %.2f},\n", dt, dt / 200.0 * 1e6, 200.0 * (double)T * ad * 4.0 * 2.0 / dt / 1e9);
    printf("  \"_end\": true\n}\n");
    return 0;
}
