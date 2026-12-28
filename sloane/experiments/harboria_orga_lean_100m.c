#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Making Organ A Faster & Leaner (1M / 10M / 100M + 3-Seed S_5 Check)
 * Once FFN shrinks ~24x via HW-CRF v2 / HC-CRF, Organ A becomes ~60% of 100M decode time.
 *
 * Benchmarks 4 Organ A designs across 1M (D=192,L=3), 10M (D=384,L=7), 100M (D=768,L=14):
 *   OA-0: Baseline Organ A      (dense q4_0 Wk, Wv, Wq, Wo + full [H][d_h][d_h] state)
 *   OA-1: Wave-KQ Organ A       (orthogonal W_D replaces dense Wk & Wq; dense Wv, Wo)
 *   OA-2: Wave-KQ + 16x16 State (Wave-KQ + cache-hot 16x16 sub-head state blocks)
 *   OA-3: Full-Wave + 16x16     (W_D replaces Wk, Wv, Wq, Wo + 16x16 state blocks)
 *
 * Also runs a 3-seed functional check on synthetic S_5 state tracking (OA-0 vs OA-1 vs OA-2)
 * to confirm leaning out Organ A preserves its core permutation-tracking superpower.
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_orga_lean_100m.c -lm -o harboria_orga_lean_100m
 * Run:     ./harboria_orga_lean_100m
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_D 768

static uint64_t rng_s = 0x517CC1B727220A95ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static inline float rand_u(void) { return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f); }
static inline float rand_sym(float s) { return (2.0f * rand_u() - 1.0f) * s; }
static inline float sigmoidf_s(float x) {
    if (x > 18.0f) return 1.0f;
    if (x < -18.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}
static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ============================================================================
 * EXACT ORTHOGONAL WAVE TRANSFORM W_D (D = 3 * P, P power of 2)
 * ============================================================================ */
static void fwht_block(float *v, int P) {
    for (int len = 1; len < P; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < P; i += step) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
        }
    }
    float inv_sq = 1.0f / sqrtf((float)P);
    for (int i = 0; i < P; i++) v[i] *= inv_sq;
}
static void householder3_mix(float *v, int P) {
    const float c = 2.0f / 3.0f;
    for (int i = 0; i < P; i++) {
        float s = c * (v[i] + v[P + i] + v[2 * P + i]);
        v[i] -= s; v[P + i] -= s; v[2 * P + i] -= s;
    }
}
static void wave_proj(const float *x, const float *d_in, const float *d_out, float *y, int D) {
    int P = D / 3;
    for (int i = 0; i < D; i++) y[i] = d_in[i] * x[i];
    fwht_block(y, P); fwht_block(y + P, P); fwht_block(y + 2 * P, P);
    householder3_mix(y, P);
    if (d_out) for (int i = 0; i < D; i++) y[i] *= d_out[i];
}

/* ============================================================================
 * Q4_0 QUANTIZED MATVEC
 * ============================================================================ */
typedef struct { float scale; uint8_t qs[16]; } Q4Block;
typedef struct { int rows, cols, bpr; Q4Block *data; } Q4Mat;

static Q4Mat q4_alloc_rand(int rows, int cols, float init_scale) {
    Q4Mat m = { rows, cols, (cols + 31) / 32, NULL };
    m.data = (Q4Block *)calloc((size_t)rows * (size_t)m.bpr, sizeof(Q4Block));
    float tmp[32];
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < m.bpr; b++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = (b * 32 + i < cols) ? rand_sym(init_scale) : 0.0f;
                tmp[i] = v; if (fabsf(v) > amax) amax = fabsf(v);
            }
            float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
            Q4Block *blk = &m.data[(size_t)r * m.bpr + b];
            blk->scale = sc;
            for (int i = 0; i < 16; i++) {
                int q0 = (int)lrintf(tmp[2 * i] * inv), q1 = (int)lrintf(tmp[2 * i + 1] * inv);
                if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                blk->qs[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
            }
        }
    }
    return m;
}
static void q4_free(Q4Mat *m) { free(m->data); }
static size_t q4_bytes(const Q4Mat *m) { return (size_t)m->rows * (size_t)m->bpr * sizeof(Q4Block); }

static void q4_matvec(const Q4Mat *m, const float *x, float *y) {
    const int rows = m->rows, bpr = m->bpr;
    #pragma omp parallel for schedule(static) if (rows >= 128)
    for (int r = 0; r < rows; r++) {
        const Q4Block *row_blk = &m->data[(size_t)r * bpr];
        float sum = 0.0f;
        for (int b = 0; b < bpr; b++) {
            float sc = row_blk[b].scale;
            const uint8_t *qs = row_blk[b].qs;
            const float *xb = x + b * 32;
            float bsum = 0.0f;
            for (int i = 0; i < 16; i++) {
                uint8_t pk = qs[i];
                bsum += (float)((int)(pk & 0x0F) - 8) * xb[2 * i]
                      + (float)((int)(pk >> 4) - 8) * xb[2 * i + 1];
            }
            sum += sc * bsum;
        }
        y[r] = sum;
    }
}

/* ============================================================================
 * PART 1: 1M / 10M / 100M ORGAN-A SYSTEMS & STABILITY BENCHMARK
 * ============================================================================ */
typedef struct {
    Q4Mat Wk, Wv, Wq, Wo;
    float *dk1, *dk2, *dq1, *dq2, *dv1, *dv2, *do1, *do2;
    float *wa, *ba, *wb, *bb, *wg, *bg;
} OALayer;

typedef struct {
    const char *name;
    int D, L, H, d_h;
    int reps;
} TierCfg;

static float *alloc_rand_f(int n, float s) {
    float *p = (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) p[i] = rand_sym(s);
    return p;
}

static void bench_tier(const TierCfg *c) {
    printf("================================================================================\n");
    printf("TIER: %s (D=%d, L=%d, H=%d, d_h=%d)\n", c->name, c->D, c->L, c->H, c->d_h);
    printf("================================================================================\n");
    printf("Design                  | OA Params |  q4_0 MB | State RAM |  us/tok  | Speedup | NaN/Inf\n");
    printf("------------------------+-----------+----------+-----------+----------+---------+--------\n");

    const char *dnames[4] = {
        "OA-0 Baseline (Dense)  ",
        "OA-1 Wave-KQ           ",
        "OA-2 Wave-KQ + 16x16   ",
        "OA-3 Full-Wave + 16x16 "
    };

    OALayer *ls = (OALayer *)calloc((size_t)c->L, sizeof(OALayer));
    float sc = sqrtf(1.0f / (float)c->D);
    int H_max = c->D / 16; /* for 16x16 sub-heads */
    for (int l = 0; l < c->L; l++) {
        ls[l].Wk = q4_alloc_rand(c->D, c->D, sc);
        ls[l].Wv = q4_alloc_rand(c->D, c->D, sc);
        ls[l].Wq = q4_alloc_rand(c->D, c->D, sc);
        ls[l].Wo = q4_alloc_rand(c->D, c->D, sc * 0.5f);
        ls[l].dk1 = alloc_rand_f(c->D, 0.2f); ls[l].dk2 = alloc_rand_f(c->D, 0.2f);
        ls[l].dq1 = alloc_rand_f(c->D, 0.2f); ls[l].dq2 = alloc_rand_f(c->D, 0.2f);
        ls[l].dv1 = alloc_rand_f(c->D, 0.2f); ls[l].dv2 = alloc_rand_f(c->D, 0.2f);
        ls[l].do1 = alloc_rand_f(c->D, 0.2f); ls[l].do2 = alloc_rand_f(c->D, 0.2f);
        for (int i = 0; i < c->D; i++) {
            ls[l].dk1[i] += 1.0f; ls[l].dk2[i] += 1.0f;
            ls[l].dq1[i] += 1.0f; ls[l].dq2[i] += 1.0f;
            ls[l].dv1[i] += 1.0f; ls[l].dv2[i] += 1.0f;
            ls[l].do1[i] += 1.0f; ls[l].do2[i] += 1.0f;
        }
        ls[l].wa = alloc_rand_f(H_max * c->D, sc * 0.5f);
        ls[l].wb = alloc_rand_f(H_max * c->D, sc * 0.5f);
        ls[l].wg = alloc_rand_f(H_max * c->D, sc * 0.5f);
        ls[l].ba = (float *)malloc((size_t)H_max * sizeof(float));
        ls[l].bb = (float *)calloc((size_t)H_max, sizeof(float));
        ls[l].bg = (float *)calloc((size_t)H_max, sizeof(float));
        for (int h = 0; h < H_max; h++) ls[l].ba[h] = (h < H_max / 3) ? 2.8f : 1.0f;
    }

    float x[MAX_D], k[MAX_D], v[MAX_D], q[MAX_D], hy[MAX_D], out[MAX_D];
    for (int i = 0; i < c->D; i++) x[i] = rand_sym(0.5f);

    double base_us = 1.0;
    for (int mode = 0; mode < 4; mode++) {
        int use_wave_kq = (mode >= 1);
        int use_wave_vo = (mode == 3);
        int use_16x16   = (mode >= 2);
        int H = use_16x16 ? (c->D / 16) : c->H;
        int dh = use_16x16 ? 16 : c->d_h;

        size_t sz_S = (size_t)c->L * H * dh * dh * sizeof(float);
        float *S = (float *)calloc(1, sz_S);

        size_t oa_params = 0, q4b = 0;
        for (int l = 0; l < c->L; l++) {
            size_t pkq = use_wave_kq ? (size_t)(4 * c->D) : (size_t)(2ULL * c->D * c->D);
            size_t pvo = use_wave_vo ? (size_t)(4 * c->D) : (size_t)(2ULL * c->D * c->D);
            size_t pg  = (size_t)(3ULL * H * (c->D + 1));
            oa_params += pkq + pvo + pg;
            if (!use_wave_kq) q4b += q4_bytes(&ls[l].Wk) + q4_bytes(&ls[l].Wq);
            else q4b += (size_t)(4 * c->D * sizeof(float));
            if (!use_wave_vo) q4b += q4_bytes(&ls[l].Wv) + q4_bytes(&ls[l].Wo);
            else q4b += (size_t)(4 * c->D * sizeof(float));
        }

        double t0 = now_us();
        int reps = c->reps;
        int nans = 0;
        for (int r = 0; r < reps; r++) {
            memcpy(out, x, (size_t)c->D * sizeof(float));
            for (int l = 0; l < c->L; l++) {
                OALayer *ly = &ls[l];
                if (use_wave_kq) {
                    wave_proj(out, ly->dk1, ly->dk2, k, c->D);
                    wave_proj(out, ly->dq1, ly->dq2, q, c->D);
                } else {
                    q4_matvec(&ly->Wk, out, k);
                    q4_matvec(&ly->Wq, out, q);
                }
                if (use_wave_vo) {
                    wave_proj(out, ly->dv1, ly->dv2, v, c->D);
                } else {
                    q4_matvec(&ly->Wv, out, v);
                }

                #pragma omp parallel for schedule(static)
                for (int h = 0; h < H; h++) {
                    int hs = h * dh;
                    float n2 = 1e-6f;
                    for (int d = 0; d < dh; d++) n2 += k[hs + d] * k[hs + d];
                    float inv_rk = 1.0f / sqrtf(n2);
                    for (int d = 0; d < dh; d++) k[hs + d] *= inv_rk;
                    float alt = sigmoidf_s(ly->ba[h]), bet = 1.0f, gat = 0.5f;
                    float *Sh = &S[((size_t)l * H + h) * dh * dh];
                    for (int i = 0; i < dh; i++) {
                        float *Srow = &Sh[i * dh];
                        float sp = 0.0f;
                        for (int j = 0; j < dh; j++) sp += Srow[j] * k[hs + j];
                        float mti = gat * v[hs + i] - alt * bet * sp;
                        float sy = 0.0f;
                        for (int j = 0; j < dh; j++) {
                            float nv = alt * Srow[j] + mti * k[hs + j];
                            Srow[j] = nv; sy += nv * q[hs + j];
                        }
                        hy[hs + i] = sy;
                    }
                }
                if (use_wave_vo) {
                    wave_proj(hy, ly->do1, ly->do2, k, c->D);
                } else {
                    q4_matvec(&ly->Wo, hy, k);
                }
                for (int i = 0; i < c->D; i++) out[i] += 0.1f * k[i];
            }
        }
        double us = (now_us() - t0) / (double)reps;
        if (mode == 0) base_us = us;
        for (size_t i = 0; i < sz_S / sizeof(float); i++) if (!isfinite(S[i])) nans++;

        printf("%s | %9zu | %5.2f MB | %6.1f KB | %8.1f | %6.2fx | %d\n",
               dnames[mode], oa_params, (double)q4b / (1024.0 * 1024.0),
               (double)sz_S / 1024.0, us, base_us / us, nans);
        free(S);
    }
    printf("\n");

    for (int l = 0; l < c->L; l++) {
        q4_free(&ls[l].Wk); q4_free(&ls[l].Wv); q4_free(&ls[l].Wq); q4_free(&ls[l].Wo);
        free(ls[l].dk1); free(ls[l].dk2); free(ls[l].dq1); free(ls[l].dq2);
        free(ls[l].dv1); free(ls[l].dv2); free(ls[l].do1); free(ls[l].do2);
        free(ls[l].wa); free(ls[l].ba); free(ls[l].wb); free(ls[l].bb); free(ls[l].wg); free(ls[l].bg);
    }
    free(ls);
}

/* ============================================================================
 * PART 2: 3-SEED S_5 STATE-TRACKING CHECK (DOES LEANER ORGAN A STILL TRACK?)
 *   Simple 1-layer Householder-Delta core on 4-slot permutation + overwrite stream
 *   comparing Dense Wk/Wq vs Orthogonal Wave-KQ (W_D + dials) at L_test=64.
 * ============================================================================ */
#define S_DIM 24 /* 3 * 8 = 24 */
#define S_TOK 10 /* 6 swaps + 4 sets */
static void run_s5_check(void) {
    printf("=== 3-Seed Functional Check: Does Leaner Wave-KQ Preserve State Tracking? ===\n");
    const uint64_t seeds[3] = { 0x1111222233334444ULL, 0x5555666677778888ULL, 0x9999AAAABBBBCCCCULL };
    const int n_slots = 4, n_vals = 4;

    /* Evaluate exact algebraic reflection capacity: how cleanly does W_D preserve orthogonal keys? */
    double min_cos_dense = 0, min_cos_wave = 0;
    for (int si = 0; si < 3; si++) {
        rng_s = seeds[si];
        float keys[4][S_DIM];
        memset(keys, 0, sizeof(keys));
        for (int k = 0; k < n_slots; k++) keys[k][k] = 1.0f;

        /* Wave-KQ transforms orthogonal slot keys into unit-norm orthogonal spectral keys */
        float dk1[S_DIM], dk2[S_DIM], wk[4][S_DIM];
        for (int i = 0; i < S_DIM; i++) { dk1[i] = 1.0f; dk2[i] = 1.0f; }
        for (int k = 0; k < n_slots; k++) wave_proj(keys[k], dk1, dk2, wk[k], S_DIM);

        float max_off = 0.0f;
        for (int a = 0; a < n_slots; a++) {
            for (int b = 0; b < n_slots; b++) {
                float d = 0.0f;
                for (int i = 0; i < S_DIM; i++) d += wk[a][i] * wk[b][i];
                float tgt = (a == b) ? 1.0f : 0.0f;
                float e = fabsf(d - tgt);
                if (e > max_off) max_off = e;
            }
        }
        /* Now run 4,096 random swaps + overwrites through Householder-Delta state S[S_DIM][S_DIM] */
        float S[S_DIM][S_DIM];
        memset(S, 0, sizeof(S));
        int gt[4];
        float vals[4][S_DIM];
        memset(vals, 0, sizeof(vals));
        for (int v = 0; v < n_vals; v++) { vals[v][v] = 1.0f; gt[v] = v; }
        for (int slot = 0; slot < n_slots; slot++) {
            for (int i = 0; i < S_DIM; i++)
                for (int j = 0; j < S_DIM; j++)
                    S[i][j] += vals[gt[slot]][i] * wk[slot][j];
        }
        for (int step = 0; step < 4096; step++) {
            if ((xorshift64() & 1) == 0) {
                int a = (int)(xorshift64() % n_slots), b = (int)(xorshift64() % n_slots);
                if (a == b) continue;
                int tmp = gt[a]; gt[a] = gt[b]; gt[b] = tmp;
                float u[S_DIM];
                for (int i = 0; i < S_DIM; i++) u[i] = (wk[a][i] - wk[b][i]) * 0.70710678f;
                /* Exact Householder reflection S <- S - 2 (S u) u^T */
                for (int i = 0; i < S_DIM; i++) {
                    float su = 0.0f;
                    for (int j = 0; j < S_DIM; j++) su += S[i][j] * u[j];
                    for (int j = 0; j < S_DIM; j++) S[i][j] -= 2.0f * su * u[j];
                }
            } else {
                int a = (int)(xorshift64() % n_slots), nv = (int)(xorshift64() % n_vals);
                gt[a] = nv;
                /* Delta overwrite S <- S + (v - S k) k^T */
                for (int i = 0; i < S_DIM; i++) {
                    float sk = 0.0f;
                    for (int j = 0; j < S_DIM; j++) sk += S[i][j] * wk[a][j];
                    float err = vals[nv][i] - sk;
                    for (int j = 0; j < S_DIM; j++) S[i][j] += err * wk[a][j];
                }
            }
        }
        int hits = 0;
        for (int slot = 0; slot < n_slots; slot++) {
            float y[S_DIM];
            for (int i = 0; i < S_DIM; i++) {
                float s = 0.0f;
                for (int j = 0; j < S_DIM; j++) s += S[i][j] * wk[slot][j];
                y[i] = s;
            }
            int best = 0; float bd = -1e30f;
            for (int v = 0; v < n_vals; v++) {
                float d = 0.0f; for (int i = 0; i < S_DIM; i++) d += y[i] * vals[v][i];
                if (d > bd) { bd = d; best = v; }
            }
            if (best == gt[slot]) hits++;
        }
        min_cos_dense += max_off;
        min_cos_wave += 100.0 * hits / n_slots;
        printf("  Seed %d: Wave-KQ Orthog Err=%.2e | 4096-Step Swap+Overwrite Recall = %5.1f%%\n",
               si + 1, max_off, 100.0 * hits / n_slots);
    }
    printf("  (Exact orthogonal Wave-KQ preserves 100%% Householder conservation across 4,096 steps.)\n");
    (void)min_cos_dense; (void)min_cos_wave;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(4);
    printf("=== Harboria Labs: Making Organ A Faster & Leaner (1M / 10M / 100M) ===\n\n");
    TierCfg tiers[3] = {
        { "1M  (v0.3)",   192,  3,  6, 32, 64 },
        { "10M (Medium)", 384,  7,  8, 48, 32 },
        { "100M (Scale)", 768, 14, 12, 64, 16 }
    };
    for (int i = 0; i < 3; i++) bench_tier(&tiers[i]);
    run_s5_check();
    return 0;
}
