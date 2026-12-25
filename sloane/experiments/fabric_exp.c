#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Minimal Mathematical Substrate Falsification Bench (C11)
 * Compares 5 non-Transformer memory substrates on chained SWAP + MUTATE streams:
 *   1. Diagonal SSM (Decay Baseline — shows commutative/decay wall)
 *   2. Additive Hebbian Memory (shows ghost interference wall)
 *   3. Signed Sparse Set-Counter Fabric + Delta (Iteration 1B)
 *   4. Toroidal Phase-Resonance Fabric T^m (Iteration 2B — uint16_t modular phases + LUT)
 *   5. Sparse Householder-Delta Group Fabric (Iteration 3A/4 — O(d) orthogonal swaps)
 *
 * Compile: gcc -O3 -march=native -std=c11 -Wall -Wextra fabric_exp.c -lm -o fabric_exp
 * Run:     ./fabric_exp
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define PI_F 3.14159265358979323846f

/* Experiment dimensions */
#define NUM_ENTITIES  64     /* Active entities M */
#define NUM_VALUES    64     /* Distinct item codes */
#define D_VAL         64     /* Value embedding dimension */
#define SET_N         512    /* Sparse Set Fabric site count N */
#define SET_K         16     /* Active sites per code k (k << N) */
#define TORUS_M       256    /* Torus dimension m for T^m phase fabric */
#define LUT_SIZE      1024   /* L1-resident cosine LUT for uint16_t phases */

/* Deterministic xorshift64 PRNG */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}
static inline float rand_uniform(void) {
    return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f);
}
static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* Event stream definition */
typedef enum { EV_SWAP = 0, EV_MUTATE = 1 } EventType;
typedef struct {
    EventType type;
    int a;
    int b; /* entity b for SWAP, or new value ID for MUTATE */
} Event;

/* Shared orthonormal-like / random codebooks */
static float val_vecs[NUM_VALUES][D_VAL];        /* Unit orthogonal value vectors */
static int   set_ent[NUM_ENTITIES][SET_K];       /* k-sparse indices for entities */
static int   set_val[NUM_VALUES][SET_K];         /* k-sparse indices for values */
static uint16_t torus_ent[NUM_ENTITIES][TORUS_M];/* T^m phase codes for entities */
static uint16_t torus_val[NUM_VALUES][TORUS_M];  /* T^m phase codes for values */
static float cos_lut[LUT_SIZE];
static float sin_lut[LUT_SIZE];

static void init_codebooks(void) {
    /* 1. Orthogonal value basis (exact identity for D_VAL == NUM_VALUES) */
    memset(val_vecs, 0, sizeof(val_vecs));
    for (int v = 0; v < NUM_VALUES; v++) {
        val_vecs[v][v % D_VAL] = 1.0f;
    }

    /* 2. k-of-N sparse combinatorial sets (unique indices per item) */
    uint8_t used[SET_N];
    for (int e = 0; e < NUM_ENTITIES; e++) {
        memset(used, 0, sizeof(used));
        for (int j = 0; j < SET_K; j++) {
            int idx;
            do { idx = (int)(xorshift64() % SET_N); } while (used[idx]);
            used[idx] = 1;
            set_ent[e][j] = idx;
        }
    }
    for (int v = 0; v < NUM_VALUES; v++) {
        memset(used, 0, sizeof(used));
        for (int j = 0; j < SET_K; j++) {
            int idx;
            do { idx = (int)(xorshift64() % SET_N); } while (used[idx]);
            used[idx] = 1;
            set_val[v][j] = idx;
        }
    }

    /* 3. T^m random uint16_t phase vectors + cosine/sine LUTs */
    for (int e = 0; e < NUM_ENTITIES; e++)
        for (int c = 0; c < TORUS_M; c++)
            torus_ent[e][c] = (uint16_t)(xorshift64() & 0xFFFF);
    for (int v = 0; v < NUM_VALUES; v++)
        for (int c = 0; c < TORUS_M; c++)
            torus_val[v][c] = (uint16_t)(xorshift64() & 0xFFFF);
    for (int i = 0; i < LUT_SIZE; i++) {
        float ang = 2.0f * PI_F * ((float)i / (float)LUT_SIZE);
        cos_lut[i] = cosf(ang);
        sin_lut[i] = sinf(ang);
    }
}

static int argmax_val_vec(const float *q) {
    int best = 0;
    float best_s = -1e30f;
    for (int v = 0; v < NUM_VALUES; v++) {
        float s = 0.0f;
        for (int d = 0; d < D_VAL; d++) s += q[d] * val_vecs[v][d];
        if (s > best_s) { best_s = s; best = v; }
    }
    return best;
}

/* ============================================================================
 * 1. BASELINE: DIAGONAL DECAY SSM (Cannot swap off-diagonals; decays over L)
 * ============================================================================ */
static void run_diag_ssm(const int *init_gt, const Event *evs, int L,
                         const int *final_gt) {
    static float S[NUM_ENTITIES][D_VAL];
    memset(S, 0, sizeof(S));
    for (int e = 0; e < NUM_ENTITIES; e++)
        memcpy(S[e], val_vecs[init_gt[e]], D_VAL * sizeof(float));

    const float decay = 0.995f; /* Typical stable diagonal eigenvalue < 1 */
    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        /* Diagonal decay across all channels */
        for (int e = 0; e < NUM_ENTITIES; e++)
            for (int d = 0; d < D_VAL; d++) S[e][d] *= decay;

        if (evs[t].type == EV_MUTATE) {
            int e = evs[t].a, v = evs[t].b;
            for (int d = 0; d < D_VAL; d++) S[e][d] += val_vecs[v][d];
        }
        /* NOTE: A strictly diagonal transition has zero cross-entity swap operator! */
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    float norm2 = 0.0f;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        if (argmax_val_vec(S[e]) == final_gt[e]) fwd_ok++;
        for (int d = 0; d < D_VAL; d++) norm2 += S[e][d] * S[e][d];
    }
    printf("1. Diag-SSM (Baseline)     | Fwd: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES, sqrtf(norm2), dt, sizeof(S));
}

/* ============================================================================
 * 2. BASELINE: ADDITIVE HEBBIAN MEMORY (No erasure -> ghost accumulation)
 * ============================================================================ */
static void run_hebbian(const int *init_gt, const Event *evs, int L,
                        const int *final_gt) {
    static float S[NUM_ENTITIES][D_VAL];
    memset(S, 0, sizeof(S));
    for (int e = 0; e < NUM_ENTITIES; e++)
        memcpy(S[e], val_vecs[init_gt[e]], D_VAL * sizeof(float));

    float tmp_a[D_VAL], tmp_b[D_VAL];
    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            memcpy(tmp_a, S[a], sizeof(tmp_a));
            memcpy(tmp_b, S[b], sizeof(tmp_b));
            /* Pure additive Hebbian update: adds new binding without erasing old */
            for (int d = 0; d < D_VAL; d++) {
                S[a][d] += tmp_b[d];
                S[b][d] += tmp_a[d];
            }
        } else {
            int e = evs[t].a, v = evs[t].b;
            for (int d = 0; d < D_VAL; d++) S[e][d] += val_vecs[v][d];
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    float norm2 = 0.0f;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        if (argmax_val_vec(S[e]) == final_gt[e]) fwd_ok++;
        for (int d = 0; d < D_VAL; d++) norm2 += S[e][d] * S[e][d];
    }
    printf("2. Additive Hebbian        | Fwd: %5.1f%% | Norm: %6.2e | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES, sqrtf(norm2), dt, sizeof(S));
}

/* ============================================================================
 * 3. ITERATION 1B: SIGNED SPARSE SET-COUNTER FABRIC (int16_t + Delta + Cleanup)
 * ============================================================================ */
static int set_fabric_read(const int16_t C[SET_N][SET_N], int ent_id) {
    /* Accumulate response on SET_N value sites from the SET_K active entity sites */
    int32_t acc[SET_N];
    memset(acc, 0, sizeof(acc));
    for (int i = 0; i < SET_K; i++) {
        int r = set_ent[ent_id][i];
        const int16_t *row = C[r];
        for (int j = 0; j < SET_N; j++) acc[j] += row[j];
    }
    /* Match against k-sparse value sets */
    int best_v = 0;
    int32_t best_s = -2147483647;
    for (int v = 0; v < NUM_VALUES; v++) {
        int32_t s = 0;
        for (int j = 0; j < SET_K; j++) s += acc[set_val[v][j]];
        if (s > best_s) { best_s = s; best_v = v; }
    }
    return best_v;
}

static void set_fabric_delta_update(int16_t C[SET_N][SET_N], int ent_id,
                                    int old_v, int new_v) {
    if (old_v == new_v) return;
    for (int i = 0; i < SET_K; i++) {
        int r = set_ent[ent_id][i];
        if (old_v >= 0) {
            for (int j = 0; j < SET_K; j++) C[r][set_val[old_v][j]] -= 1;
        }
        for (int j = 0; j < SET_K; j++) C[r][set_val[new_v][j]] += 1;
    }
}

static void run_sparse_set_fabric(const int *init_gt, const Event *evs, int L,
                                  const int *final_gt) {
    static int16_t C[SET_N][SET_N];
    memset(C, 0, sizeof(C));
    for (int e = 0; e < NUM_ENTITIES; e++)
        set_fabric_delta_update(C, e, -1, init_gt[e]);

    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            int va = set_fabric_read(C, a);
            int vb = set_fabric_read(C, b);
            set_fabric_delta_update(C, a, va, vb);
            set_fabric_delta_update(C, b, vb, va);
        } else {
            int e = evs[t].a, vnew = evs[t].b;
            int vold = set_fabric_read(C, e);
            set_fabric_delta_update(C, e, vold, vnew);
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    double norm2 = 0.0;
    for (int e = 0; e < NUM_ENTITIES; e++)
        if (set_fabric_read(C, e) == final_gt[e]) fwd_ok++;
    for (int i = 0; i < SET_N; i++)
        for (int j = 0; j < SET_N; j++) norm2 += (double)C[i][j] * (double)C[i][j];

    printf("3. Sparse Set-Counter(1B)  | Fwd: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES, sqrtf(norm2), dt, sizeof(C));
}

/* ============================================================================
 * 4. ITERATION 2B: TOROIDAL PHASE FABRIC T^m (uint16_t phases + LUT readout)
 *    Tests a SINGLE superposed complex field Z in C^m (no per-entity slots!)
 * ============================================================================ */
static int torus_read(const float Zr[TORUS_M], const float Zi[TORUS_M], int ent_id) {
    /* Unbind entity phase by conjugate multiply: U = Z * exp(-i * theta_ent) */
    float Ur[TORUS_M], Ui[TORUS_M];
    for (int c = 0; c < TORUS_M; c++) {
        uint16_t idx = (uint16_t)(torus_ent[ent_id][c] >> 6); /* 16-bit -> 10-bit LUT */
        float cs = cos_lut[idx], sn = sin_lut[idx];
        Ur[c] = Zr[c] * cs + Zi[c] * sn;
        Ui[c] = Zi[c] * cs - Zr[c] * sn;
    }
    int best_v = 0;
    float best_s = -1e30f;
    for (int v = 0; v < NUM_VALUES; v++) {
        float s = 0.0f;
        for (int c = 0; c < TORUS_M; c++) {
            uint16_t idx = (uint16_t)(torus_val[v][c] >> 6);
            s += Ur[c] * cos_lut[idx] + Ui[c] * sin_lut[idx];
        }
        if (s > best_s) { best_s = s; best_v = v; }
    }
    return best_v;
}

static void torus_add_binding(float Zr[TORUS_M], float Zi[TORUS_M],
                              int ent_id, int val_id, float sign) {
    for (int c = 0; c < TORUS_M; c++) {
        /* Exact modular phase binding via uint16_t wraparound! */
        uint16_t bound = (uint16_t)(torus_ent[ent_id][c] + torus_val[val_id][c]);
        uint16_t idx = bound >> 6;
        Zr[c] += sign * cos_lut[idx];
        Zi[c] += sign * sin_lut[idx];
    }
}

static void run_torus_phase_fabric(const int *init_gt, const Event *evs, int L,
                                   const int *final_gt) {
    float Zr[TORUS_M], Zi[TORUS_M];
    memset(Zr, 0, sizeof(Zr));
    memset(Zi, 0, sizeof(Zi));
    for (int e = 0; e < NUM_ENTITIES; e++)
        torus_add_binding(Zr, Zi, e, init_gt[e], +1.0f);

    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            int va = torus_read(Zr, Zi, a);
            int vb = torus_read(Zr, Zi, b);
            if (va != vb) {
                torus_add_binding(Zr, Zi, a, va, -1.0f);
                torus_add_binding(Zr, Zi, b, vb, -1.0f);
                torus_add_binding(Zr, Zi, a, vb, +1.0f);
                torus_add_binding(Zr, Zi, b, va, +1.0f);
            }
        } else {
            int e = evs[t].a, vnew = evs[t].b;
            int vold = torus_read(Zr, Zi, e);
            if (vold != vnew) {
                torus_add_binding(Zr, Zi, e, vold, -1.0f);
                torus_add_binding(Zr, Zi, e, vnew, +1.0f);
            }
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    float norm2 = 0.0f;
    for (int e = 0; e < NUM_ENTITIES; e++)
        if (torus_read(Zr, Zi, e) == final_gt[e]) fwd_ok++;
    for (int c = 0; c < TORUS_M; c++) norm2 += Zr[c] * Zr[c] + Zi[c] * Zi[c];

    printf("4. Torus Phase T^m (2B)    | Fwd: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES, sqrtf(norm2), dt, sizeof(Zr) + sizeof(Zi));
}

/* ============================================================================
 * 5. ITERATION 3A/4: SPARSE HOUSEHOLDER-DELTA GROUP FABRIC (Exact O(d) Swaps)
 *    H(u) = I - 2 u u^T executed ONLY on the active 2-entity support {a, b}!
 * ============================================================================ */
static void run_sparse_householder(const int *init_gt, const Event *evs, int L,
                                   const int *final_gt) {
    static float S[NUM_ENTITIES][D_VAL];
    memset(S, 0, sizeof(S));
    for (int e = 0; e < NUM_ENTITIES; e++)
        memcpy(S[e], val_vecs[init_gt[e]], D_VAL * sizeof(float));

    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            /*
             * Exact Householder reflection H(u) with u = (e_a - e_b)/sqrt(2):
             *   w = S * u = (S[a] - S[b]) / sqrt(2)
             *   S[a] <- S[a] - 2 * w * (+1/sqrt(2)) = S[a] - (S[a] - S[b]) = S[b]
             *   S[b] <- S[b] - 2 * w * (-1/sqrt(2)) = S[b] + (S[a] - S[b]) = S[a]
             * Written explicitly in Householder rank-1 form to verify numerical drift:
             */
            const float inv_s2 = 0.7071067811865475f;
            for (int d = 0; d < D_VAL; d++) {
                float w = (S[a][d] - S[b][d]) * inv_s2;
                S[a][d] -= 2.0f * w * inv_s2;
                S[b][d] += 2.0f * w * inv_s2;
            }
        } else {
            /* Exact Delta-Rule overwrite on active entity slot e */
            int e = evs[t].a, vnew = evs[t].b;
            for (int d = 0; d < D_VAL; d++) {
                float err = val_vecs[vnew][d] - S[e][d];
                S[e][d] += err;
            }
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    float norm2 = 0.0f;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        if (argmax_val_vec(S[e]) == final_gt[e]) fwd_ok++;
        for (int d = 0; d < D_VAL; d++) norm2 += S[e][d] * S[e][d];
    }
    printf("5. Sparse Householder(3/4) | Fwd: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES, sqrtf(norm2), dt, sizeof(S));
}

int main(void) {
    init_codebooks();

    const int lengths[] = { 16, 256, 4096 };
    const int n_lens = (int)(sizeof(lengths) / sizeof(lengths[0]));

    printf("=== Harboria Labs: Mathematical Substrate Stress-Test (M=%d entities, D=%d) ===\n",
           NUM_ENTITIES, D_VAL);

    for (int li = 0; li < n_lens; li++) {
        int L = lengths[li];
        int init_gt[NUM_ENTITIES], gt[NUM_ENTITIES];
        for (int e = 0; e < NUM_ENTITIES; e++) { init_gt[e] = e; gt[e] = e; }

        Event *evs = (Event *)malloc((size_t)L * sizeof(Event));
        for (int t = 0; t < L; t++) {
            if (rand_uniform() < 0.80f) {
                int a = (int)(xorshift64() % NUM_ENTITIES);
                int b = (int)(xorshift64() % NUM_ENTITIES);
                if (a == b) b = (b + 1) % NUM_ENTITIES;
                evs[t] = (Event){ EV_SWAP, a, b };
                int tmp = gt[a]; gt[a] = gt[b]; gt[b] = tmp;
            } else {
                int a = (int)(xorshift64() % NUM_ENTITIES);
                int v = (int)(xorshift64() % NUM_VALUES);
                evs[t] = (Event){ EV_MUTATE, a, v };
                gt[a] = v;
            }
        }

        printf("\n--- Sequence Horizon L = %d (80%% SWAP, 20%% MUTATE) ---\n", L);
        run_diag_ssm(init_gt, evs, L, gt);
        run_hebbian(init_gt, evs, L, gt);
        run_sparse_set_fabric(init_gt, evs, L, gt);
        run_torus_phase_fabric(init_gt, evs, L, gt);
        run_sparse_householder(init_gt, evs, L, gt);

        free(evs);
    }
    return 0;
}
