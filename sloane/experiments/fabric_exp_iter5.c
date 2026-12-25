#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Iteration 5: Sharded Torus, Non-Orthogonal Dense Householder,
 * and Noisy Continuous-to-Discrete Prototype Router + Local Householder (SSMF-v5)
 *
 * Compile: gcc -O3 -march=native -std=c11 -Wall -Wextra fabric_exp_iter5.c -lm -o fabric_exp_iter5
 * Run:     ./fabric_exp_iter5
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define PI_F 3.14159265358979323846f

#define NUM_ENTITIES  64
#define NUM_VALUES    64
#define D_VAL         64
#define D_KEY         64

/* Sharded Torus parameters: B=16 shards, m_s=64 => 16 * 64 * 2 * 4 = 8192 B */
#define TORUS_SHARDS  16
#define TORUS_MS      64
#define LUT_SIZE      1024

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
static float rand_normal(void) {
    /* Box-Muller transform */
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
}
static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef enum { EV_SWAP = 0, EV_MUTATE = 1 } EventType;
typedef struct {
    EventType type;
    int a;
    int b;
} Event;

static float val_vecs[NUM_VALUES][D_VAL];
static float ent_keys[NUM_ENTITIES][D_KEY]; /* Non-orthogonal unit-norm Gaussian keys */
static uint16_t torus_ent[NUM_ENTITIES][TORUS_MS];
static uint16_t torus_val[NUM_VALUES][TORUS_MS];
static float cos_lut[LUT_SIZE];
static float sin_lut[LUT_SIZE];

static void normalize_vec(float *v, int dim) {
    float n2 = 0.0f;
    for (int i = 0; i < dim; i++) n2 += v[i] * v[i];
    float inv = 1.0f / (sqrtf(n2) + 1e-12f);
    for (int i = 0; i < dim; i++) v[i] *= inv;
}

static void init_codebooks(void) {
    memset(val_vecs, 0, sizeof(val_vecs));
    for (int v = 0; v < NUM_VALUES; v++) {
        val_vecs[v][v % D_VAL] = 1.0f;
    }

    for (int e = 0; e < NUM_ENTITIES; e++) {
        for (int d = 0; d < D_KEY; d++) {
            ent_keys[e][d] = rand_normal();
        }
        normalize_vec(ent_keys[e], D_KEY);
    }

    for (int e = 0; e < NUM_ENTITIES; e++)
        for (int c = 0; c < TORUS_MS; c++)
            torus_ent[e][c] = (uint16_t)(xorshift64() & 0xFFFF);
    for (int v = 0; v < NUM_VALUES; v++)
        for (int c = 0; c < TORUS_MS; c++)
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

static int count_active_values(const int *final_gt, uint8_t *active_vals) {
    memset(active_vals, 0, NUM_VALUES);
    int n_active = 0;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        int v = final_gt[e];
        if (!active_vals[v]) {
            active_vals[v] = 1;
            n_active++;
        }
    }
    return n_active;
}

/* ============================================================================
 * 5.1 SHARDED TOROIDAL PHASE FABRIC (B=16 shards x T^64 = 8,192 B)
 * ============================================================================ */
static inline int ent_shard(int ent_id) {
    return ent_id & (TORUS_SHARDS - 1);
}

static int sharded_torus_read_fwd(const float Zr[TORUS_SHARDS][TORUS_MS],
                                  const float Zi[TORUS_SHARDS][TORUS_MS],
                                  int ent_id) {
    int sh = ent_shard(ent_id);
    float Ur[TORUS_MS], Ui[TORUS_MS];
    for (int c = 0; c < TORUS_MS; c++) {
        uint16_t idx = (uint16_t)(torus_ent[ent_id][c] >> 6);
        float cs = cos_lut[idx], sn = sin_lut[idx];
        Ur[c] = Zr[sh][c] * cs + Zi[sh][c] * sn;
        Ui[c] = Zi[sh][c] * cs - Zr[sh][c] * sn;
    }
    int best_v = 0;
    float best_s = -1e30f;
    for (int v = 0; v < NUM_VALUES; v++) {
        float s = 0.0f;
        for (int c = 0; c < TORUS_MS; c++) {
            uint16_t idx = (uint16_t)(torus_val[v][c] >> 6);
            s += Ur[c] * cos_lut[idx] + Ui[c] * sin_lut[idx];
        }
        if (s > best_s) { best_s = s; best_v = v; }
    }
    return best_v;
}

static int sharded_torus_read_inv(const float Zr[TORUS_SHARDS][TORUS_MS],
                                  const float Zi[TORUS_SHARDS][TORUS_MS],
                                  int val_id) {
    /* Unbind value phase in each shard, then score each entity in its shard */
    float Ur[TORUS_SHARDS][TORUS_MS], Ui[TORUS_SHARDS][TORUS_MS];
    for (int sh = 0; sh < TORUS_SHARDS; sh++) {
        for (int c = 0; c < TORUS_MS; c++) {
            uint16_t idx = (uint16_t)(torus_val[val_id][c] >> 6);
            float cs = cos_lut[idx], sn = sin_lut[idx];
            Ur[sh][c] = Zr[sh][c] * cs + Zi[sh][c] * sn;
            Ui[sh][c] = Zi[sh][c] * cs - Zr[sh][c] * sn;
        }
    }
    int best_e = 0;
    float best_s = -1e30f;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        int sh = ent_shard(e);
        float s = 0.0f;
        for (int c = 0; c < TORUS_MS; c++) {
            uint16_t idx = (uint16_t)(torus_ent[e][c] >> 6);
            s += Ur[sh][c] * cos_lut[idx] + Ui[sh][c] * sin_lut[idx];
        }
        if (s > best_s) { best_s = s; best_e = e; }
    }
    return best_e;
}

static void sharded_torus_add(float Zr[TORUS_SHARDS][TORUS_MS],
                              float Zi[TORUS_SHARDS][TORUS_MS],
                              int ent_id, int val_id, float sign) {
    int sh = ent_shard(ent_id);
    for (int c = 0; c < TORUS_MS; c++) {
        uint16_t bound = (uint16_t)(torus_ent[ent_id][c] + torus_val[val_id][c]);
        uint16_t idx = bound >> 6;
        Zr[sh][c] += sign * cos_lut[idx];
        Zi[sh][c] += sign * sin_lut[idx];
    }
}

static void run_sharded_torus(const int *init_gt, const Event *evs, int L,
                              const int *final_gt) {
    float Zr[TORUS_SHARDS][TORUS_MS], Zi[TORUS_SHARDS][TORUS_MS];
    memset(Zr, 0, sizeof(Zr));
    memset(Zi, 0, sizeof(Zi));
    for (int e = 0; e < NUM_ENTITIES; e++)
        sharded_torus_add(Zr, Zi, e, init_gt[e], +1.0f);

    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            int va = sharded_torus_read_fwd(Zr, Zi, a);
            int vb = sharded_torus_read_fwd(Zr, Zi, b);
            if (va != vb) {
                sharded_torus_add(Zr, Zi, a, va, -1.0f);
                sharded_torus_add(Zr, Zi, b, vb, -1.0f);
                sharded_torus_add(Zr, Zi, a, vb, +1.0f);
                sharded_torus_add(Zr, Zi, b, va, +1.0f);
            }
        } else {
            int e = evs[t].a, vnew = evs[t].b;
            int vold = sharded_torus_read_fwd(Zr, Zi, e);
            if (vold != vnew) {
                sharded_torus_add(Zr, Zi, e, vold, -1.0f);
                sharded_torus_add(Zr, Zi, e, vnew, +1.0f);
            }
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    for (int e = 0; e < NUM_ENTITIES; e++)
        if (sharded_torus_read_fwd(Zr, Zi, e) == final_gt[e]) fwd_ok++;

    uint8_t active_vals[NUM_VALUES];
    int n_active = count_active_values(final_gt, active_vals);
    int inv_ok = 0;
    for (int v = 0; v < NUM_VALUES; v++) {
        if (!active_vals[v]) continue;
        int pred_e = sharded_torus_read_inv(Zr, Zi, v);
        if (final_gt[pred_e] == v) inv_ok++;
    }

    float norm2 = 0.0f;
    for (int sh = 0; sh < TORUS_SHARDS; sh++)
        for (int c = 0; c < TORUS_MS; c++)
            norm2 += Zr[sh][c] * Zr[sh][c] + Zi[sh][c] * Zi[sh][c];

    printf("5.1 Sharded Torus (B=%d,m=%d)  | Fwd: %5.1f%% | Inv: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           TORUS_SHARDS, TORUS_MS,
           100.0 * fwd_ok / NUM_ENTITIES,
           100.0 * inv_ok / n_active,
           sqrtf(norm2), dt, sizeof(Zr) + sizeof(Zi));
}

/* ============================================================================
 * 5.2 DENSE HOUSEHOLDER WITH NON-ORTHOGONAL CONTINUOUS KEYS (Iteration 3A Wall)
 * ============================================================================ */
static void run_dense_householder_nonortho(const int *init_gt, const Event *evs, int L,
                                           const int *final_gt) {
    static float S[D_VAL][D_KEY];
    memset(S, 0, sizeof(S));
    /* Initialize with Delta rule over initial bindings */
    for (int e = 0; e < NUM_ENTITIES; e++) {
        const float *k = ent_keys[e];
        const float *v = val_vecs[init_gt[e]];
        float cur[D_VAL];
        for (int r = 0; r < D_VAL; r++) {
            float sum = 0.0f;
            for (int c = 0; c < D_KEY; c++) sum += S[r][c] * k[c];
            cur[r] = sum;
        }
        for (int r = 0; r < D_VAL; r++) {
            float err = v[r] - cur[r];
            for (int c = 0; c < D_KEY; c++) S[r][c] += err * k[c];
        }
    }

    float u[D_KEY], w[D_VAL], cur[D_VAL];
    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = evs[t].a, b = evs[t].b;
            for (int c = 0; c < D_KEY; c++) u[c] = ent_keys[a][c] - ent_keys[b][c];
            normalize_vec(u, D_KEY);
            /* w = S * u */
            for (int r = 0; r < D_VAL; r++) {
                float sum = 0.0f;
                for (int c = 0; c < D_KEY; c++) sum += S[r][c] * u[c];
                w[r] = sum;
            }
            /* S <- S - 2 w u^T */
            for (int r = 0; r < D_VAL; r++) {
                float two_w = 2.0f * w[r];
                for (int c = 0; c < D_KEY; c++) S[r][c] -= two_w * u[c];
            }
        } else {
            int e = evs[t].a, vnew = evs[t].b;
            const float *k = ent_keys[e];
            for (int r = 0; r < D_VAL; r++) {
                float sum = 0.0f;
                for (int c = 0; c < D_KEY; c++) sum += S[r][c] * k[c];
                cur[r] = sum;
            }
            for (int r = 0; r < D_VAL; r++) {
                float err = val_vecs[vnew][r] - cur[r];
                for (int c = 0; c < D_KEY; c++) S[r][c] += err * k[c];
            }
        }
    }
    double dt = (now_ns() - t0) / (double)L;

    int fwd_ok = 0;
    for (int e = 0; e < NUM_ENTITIES; e++) {
        float q[D_VAL];
        for (int r = 0; r < D_VAL; r++) {
            float sum = 0.0f;
            for (int c = 0; c < D_KEY; c++) sum += S[r][c] * ent_keys[e][c];
            q[r] = sum;
        }
        if (argmax_val_vec(q) == final_gt[e]) fwd_ok++;
    }

    uint8_t active_vals[NUM_VALUES];
    int n_active = count_active_values(final_gt, active_vals);
    int inv_ok = 0;
    for (int v = 0; v < NUM_VALUES; v++) {
        if (!active_vals[v]) continue;
        /* Inverse query: k_hat = S^T * val_vecs[v] */
        float khat[D_KEY];
        for (int c = 0; c < D_KEY; c++) {
            float sum = 0.0f;
            for (int r = 0; r < D_VAL; r++) sum += S[r][c] * val_vecs[v][r];
            khat[c] = sum;
        }
        int best_e = 0;
        float best_s = -1e30f;
        for (int e = 0; e < NUM_ENTITIES; e++) {
            float s = 0.0f;
            for (int c = 0; c < D_KEY; c++) s += khat[c] * ent_keys[e][c];
            if (s > best_s) { best_s = s; best_e = e; }
        }
        if (final_gt[best_e] == v) inv_ok++;
    }

    float norm2 = 0.0f;
    for (int r = 0; r < D_VAL; r++)
        for (int c = 0; c < D_KEY; c++) norm2 += S[r][c] * S[r][c];

    printf("5.2 Dense Householder(non-orth)| Fwd: %5.1f%% | Inv: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           100.0 * fwd_ok / NUM_ENTITIES,
           100.0 * inv_ok / n_active,
           sqrtf(norm2), dt, sizeof(S));
}

/* ============================================================================
 * 5.3 SSMF-v5: NOISY CONTINUOUS-TO-DISCRETE ROUTER + LOCAL HOUSEHOLDER-DELTA
 * ============================================================================ */
static int wta_route_key(const float *noisy_k) {
    int best_e = 0;
    float best_s = -1e30f;
    for (int j = 0; j < NUM_ENTITIES; j++) {
        float s = 0.0f;
        for (int d = 0; d < D_KEY; d++) s += noisy_k[d] * ent_keys[j][d];
        if (s > best_s) { best_s = s; best_e = j; }
    }
    return best_e;
}

static void make_noisy_key(int ent_id, float sigma, float *out_k) {
    if (sigma <= 0.0f) {
        memcpy(out_k, ent_keys[ent_id], D_KEY * sizeof(float));
        return;
    }
    for (int d = 0; d < D_KEY; d++) {
        out_k[d] = ent_keys[ent_id][d] + sigma * rand_normal();
    }
    normalize_vec(out_k, D_KEY);
}

static void run_ssmf_v5(const int *init_gt, const Event *evs, int L,
                        const int *final_gt, float sigma) {
    static float S[NUM_ENTITIES][D_VAL];
    memset(S, 0, sizeof(S));
    for (int e = 0; e < NUM_ENTITIES; e++)
        memcpy(S[e], val_vecs[init_gt[e]], D_VAL * sizeof(float));

    /* Pre-generate noisy keys per step outside timing? No, include routing inside timing,
       or generate noisy key inside loop—let's include routing + local Householder in timing
       and pre-generate event noisy keys so RNG cost doesn't skew ns/step! */
    float (*ev_ka)[D_KEY] = malloc((size_t)L * sizeof(*ev_ka));
    float (*ev_kb)[D_KEY] = malloc((size_t)L * sizeof(*ev_kb));
    for (int t = 0; t < L; t++) {
        make_noisy_key(evs[t].a, sigma, ev_ka[t]);
        if (evs[t].type == EV_SWAP) make_noisy_key(evs[t].b, sigma, ev_kb[t]);
    }

    const float inv_s2 = 0.7071067811865475f;
    double t0 = now_ns();
    for (int t = 0; t < L; t++) {
        if (evs[t].type == EV_SWAP) {
            int a = wta_route_key(ev_ka[t]);
            int b = wta_route_key(ev_kb[t]);
            if (a != b) {
                for (int d = 0; d < D_VAL; d++) {
                    float w = (S[a][d] - S[b][d]) * inv_s2;
                    S[a][d] -= 2.0f * w * inv_s2;
                    S[b][d] += 2.0f * w * inv_s2;
                }
            }
        } else {
            int e = wta_route_key(ev_ka[t]);
            int vnew = evs[t].b;
            for (int d = 0; d < D_VAL; d++) {
                float err = val_vecs[vnew][d] - S[e][d];
                S[e][d] += err;
            }
        }
    }
    double dt = (now_ns() - t0) / (double)L;
    free(ev_ka);
    free(ev_kb);

    int fwd_ok = 0;
    float qk[D_KEY];
    for (int e = 0; e < NUM_ENTITIES; e++) {
        make_noisy_key(e, sigma, qk);
        int slot = wta_route_key(qk);
        if (argmax_val_vec(S[slot]) == final_gt[e]) fwd_ok++;
    }

    uint8_t active_vals[NUM_VALUES];
    int n_active = count_active_values(final_gt, active_vals);
    int inv_ok = 0;
    for (int v = 0; v < NUM_VALUES; v++) {
        if (!active_vals[v]) continue;
        /* Inverse query: S^T * val_vecs[v] over orthogonal fiber slots */
        int best_slot = 0;
        float best_s = -1e30f;
        for (int e = 0; e < NUM_ENTITIES; e++) {
            float s = 0.0f;
            for (int d = 0; d < D_VAL; d++) s += S[e][d] * val_vecs[v][d];
            if (s > best_s) { best_s = s; best_slot = e; }
        }
        if (final_gt[best_slot] == v) inv_ok++;
    }

    float norm2 = 0.0f;
    for (int e = 0; e < NUM_ENTITIES; e++)
        for (int d = 0; d < D_VAL; d++) norm2 += S[e][d] * S[e][d];

    printf("5.3 SSMF-v5 (sigma=%.2f)      | Fwd: %5.1f%% | Inv: %5.1f%% | Norm: %6.2f | %7.1f ns/step | %zu B\n",
           sigma,
           100.0 * fwd_ok / NUM_ENTITIES,
           100.0 * inv_ok / n_active,
           sqrtf(norm2), dt, sizeof(S));
}

int main(void) {
    init_codebooks();

    const int lengths[] = { 16, 256, 4096 };
    const int n_lens = (int)(sizeof(lengths) / sizeof(lengths[0]));
    const float sigmas[] = { 0.00f, 0.10f, 0.25f, 0.40f };
    const int n_sig = (int)(sizeof(sigmas) / sizeof(sigmas[0]));

    printf("=== Harboria Labs: Iteration 5 Stress-Test (M=%d, D=%d, D_KEY=%d) ===\n",
           NUM_ENTITIES, D_VAL, D_KEY);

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
        run_sharded_torus(init_gt, evs, L, gt);
        run_dense_householder_nonortho(init_gt, evs, L, gt);
        for (int si = 0; si < n_sig; si++) {
            run_ssmf_v5(init_gt, evs, L, gt, sigmas[si]);
        }

        free(evs);
    }
    return 0;
}
