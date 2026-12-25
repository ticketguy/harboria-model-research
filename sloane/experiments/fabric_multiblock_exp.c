#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Path B: Multi-Block Slot Interference Falsification Bench (C11)
 * Directly attacks Memory Fabric's K=10..50 Direct-KV Interference Gap (2/8 -> 0/8).
 *
 * Components tested on 32,768 slots (1 MB 2-bit Sieve L3-resident sketch + q4_0):
 *   1. Raw Softmax Paste (reproduces shared-prefix + stale + rumor dilution)
 *   2. Sharpened Softmax (beta=8.0 ablation)
 *   3. Intrinsic Fabric Fusion (FP32): Prefix-Orthog + CAS supersedes_slot +
 *      Sheaf Conflict Subspace (RM-04/RM-05) + Delta-Rule Working-State Absorption
 *   4. Intrinsic Fabric Fusion (q4_0 quantized slots + 2-bit Sieve -mpopcnt)
 *
 * Compile: gcc -O3 -march=native -mpopcnt -std=c11 -Wall -Wextra fabric_multiblock_exp.c -lm -o fabric_multiblock_exp
 * Run:     ./fabric_multiblock_exp
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D_DIM       128      /* Neural key/value dimension (4 x q4_0 blocks of 32) */
#define Q4_BLOCKS   (D_DIM / 32)
#define N_SLOTS     32768    /* Total neural slots in Memory Fabric bank */
#define N_TARGETS   2000     /* Active entities with history + contradictions */
#define N_VALS      128      /* Distinct value concepts (non-orthogonal unit codes) */
#define N_QUERIES   400      /* Blind evaluation queries per K */
#define MAX_K       128

/* Deterministic xorshift64 + Box-Muller Gaussian */
static uint64_t rng_s = 0xA5A5F0F012345678ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static inline float rand_u(void) {
    return (float)((xorshift64() >> 40) + 1ULL) * (1.0f / 16777217.0f);
}
static float rand_gauss(void) {
    float u1 = rand_u(), u2 = rand_u();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* 2-bit Sieve Key Sketch: 128 dims = 2 x uint64_t sign + 2 x uint64_t magnitude = 32 B/slot */
typedef struct {
    uint64_t pos[2];
    uint64_t mag[2];
} SieveKey;

/* q4_0 Block: 32 signed 4-bit weights [-7..+7] packed into 16 bytes + 1 FP32 scale = 20 B */
typedef struct {
    float scale;
    uint8_t qs[16];
} Q4Block;

typedef struct {
    Q4Block b[Q4_BLOCKS]; /* 80 bytes per 128-dim vector */
} Q4Vec;

/* Slot Metadata (Ember's Diaries / Memory Fabric control-plane fields) */
typedef struct {
    int32_t  entity_id;
    int32_t  val_id;
    int32_t  supersedes_slot; /* -1 if none; else slot_id of older superseded fact */
    uint32_t timestamp;
    float    ella_evidence;   /* [0..1] evidence / rumor score */
    uint8_t  is_rumor;        /* ground-truth flag for evaluation only */
    uint8_t  is_stale;        /* ground-truth flag for evaluation only */
} SlotMeta;

typedef struct {
    int32_t slot_id;
    int32_t score;
} Cand;

static void vec_normalize(float *v, int d) {
    float s = 1e-12f;
    for (int i = 0; i < d; i++) s += v[i] * v[i];
    float inv = 1.0f / sqrtf(s);
    for (int i = 0; i < d; i++) v[i] *= inv;
}

static float vec_dot(const float *a, const float *b, int d) {
    float s = 0.0f;
    for (int i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

/* Encode FP32 vector into 2-bit Sieve Sketch (sign + Gaussian-median magnitude bit) */
static SieveKey sieve_encode(const float *v) {
    SieveKey sk = {{0, 0}, {0, 0}};
    const float mag_thr = 0.6745f / sqrtf((float)D_DIM);
    for (int i = 0; i < D_DIM; i++) {
        int w = i >> 6, bit = i & 63;
        if (v[i] >= 0.0f) sk.pos[w] |= (1ULL << bit);
        if (fabsf(v[i]) >= mag_thr) sk.mag[w] |= (1ULL << bit);
    }
    return sk;
}

/* Exact Signed 2-bit Sieve Similarity using hardware POPCNT */
static inline int32_t sieve_score(const SieveKey *q, const SieveKey *s) {
    int32_t pos_sum = 0, norm_sum = 0;
    for (int w = 0; w < 2; w++) {
        uint64_t eq      = ~(q->pos[w] ^ s->pos[w]);
        uint64_t any_hi  = q->mag[w] | s->mag[w];
        uint64_t both_hi = q->mag[w] & s->mag[w];
        pos_sum  += __builtin_popcountll(eq)
                  + __builtin_popcountll(eq & any_hi)
                  + __builtin_popcountll(eq & both_hi);
        norm_sum += __builtin_popcountll(any_hi)
                  + __builtin_popcountll(both_hi);
    }
    return 2 * pos_sum - (D_DIM + norm_sum);
}

/* q4_0 Quantization & Dequantization */
static void q4_quantize(const float *src, Q4Vec *dst) {
    for (int b = 0; b < Q4_BLOCKS; b++) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        dst->b[b].scale = scale;
        for (int i = 0; i < 16; i++) {
            int q0 = (int)lrintf(x[2 * i] * inv);
            int q1 = (int)lrintf(x[2 * i + 1] * inv);
            if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
            if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
            dst->b[b].qs[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

static void q4_dequantize(const Q4Vec *src, float *dst) {
    for (int b = 0; b < Q4_BLOCKS; b++) {
        float scale = src->b[b].scale;
        float *y = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            uint8_t pk = src->b[b].qs[i];
            int q0 = (int)(pk & 0x0F) - 8;
            int q1 = (int)(pk >> 4) - 8;
            y[2 * i]     = (float)q0 * scale;
            y[2 * i + 1] = (float)q1 * scale;
        }
    }
}

/* Fast Top-K Sieve Scan (insertion into tiny K-element min-heap / sorted tail) */
static void sieve_topk(const SieveKey *bank, int n_slots, const SieveKey *q,
                       int K, Cand *out) {
    for (int i = 0; i < K; i++) { out[i].slot_id = -1; out[i].score = -1000000; }
    int min_idx = 0, min_sc = -1000000;
    for (int i = 0; i < n_slots; i++) {
        int32_t sc = sieve_score(q, &bank[i]);
        if (sc > min_sc) {
            out[min_idx].slot_id = i;
            out[min_idx].score = sc;
            /* Recompute current min in K-buffer */
            min_sc = out[0].score; min_idx = 0;
            for (int j = 1; j < K; j++) {
                if (out[j].score < min_sc) { min_sc = out[j].score; min_idx = j; }
            }
        }
    }
}

/* Decode fused vector against non-orthogonal value codebook */
static int decode_value(const float *y, float val_cb[N_VALS][D_DIM]) {
    int best = 0;
    float best_s = -1e30f;
    for (int v = 0; v < N_VALS; v++) {
        float s = vec_dot(y, val_cb[v], D_DIM);
        if (s > best_s) { best_s = s; best = v; }
    }
    return best;
}

/* ============================================================================
 * FUSION 1 & 2: SOFTMAX ATTENTION PASTE (Raw beta=1.0, Sharpened beta=8.0)
 * ============================================================================ */
static void fuse_softmax(const float *q, const Cand *cands, int K,
                         float (*K_bank)[D_DIM], float (*V_bank)[D_DIM],
                         float beta, float *y_out) {
    float logits[MAX_K], mx = -1e30f;
    const float scale = beta / sqrtf((float)D_DIM);
    for (int i = 0; i < K; i++) {
        float s = vec_dot(q, K_bank[cands[i].slot_id], D_DIM) * scale;
        logits[i] = s;
        if (s > mx) mx = s;
    }
    float sum = 0.0f;
    for (int i = 0; i < K; i++) { logits[i] = expf(logits[i] - mx); sum += logits[i]; }
    memset(y_out, 0, D_DIM * sizeof(float));
    float inv = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < K; i++) {
        float w = logits[i] * inv;
        const float *v = V_bank[cands[i].slot_id];
        for (int d = 0; d < D_DIM; d++) y_out[d] += w * v[d];
    }
}

/* ============================================================================
 * FUSION 3 & 4: INTRINSIC MEMORY-FABRIC FUSION (FP32 or q4_0)
 *   Step 1: CAS supersedes_slot partial-order mask (kills stale ghosts)
 *   Step 2: Common-mode prefix orthogonalization across retrieved K keys
 *   Step 3: RM-04 ELLA floor + Sheaf Conflict Subspace check (RM-05)
 *   Step 4: Chronological Delta-Rule absorption into Working State S[D][D]
 * ============================================================================ */
static void fuse_intrinsic_fabric(const float *q, const Cand *cands, int K,
                                  float (*K_fp32)[D_DIM], float (*V_fp32)[D_DIM],
                                  const Q4Vec *K_q4, const Q4Vec *V_q4,
                                  const SlotMeta *meta, int use_q4,
                                  float *y_out, int *conflict_flagged) {
    float k_loc[MAX_K][D_DIM], v_loc[MAX_K][D_DIM];
    uint8_t active[MAX_K];
    memset(active, 1, (size_t)K);

    /* Load / dequantize K retrieved slots */
    for (int i = 0; i < K; i++) {
        int id = cands[i].slot_id;
        if (use_q4) {
            q4_dequantize(&K_q4[id], k_loc[i]);
            q4_dequantize(&V_q4[id], v_loc[i]);
        } else {
            memcpy(k_loc[i], K_fp32[id], D_DIM * sizeof(float));
            memcpy(v_loc[i], V_fp32[id], D_DIM * sizeof(float));
        }
    }

    /* Step 1: CAS supersedes_slot partial-order mask */
    for (int i = 0; i < K; i++) {
        int sup = meta[cands[i].slot_id].supersedes_slot;
        if (sup >= 0) {
            for (int j = 0; j < K; j++) {
                if (cands[j].slot_id == sup) active[j] = 0;
            }
        }
    }

    /* Step 2: Common-mode shared-prefix orthogonalization across K keys */
    float k_mean[D_DIM];
    memset(k_mean, 0, sizeof(k_mean));
    for (int i = 0; i < K; i++)
        for (int d = 0; d < D_DIM; d++) k_mean[d] += k_loc[i][d];
    vec_normalize(k_mean, D_DIM);

    float q_orth[D_DIM];
    float q_proj = vec_dot(q, k_mean, D_DIM);
    for (int d = 0; d < D_DIM; d++) q_orth[d] = q[d] - q_proj * k_mean[d];
    vec_normalize(q_orth, D_DIM);

    float scores[MAX_K], max_sc = -1e30f;
    for (int i = 0; i < K; i++) {
        float kp = vec_dot(k_loc[i], k_mean, D_DIM);
        for (int d = 0; d < D_DIM; d++) k_loc[i][d] -= kp * k_mean[d];
        vec_normalize(k_loc[i], D_DIM);
        scores[i] = vec_dot(q_orth, k_loc[i], D_DIM);
        if (active[i] && scores[i] > max_sc) max_sc = scores[i];
    }

    /* Step 3: Sparse relevance gate + Sheaf Conflict Subspace detection (RM-04 / RM-05) */
    int surv[MAX_K], n_surv = 0;
    const float rel_margin = 0.16f; /* Keep slots near top relevance peak */
    for (int i = 0; i < K; i++) {
        if (active[i] && scores[i] >= max_sc - rel_margin) {
            surv[n_surv++] = i;
        }
    }

    /* Check Sheaf disagreement energy among top surviving slots BEFORE rumor filter */
    *conflict_flagged = 0;
    for (int a = 0; a < n_surv; a++) {
        for (int b = a + 1; b < n_surv; b++) {
            float cos_v = vec_dot(v_loc[surv[a]], v_loc[surv[b]], D_DIM);
            if (cos_v < 0.25f) *conflict_flagged = 1;
        }
    }

    /* Apply RM-04 ELLA evidence gate (only drop low-ELLA rumors if higher-ELLA evidence exists) */
    float max_ella = 0.0f;
    for (int a = 0; a < n_surv; a++) {
        float e = meta[cands[surv[a]].slot_id].ella_evidence;
        if (e > max_ella) max_ella = e;
    }
    int filt[MAX_K], n_filt = 0;
    for (int a = 0; a < n_surv; a++) {
        float e = meta[cands[surv[a]].slot_id].ella_evidence;
        if (e >= max_ella - 0.30f) filt[n_filt++] = surv[a];
    }

    /* Sort surviving slots by ascending timestamp so newer valid facts cleanly overwrite */
    for (int a = 0; a < n_filt; a++) {
        for (int b = a + 1; b < n_filt; b++) {
            if (meta[cands[filt[b]].slot_id].timestamp < meta[cands[filt[a]].slot_id].timestamp) {
                int tmp = filt[a]; filt[a] = filt[b]; filt[b] = tmp;
            }
        }
    }

    /* Step 4: Exact Delta-Rule Absorption into L2-resident Working State S[D][D] */
    static float S[D_DIM][D_DIM];
    memset(S, 0, sizeof(S));
    for (int a = 0; a < n_filt; a++) {
        int idx = filt[a];
        const float *k = k_loc[idx];
        const float *v = v_loc[idx];
        float w = meta[cands[idx].slot_id].ella_evidence;
        /* S <- S + w * (v - S * k) * k^T */
        for (int r = 0; r < D_DIM; r++) {
            float sk = 0.0f;
            for (int c = 0; c < D_DIM; c++) sk += S[r][c] * k[c];
            float err = w * (v[r] - sk);
            for (int c = 0; c < D_DIM; c++) S[r][c] += err * k[c];
        }
    }

    /* Read out working state with orthogonalized query */
    for (int r = 0; r < D_DIM; r++) {
        float s = 0.0f;
        for (int c = 0; c < D_DIM; c++) s += S[r][c] * q_orth[c];
        y_out[r] = s;
    }
}

int main(void) {
    printf("=== Harboria Labs: Path B — Multi-Block Slot Interference & 2-Bit Sieve Bench ===\n");
    printf("Bank: %d slots | D=%d | Sieve RAM: %.2f MB | q4_0 Bank: %.2f MB\n\n",
           N_SLOTS, D_DIM,
           (double)(N_SLOTS * sizeof(SieveKey)) / (1024.0 * 1024.0),
           (double)(N_SLOTS * 2 * sizeof(Q4Vec)) / (1024.0 * 1024.0));

    /* Allocate slot banks on heap */
    SieveKey *sieve_bank = (SieveKey *)malloc((size_t)N_SLOTS * sizeof(SieveKey));
    float (*K_fp32)[D_DIM] = malloc((size_t)N_SLOTS * sizeof(*K_fp32));
    float (*V_fp32)[D_DIM] = malloc((size_t)N_SLOTS * sizeof(*V_fp32));
    Q4Vec *K_q4 = (Q4Vec *)malloc((size_t)N_SLOTS * sizeof(Q4Vec));
    Q4Vec *V_q4 = (Q4Vec *)malloc((size_t)N_SLOTS * sizeof(Q4Vec));
    SlotMeta *meta = (SlotMeta *)calloc((size_t)N_SLOTS, sizeof(SlotMeta));

    static float val_cb[N_VALS][D_DIM];
    static float ent_keys[N_TARGETS][D_DIM];
    static int   true_slot[N_TARGETS], true_val[N_TARGETS], old_val[N_TARGETS], has_rumor[N_TARGETS];
    float shared_prefix[D_DIM];

    /* Build shared prefix direction (modeling K2-B shared-prefix capture) & codebooks */
    for (int d = 0; d < D_DIM; d++) shared_prefix[d] = rand_gauss();
    vec_normalize(shared_prefix, D_DIM);

    for (int v = 0; v < N_VALS; v++) {
        for (int d = 0; d < D_DIM; d++) val_cb[v][d] = rand_gauss();
        vec_normalize(val_cb[v], D_DIM);
    }
    for (int e = 0; e < N_TARGETS; e++) {
        for (int d = 0; d < D_DIM; d++) ent_keys[e][d] = rand_gauss();
        vec_normalize(ent_keys[e], D_DIM);
    }

    /* Populate Memory Fabric: Superseded old slots + Current valid slots + Rumors + Distractors */
    const float alpha_pref = 0.60f; /* Shared prefix correlation */
    const float inv_sqd    = 1.0f / sqrtf((float)D_DIM);
    const float sigma_cap  = 0.22f * inv_sqd; /* Independent capture noise */
    int sid = 0;
    for (int e = 0; e < N_TARGETS; e++) {
        int ov = (int)(xorshift64() % N_VALS);
        int tv = (ov + 1 + (int)(xorshift64() % (N_VALS - 1))) % N_VALS;
        old_val[e] = ov; true_val[e] = tv;

        /* 1. Older superseded slot */
        int old_id = sid++;
        for (int d = 0; d < D_DIM; d++)
            K_fp32[old_id][d] = ent_keys[e][d] + alpha_pref * shared_prefix[d] + sigma_cap * rand_gauss();
        vec_normalize(K_fp32[old_id], D_DIM);
        memcpy(V_fp32[old_id], val_cb[ov], D_DIM * sizeof(float));
        meta[old_id] = (SlotMeta){ e, ov, -1, 100, 0.85f, 0, 1 };

        /* 2. Current valid slot (supersedes old_id via CAS lineage) */
        int cur_id = sid++;
        true_slot[e] = cur_id;
        for (int d = 0; d < D_DIM; d++)
            K_fp32[cur_id][d] = ent_keys[e][d] + alpha_pref * shared_prefix[d] + sigma_cap * rand_gauss();
        vec_normalize(K_fp32[cur_id], D_DIM);
        memcpy(V_fp32[cur_id], val_cb[tv], D_DIM * sizeof(float));
        meta[cur_id] = (SlotMeta){ e, tv, old_id, 200, 0.88f, 0, 0 };

        /* 3. 50% of entities get a high-similarity low-ELLA rumor/contradiction slot */
        if (e % 2 == 0) {
            has_rumor[e] = 1;
            int rv = (tv + 1 + (int)(xorshift64() % (N_VALS - 1))) % N_VALS;
            if (rv == ov) rv = (rv + 1) % N_VALS;
            int rum_id = sid++;
            for (int d = 0; d < D_DIM; d++)
                K_fp32[rum_id][d] = ent_keys[e][d] + alpha_pref * shared_prefix[d] + sigma_cap * rand_gauss();
            vec_normalize(K_fp32[rum_id], D_DIM);
            memcpy(V_fp32[rum_id], val_cb[rv], D_DIM * sizeof(float));
            meta[rum_id] = (SlotMeta){ e, rv, -1, 210, 0.22f, 1, 0 };
        } else {
            has_rumor[e] = 0;
        }
    }

    /* Fill remaining slots with realistic shared-prefix background distractors */
    while (sid < N_SLOTS) {
        int rv = (int)(xorshift64() % N_VALS);
        for (int d = 0; d < D_DIM; d++)
            K_fp32[sid][d] = rand_gauss() / sqrtf((float)D_DIM) + alpha_pref * shared_prefix[d];
        vec_normalize(K_fp32[sid], D_DIM);
        memcpy(V_fp32[sid], val_cb[rv], D_DIM * sizeof(float));
        meta[sid] = (SlotMeta){ -1, rv, -1, 50, 0.75f, 0, 0 };
        sid++;
    }

    /* Build 2-bit Sieve sketches & q4_0 compressed slots */
    for (int i = 0; i < N_SLOTS; i++) {
        sieve_bank[i] = sieve_encode(K_fp32[i]);
        q4_quantize(K_fp32[i], &K_q4[i]);
        q4_quantize(V_fp32[i], &V_q4[i]);
    }

    const int Ks[] = { 10, 20, 50, 128 };
    for (int ki = 0; ki < 4; ki++) {
        int K = Ks[ki];
        int sieve_hit = 0;
        int ok_m1 = 0, stale_m1 = 0, ok_m2 = 0, stale_m2 = 0;
        int ok_m3 = 0, stale_m3 = 0, ok_m4 = 0, stale_m4 = 0;
        int tp_c = 0, fp_c = 0, fn_c = 0;
        double us_sieve = 0.0, us_m1 = 0.0, us_m3 = 0.0, us_m4 = 0.0;

        for (int q_idx = 0; q_idx < N_QUERIES; q_idx++) {
            int e = q_idx % N_TARGETS;
            float q_vec[D_DIM];
            for (int d = 0; d < D_DIM; d++)
                q_vec[d] = ent_keys[e][d] + alpha_pref * shared_prefix[d] + (0.15f * inv_sqd) * rand_gauss();
            vec_normalize(q_vec, D_DIM);

            SieveKey q_sk = sieve_encode(q_vec);
            Cand cands[MAX_K];

            double t0 = now_us();
            sieve_topk(sieve_bank, N_SLOTS, &q_sk, K, cands);
            us_sieve += (now_us() - t0);

            for (int i = 0; i < K; i++)
                if (cands[i].slot_id == true_slot[e]) { sieve_hit++; break; }

            float y[D_DIM];
            int p, cf = 0;

            /* 1. Raw Softmax Paste (beta=1.0) */
            t0 = now_us();
            fuse_softmax(q_vec, cands, K, K_fp32, V_fp32, 1.0f, y);
            us_m1 += (now_us() - t0);
            p = decode_value(y, val_cb);
            if (p == true_val[e]) ok_m1++; else if (p == old_val[e]) stale_m1++;

            /* 2. Sharpened Softmax Paste (beta=8.0) */
            fuse_softmax(q_vec, cands, K, K_fp32, V_fp32, 8.0f, y);
            p = decode_value(y, val_cb);
            if (p == true_val[e]) ok_m2++; else if (p == old_val[e]) stale_m2++;

            /* 3. Intrinsic Memory-Fabric Fusion (FP32) */
            t0 = now_us();
            fuse_intrinsic_fabric(q_vec, cands, K, K_fp32, V_fp32, K_q4, V_q4, meta, 0, y, &cf);
            us_m3 += (now_us() - t0);
            p = decode_value(y, val_cb);
            if (p == true_val[e]) ok_m3++; else if (p == old_val[e]) stale_m3++;

            /* 4. Intrinsic Memory-Fabric Fusion (q4_0 + Sieve) */
            t0 = now_us();
            fuse_intrinsic_fabric(q_vec, cands, K, K_fp32, V_fp32, K_q4, V_q4, meta, 1, y, &cf);
            us_m4 += (now_us() - t0);
            p = decode_value(y, val_cb);
            if (p == true_val[e]) ok_m4++; else if (p == old_val[e]) stale_m4++;
            if (cf && has_rumor[e]) tp_c++;
            else if (cf && !has_rumor[e]) fp_c++;
            else if (!cf && has_rumor[e]) fn_c++;
        }

        double f1_c = (2.0 * tp_c) / (2.0 * tp_c + fp_c + fn_c + 1e-9);
        printf("--- Top-K = %3d | 2-Bit Sieve Recall@K: %5.1f%% (%.1f us/query) ---\n",
               K, 100.0 * sieve_hit / N_QUERIES, us_sieve / N_QUERIES);
        printf("  1. Raw Softmax Paste (beta=1)  | Exact: %5.1f%% | StaleGhost: %4.1f%% | Fuse: %6.1f us\n",
               100.0 * ok_m1 / N_QUERIES, 100.0 * stale_m1 / N_QUERIES, us_m1 / N_QUERIES);
        printf("  2. Sharp Softmax (beta=8)      | Exact: %5.1f%% | StaleGhost: %4.1f%%\n",
               100.0 * ok_m2 / N_QUERIES, 100.0 * stale_m2 / N_QUERIES);
        printf("  3. Intrinsic Fabric (FP32)     | Exact: %5.1f%% | StaleGhost: %4.1f%% | Fuse: %6.1f us\n",
               100.0 * ok_m3 / N_QUERIES, 100.0 * stale_m3 / N_QUERIES, us_m3 / N_QUERIES);
        printf("  4. Intrinsic Fabric (q4_0)     | Exact: %5.1f%% | StaleGhost: %4.1f%% | Fuse: %6.1f us | Conflict F1: %.3f\n\n",
               100.0 * ok_m4 / N_QUERIES, 100.0 * stale_m4 / N_QUERIES, us_m4 / N_QUERIES, f1_c);
    }

    free(sieve_bank); free(K_fp32); free(V_fp32); free(K_q4); free(V_q4); free(meta);
    return 0;
}
