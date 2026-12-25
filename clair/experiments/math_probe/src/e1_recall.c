/* e1_recall.c — exact-recall capacity: dense attention (candidate baseline),
 * dense bipolar Hopfield, sparse k-of-N SDM/combinatorial set memory, and
 * sparse VSA with cleanup.
 *
 * Task: store M random key->value pairs, query each key with 20% bit flips.
 * A read returns the best-matching value from the stored set (cleanup by
 * nearest value code), which is the cleanest measure of storage capacity.
 *
 * Build: gcc -O3 -march=native -fopenmp -o e1_recall e1_recall.c -lm
 */
#include "common.h"

/* ---------- helpers ---------- */
static inline int hamming(const uint64_t *a, const uint64_t *b, int words) {
    int d = 0; for (int w = 0; w < words; w++) d += __builtin_popcountll(a[w] ^ b[w]); return d;
}
static void rand_bits(uint64_t *x, int words, rng_t *r) { for (int w = 0; w < words; w++) x[w] = rng_next(r); }
static void flip_bits(uint64_t *x, int words, double frac, rng_t *r) {
    int D = words * 64, nf = (int)(frac * D);
    for (int i = 0; i < nf; i++) { int p = (int)(rng_next(r) % (uint64_t)D); x[p >> 6] ^= 1ULL << (p & 63); }
}
/* pick k random distinct positions in [0,N) */
static void rand_sparse(uint8_t *s, int N, int k, rng_t *r) {
    memset(s, 0, (size_t)N);
    int placed = 0;
    while (placed < k) { int p = (int)(rng_next(r) % (uint64_t)N); if (!s[p]) { s[p] = 1; placed++; } }
}
static int sparse_overlap(const uint8_t *a, const uint8_t *b, int N) {
    int o = 0; for (int i = 0; i < N; i++) o += (a[i] & b[i]); return o;
}

/* ---------- (a) dense bipolar Hopfield: D bits, M patterns ----------
 * Reports: exact = fraction of settled states equal to the stored pattern;
 *          cue_baseline = fraction where the 20%-flipped cue is already closest
 *          to the stored pattern (shows whether the metric is trivial). */
static void hopfield_recall(int D, int M, int reps, rng_t *r, double *exact_out, double *cue_base_out) {
    int words = D / 64;
    uint64_t *P = (uint64_t *)malloc((size_t)M * words * 8);
    for (int i = 0; i < M * words; i++) P[i] = rng_next(r);
    float *W = (float *)calloc((size_t)D * D, sizeof(float));
    for (int m = 0; m < M; m++) {
        const uint64_t *p = P + (size_t)m * words;
        for (int i = 0; i < D; i++) {
            float pi = ((p[i >> 6] >> (i & 63)) & 1) ? 1.0f : -1.0f;
            float *wi = W + (size_t)i * D;
            for (int j = 0; j < D; j++) {
                float pj = ((p[j >> 6] >> (j & 63)) & 1) ? 1.0f : -1.0f;
                wi[j] += pi * pj;
            }
        }
    }
    int exact = 0, cue_base = 0;
    float *x = (float *)malloc(sizeof(float) * D);
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        uint64_t *cue = (uint64_t *)malloc((size_t)words * 8);
        memcpy(cue, P + (size_t)m * words, (size_t)words * 8);
        flip_bits(cue, words, 0.20, r);
        /* baseline: nearest pattern to the cue */
        int bcue = -1, bcd = 1 << 30;
        for (int j = 0; j < M; j++) { int d = hamming(cue, P + (size_t)j * words, words); if (d < bcd) { bcd = d; bcue = j; } }
        if (bcue == m) cue_base++;
        for (int i = 0; i < D; i++) x[i] = ((cue[i >> 6] >> (i & 63)) & 1) ? 1.0f : -1.0f;
        for (int it = 0; it < 8; it++) {
            for (int i = 0; i < D; i++) {
                const float *wi = W + (size_t)i * D; float a = 0;
                for (int j = 0; j < D; j++) a += wi[j] * x[j];
                x[i] = (a >= 0) ? 1.0f : -1.0f;
            }
        }
        /* exact recovery: settled state equals pattern m */
        int same = 1;
        for (int i = 0; i < D; i++) {
            int xb = x[i] > 0 ? 1 : 0, pb = (P[(size_t)m * words + (i >> 6)] >> (i & 63)) & 1;
            if (xb != pb) { same = 0; break; }
        }
        if (same) exact++;
        free(cue);
    }
    free(P); free(W); free(x);
    *exact_out = (double)exact / reps;
    *cue_base_out = (double)cue_base / reps;
}

/* ---------- (b) dense binary VSA: D-bit keys/values, XOR binding ---------- */
/* stores S = XOR_i (role_perm_i(k_i) ^ v_i) in a bundle (sum of signed) and
 * queries by unbinding a role. Simpler: key = D-bit, value = D-bit, store
 * bundle B = sum_i (k_i ^ v_i) bitwise majority; query: v = B ^ k. */
static double dense_vsa_recall(int D, int M, int reps, rng_t *r) {
    int words = D / 64;
    uint64_t *K = (uint64_t *)malloc((size_t)M * words * 8);
    uint64_t *V = (uint64_t *)malloc((size_t)M * words * 8);
    for (int i = 0; i < M * words; i++) { K[i] = rng_next(r); V[i] = rng_next(r); }
    /* bundle: per-bit signed sum of (k ^ v) */
    int16_t *acc = (int16_t *)calloc((size_t)D, sizeof(int16_t));
    for (int m = 0; m < M; m++) for (int i = 0; i < D; i++) {
        int kb = (K[(size_t)m * words + (i >> 6)] >> (i & 63)) & 1;
        int vb = (V[(size_t)m * words + (i >> 6)] >> (i & 63)) & 1;
        acc[i] += (kb ^ vb) ? 1 : -1;
    }
    uint64_t *B = (uint64_t *)calloc((size_t)words, 8);
    for (int i = 0; i < D; i++) if (acc[i] > 0) B[i >> 6] |= 1ULL << (i & 63);
    int correct = 0;
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        uint64_t *cue = (uint64_t *)malloc((size_t)words * 8);
        memcpy(cue, K + (size_t)m * words, (size_t)words * 8);
        flip_bits(cue, words, 0.05, r);
        uint64_t *out = (uint64_t *)malloc((size_t)words * 8);
        for (int w = 0; w < words; w++) out[w] = B[w] ^ cue[w];
        /* nearest value in codebook */
        int best = -1, bd = 1 << 30;
        for (int j = 0; j < M; j++) { int d = hamming(out, V + (size_t)j * words, words); if (d < bd) { bd = d; best = j; } }
        if (best == m) correct++;
        free(cue); free(out);
    }
    free(K); free(V); free(acc); free(B);
    return (double)correct / reps;
}

/* ---------- (c) sparse combinatorial memory: k-of-N sets, SDM-like write ---------- */
/* Each memory item is a sparse k-subset (k bits set in N). Write: for each
 * stored item, increment counters at its active sites for its value. Read:
 * intersect cue with each item's set and take the item with max overlap. */
static double sparse_recall(int N, int k, int M, int reps, rng_t *r) {
    uint8_t *S = (uint8_t *)calloc((size_t)M * N, 1);
    int *val = (int *)malloc(sizeof(int) * M);
    for (int m = 0; m < M; m++) { rand_sparse(S + (size_t)m * N, N, k, r); val[m] = m; }
    int correct = 0;
    uint8_t *cue = (uint8_t *)malloc(N);
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        memcpy(cue, S + (size_t)m * N, N);
        /* corrupt: drop 20% of active sites and add 20% random noise sites */
        int drop = (int)(0.2 * k), add = (int)(0.2 * k);
        for (int i = 0; i < drop; i++) { int p = (int)(rng_next(r) % (uint64_t)N); cue[p] = 0; }
        for (int i = 0; i < add; i++) { int p = (int)(rng_next(r) % (uint64_t)N); cue[p] = 1; }
        int best = -1, bo = -1;
        for (int j = 0; j < M; j++) {
            int o = sparse_overlap(cue, S + (size_t)j * N, N);
            if (o > bo) { bo = o; best = j; }
        }
        if (best == m) correct++;
    }
    free(S); free(val); free(cue);
    return (double)correct / reps;
}

/* ---------- (d) sparse VSA with XOR binding, sparse code ---------- */
/* Sparse binary codes of weight k. Bind(a,b) = (a & b) | (~a & ~b) (XNOR)
 * or a XOR b (keeps weight ~2k(1-k/N)). Bundle = bitwise majority. */
static double sparse_vsa_recall(int N, int k, int M, int reps, rng_t *r) {
    uint8_t *K = (uint8_t *)calloc((size_t)M * N, 1);
    uint8_t *V = (uint8_t *)calloc((size_t)M * N, 1);
    for (int m = 0; m < M; m++) { rand_sparse(K + (size_t)m * N, N, k, r); rand_sparse(V + (size_t)m * N, N, k, r); }
    int16_t *acc = (int16_t *)calloc((size_t)N, sizeof(int16_t));
    for (int m = 0; m < M; m++) for (int i = 0; i < N; i++)
        acc[i] += (K[(size_t)m * N + i] ^ V[(size_t)m * N + i]) ? 1 : -1;
    uint8_t *B = (uint8_t *)calloc((size_t)N, 1);
    for (int i = 0; i < N; i++) B[i] = acc[i] > 0;
    int correct = 0;
    uint8_t *out = (uint8_t *)malloc(N);
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        for (int i = 0; i < N; i++) out[i] = B[i] ^ K[(size_t)m * N + i];
        int best = -1, bo = -1;
        for (int j = 0; j < M; j++) {
            int o = sparse_overlap(out, V + (size_t)j * N, N);
            if (o > bo) { bo = o; best = j; }
        }
        if (best == m) correct++;
    }
    free(K); free(V); free(acc); free(B); free(out);
    return (double)correct / reps;
}

/* ---------- (e) softmax attention read: M key/value vectors, d dims ---------- */
static double attention_recall(int d, int M, int reps, rng_t *r) {
    float *K = (float *)malloc(sizeof(float) * M * d), *V = (float *)malloc(sizeof(float) * M * d);
    for (int i = 0; i < M * d; i++) { K[i] = (float)rng_normal(r); V[i] = (float)rng_normal(r); }
    int correct = 0;
    float *q = (float *)malloc(sizeof(float) * d), *s = (float *)malloc(sizeof(float) * M);
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        for (int j = 0; j < d; j++) q[j] = K[(size_t)m * d + j] + 0.2f * (float)rng_normal(r);
        float mx = -1e30f;
        for (int i = 0; i < M; i++) {
            const float *k = K + (size_t)i * d; float a = 0;
            for (int j = 0; j < d; j++) a += k[j] * q[j];
            a /= sqrtf((float)d); s[i] = a; if (a > mx) mx = a;
        }
        float sum = 0; for (int i = 0; i < M; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
        /* argmax of attention weight should be m */
        int best = 0; for (int i = 1; i < M; i++) if (s[i] > s[best]) best = i;
        if (best == m) correct++;
    }
    free(K); free(V); free(q); free(s);
    return (double)correct / reps;
}

int main(void) {
    rng_t rng; rng_seed(&rng, 2024);
    int reps = 200;
    printf("{\n  \"reps\": %d,\n  \"results\": [\n", reps);
    int first = 1;
    /* Hopfield D=512, M sweep */
    int D = 512;
    for (int M = 8; M <= 256; M *= 2) {
        double ex, cb; hopfield_recall(D, M, reps, &rng, &ex, &cb);
        printf("%s    {\"model\":\"hopfield_dense_bipolar\",\"D\":%d,\"M\":%d,\"exact\":%.3f,\"cue_nearest_baseline\":%.3f}", first ? "" : ",\n", D, M, ex, cb); first = 0;
    }
    /* dense VSA D=512 */
    for (int M = 8; M <= 128; M *= 2) {
        double acc = dense_vsa_recall(D, M, reps, &rng);
        printf("%s    {\"model\":\"vsa_dense_xor\",\"D\":%d,\"M\":%d,\"acc\":%.3f}", first ? "" : ",\n", D, M, acc); first = 0;
    }
    /* sparse combinatorial memory: N=4096, k=64 */
    for (int M = 8; M <= 256; M *= 2) {
        double acc = sparse_recall(4096, 64, M, reps, &rng);
        printf("%s    {\"model\":\"sparse_set_memory\",\"N\":4096,\"k\":64,\"M\":%d,\"acc\":%.3f}", first ? "" : ",\n", M, acc); first = 0;
    }
    /* sparse VSA: N=4096, k=64 */
    for (int M = 8; M <= 128; M *= 2) {
        double acc = sparse_vsa_recall(4096, 64, M, reps, &rng);
        printf("%s    {\"model\":\"vsa_sparse_xor\",\"N\":4096,\"k\":64,\"M\":%d,\"acc\":%.3f}", first ? "" : ",\n", M, acc); first = 0;
    }
    /* softmax attention d=64 */
    for (int M = 8; M <= 256; M *= 2) {
        double acc = attention_recall(64, M, reps, &rng);
        printf("%s    {\"model\":\"softmax_attention\",\"d\":64,\"M\":%d,\"acc\":%.3f}", first ? "" : ",\n", M, acc); first = 0;
    }
    printf("\n  ]\n}\n");
    return 0;
}
