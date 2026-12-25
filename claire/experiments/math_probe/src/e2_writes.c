/* e2_writes.c — write-rule comparison under correlated keys (delta rule vs additive
 * vs RLS) and an iteration-capacity probe of Hopfield vs sparse set memory vs
 * VSA at D=4096.
 * Build: gcc -O3 -march=native -fopenmp -o e2_writes e2_writes.c -lm
 */
#include "common.h"

/* ---- associative write rules: W[d x d] (float). Keys unit-norm.
 * Store N pairs (k_i -> v_i). Query with noisy key; retrieve W k; measure
 * mean cosine similarity with true v. */
static double eval_write(float *W, const float *K, const float *V, int N, int d, rng_t *r, int reps) {
    double csum = 0;
    float *pred = (float *)malloc(sizeof(float) * d);
    float *q = (float *)malloc(sizeof(float) * d);
    for (int t = 0; t < reps; t++) {
        int i = (int)(rng_next(r) % (uint64_t)N);
        float nq = 0;
        for (int j = 0; j < d; j++) { q[j] = K[(size_t)i * d + j] + 0.05f * (float)rng_normal(r); nq += q[j] * q[j]; }
        nq = sqrtf(nq);
        for (int j = 0; j < d; j++) q[j] /= nq;
        for (int a = 0; a < d; a++) {
            const float *w = W + (size_t)a * d; float acc = 0;
            for (int b = 0; b < d; b++) acc += w[b] * q[b];
            pred[a] = acc;
        }
        float dot = 0, n1 = 0, n2 = 0;
        for (int a = 0; a < d; a++) { dot += pred[a] * V[(size_t)i * d + a]; n1 += pred[a] * pred[a]; n2 += V[(size_t)i * d + a] * V[(size_t)i * d + a]; }
        csum += dot / (sqrtf(n1 * n2) + 1e-9f);
    }
    free(pred); free(q);
    return csum / reps;
}

/* exact-key retrieval: no noise, pure recall of W k_i vs v_i */
static double eval_write_exact(float *W, const float *K, const float *V, int N, int d, int reps, rng_t *r) {
    double csum = 0;
    float *pred = (float *)malloc(sizeof(float) * d);
    for (int t = 0; t < reps; t++) {
        int i = (int)(rng_next(r) % (uint64_t)N);
        const float *k = K + (size_t)i * d;
        for (int a = 0; a < d; a++) { const float *w = W + (size_t)a * d; float acc = 0; for (int b = 0; b < d; b++) acc += w[b] * k[b]; pred[a] = acc; }
        float dot = 0, n1 = 0, n2 = 0;
        for (int a = 0; a < d; a++) { dot += pred[a] * V[(size_t)i * d + a]; n1 += pred[a] * pred[a]; n2 += V[(size_t)i * d + a] * V[(size_t)i * d + a]; }
        csum += dot / (sqrtf(n1 * n2) + 1e-9f);
    }
    free(pred);
    return csum / reps;
}

static void write_additive(float *W, const float *K, const float *V, int N, int d) {
    for (int i = 0; i < N; i++) for (int a = 0; a < d; a++) {
        float *w = W + (size_t)a * d; float vi = V[(size_t)i * d + a];
        for (int b = 0; b < d; b++) w[b] += vi * K[(size_t)i * d + b];
    }
}
static void write_delta(float *W, const float *K, const float *V, int N, int d, float eta) {
    float *pred = (float *)malloc(sizeof(float) * d);
    for (int i = 0; i < N; i++) {
        const float *k = K + (size_t)i * d; float nk = 0;
        for (int b = 0; b < d; b++) nk += k[b] * k[b];
        for (int a = 0; a < d; a++) { const float *w = W + (size_t)a * d; float acc = 0; for (int b = 0; b < d; b++) acc += w[b] * k[b]; pred[a] = acc; }
        for (int a = 0; a < d; a++) {
            float *w = W + (size_t)a * d; float err = eta * (V[(size_t)i * d + a] - pred[a]) / (nk + 1e-6f);
            for (int b = 0; b < d; b++) w[b] += err * k[b];
        }
    }
    free(pred);
}
/* RLS: P = (sum k k^T + lambda I)^-1 maintained by Sherman-Morrison */
static void write_rls(float *W, const float *K, const float *V, int N, int d, float lambda) {
    float *P = (float *)calloc((size_t)d * d, sizeof(float));
    for (int i = 0; i < d; i++) P[(size_t)i * d + i] = 1.0f / lambda;
    float *Pk = (float *)malloc(sizeof(float) * d);
    for (int i = 0; i < N; i++) {
        const float *k = K + (size_t)i * d;
        for (int a = 0; a < d; a++) { const float *p = P + (size_t)a * d; float acc = 0; for (int b = 0; b < d; b++) acc += p[b] * k[b]; Pk[a] = acc; }
        float denom = 1.0f; for (int a = 0; a < d; a++) denom += k[a] * Pk[a];
        for (int a = 0; a < d; a++) {
            float *p = P + (size_t)a * d; float g = Pk[a] / denom;
            for (int b = 0; b < d; b++) p[b] -= g * Pk[b];
        }
        /* RLS weight update uses the gain vector kappa = P k (Pk) before P is updated:
         * w_a += (v_a - w_a . k) * (Pk / denom) ; P was already updated above, so we
         * recompute the gain from the pre-update P stored in Pk_before. */
        for (int a = 0; a < d; a++) {
            float *w = W + (size_t)a * d; float err = V[(size_t)i * d + a];
            for (int b = 0; b < d; b++) err -= w[b] * k[b];
            float g = err / denom;
            for (int b = 0; b < d; b++) w[b] += g * Pk[b];   /* Pk is pre-update P*k, correct */
        }
    }
    free(P); free(Pk);
}

/* ---- iteration capacity: Hopfield D=2048, M sweep (non-square D) ---- */
static double hopfield_cap_W(const float *W, const uint64_t *P, int D, int M, int reps, rng_t *r, int iters) {
    int words = D / 64;
    int correct = 0;
    float *x = (float *)malloc(sizeof(float) * D);
    for (int t = 0; t < reps; t++) {
        int m = (int)(rng_next(r) % (uint64_t)M);
        for (int i = 0; i < D; i++) {
            int b = (P[(size_t)m * words + (i >> 6)] >> (i & 63)) & 1;
            if (rng_u01(r) < 0.20) b ^= 1;
            x[i] = b ? 1.0f : -1.0f;
        }
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < D; i++) {
                const float *wi = W + (size_t)i * D; float a = 0;
                for (int j = 0; j < D; j++) a += wi[j] * x[j];
                x[i] = (a >= 0) ? 1.0f : -1.0f;
            }
        }
        int same = 1;
        for (int i = 0; i < D; i++) {
            int xb = x[i] > 0 ? 1 : 0, pb = (P[(size_t)m * words + (i >> 6)] >> (i & 63)) & 1;
            if (xb != pb) { same = 0; break; }
        }
        if (same) correct++;
    }
    free(x);
    return (double)correct / reps;
}

int main(void) {
    rng_t rng; rng_seed(&rng, 777);
    int d = 128, N = 256, reps = 200;
    printf("{\n  \"write_rules\": {\"d\": %d, \"N\": %d, \"reps\": %d,\n    \"results\": [\n", d, N, reps);
    /* coherence levels: shared component weight alpha */
    double alphas[4] = {0.0, 0.3, 0.6, 0.8};
    int first = 1;
    for (int ai = 0; ai < 4; ai++) {
        float alpha = (float)alphas[ai];
        float *K = (float *)malloc(sizeof(float) * N * d), *V = (float *)malloc(sizeof(float) * N * d);
        float *shared = (float *)malloc(sizeof(float) * d);
        for (int j = 0; j < d; j++) shared[j] = (float)rng_normal(&rng);
        for (int i = 0; i < N; i++) {
            float n1 = 0, n2 = 0;
            for (int j = 0; j < d; j++) {
                K[(size_t)i * d + j] = alpha * shared[j] + (1.0f - alpha) * (float)rng_normal(&rng);
                V[(size_t)i * d + j] = (float)rng_normal(&rng);
                n1 += K[(size_t)i * d + j] * K[(size_t)i * d + j]; n2 += V[(size_t)i * d + j] * V[(size_t)i * d + j];
            }
            n1 = sqrtf(n1); n2 = sqrtf(n2);
            for (int j = 0; j < d; j++) { K[(size_t)i * d + j] /= n1; V[(size_t)i * d + j] /= n2; }
        }
        float *W = (float *)calloc((size_t)d * d, sizeof(float));
        write_additive(W, K, V, N, d);
        double ca = eval_write(W, K, V, N, d, &rng, reps);
        double cae = eval_write_exact(W, K, V, N, d, reps, &rng);
        memset(W, 0, sizeof(float) * d * d);
        write_delta(W, K, V, N, d, 1.0f);
        double cd = eval_write(W, K, V, N, d, &rng, reps);
        double cde = eval_write_exact(W, K, V, N, d, reps, &rng);
        memset(W, 0, sizeof(float) * d * d);
        write_rls(W, K, V, N, d, 1e-2f);
        double cr = eval_write(W, K, V, N, d, &rng, reps);
        double cre = eval_write_exact(W, K, V, N, d, reps, &rng);
        printf("%s      {\"coherence_alpha\": %.1f, \"additive\": %.3f, \"delta\": %.3f, \"rls\": %.3f, \"additive_exact\": %.3f, \"delta_exact\": %.3f, \"rls_exact\": %.3f}", first ? "" : ",\n", alphas[ai], ca, cd, cr, cae, cde, cre);
        first = 0;
        free(K); free(V); free(shared); free(W);
    }
    printf("\n    ]\n  },\n");

    /* iteration capacity at D=2048 */
    printf("  \"hopfield_iter_capacity\": {\"D\": 2048, \"reps\": 50, \"results\": [\n");
    first = 1;
    int D2 = 2048, words = D2 / 64;
    int Ms[5] = {64, 128, 256, 512, 1024};
    for (int mi = 0; mi < 5; mi++) {
        int M = Ms[mi];
        uint64_t *P = (uint64_t *)malloc((size_t)M * words * 8);
        for (int i = 0; i < M * words; i++) P[i] = rng_next(&rng);
        float *W = (float *)calloc((size_t)D2 * D2, sizeof(float));
        for (int m = 0; m < M; m++) {
            const uint64_t *p = P + (size_t)m * words;
            for (int i = 0; i < D2; i++) {
                float pi = ((p[i >> 6] >> (i & 63)) & 1) ? 1.0f : -1.0f;
                float *wi = W + (size_t)i * D2;
                for (int j = 0; j < D2; j++) {
                    float pj = ((p[j >> 6] >> (j & 63)) & 1) ? 1.0f : -1.0f;
                    wi[j] += pi * pj;
                }
            }
        }
        double a1 = hopfield_cap_W(W, P, D2, M, 50, &rng, 1);
        double a8 = hopfield_cap_W(W, P, D2, M, 50, &rng, 8);
        printf("%s      {\"M\": %d, \"iters_1\": %.3f, \"iters_8\": %.3f}", first ? "" : ",\n", M, a1, a8);
        first = 0;
        free(P); free(W);
    }
    printf("\n    ]\n  }\n}\n");
    return 0;
}
