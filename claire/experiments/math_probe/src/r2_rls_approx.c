/* r2_rls_approx.c — Round 2, experiment R2.
 * Round 1: full RLS was the only write rule robust to correlated keys, but it
 * stores a d x d inverse-covariance matrix (O(d^2) state, O(d^2) per update).
 * Question: can a cheap rank-r "windowed" approximation of RLS recover most of
 * the accuracy at O(d*r) state and O(d*r) per update?
 *
 * Approx: P_r = (lambda I + K_r K_r^T)^{-1} where K_r is the last r keys, applied
 * via Woodbury. Gain for query k: g = P_r k / (1 + k^T P_r k). W += (v - W k) g^T.
 * Compare: additive, delta, full RLS, windowed RLS (r=4,16,64,128), d=128, N=256,
 * coherence alpha in {0, 0.3, 0.6, 0.8}. 200 reps.
 *
 * Build: gcc -O3 -march=native -fopenmp -o results/r2 src/r2_rls_approx.c -lm
 */
#include "common.h"

/* apply P_r to vector k where P_r = (lam I + K K^T)^-1 via Woodbury:
 *   P k = (1/lam) k - (1/lam^2) K (I + (1/lam) K^T K)^-1 K^T k
 * K has r columns (the window keys), each of length d.  r <= 128. */
static void apply_Pr(const float *K, int r, int d, float lam, const float *k, float *out) {
    /* y = K^T k (r) ; solve A z = y with A = I + (1/lam) K^T K (r x r) */
    float y[256], A[256 * 256], z[256];
    for (int i = 0; i < r; i++) {
        const float *ki = K + (size_t)i * d; float s = 0;
        for (int j = 0; j < d; j++) s += ki[j] * k[j];
        y[i] = s;
    }
    for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) {
        const float *ki = K + (size_t)i * d, *kj = K + (size_t)j * d; float s = 0;
        for (int a = 0; a < d; a++) s += ki[a] * kj[a];
        A[i * r + j] = (i == j ? 1.0f : 0.0f) + (1.0f / lam) * s;
    }
    /* Gaussian elimination with partial pivoting (r small) */
    for (int i = 0; i < r; i++) {
        int piv = i; float best = fabsf(A[i * r + i]);
        for (int j = i + 1; j < r; j++) { float v = fabsf(A[j * r + i]); if (v > best) { best = v; piv = j; } }
        if (piv != i) {
            for (int c = 0; c < r; c++) { float t = A[i * r + c]; A[i * r + c] = A[piv * r + c]; A[piv * r + c] = t; }
            float t = y[i]; y[i] = y[piv]; y[piv] = t;
        }
        float diag = A[i * r + i] + 1e-12f;
        for (int j = i + 1; j < r; j++) {
            float f = A[j * r + i] / diag;
            for (int c = i; c < r; c++) A[j * r + c] -= f * A[i * r + c];
            y[j] -= f * y[i];
        }
    }
    for (int i = r - 1; i >= 0; i--) {
        float s = y[i];
        for (int c = i + 1; c < r; c++) s -= A[i * r + c] * z[c];
        z[i] = s / (A[i * r + i] + 1e-12f);
    }
    for (int a = 0; a < d; a++) out[a] = k[a] / lam;
    float c2 = 1.0f / (lam * lam);
    for (int i = 0; i < r; i++) {
        float coef = c2 * z[i];
        const float *ki = K + (size_t)i * d;
        for (int a = 0; a < d; a++) out[a] -= coef * ki[a];
    }
}

static double eval_write(const float *W, const float *K, const float *V, int N, int d, rng_t *r, int reps, float qnoise) {
    double csum = 0; float pred[256], q[256];
    for (int t = 0; t < reps; t++) {
        int i = (int)(rng_next(r) % (uint64_t)N);
        float nq = 0;
        for (int j = 0; j < d; j++) { q[j] = K[(size_t)i * d + j] + qnoise * (float)rng_normal(r); nq += q[j] * q[j]; }
        nq = sqrtf(nq); for (int j = 0; j < d; j++) q[j] /= nq;
        for (int a = 0; a < d; a++) { const float *w = W + (size_t)a * d; float s = 0; for (int b = 0; b < d; b++) s += w[b] * q[b]; pred[a] = s; }
        float dot = 0, n1 = 0, n2 = 0;
        for (int a = 0; a < d; a++) { dot += pred[a] * V[(size_t)i * d + a]; n1 += pred[a] * pred[a]; n2 += V[(size_t)i * d + a] * V[(size_t)i * d + a]; }
        csum += dot / (sqrtf(n1 * n2) + 1e-9f);
    }
    return csum / reps;
}

int main(void) {
    int d = 128, N = 256, reps = 200;
    double alphas[4] = {0.0, 0.3, 0.6, 0.8};
    rng_t rng; rng_seed(&rng, 555);
    printf("{\n  \"d\": %d, \"N\": %d, \"reps\": %d,\n  \"results\": [\n", d, N, reps);
    int first = 1;
    for (int ai = 0; ai < 4; ai++) {
        /* build keys/values with coherence */
        float *K = (float *)malloc(sizeof(float) * N * d), *V = (float *)malloc(sizeof(float) * N * d);
        float *shared = (float *)malloc(sizeof(float) * d);
        for (int j = 0; j < d; j++) shared[j] = (float)rng_normal(&rng);
        for (int i = 0; i < N; i++) {
            float n1 = 0, n2 = 0;
            for (int j = 0; j < d; j++) {
                K[(size_t)i * d + j] = (float)alphas[ai] * shared[j] + (1.0f - (float)alphas[ai]) * (float)rng_normal(&rng);
                V[(size_t)i * d + j] = (float)rng_normal(&rng);
                n1 += K[(size_t)i * d + j] * K[(size_t)i * d + j]; n2 += V[(size_t)i * d + j] * V[(size_t)i * d + j];
            }
            n1 = sqrtf(n1); n2 = sqrtf(n2);
            for (int j = 0; j < d; j++) { K[(size_t)i * d + j] /= n1; V[(size_t)i * d + j] /= n2; }
        }
        /* additive */
        float *W = (float *)calloc((size_t)d * d, sizeof(float));
        for (int i = 0; i < N; i++) for (int a = 0; a < d; a++) {
            float *w = W + (size_t)a * d; float vi = V[(size_t)i * d + a];
            for (int b = 0; b < d; b++) w[b] += vi * K[(size_t)i * d + b];
        }
        double c_add = eval_write(W, K, V, N, d, &rng, reps, 0.05f);
        double c_add0 = eval_write(W, K, V, N, d, &rng, reps, 0.0f);

        /* delta rule eta=1 */
        memset(W, 0, sizeof(float) * d * d);
        for (int i = 0; i < N; i++) {
            const float *k = K + (size_t)i * d; float nk = 0; for (int b = 0; b < d; b++) nk += k[b] * k[b];
            for (int a = 0; a < d; a++) {
                float *w = W + (size_t)a * d; float pred = 0; for (int b = 0; b < d; b++) pred += w[b] * k[b];
                float err = (V[(size_t)i * d + a] - pred) / (nk + 1e-6f);
                for (int b = 0; b < d; b++) w[b] += err * k[b];
            }
        }
        double c_del = eval_write(W, K, V, N, d, &rng, reps, 0.05f);
        double c_del0 = eval_write(W, K, V, N, d, &rng, reps, 0.0f);

        /* full RLS */
        memset(W, 0, sizeof(float) * d * d);
        {
            float lam = 1e-2f; float *P = (float *)calloc((size_t)d * d, sizeof(float));
            for (int i = 0; i < d; i++) P[(size_t)i * d + i] = 1.0f / lam;
            float *Pk = (float *)malloc(sizeof(float) * d);
            for (int i = 0; i < N; i++) {
                const float *k = K + (size_t)i * d;
                for (int a = 0; a < d; a++) { const float *p = P + (size_t)a * d; float s = 0; for (int b = 0; b < d; b++) s += p[b] * k[b]; Pk[a] = s; }
                float denom = 1.0f; for (int a = 0; a < d; a++) denom += k[a] * Pk[a];
                for (int a = 0; a < d; a++) { float *p = P + (size_t)a * d; float g = Pk[a] / denom; for (int b = 0; b < d; b++) p[b] -= g * Pk[b]; }
                for (int a = 0; a < d; a++) { float *w = W + (size_t)a * d; float err = V[(size_t)i * d + a]; for (int b = 0; b < d; b++) err -= w[b] * k[b]; float g = err / denom; for (int b = 0; b < d; b++) w[b] += g * Pk[b]; }
            }
            free(P); free(Pk);
        }
        double c_rls = eval_write(W, K, V, N, d, &rng, reps, 0.05f);
        double c_rls0 = eval_write(W, K, V, N, d, &rng, reps, 0.0f);

        /* windowed RLS approx: r = 4, 16, 64, 128 */
        int rs[4] = {4, 16, 64, 128};
        double cw[4], cw0[4];
        for (int ri = 0; ri < 4; ri++) {
            int r = rs[ri];
            memset(W, 0, sizeof(float) * d * d);
            float *win = (float *)calloc((size_t)r * d, sizeof(float));  /* ring of last r keys */
            float *Pk = (float *)malloc(sizeof(float) * d);
            int count = 0;
            for (int i = 0; i < N; i++) {
                const float *k = K + (size_t)i * d;
                int used = count < r ? count : r;
                apply_Pr(win, used, d, 0.5f, k, Pk);
                /* denom = 1 + k . Pk */
                float denom = 1.0f; for (int a = 0; a < d; a++) denom += k[a] * Pk[a];
                for (int a = 0; a < d; a++) {
                    float *w = W + (size_t)a * d; float err = V[(size_t)i * d + a];
                    for (int b = 0; b < d; b++) err -= w[b] * k[b];
                    float g = err / denom;
                    for (int b = 0; b < d; b++) w[b] += g * Pk[b];
                }
                int slot = count % r;
                memcpy(win + (size_t)slot * d, k, sizeof(float) * d);
                count++;
            }
            cw[ri] = eval_write(W, K, V, N, d, &rng, reps, 0.05f);
            cw0[ri] = eval_write(W, K, V, N, d, &rng, reps, 0.0f);
            free(win); free(Pk);
        }
        printf("%s    {\"alpha\": %.1f, \"additive\": %.3f, \"additive_exact\": %.3f, \"delta\": %.3f, \"delta_exact\": %.3f, \"rls\": %.3f, \"rls_exact\": %.3f, \"rls4\": %.3f, \"rls16\": %.3f, \"rls64\": %.3f, \"rls128\": %.3f, \"rls4_exact\": %.3f, \"rls16_exact\": %.3f, \"rls64_exact\": %.3f, \"rls128_exact\": %.3f}",
               first ? "" : ",\n", alphas[ai], c_add, c_add0, c_del, c_del0, c_rls, c_rls0, cw[0], cw[1], cw[2], cw[3], cw0[0], cw0[1], cw0[2], cw0[3]);
        first = 0;
        free(K); free(V); free(shared); free(W);
    }
    printf("\n  ]\n}\n");
    return 0;
}
