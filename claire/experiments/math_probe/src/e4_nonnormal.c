/* e4_nonnormal.c — probe M5 from the mathematics agenda: do non-normal linear
 * operators give a longer transient memory horizon than normal contractive
 * recurrence at equal state bytes?
 *
 * A linear recurrent state h_{t+1} = A h_t + b x_t, readout y_t = c^T h_t.
 * We measure the memory horizon: the lag L at which the readout still
 * correlates with the input x_{t-L} (for an impulse, the time until the
 * response decays below 1% of peak).
 *
 * Operators (same state dimension d, same bytes):
 *   N: normal contractive  A = diag(1 - k/d) with random orthogonal rotation
 *   J: non-normal Jordan-like A = s*I + N  (N nilpotent chain)
 *   G: gated recurrence    h <- (1-g) h + g x  (exponential decay baseline)
 *
 * Build: gcc -O3 -march=native -fopenmp -o e4_nonnormal e4_nonnormal.c -lm
 */
#include "common.h"

#define D 128
#ifndef OFF
#define OFF 0.05
#endif

static void impulse_response_normal(double *h, int d, int steps, double *out) {
    /* normal contractive: rotate + scale 0.98 per step (spectral radius 0.98) */
    double *tmp = (double *)malloc(sizeof(double) * d);
    for (int t = 0; t < steps; t++) {
        /* orthogonal-ish mixing via pairwise Givens rotations, then scale */
        for (int i = 0; i < d; i++) tmp[i] = 0.98 * h[i];
        for (int i = 0; i + 1 < d; i += 2) {
            double a = tmp[i], b = tmp[i + 1], c = 0.8, s = 0.6;
            h[i] = c * a - s * b; h[i + 1] = s * a + c * b;
        }
        double n = 0; for (int i = 0; i < d; i++) n += h[i] * h[i];
        out[t] = sqrt(n);
    }
    free(tmp);
}
static void impulse_response_jordan(double *h, int d, int steps, double *out) {
    /* non-normal: upper bidiagonal with 1 on superdiagonal and s on diagonal,
     * scaled so spectral radius = 0.98; transient growth from the Jordan block */
    double s = 0.98;
    for (int t = 0; t < steps; t++) {
        double nxt[D];
        for (int i = 0; i < d; i++) nxt[i] = s * h[i] + (i > 0 ? OFF * h[i - 1] : 0.0);
        /* normalise to keep bounded (avoid overflow) but record the growth */
        memcpy(h, nxt, sizeof(double) * d);
        double n = 0; for (int i = 0; i < d; i++) n += h[i] * h[i];
        out[t] = sqrt(n);
    }
}
static void impulse_response_gated(double *h, int d, int steps, double *out) {
    /* gated recurrence: h <- (1-g) h + g x; with g=0.02, decay ~ exp(-0.02 t) */
    double g = 0.02;
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < d; i++) h[i] = (1 - g) * h[i];
        double n = 0; for (int i = 0; i < d; i++) n += h[i] * h[i];
        out[t] = sqrt(n);
    }
}

int main(void) {
    int steps = 400;
    double *out = (double *)malloc(sizeof(double) * steps);
    double h[D];
    printf("{\n  \"dim\": %d, \"steps\": %d,\n  \"operators\": [\n", D, steps);

    /* Normal */
    for (int i = 0; i < D; i++) h[i] = (i == 0) ? 1.0 : 0.0;
    impulse_response_normal(h, D, steps, out);
    double peak = out[0]; int horizon = 0;
    for (int t = 1; t < steps; t++) { if (out[t] > 0.01 * peak) horizon = t; }
    double maxg = 0; for (int t = 0; t < steps; t++) if (out[t] > maxg) maxg = out[t];
    printf("    {\"op\": \"normal_contractive\", \"peak\": %.3f, \"horizon_1pct\": %d, \"max\": %.3f},\n", peak, horizon, maxg);

    /* Jordan */
    for (int i = 0; i < D; i++) h[i] = (i == 0) ? 1.0 : 0.0;
    impulse_response_jordan(h, D, steps, out);
    peak = out[0]; horizon = 0; maxg = 0;
    int tpeak = 0;
    for (int t = 0; t < steps; t++) if (out[t] > maxg) { maxg = out[t]; tpeak = t; }
    for (int t = 1; t < steps; t++) { if (out[t] > 0.01 * maxg) horizon = t; }
    printf("    {\"op\": \"jordan_nonnormal\", \"peak\": %.3f, \"t_peak\": %d, \"horizon_1pct\": %d, \"max\": %.3f},\n", peak, tpeak, horizon, maxg);

    /* Gated */
    for (int i = 0; i < D; i++) h[i] = (i == 0) ? 1.0 : 0.0;
    impulse_response_gated(h, D, steps, out);
    peak = out[0]; horizon = 0;
    for (int t = 1; t < steps; t++) { if (out[t] > 0.01 * peak) horizon = t; }
    printf("    {\"op\": \"gated_recurrence\", \"peak\": %.3f, \"horizon_1pct\": %d}\n  ]\n}\n", peak, horizon);
    free(out);
    return 0;
}
