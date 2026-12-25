/* r5_bounded.c — Round 2, experiment R5.
 * Round 1: Jordan-like non-normal recurrence extended memory horizon (227 ->
 * 364-400 steps at d=128) but the state exploded (x15 .. x1e12). Question: can
 * bounding (norm clipping or damping) keep the longer horizon without blow-up?
 *
 * Variants (d=128, 400 steps, impulse e0, spectral radius 0.98, offdiag 0.03):
 *   normal_contractive : rotation + 0.98 scale
 *   jordan_unbounded   : A = 0.98 I + 0.03 N
 *   jordan_clip        : same, norm clipped to 1.0 each step
 *   jordan_damped      : same, extra 0.995 multiplier per step
 *   jordan_clip_damped : both
 * Report: horizon (last t >1% of max), max amplitude, final amplitude.
 *
 * Build: gcc -O3 -march=native -o results/r5 src/r5_bounded.c -lm
 */
#include "common.h"

#define D 128
#define OFF 0.03f
#define S 0.98f

static void run(int kind, double *out, int steps, double *cosout) {
    double h[D], h0[D]; for (int i = 0; i < D; i++) h[i] = h0[i] = (i == 0) ? 1.0 : 0.0;
    for (int t = 0; t < steps; t++) {
        double nxt[D];
        if (kind == 0) { /* normal contractive: rotate + scale */
            for (int i = 0; i < D; i++) nxt[i] = S * h[i];
            for (int i = 0; i + 1 < D; i += 2) {
                double a = nxt[i], b = nxt[i + 1], c = 0.8, s = 0.6;
                nxt[i] = c * a - s * b; nxt[i + 1] = s * a + c * b;
            }
        } else {
            for (int i = 0; i < D; i++) nxt[i] = S * h[i] + (i > 0 ? OFF * h[i - 1] : 0.0);
            if (kind == 3 || kind == 4) for (int i = 0; i < D; i++) nxt[i] *= 0.995;
            if (kind == 2 || kind == 4) { /* clip norm to 1 */
                double n = 0; for (int i = 0; i < D; i++) n += nxt[i] * nxt[i];
                n = sqrt(n); if (n > 1.0) for (int i = 0; i < D; i++) nxt[i] /= n;
            }
        }
        memcpy(h, nxt, sizeof(h));
        double n = 0, dot = 0; for (int i = 0; i < D; i++) { n += h[i] * h[i]; dot += h[i] * h0[i]; }
        out[t] = sqrt(n);
        cosout[t] = (n > 1e-30) ? dot / sqrt(n) : 0.0;   /* cosine with initial direction */
    }
}

int main(void) {
    int steps = 400;
    double *out = (double *)malloc(sizeof(double) * steps);
    double *cosv = (double *)malloc(sizeof(double) * steps);
    const char *names[5] = {"normal_contractive", "jordan_unbounded", "jordan_clip", "jordan_damped", "jordan_clip_damped"};
    printf("{\n  \"dim\": %d, \"steps\": %d, \"offdiag\": %.2f, \"spectral_radius\": %.2f,\n  \"results\": [\n", D, steps, OFF, S);
    for (int k = 0; k < 5; k++) {
        run(k, out, steps, cosv);
        double mx = 0; int tpeak = 0;
        for (int t = 0; t < steps; t++) if (out[t] > mx) { mx = out[t]; tpeak = t; }
        int horizon = 0;
        for (int t = 0; t < steps; t++) if (out[t] > 0.01 * mx) horizon = t;
        int dir_horizon = 0;
        for (int t = 0; t < steps; t++) if (cosv[t] > 0.5) dir_horizon = t;
        printf("    {\"variant\": \"%s\", \"horizon_1pct\": %d, \"direction_horizon_cos50\": %d, \"cos_final\": %.3f, \"max_amplitude\": %.3f, \"t_peak\": %d, \"final\": %.4f}%s\n",
               names[k], horizon, dir_horizon, cosv[steps - 1], mx, tpeak, out[steps - 1], k < 4 ? "," : "");
    }
    printf("  ]\n}\n");
    free(out);
    return 0;
}
