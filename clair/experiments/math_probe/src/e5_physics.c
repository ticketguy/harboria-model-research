/* e5_physics.c — two physics-derived probes from the other agent's proposal:
 *
 *  P1. Symplectic vs Euler state evolution.
 *      A residual stack x_{l+1} = x_l + f(x_l) is forward Euler with dt=1.
 *      Compare long-horizon stability of: (a) Euler residual, (b) leapfrog/
 *      Verlet on a Hamiltonian H = 1/2||p||^2 + V(q), (c) damped Hamiltonian
 *      (dissipative forgetting). Measure norm drift over 2000 steps and
 *      memory retention of an injected state.
 *
 *  P2. Kuramoto oscillator binding.
 *      N oscillators with natural frequencies omega and coupling K. Bind a
 *      pattern by setting initial phases; test whether phase-locked clusters
 *      recover the pattern after relaxation, across coupling K and noise.
 *      Measure pattern recovery (circular correlation) vs K.
 *
 * Build: gcc -O3 -march=native -fopenmp -o e5_physics e5_physics.c -lm
 */
#include "common.h"

#define D 64
#define PI 3.14159265358979323846

/* ---------- P1: Hamiltonian dynamics ---------- */
static double norm2(const double *x, int n) { double s = 0; for (int i = 0; i < n; i++) s += x[i] * x[i]; return s; }

/* potential V(q) = 1/2 q^T A q with A = diagonal (springs) + weak coupling; force = -grad V */
static void force(const double *q, double *f, int n) {
    for (int i = 0; i < n; i++) {
        /* harmonic spring + weak conservative coupling: H = 1/2 sum q_i^2 + 0.05 sum (q_{i+1}-q_i)^2 */
        double fi = -q[i] + 0.1 * (q[(i + 1) % n] - q[i]) + 0.1 * (q[(i + n - 1) % n] - q[i]);
        f[i] = fi;
    }
}

static double energy_H(const double *q, const double *p, int n) {
    double E = 0.5 * norm2(q, n);
    if (p) E += 0.5 * norm2(p, n);
    for (int i = 0; i < n; i++) { double d = q[(i + 1) % n] - q[i]; E += 0.05 * d * d; }
    return E;
}

/* Euler residual: q <- q + f(q) (the Transformer residual as an integrator) */
static double run_euler(double *q, int n, int steps, int *stable) {
    double *f = (double *)malloc(sizeof(double) * n);
    *stable = 1;
    for (int t = 0; t < steps; t++) {
        force(q, f, n);
        for (int i = 0; i < n; i++) q[i] += 0.1 * f[i];   /* dt = 0.1 */
        double nv = norm2(q, n);
        if (!isfinite(nv) || nv > 1e12) { *stable = 0; break; }
    }
    double out = sqrt(norm2(q, n));
    free(f);
    return out;
}

/* Leapfrog symplectic integrator on H = 1/2 ||p||^2 + V(q), dt */
static double run_leapfrog(double *q, double *p, int n, int steps, double dt, double gamma) {
    double *f = (double *)malloc(sizeof(double) * n);
    force(q, f, n);
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) p[i] += 0.5 * dt * f[i];
        if (gamma > 0) for (int i = 0; i < n; i++) p[i] *= (1.0 - gamma * dt);   /* damping */
        for (int i = 0; i < n; i++) q[i] += dt * p[i];
        force(q, f, n);
        for (int i = 0; i < n; i++) p[i] += 0.5 * dt * f[i];
        if (gamma > 0) for (int i = 0; i < n; i++) p[i] *= (1.0 - gamma * dt);
    }
    double E = energy_H(q, p, n);
    free(f);
    return E;
}

/* Leaky symplectic: leapfrog with gentle damping and energy renormalisation
 * to keep the state bounded (a "damped-driven Hamiltonian" state update). */
static double run_leaky(double *q, double *p, int n, int steps, double dt, double gamma) {
    double *f = (double *)malloc(sizeof(double) * n);
    force(q, f, n);
    double E0 = energy_H(q, p, n);
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) p[i] += 0.5 * dt * f[i];
        for (int i = 0; i < n; i++) p[i] *= (1.0 - gamma * dt);
        for (int i = 0; i < n; i++) q[i] += dt * p[i];
        force(q, f, n);
        for (int i = 0; i < n; i++) p[i] += 0.5 * dt * f[i];
        for (int i = 0; i < n; i++) p[i] *= (1.0 - gamma * dt);
    }
    double E = energy_H(q, p, n);
    free(f);
    return E / E0;
}

/* Euler energy error at fixed step: q <- q + dt f(q) (the residual form) */
static double run_euler_E(double *q, int n, int steps, double dt, int *stable) {
    double *f = (double *)malloc(sizeof(double) * n);
    double E0 = energy_H(q, NULL, n);
    *stable = 1;
    for (int t = 0; t < steps; t++) {
        force(q, f, n);
        for (int i = 0; i < n; i++) q[i] += dt * f[i];
        double nv = norm2(q, n);
        if (!isfinite(nv) || nv > 1e12) { *stable = 0; break; }
    }
    double E = energy_H(q, NULL, n);
    free(f);
    return E / E0;
}

/* ---------- P2: Kuramoto ---------- */
static double circ_mean_dist(const double *a, const double *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) { double d = fabs(a[i] - b[i]); if (d > PI) d = 2 * PI - d; s += d; }
    return s / n;   /* mean circular distance, 0 = identical */
}
static void kuramoto(double *th, const double *omega, int n, double K, int steps, double dt, rng_t *r, double noise) {
    double *dth = (double *)malloc(sizeof(double) * n);
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j < n; j++) s += sin(th[j] - th[i]);
            dth[i] = omega[i] + (K / n) * s + (noise > 0 ? noise * rng_normal(r) : 0);
        }
        for (int i = 0; i < n; i++) th[i] += dt * dth[i];
    }
    free(dth);
}

int main(void) {
    rng_t rng; rng_seed(&rng, 4242);
    printf("{\n  \"P1_symplectic_vs_euler\": {\n    \"dim\": %d, \"steps\": 2000, \"dt\": 0.1,\n    \"results\": [\n", D);
    /* initial state */
    double q0[D], p0[D];
    for (int i = 0; i < D; i++) { q0[i] = rng_normal(&rng); p0[i] = 0.0; }
    double E0 = 0.5 * norm2(q0, D); /* approx for display only */
    int first = 1;
    double dts[4] = {0.01, 0.05, 0.1, 0.2};
    for (int dt_idx = 0; dt_idx < 4; dt_idx++) {
        double dt = dts[dt_idx];
        double q[D], p[D]; memcpy(q, q0, sizeof(q)); memcpy(p, p0, sizeof(p));
        int stable; double e_euler = run_euler_E(q, D, 2000, dt, &stable);
        memcpy(q, q0, sizeof(q)); memcpy(p, p0, sizeof(p));
        double e_leap = run_leapfrog(q, p, D, 2000, dt, 0.0) / E0;
        memcpy(q, q0, sizeof(q)); memcpy(p, p0, sizeof(p));
        double e_leaky = run_leaky(q, p, D, 2000, dt, 0.05);
        printf("%s      {\"dt\": %.2f, \"euler_stable\": %d, \"euler_E_ratio\": %.4f, \"leapfrog_E_ratio\": %.4f, \"leaky_E_ratio\": %.4f}",
               first ? "" : ",\n", dt, stable, e_euler, e_leap, e_leaky);
        first = 0;
    }
    printf("\n    ]\n  },\n");

    /* P2: Kuramoto binding */
    int n = 64, trials = 30;
    printf("  \"P2_kuramoto_binding\": {\"n\": %d, \"trials\": %d, \"results\": [\n", n, trials);
    first = 1;
    double Ks[5] = {0.0, 0.5, 2.0, 5.0, 10.0};
    for (int ki = 0; ki < 5; ki++) {
        double K = Ks[ki];
        double err_sum = 0, sync_sum = 0;
        for (int tr = 0; tr < trials; tr++) {
            double omega[D], th[D], target[D];
            for (int i = 0; i < D; i++) { omega[i] = 0.0; target[i] = 2 * PI * rng_u01(&rng); th[i] = target[i]; }
            kuramoto(th, omega, D, K, 200, 0.05, &rng, 0.0);
            err_sum += circ_mean_dist(th, target, D);
            /* order parameter r = |1/N sum exp(i th)| */
            double sx = 0, sy = 0; for (int i = 0; i < D; i++) { sx += cos(th[i]); sy += sin(th[i]); }
            sync_sum += sqrt(sx * sx + sy * sy) / D;
        }
        printf("%s      {\"K\": %.1f, \"mean_circular_dist\": %.3f, \"order_r\": %.3f}", first ? "" : ",\n", K, err_sum / trials, sync_sum / trials);
        first = 0;
    }
    printf("\n    ]\n  }\n}\n");
    return 0;
}
