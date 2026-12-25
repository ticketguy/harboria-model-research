/* common.h — shared utilities for the first-principles math probe experiments.
 * C11, no dependencies beyond libc/libm.  Build with -O3 -march=native -fopenmp.
 */
#ifndef HP_COMMON_H
#define HP_COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* xoshiro256** — small deterministic PRNG */
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s;
    uint64_t res = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return res;
}
static inline void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}
static inline double rng_u01(rng_t *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline double rng_normal(rng_t *r) {
    double u1 = rng_u01(r) + 1e-12, u2 = rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

static inline int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static inline double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static inline double mean(const double *v, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / (double)n;
}
static inline double stddev(const double *v, int n) {
    double m = mean(v, n), s = 0; for (int i = 0; i < n; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / (double)(n > 1 ? n - 1 : 1));
}

/* sort indices of an array by value descending (for top-k) */
typedef struct { double v; int i; } pair_t;
static int cmp_pair_desc(const void *a, const void *b) {
    double x = ((const pair_t *)a)->v, y = ((const pair_t *)b)->v;
    return (x < y) - (x > y);
}

#endif
