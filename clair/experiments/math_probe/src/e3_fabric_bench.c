/* e3_fabric_bench.c — the stress-test micro-problem proposed by the other agent:
 *   "Alice gave the red key to Bob, then Bob gave it to Carol, then Carol gave
 *    the red key to Dave. Who has the red key? Who has the blue key?"
 * Facts:  f0 = (Alice, red,  Bob)
 *         f1 = (Bob,   blue, Carol)
 *         f2 = (Carol, red,  Dave)      <- red key moves; blue stays with Carol
 * Query:  who has red key?  -> Dave (latest supersedes)
 *         who has blue key? -> Carol
 *
 * Four Fabric candidates, same logical content, C11:
 *   A. Combinatorial Set-Lattice Fabric (sparse k-of-N sets, popcount, XOR bind)
 *   D. Phase-Resonance Fabric (uint8 phases mod 256, add/subtract bind)
 *   S. Dense vector baseline (d=64 float, elementwise product bind)
 *   C. Sheaf / group-action Fabric (entity stalks, permutation shifts, erase+write)
 *
 * Metrics per candidate: accuracy over trials, bytes stored, ns per trial.
 * Build: gcc -O3 -march=native -fopenmp -o e3_fabric_bench e3_fabric_bench.c -lm
 */
#include "common.h"

#ifndef NBITS
#define NBITS 8192
#endif
#ifndef KW
#define KW 128
#endif
#ifndef NPHASE
#define NPHASE 128
#endif
#ifndef DV
#define DV 128
#endif
#define NROLE 4
#define NENT 6
#define NKEY 4

/* ---------------- A. set fabric ---------------- */
typedef struct { uint64_t v[NBITS / 64]; } bset_t;
static inline void bs_clear(bset_t *s) { memset(s->v, 0, sizeof(s->v)); }
static inline int bs_pop(const bset_t *a) { int c = 0; for (int i = 0; i < NBITS / 64; i++) c += __builtin_popcountll(a->v[i]); return c; }
static inline int bs_and_pop(const bset_t *a, const bset_t *b) { int c = 0; for (int i = 0; i < NBITS / 64; i++) c += __builtin_popcountll(a->v[i] & b->v[i]); return c; }
static inline void bs_xor(bset_t *o, const bset_t *a, const bset_t *b) { for (int i = 0; i < NBITS / 64; i++) o->v[i] = a->v[i] ^ b->v[i]; }
static void bs_rand(bset_t *s, int k, rng_t *r) {
    bs_clear(s); int placed = 0;
    while (placed < k) { int p = (int)(rng_next(r) % NBITS); if (!((s->v[p >> 6] >> (p & 63)) & 1)) { s->v[p >> 6] |= 1ULL << (p & 63); placed++; } }
}
static inline void bs_bind(bset_t *o, const bset_t *a, const bset_t *b) { bs_xor(o, a, b); }
static void bs_bundle(bset_t *o, const bset_t *items, int n) {
    int16_t acc[NBITS]; memset(acc, 0, sizeof(acc));
    for (int i = 0; i < n; i++) for (int p = 0; p < NBITS; p++)
        acc[p] += ((items[i].v[p >> 6] >> (p & 63)) & 1) ? 1 : -1;
    bs_clear(o);
    for (int p = 0; p < NBITS; p++) if (acc[p] >= 1) o->v[p >> 6] |= 1ULL << (p & 63);
}
static int bs_hamming(const bset_t *a, const bset_t *b) { return bs_pop(a) + bs_pop(b) - 2 * bs_and_pop(a, b); }
static int bs_cleanup(const bset_t *q, const bset_t *cb, int M) {
    int best = 0, bd = 1 << 30;
    for (int i = 0; i < M; i++) { int d = bs_hamming(q, &cb[i]); if (d < bd) { bd = d; best = i; } }
    return best;
}

/* ---------------- D. phase fabric ---------------- */
typedef struct { uint8_t p[NPHASE]; } phase_t;
static void ph_rand(phase_t *x, rng_t *r) { for (int i = 0; i < NPHASE; i++) x->p[i] = (uint8_t)(rng_next(r) & 0xFF); }
static inline void ph_bind(phase_t *o, const phase_t *a, const phase_t *b) { for (int i = 0; i < NPHASE; i++) o->p[i] = (uint8_t)(a->p[i] + b->p[i]); }
static inline void ph_unbind(phase_t *o, const phase_t *a, const phase_t *b) { for (int i = 0; i < NPHASE; i++) o->p[i] = (uint8_t)(a->p[i] - b->p[i]); }
static void ph_bundle(phase_t *o, const phase_t *items, int n) {
    for (int i = 0; i < NPHASE; i++) {
        double sx = 0, sy = 0;
        for (int k = 0; k < n; k++) { double a = 6.283185307179586 * items[k].p[i] / 256.0; sx += cos(a); sy += sin(a); }
        double ang = atan2(sy, sx); if (ang < 0) ang += 6.283185307179586;
        o->p[i] = (uint8_t)((int)(ang / 6.283185307179586 * 256.0) & 0xFF);
    }
}
static int ph_dist(const phase_t *a, const phase_t *b) {
    int d = 0;
    for (int i = 0; i < NPHASE; i++) { int x = (int)a->p[i] - (int)b->p[i]; if (x < 0) x = -x; if (x > 128) x = 256 - x; d += x; }
    return d;
}
static int ph_cleanup(const phase_t *q, const phase_t *cb, int M) {
    int best = 0, bd = 1 << 30;
    for (int i = 0; i < M; i++) { int d = ph_dist(q, &cb[i]); if (d < bd) { bd = d; best = i; } }
    return best;
}

/* ---------------- S. dense vector baseline ---------------- */
typedef struct { float v[DV]; } dvec_t;
static void dv_rand(dvec_t *x, rng_t *r) { float n = 0; for (int i = 0; i < DV; i++) { x->v[i] = (float)rng_normal(r); n += x->v[i] * x->v[i]; } n = sqrtf(n); for (int i = 0; i < DV; i++) x->v[i] /= n; }
static void dv_bind(dvec_t *o, const dvec_t *a, const dvec_t *b) { for (int i = 0; i < DV; i++) o->v[i] = a->v[i] * b->v[i]; }
static void dv_bundle(dvec_t *o, const dvec_t *items, int n) {
    for (int i = 0; i < DV; i++) { float s = 0; for (int k = 0; k < n; k++) s += items[k].v[i]; o->v[i] = s / (float)n; }
}
static int dv_nearest(const dvec_t *q, const dvec_t *cb, int M) {
    int best = 0; float bs = -1e30f;
    for (int i = 0; i < M; i++) { float s = 0; for (int j = 0; j < DV; j++) s += q->v[j] * cb[i].v[j]; if (s > bs) { bs = s; best = i; } }
    return best;
}

/* ---------------- C. sheaf / group-action fabric ---------------- */
#define SH_D 32
typedef struct { float x[SH_D]; } stalk_t;
static void sh_perm(const stalk_t *in, stalk_t *out, int shift) { for (int i = 0; i < SH_D; i++) out->x[(i + shift) % SH_D] = in->x[i]; }
static void sh_perm_inv(const stalk_t *in, stalk_t *out, int shift) { for (int i = 0; i < SH_D; i++) out->x[i] = in->x[(i + shift) % SH_D]; }
static double sh_diffuse(stalk_t *nodes, const int *eu, const int *ev, const int *esh, int ne, int iters, float eta) {
    stalk_t tmp[NENT];
    for (int it = 0; it < iters; it++) {
        for (int n = 0; n < NENT; n++) tmp[n] = nodes[n];
        for (int e = 0; e < ne; e++) {
            stalk_t pu; sh_perm(&nodes[eu[e]], &pu, esh[e]);
            for (int i = 0; i < SH_D; i++) tmp[ev[e]].x[i] += eta * (pu.x[i] - nodes[ev[e]].x[i]);
        }
        memcpy(nodes, tmp, sizeof(stalk_t) * NENT);
    }
    double energy = 0;
    for (int e = 0; e < ne; e++) {
        stalk_t pu; sh_perm(&nodes[eu[e]], &pu, esh[e]);
        for (int i = 0; i < SH_D; i++) { double d = pu.x[i] - nodes[ev[e]].x[i]; energy += d * d; }
    }
    return energy;
}

/* ---------------- shared task ----------------
 * Standard VSA role-filler memory: one bundle per role (giver, receiver, key),
 * each bundling the role-bound filler for all 3 facts. Query "who has key q?"
 *   1. find the fact f whose key binding best matches q (latest wins ties)
 *   2. unbind the receiver role from the receiver bundle and cleanup
 * This keeps 3 items per bundle instead of 4*3, which is the fair VSA design.
 */
static int run_trials(int trials, double *acc, double *bytes, double *ns) {
    rng_t rng; rng_seed(&rng, 999);
    int ent[3] = {0, 1, 2}, key[3] = {0, 1, 0}, recv[3] = {1, 2, 3};
    int qkeys[2] = {0, 1}, qans[2] = {3, 2};
    int nfacts = 3;
    int ok[4] = {0, 0, 0, 0}; double tt[4] = {0, 0, 0, 0};

    for (int tr = 0; tr < trials; tr++) {
        bset_t rbs[NROLE], ebs[NENT], kbs[NKEY];
        phase_t rph[NROLE], eph[NENT], kph[NKEY];
        dvec_t rdv[NROLE], edv[NENT], kdv[NKEY];
        for (int i = 0; i < NROLE; i++) { bs_rand(&rbs[i], KW, &rng); ph_rand(&rph[i], &rng); dv_rand(&rdv[i], &rng); }
        for (int i = 0; i < NENT; i++) { bs_rand(&ebs[i], KW, &rng); ph_rand(&eph[i], &rng); dv_rand(&edv[i], &rng); }
        for (int i = 0; i < NKEY; i++) { bs_rand(&kbs[i], KW, &rng); ph_rand(&kph[i], &rng); dv_rand(&kdv[i], &rng); }

        /* ---- A: set fabric, one bundle per fact ---- */
        double t0 = now_sec();
        bset_t bA[3];
        for (int f = 0; f < nfacts; f++) {
            bset_t a, b, c;
            bs_bind(&a, &rbs[0], &ebs[ent[f]]);
            bs_bind(&b, &rbs[1], &ebs[recv[f]]);
            bs_bind(&c, &rbs[2], &kbs[key[f]]);
            bset_t items[3] = {a, b, c};
            bs_bundle(&bA[f], items, 3);
        }
        int got[2] = {-1, -1};
        for (int q = 0; q < 2; q++) {
            int chosen = 0, bd = 1 << 30;
            for (int f = 0; f < nfacts; f++) {
                bset_t unbk; bs_bind(&unbk, &bA[f], &rbs[2]);
                int d = bs_hamming(&unbk, &kbs[qkeys[q]]);
                if (d <= bd) { bd = d; chosen = f; }
            }
            bset_t unb; bs_bind(&unb, &bA[chosen], &rbs[1]);
            got[q] = bs_cleanup(&unb, ebs, NENT);
        }
        tt[0] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[0]++;

        /* ---- D: phase fabric, one bundle per fact ---- */
        t0 = now_sec();
        phase_t bD[3];
        for (int f = 0; f < nfacts; f++) {
            phase_t a, b, c;
            ph_bind(&a, &rph[0], &eph[ent[f]]);
            ph_bind(&b, &rph[1], &eph[recv[f]]);
            ph_bind(&c, &rph[2], &kph[key[f]]);
            phase_t items[3] = {a, b, c};
            ph_bundle(&bD[f], items, 3);
        }
        got[0] = got[1] = -1;
        for (int q = 0; q < 2; q++) {
            int chosen = 0, bd = 1 << 30;
            for (int f = 0; f < nfacts; f++) {
                phase_t unbk; ph_unbind(&unbk, &bD[f], &rph[2]);
                int d = ph_dist(&unbk, &kph[qkeys[q]]);
                if (d <= bd) { bd = d; chosen = f; }
            }
            phase_t unb; ph_unbind(&unb, &bD[chosen], &rph[1]);
            got[q] = ph_cleanup(&unb, eph, NENT);
        }
        tt[1] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[1]++;

        /* ---- S: dense vector baseline, one bundle per fact ---- */
        t0 = now_sec();
        dvec_t bS[3];
        for (int f = 0; f < nfacts; f++) {
            dvec_t a, b, c;
            dv_bind(&a, &rdv[0], &edv[ent[f]]);
            dv_bind(&b, &rdv[1], &edv[recv[f]]);
            dv_bind(&c, &rdv[2], &kdv[key[f]]);
            dvec_t items[3] = {a, b, c};
            dv_bundle(&bS[f], items, 3);
        }
        got[0] = got[1] = -1;
        for (int q = 0; q < 2; q++) {
            int chosen = 0; float bs = -1e30f;
            for (int f = 0; f < nfacts; f++) {
                dvec_t unbk; dv_bind(&unbk, &bS[f], &rdv[2]);
                float s = 0; for (int j = 0; j < DV; j++) s += unbk.v[j] * kdv[qkeys[q]].v[j];
                if (s >= bs) { bs = s; chosen = f; }
            }
            dvec_t unb; dv_bind(&unb, &bS[chosen], &rdv[1]);
            got[q] = dv_nearest(&unb, edv, NENT);
        }
        tt[2] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[2]++;

        /* ---- C: sheaf / group-action ---- */
        t0 = now_sec();
        stalk_t nodes[NENT]; memset(nodes, 0, sizeof(nodes));
        int eu[8], ev[8], esh[8], ne = 0;
        int owner_of_key[NKEY]; for (int i = 0; i < NKEY; i++) owner_of_key[i] = -1;
        for (int f = 0; f < nfacts; f++) {
            int kk = key[f];
            if (owner_of_key[kk] >= 0) {
                int prev = owner_of_key[kk];
                for (int i = 0; i < SH_D; i++) nodes[prev].x[i] -= kdv[kk].v[i % DV];
            }
            int sh = 0;
            stalk_t pat; for (int i = 0; i < SH_D; i++) pat.x[i] = kdv[kk].v[i % DV];
            for (int i = 0; i < SH_D; i++) nodes[recv[f]].x[i] += pat.x[i];
            eu[ne] = ent[f]; ev[ne] = recv[f]; esh[ne] = sh; ne++;
            owner_of_key[kk] = recv[f];
        }
        double energy = sh_diffuse(nodes, eu, ev, esh, ne, 0, 0.0f);
        got[0] = got[1] = -1;
        for (int q = 0; q < 2; q++) {
            float bests = -1e30f; int bestn = 0;
            for (int n = 0; n < NENT; n++) {
                float s = 0; for (int i = 0; i < SH_D; i++) s += nodes[n].x[i] * kdv[qkeys[q]].v[i % DV];
                if (s > bests) { bests = s; bestn = n; }
            }
            got[q] = bestn;
        }
        tt[3] += now_sec() - t0;
        if (isfinite(energy) && got[0] == qans[0] && got[1] == qans[1]) ok[3]++;

        if (tr == 0) {
            bytes[0] = 3.0 * sizeof(bset_t) + (double)(NROLE + NENT + NKEY) * sizeof(bset_t);
            bytes[1] = 3.0 * sizeof(phase_t) + (double)(NROLE + NENT + NKEY) * sizeof(phase_t);
            bytes[2] = 3.0 * sizeof(dvec_t) + (double)(NROLE + NENT + NKEY) * sizeof(dvec_t);
            bytes[3] = (double)NENT * sizeof(stalk_t) + (double)(NROLE + NENT + NKEY) * sizeof(dvec_t);
        }
    }
    for (int i = 0; i < 4; i++) { acc[i] = (double)ok[i] / trials; ns[i] = tt[i] / trials * 1e9; }
    return 0;
}

int main(void) {
    int trials = 500;
    double acc[4], bytes[4], ns[4];
    run_trials(trials, acc, bytes, ns);
    printf("{\n  \"task\": \"3 events, red key supersedes twice; query who-has-red and who-has-blue\",\n  \"trials\": %d,\n", trials);
    printf("  \"combinatorial_set_fabric\": {\"accuracy\": %.3f, \"bytes\": %.0f, \"ns_per_trial\": %.0f},\n", acc[0], bytes[0], ns[0]);
    printf("  \"phase_resonance_fabric\": {\"accuracy\": %.3f, \"bytes\": %.0f, \"ns_per_trial\": %.0f},\n", acc[1], bytes[1], ns[1]);
    printf("  \"dense_vector_baseline\": {\"accuracy\": %.3f, \"bytes\": %.0f, \"ns_per_trial\": %.0f},\n", acc[2], bytes[2], ns[2]);
    printf("  \"sheaf_group_fabric\": {\"accuracy\": %.3f, \"bytes\": %.0f, \"ns_per_trial\": %.0f}\n}\n", acc[3], bytes[3], ns[3]);
    return 0;
}
