/* r1_slot_fabric.c — Round 2, experiment R1.
 * Question: in Round 1 the sheaf/group fabric solved the "who has the red key?"
 * update task (100%) while bundle-style fabrics stuck near 50%. Was the win the
 * *encoding* or the *structure* (per-object slots + overwrite-as-supersession)?
 *
 * Here every fabric gets the same known structure: one slot per object, and a
 * GIVE event overwrites the slot (that is the explicit erase/ supersession).
 * Only the encoding of a slot's value differs:
 *   sparse set (N=1024, k=32)   vs  phase (N=64 uint8)  vs  dense vector (d=64)
 *   vs  sheaf/permutation stalk (32 floats).
 * Task: 6 objects, initial holder = itself, random sequence of 4 GIVE events
 * (giver, key-object, receiver), query the holder of 2 random objects.
 * 500 trials. Report accuracy, bytes per slot, ns per trial.
 *
 * Build: gcc -O3 -march=native -o results/r1 src/r1_slot_fabric.c -lm
 */
#include "common.h"

#define NOBJ 6
#define NENT 6
#define NBITS 1024
#define KW 32
#define NPHASE 64
#define DV 64
#define SH_D 32

typedef struct { uint64_t v[NBITS / 64]; } bset_t;
static inline void bs_clear(bset_t *s) { memset(s->v, 0, sizeof(s->v)); }
static inline int bs_pop(const bset_t *a) { int c = 0; for (int i = 0; i < NBITS / 64; i++) c += __builtin_popcountll(a->v[i]); return c; }
static inline int bs_and_pop(const bset_t *a, const bset_t *b) { int c = 0; for (int i = 0; i < NBITS / 64; i++) c += __builtin_popcountll(a->v[i] & b->v[i]); return c; }
static void bs_rand(bset_t *s, int k, rng_t *r) {
    bs_clear(s); int placed = 0;
    while (placed < k) { int p = (int)(rng_next(r) % NBITS); if (!((s->v[p >> 6] >> (p & 63)) & 1)) { s->v[p >> 6] |= 1ULL << (p & 63); placed++; } }
}
static int bs_cleanup(const bset_t *q, const bset_t *cb, int M) {
    int best = 0, bd = 1 << 30;
    for (int i = 0; i < M; i++) { int d = bs_pop(q) + bs_pop(&cb[i]) - 2 * bs_and_pop(q, &cb[i]); if (d < bd) { bd = d; best = i; } }
    return best;
}

typedef struct { uint8_t p[NPHASE]; } phase_t;
static void ph_rand(phase_t *x, rng_t *r) { for (int i = 0; i < NPHASE; i++) x->p[i] = (uint8_t)(rng_next(r) & 0xFF); }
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

typedef struct { float v[DV]; } dvec_t;
static void dv_rand(dvec_t *x, rng_t *r) { float n = 0; for (int i = 0; i < DV; i++) { x->v[i] = (float)rng_normal(r); n += x->v[i] * x->v[i]; } n = sqrtf(n); for (int i = 0; i < DV; i++) x->v[i] /= n; }
static int dv_cleanup(const dvec_t *q, const dvec_t *cb, int M) {
    int best = 0; float bs = -1e30f;
    for (int i = 0; i < M; i++) { float s = 0; for (int j = 0; j < DV; j++) s += q->v[j] * cb[i].v[j]; if (s > bs) { bs = s; best = i; } }
    return best;
}

typedef struct { float x[SH_D]; } stalk_t;
static void sh_rand(stalk_t *s, rng_t *r) { float n = 0; for (int i = 0; i < SH_D; i++) { s->x[i] = (float)rng_normal(r); n += s->x[i] * s->x[i]; } n = sqrtf(n); for (int i = 0; i < SH_D; i++) s->x[i] /= n; }
static int sh_cleanup(const stalk_t *q, const stalk_t *cb, int M) {
    int best = 0; float bs = -1e30f;
    for (int i = 0; i < M; i++) { float s = 0; for (int j = 0; j < SH_D; j++) s += q->x[j] * cb[i].x[j]; if (s > bs) { bs = s; best = i; } }
    return best;
}

int main(void) {
    int trials = 500, nev = 4, nq = 2;
    rng_t rng; rng_seed(&rng, 31415);
    int ok[4] = {0, 0, 0, 0}; double tt[4] = {0, 0, 0, 0};

    for (int tr = 0; tr < trials; tr++) {
        /* codebooks */
        bset_t ebs[NENT]; phase_t eph[NENT]; dvec_t edv[NENT]; stalk_t esh[NENT];
        for (int i = 0; i < NENT; i++) { bs_rand(&ebs[i], KW, &rng); ph_rand(&eph[i], &rng); dv_rand(&edv[i], &rng); sh_rand(&esh[i], &rng); }

        /* events */
        int giver[12], keyo[12], recv[12];
        for (int e = 0; e < nev; e++) { giver[e] = (int)(rng_next(&rng) % NENT); keyo[e] = (int)(rng_next(&rng) % NOBJ); recv[e] = (int)(rng_next(&rng) % NENT); }
        int qo[2], qans[2];
        for (int q = 0; q < nq; q++) {
            qo[q] = (int)(rng_next(&rng) % NOBJ);
            qans[q] = qo[q];
            for (int e = 0; e < nev; e++) if (keyo[e] == qo[q]) qans[q] = recv[e];
        }

        /* ---- sparse set slots ---- */
        double t0 = now_sec();
        bset_t slot[NOBJ];
        for (int o = 0; o < NOBJ; o++) slot[o] = ebs[o];
        for (int e = 0; e < nev; e++) slot[keyo[e]] = ebs[recv[e]];   /* overwrite = supersession */
        int got[2];
        for (int q = 0; q < nq; q++) got[q] = bs_cleanup(&slot[qo[q]], ebs, NENT);
        tt[0] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[0]++;

        /* ---- phase slots ---- */
        t0 = now_sec();
        phase_t pslot[NOBJ];
        for (int o = 0; o < NOBJ; o++) pslot[o] = eph[o];
        for (int e = 0; e < nev; e++) pslot[keyo[e]] = eph[recv[e]];
        for (int q = 0; q < nq; q++) got[q] = ph_cleanup(&pslot[qo[q]], eph, NENT);
        tt[1] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[1]++;

        /* ---- dense vector slots ---- */
        t0 = now_sec();
        dvec_t vslot[NOBJ];
        for (int o = 0; o < NOBJ; o++) vslot[o] = edv[o];
        for (int e = 0; e < nev; e++) vslot[keyo[e]] = edv[recv[e]];
        for (int q = 0; q < nq; q++) got[q] = dv_cleanup(&vslot[qo[q]], edv, NENT);
        tt[2] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[2]++;

        /* ---- sheaf/permutation stalk slots ---- */
        t0 = now_sec();
        stalk_t sslot[NOBJ];
        for (int o = 0; o < NOBJ; o++) sslot[o] = esh[o];
        for (int e = 0; e < nev; e++) sslot[keyo[e]] = esh[recv[e]];
        for (int q = 0; q < nq; q++) got[q] = sh_cleanup(&sslot[qo[q]], esh, NENT);
        tt[3] += now_sec() - t0;
        if (got[0] == qans[0] && got[1] == qans[1]) ok[3]++;

        if (tr == 0) {
            printf("{\n  \"task\": \"slot-based fabric: 6 objects, 4 GIVE events, query holder of 2 objects; supersession = slot overwrite\",\n  \"trials\": %d,\n", trials);
            printf("  \"sparse_set_slot\": {\"bytes_per_slot\": %d},\n", NBITS / 8);
            printf("  \"phase_slot\": {\"bytes_per_slot\": %d},\n", NPHASE);
            printf("  \"dense_vector_slot\": {\"bytes_per_slot\": %d},\n", DV * 4);
            printf("  \"sheaf_stalk_slot\": {\"bytes_per_slot\": %d},\n", SH_D * 4);
        }
    }
    printf("  \"results\": [\n");
    printf("    {\"fabric\": \"sparse_set_slot\", \"accuracy\": %.3f, \"ns_per_trial\": %.0f},\n", (double)ok[0] / trials, tt[0] / trials * 1e9);
    printf("    {\"fabric\": \"phase_slot\", \"accuracy\": %.3f, \"ns_per_trial\": %.0f},\n", (double)ok[1] / trials, tt[1] / trials * 1e9);
    printf("    {\"fabric\": \"dense_vector_slot\", \"accuracy\": %.3f, \"ns_per_trial\": %.0f},\n", (double)ok[2] / trials, tt[2] / trials * 1e9);
    printf("    {\"fabric\": \"sheaf_stalk_slot\", \"accuracy\": %.3f, \"ns_per_trial\": %.0f}\n", (double)ok[3] / trials, tt[3] / trials * 1e9);
    printf("  ]\n}\n");
    return 0;
}
