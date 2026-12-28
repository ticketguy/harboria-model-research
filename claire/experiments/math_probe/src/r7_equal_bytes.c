/* r7_equal_bytes.c — answers the reviewer's objection to "sparse sets don't blur":
 * compare sparse k-of-N sets vs dense bipolar vectors at EQUAL BYTES, both as
 * (a) an explicit codebook (each item stored separately) and (b) a superposed
 * bundle (union / majority), as load M grows.
 *
 * Budget: B = 512 bytes per item  ->  N = 4096 bits.
 *   sparse: k bits set of 4096
 *   dense bipolar: 4096 bits (+1/-1) packed
 * Query: item code with 10% bit flips.
 * Read: unbind cue from bundle (AND for sparse, XOR for bipolar), then nearest
 * item by overlap/Hamming among the M stored items (top-1 accuracy).
 * Build: gcc -O3 -march=native -o results/r7 src/r7_equal_bytes.c -lm
 */
#include "common.h"

#define NB 4096
#define W (NB / 64)
#define BYTES 512
#ifndef NOISE
#define NOISE 0.10
#endif
#ifndef KVAL
#define KVAL 64
#endif

static inline int popc(uint64_t x) { return __builtin_popcountll(x); }
static void rand_sparse(uint64_t *s, int k, rng_t *r) {
    memset(s, 0, sizeof(uint64_t) * W);
    int placed = 0;
    while (placed < k) {
        int p = (int)(rng_next(r) % NB);
        if (!((s[p >> 6] >> (p & 63)) & 1)) { s[p >> 6] |= 1ULL << (p & 63); placed++; }
    }
}
static void flip(uint64_t *s, double frac, rng_t *r) {
    int nf = (int)(frac * NB);
    for (int i = 0; i < nf; i++) { int p = (int)(rng_next(r) % NB); s[p >> 6] ^= 1ULL << (p & 63); }
}
static int and_pop(const uint64_t *a, const uint64_t *b) { int c = 0; for (int i = 0; i < W; i++) c += popc(a[i] & b[i]); return c; }
static int xor_pop(const uint64_t *a, const uint64_t *b) { int c = 0; for (int i = 0; i < W; i++) c += popc(a[i] ^ b[i]); return c; }

int main(void) {
    rng_t rng; rng_seed(&rng, 777);
    int Ms[7] = {2, 4, 8, 16, 32, 64, 128};
    int trials = 60, reps = 50;
    printf("{\n  \"bytes_per_item\": %d, \"bits\": %d, \"sparse_k\": 64, \"query_noise\": 0.10, \"trials\": %d,\n  \"results\": [\n", BYTES, NB, trials);
    int first = 1;
    for (int mi = 0; mi < 7; mi++) {
        int M = Ms[mi];
        int ok_sparse_cb = 0, ok_dense_cb = 0, ok_sparse_bundle = 0, ok_dense_bundle = 0;
        double dens = 0;
        for (int tr = 0; tr < trials; tr++) {
            uint64_t *S = (uint64_t *)calloc((size_t)M * W, 8);
            uint64_t *D = (uint64_t *)calloc((size_t)M * W, 8);
            for (int i = 0; i < M; i++) {
                rand_sparse(S + (size_t)i * W, KVAL, &rng);
                for (int w = 0; w < W; w++) D[(size_t)i * W + w] = rng_next(&rng);
            }
            /* sparse bundle = OR; dense bundle = majority (sign of sum) */
            uint64_t *BS = (uint64_t *)calloc(W, 8);
            int *acc = (int *)calloc(NB, sizeof(int));
            for (int i = 0; i < M; i++) {
                for (int w = 0; w < W; w++) BS[w] |= S[(size_t)i * W + w];
                for (int p = 0; p < NB; p++) {
                    int b = (D[(size_t)i * W + (p >> 6)] >> (p & 63)) & 1;
                    acc[p] += b ? 1 : -1;
                }
            }
            uint64_t *BD = (uint64_t *)calloc(W, 8);
            for (int p = 0; p < NB; p++) if (acc[p] > 0) BD[p >> 6] |= 1ULL << (p & 63);
            int lit = 0; for (int w = 0; w < W; w++) lit += popc(BS[w]);
            dens += (double)lit / NB;

            for (int q = 0; q < reps; q++) {
                int idx = (int)(rng_next(&rng) % M);
                uint64_t *cue = (uint64_t *)malloc(sizeof(uint64_t) * W);
                memcpy(cue, S + (size_t)idx * W, sizeof(uint64_t) * W); flip(cue, NOISE, &rng);
                /* sparse explicit: overlap */
                int best = 0, bo = -1;
                for (int i = 0; i < M; i++) { int o = and_pop(cue, S + (size_t)i * W); if (o > bo) { bo = o; best = i; } }
                if (best == idx) ok_sparse_cb++;
                /* dense explicit: Hamming (separate dense cue) */
                uint64_t *dcue = (uint64_t *)malloc(sizeof(uint64_t) * W);
                memcpy(dcue, D + (size_t)idx * W, sizeof(uint64_t) * W); flip(dcue, NOISE, &rng);
                best = 0; bo = 1 << 30;
                for (int i = 0; i < M; i++) { int d = xor_pop(dcue, D + (size_t)i * W); if (d < bo) { bo = d; best = i; } }
                if (best == idx) ok_dense_cb++;
                /* sparse bundle: unbind = BS & cue, cleanup by overlap with item code */
                uint64_t *ub = (uint64_t *)malloc(sizeof(uint64_t) * W);
                for (int w = 0; w < W; w++) ub[w] = BS[w] & cue[w];
                best = 0; bo = -1;
                for (int i = 0; i < M; i++) { int o = and_pop(ub, S + (size_t)i * W); if (o > bo) { bo = o; best = i; } }
                if (best == idx) ok_sparse_bundle++;
                /* dense bundle: unbind = BD XOR dcue, cleanup by Hamming */
                for (int w = 0; w < W; w++) ub[w] = BD[w] ^ dcue[w];
                best = 0; bo = 1 << 30;
                for (int i = 0; i < M; i++) { int d = xor_pop(ub, D + (size_t)i * W); if (d < bo) { bo = d; best = i; } }
                if (best == idx) ok_dense_bundle++;
                free(cue); free(dcue); free(ub);
            }
            free(S); free(D); free(BS); free(BD); free(acc);
        }
        int tot = trials * reps;
        printf("%s    {\"M\": %d, \"sparse_codebook\": %.3f, \"dense_codebook\": %.3f, \"sparse_bundle\": %.3f, \"dense_bundle\": %.3f, \"sparse_bundle_density\": %.3f}",
               first ? "" : ",\n", M, (double)ok_sparse_cb / tot, (double)ok_dense_cb / tot,
               (double)ok_sparse_bundle / tot, (double)ok_dense_bundle / tot, dens / trials);
        first = 0;
    }
    printf("\n  ]\n}\n");
    return 0;
}
