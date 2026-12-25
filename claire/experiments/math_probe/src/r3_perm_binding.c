/* r3_perm_binding.c — Round 2, experiment R3.
 * Round 1: sparse XOR binding destroyed sparse codes. Question: does a
 * sparsity-preserving binding operator (bit-permutation / rotation) work for
 * sparse VSA, and what is its capacity vs dense VSA?
 *
 * Setup: N-bit codes, weight k. M pairs (key i -> value V_i). Bind: rotate V_i
 * by a key-specific shift. Bundle: bitwise OR (union). Query: rotate bundle by
 * -shift_i, cleanup over value codebook by max intersection. Compare with
 * dense bipolar MAP (D=512, D=4096) at matched bit budgets.
 *
 * Build: gcc -O3 -march=native -o results/r3 src/r3_perm_binding.c -lm
 */
#include "common.h"

#define MAXN 8192

typedef struct { uint64_t w[MAXN / 64]; } bits_t;

static inline void b_clear(bits_t *b, int words) { memset(b->w, 0, sizeof(uint64_t) * words); }
static inline int b_pop(const bits_t *b, int words) { int c = 0; for (int i = 0; i < words; i++) c += __builtin_popcountll(b->w[i]); return c; }
static inline int b_andpop(const bits_t *a, const bits_t *b, int words) { int c = 0; for (int i = 0; i < words; i++) c += __builtin_popcountll(a->w[i] & b->w[i]); return c; }
static inline void b_or(bits_t *o, const bits_t *a, const bits_t *b, int words) { for (int i = 0; i < words; i++) o->w[i] = a->w[i] | b->w[i]; }

/* rotate a bitset by s bits (cyclic) */
static void b_rot(bits_t *o, const bits_t *a, int N, int s) {
    int words = N / 64; s %= N; if (s < 0) s += N;
    int ws = s / 64, bs = s % 64;
    for (int i = 0; i < words; i++) {
        uint64_t v = a->w[(i - ws + words) % words];
        if (bs == 0) o->w[i] = v;
        else {
            uint64_t v2 = a->w[(i - ws - 1 + words) % words];
            o->w[i] = (v << bs) | (v2 >> (64 - bs));
        }
    }
}
static void b_rand(bits_t *b, int N, int k, rng_t *r) {
    int words = N / 64; b_clear(b, words); int placed = 0;
    while (placed < k) { int p = (int)(rng_next(r) % (uint64_t)N); if (!((b->w[p >> 6] >> (p & 63)) & 1)) { b->w[p >> 6] |= 1ULL << (p & 63); placed++; } }
}
static int b_cleanup_maxinter(const bits_t *q, const bits_t *cb, int M, int words) {
    int best = 0, bo = -1;
    for (int i = 0; i < M; i++) { int o = b_andpop(q, &cb[i], words); if (o > bo) { bo = o; best = i; } }
    return best;
}

static void shift_of(int i, int N, int *s) { *s = (int)(((uint64_t)i * 2654435761ULL) % (uint64_t)N); }

int main(void) {
    rng_t rng; rng_seed(&rng, 2718);
    printf("{\n  \"task\": \"permutation binding (rotate) vs XOR binding for sparse VSA\",\n  \"results\": [\n");
    int first = 1;
    int Ns[2] = {4096, 8192};
    for (int ni = 0; ni < 2; ni++) {
        int N = Ns[ni], words = N / 64, k = 64;
        int Ms[5] = {8, 16, 32, 64, 128};
        for (int mi = 0; mi < 5; mi++) {
            int M = Ms[mi], reps = 100, ok_perm = 0, ok_xor = 0;
            for (int tr = 0; tr < reps; tr++) {
                bits_t *V = (bits_t *)calloc((size_t)M, sizeof(bits_t));
                bits_t *Bperm = (bits_t *)calloc(1, sizeof(bits_t));
                bits_t *Bxor = (bits_t *)calloc(1, sizeof(bits_t));
                for (int i = 0; i < M; i++) b_rand(&V[i], N, k, &rng);
                for (int i = 0; i < M; i++) {
                    bits_t r; int s; shift_of(i, N, &s); b_rot(&r, &V[i], N, s);
                    b_or(Bperm, Bperm, &r, words);
                    /* XOR binding: xor rotated value into bundle via per-bit majority is
                     * not representable as OR; use XOR of all (dense) for comparison */
                    for (int w = 0; w < words; w++) Bxor->w[w] ^= r.w[w];
                }
                int q = (int)(rng_next(&rng) % (uint64_t)M);
                bits_t qb; int s; shift_of(q, N, &s); b_rot(&qb, Bperm, N, -s);
                int got = b_cleanup_maxinter(&qb, V, M, words);
                if (got == q) ok_perm++;
                b_rot(&qb, Bxor, N, -s);
                got = b_cleanup_maxinter(&qb, V, M, words);
                if (got == q) ok_xor++;
                free(V); free(Bperm); free(Bxor);
            }
            printf("%s    {\"N\": %d, \"k\": %d, \"M\": %d, \"perm_union_acc\": %.3f, \"xor_bundle_acc\": %.3f}",
                   first ? "" : ",\n", N, k, M, (double)ok_perm / reps, (double)ok_xor / reps);
            first = 0;
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
