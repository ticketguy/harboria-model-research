/* r4_diffusion.c — Round 2, experiment R4: the reaction-diffusion field fabric
 * (candidate B from the other agent) tested on the same "who has the red key?"
 * update task as E3.
 *
 * Field: ring of N=256 cells, 1 channel float. Each entity e has an address
 * pos[e]. Each key k has a random +-1 pattern pat_k[N]. Writing a fact (k -> e)
 * adds pat_k centred at pos[e] (wrapped). Supersession: explicitly subtract the
 * old pattern from the old owner before adding the new one. Evolution: T steps
 * of 1D diffusion f <- f + eta*laplacian(f) - decay*f. Query for key k: correlate
 * field with pat_k at every cell; the argmax cell is decoded to the nearest
 * entity address.
 *
 * Sweep: T in {0,1,2,4,8}, diffusion eta in {0.1, 0.25}. 200 trials, 6 entities,
 * 4 keys, 5 random facts (2 keys repeated = supersession).
 *
 * Build: gcc -O3 -march=native -o results/r4 src/r4_diffusion.c -lm
 */
#include "common.h"

#define N 256
#define NENT 6
#define NKEY 4
#define NPAT 16   /* pattern width in cells */

static void diffuse(float *f, float *tmp, int n, float eta, float decay) {
    for (int i = 0; i < n; i++) {
        int l = (i + n - 1) % n, r = (i + 1) % n;
        tmp[i] = f[i] + eta * (f[l] + f[r] - 2.0f * f[i]) - decay * f[i];
    }
    memcpy(f, tmp, sizeof(float) * n);
}

int main(void) {
    int trials = 200, nfacts = 5;
    float etas[2] = {0.1f, 0.25f};
    int Ts[5] = {0, 1, 2, 4, 8};
    printf("{\n  \"task\": \"diffusion field fabric: 6 entities, 4 keys, 5 facts with supersession; query key owner\",\n  \"field_N\": %d, \"pattern_width\": %d, \"trials\": %d,\n  \"results\": [\n", N, NPAT, trials);
    int first = 1;
    rng_t rng; rng_seed(&rng, 1618);
    for (int ei = 0; ei < 2; ei++) {
        for (int ti = 0; ti < 5; ti++) {
            float eta = etas[ei]; int T = Ts[ti];
            int ok = 0, ok_noerase = 0;
            for (int tr = 0; tr < trials; tr++) {
                int pos[NENT]; for (int e = 0; e < NENT; e++) pos[e] = (e * N) / NENT;
                float pat[NKEY][NPAT]; for (int k = 0; k < NKEY; k++) for (int j = 0; j < NPAT; j++) pat[k][j] = rng_u01(&rng) < 0.5 ? -1.0f : 1.0f;
                int fact_k[8], fact_e[8], owner[NKEY]; for (int k = 0; k < NKEY; k++) owner[k] = -1;
                for (int f = 0; f < nfacts; f++) {
                    int k = (int)(rng_next(&rng) % NKEY), e = (int)(rng_next(&rng) % NENT);
                    fact_k[f] = k; fact_e[f] = e;
                }
                /* with explicit erase (supersession) */
                float fld[N], tmp[N]; memset(fld, 0, sizeof(fld));
                for (int f = 0; f < nfacts; f++) {
                    int k = fact_k[f], e = fact_e[f];
                    if (owner[k] >= 0) { /* erase old owner's copy */
                        int p0 = pos[owner[k]] - NPAT / 2;
                        for (int j = 0; j < NPAT; j++) fld[((p0 + j) % N + N) % N] -= pat[k][j];
                    }
                    int p0 = pos[e] - NPAT / 2;
                    for (int j = 0; j < NPAT; j++) fld[((p0 + j) % N + N) % N] += pat[k][j];
                    owner[k] = e;
                }
                for (int t = 0; t < T; t++) diffuse(fld, tmp, N, eta, 0.0f);
                int qk = (int)(rng_next(&rng) % NKEY);
                /* correlate; pick entity whose pos window correlates best */
                int best_e = 0; float best_s = -1e30f;
                for (int e = 0; e < NENT; e++) {
                    int p0 = pos[e] - NPAT / 2; float s = 0;
                    for (int j = 0; j < NPAT; j++) s += fld[((p0 + j) % N + N) % N] * pat[qk][j];
                    if (s > best_s) { best_s = s; best_e = e; }
                }
                if (best_e == owner[qk]) ok++;

                /* without erase (bundle only) — same query */
                memset(fld, 0, sizeof(fld));
                for (int f = 0; f < nfacts; f++) {
                    int k = fact_k[f], e = fact_e[f];
                    int p0 = pos[e] - NPAT / 2;
                    for (int j = 0; j < NPAT; j++) fld[((p0 + j) % N + N) % N] += pat[k][j];
                }
                for (int t = 0; t < T; t++) diffuse(fld, tmp, N, eta, 0.0f);
                best_e = 0; best_s = -1e30f;
                for (int e = 0; e < NENT; e++) {
                    int p0 = pos[e] - NPAT / 2; float s = 0;
                    for (int j = 0; j < NPAT; j++) s += fld[((p0 + j) % N + N) % N] * pat[qk][j];
                    if (s > best_s) { best_s = s; best_e = e; }
                }
                if (best_e == owner[qk]) ok_noerase++;
            }
            printf("%s    {\"eta\": %.2f, \"diffusion_steps\": %d, \"accuracy_with_erase\": %.3f, \"accuracy_no_erase\": %.3f}",
                   first ? "" : ",\n", eta, T, (double)ok / trials, (double)ok_noerase / trials);
            first = 0;
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
