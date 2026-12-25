/* r6_epistemic_fabric.c — Round 3: an epistemic, versioned Memory Fabric
 * prototype (semantics layer) in C11.
 *
 * Nothing here copies other agents' work (no language model, no codebook,
 * no compression, no Transformer baseline). This tests the *mathematical
 * semantics* from doc 09: append-only event log, supersession, conflict
 * preservation (paraconsistent / bilattice status), provenance, source
 * independence (rumour filter), and retraction.
 *
 * Domain: functional relations (subject, relation) -> object. 6 slots, 4 objects,
 * 4 sources. A stream of 40 events per trial: assert a new object (move),
 * corroborate an existing claim, deny a claim (opposing polarity), retract an
 * earlier event, duplicate an earlier report from the same source.
 *
 * Six query types:
 *   CURRENT(sr)         latest active assertion's object
 *   AS_OF(sr, t)        latest assertion active at time t (retraction after t does not count)
 *   STATUS(sr, obj)     verified / provisional / disputed / disfavoured / unknown
 *   CONFLICT(sr, obj)   is this claim disputed?
 *   PROVENANCE(sr,obj)  bitmask of active sources asserting + (rumour filter: same source counts once)
 *   HISTORY(sr)         number of distinct objects ever asserted
 *
 * Compared: (a) the Fabric incremental store (event log + incremental epistemic
 * index), (b) a plain overwrite memory (last write wins, no history/status/
 * provenance), against a direct reference scan of the event log.
 *
 * Build: gcc -O3 -march=native -o results/r6 src/r6_epistemic_fabric.c -lm
 */
#include "common.h"

#define NSLOT 6
#define NOBJ 4
#define NSRC 4
#define MAXEV 64

enum { K_ASSERT = 0, K_DENY = 1, K_RETRACT = 2 };
enum { ST_UNKNOWN = 0, ST_PROVISIONAL = 1, ST_VERIFIED = 2, ST_DISPUTED = 3, ST_DISFAVOURED = 4 };

typedef struct {
    short t, sr, obj, src, kind, target;
    signed char pol;
    signed char active;   /* 1 if not retracted (final state) */
} Event;

typedef struct { Event ev[MAXEV]; int n; } Log;

/* ================= reference semantics (direct scan) ================= */
static int is_active_at(const Log *L, int idx, int tmax) {
    /* event idx is active at time tmax iff no retraction targeting it occurred by tmax */
    for (int i = 0; i < L->n; i++) {
        const Event *r = &L->ev[i];
        if (r->kind == K_RETRACT && r->target == idx && r->t <= tmax) return 0;
    }
    return 1;
}
static int latest_assert_ref(const Log *L, int sr, int tmax) {
    int best = -1;
    for (int i = 0; i < L->n; i++) {
        const Event *e = &L->ev[i];
        if (e->kind == K_ASSERT && e->sr == sr && e->t <= tmax && is_active_at(L, i, tmax)) best = i;
    }
    return best;
}
static int claim_status_ref(const Log *L, int sr, int obj) {
    int pos[NSRC] = {0}, neg[NSRC] = {0};
    for (int i = 0; i < L->n; i++) {
        const Event *e = &L->ev[i];
        if (!e->active || e->sr != sr || e->obj != obj) continue;
        if (e->kind == K_ASSERT) pos[e->src] = 1;
        else if (e->kind == K_DENY) neg[e->src] = 1;
    }
    int np = 0, nn = 0; for (int s = 0; s < NSRC; s++) { np += pos[s]; nn += neg[s]; }
    if (np > 0 && nn > 0) return ST_DISPUTED;
    if (np >= 2) return ST_VERIFIED;
    if (np == 1) return ST_PROVISIONAL;
    if (nn >= 1) return ST_DISFAVOURED;
    return ST_UNKNOWN;
}

typedef struct { int type, sr, obj, t; } Query;
enum { Q_CURRENT = 0, Q_ASOF = 1, Q_STATUS = 2, Q_CONFLICT = 3, Q_PROVENANCE = 4, Q_HISTORY = 5 };

static int ref_answer(const Log *L, const Query *q) {
    switch (q->type) {
        case Q_CURRENT: return latest_assert_ref(L, q->sr, L->n - 1) >= 0 ? L->ev[latest_assert_ref(L, q->sr, L->n - 1)].obj : -1;
        case Q_ASOF: { int i = latest_assert_ref(L, q->sr, q->t); return i < 0 ? -1 : L->ev[i].obj; }
        case Q_STATUS: return claim_status_ref(L, q->sr, q->obj);
        case Q_CONFLICT: return claim_status_ref(L, q->sr, q->obj) == ST_DISPUTED ? 1 : 0;
        case Q_PROVENANCE: { int mask = 0; for (int i = 0; i < L->n; i++) { const Event *e = &L->ev[i]; if (e->active && e->sr == q->sr && e->obj == q->obj && e->kind == K_ASSERT) mask |= 1 << e->src; } return mask; }
        case Q_HISTORY: { int seen[NOBJ] = {0}, c = 0; for (int i = 0; i < L->n; i++) { const Event *e = &L->ev[i]; if (e->kind == K_ASSERT && e->sr == q->sr && !seen[e->obj]) { seen[e->obj] = 1; c++; } } return c; }
    }
    return -2;
}

/* ================= Fabric incremental store ================= */
/* Append-only event log + epistemic index updated on every append. */
typedef struct {
    Log log;
    int pos[NSLOT][NOBJ][NSRC];   /* counts of active assertions per source */
    int neg[NSLOT][NOBJ][NSRC];   /* counts of active denials per source */
    int latest_obj[NSLOT];
    int latest_t[NSLOT];
    int ever[NSLOT];              /* bitmask of objects ever asserted */
    int active[MAXEV];            /* event active flags */
} Fabric;

static void fab_init(Fabric *F) { memset(F, 0, sizeof(*F)); for (int s = 0; s < NSLOT; s++) { F->latest_obj[s] = -1; F->latest_t[s] = -1; } }

static void fab_append(Fabric *F, int t, int sr, int obj, int pol, int src, int kind, int target) {
    Event e = { (short)t, (short)sr, (short)obj, (short)src, (short)kind, (short)target, (signed char)pol, 1 };
    int idx = F->log.n; F->log.ev[F->log.n++] = e; F->active[idx] = 1;
    if (kind == K_RETRACT) {
        if (target >= 0 && target < idx && F->active[target]) {
            F->active[target] = 0;
            F->log.ev[target].active = 0;
            const Event *te = &F->log.ev[target];
            if (te->kind == K_ASSERT) F->pos[te->sr][te->obj][te->src]--;
            else if (te->kind == K_DENY) F->neg[te->sr][te->obj][te->src]--;
            /* if the retracted assertion was the latest, fall back to the previous active one */
            if (te->kind == K_ASSERT && F->latest_obj[sr] == te->obj) {
                int best = -1, bt = -1;
                for (int i = 0; i < idx; i++) {
                    const Event *x = &F->log.ev[i];
                    if (x->kind == K_ASSERT && x->sr == sr && F->active[i] && x->t > bt) { bt = x->t; best = i; }
                }
                F->latest_obj[sr] = best >= 0 ? F->log.ev[best].obj : -1;
                F->latest_t[sr] = bt;
            }
        }
        return;
    }
    if (kind == K_ASSERT) {
        F->pos[sr][obj][src]++;
        F->ever[sr] |= 1 << obj;
        if (t > F->latest_t[sr]) { F->latest_t[sr] = t; F->latest_obj[sr] = obj; }
    } else if (kind == K_DENY) {
        F->neg[sr][obj][src]++;
    }
}

static int fab_status(const Fabric *F, int sr, int obj) {
    int np = 0, nn = 0;
    for (int s = 0; s < NSRC; s++) { if (F->pos[sr][obj][s] > 0) np++; if (F->neg[sr][obj][s] > 0) nn++; }
    if (np > 0 && nn > 0) return ST_DISPUTED;
    if (np >= 2) return ST_VERIFIED;
    if (np == 1) return ST_PROVISIONAL;
    if (nn >= 1) return ST_DISFAVOURED;
    return ST_UNKNOWN;
}

static int fab_answer(const Fabric *F, const Query *q) {
    switch (q->type) {
        case Q_CURRENT: return F->latest_obj[q->sr];
        case Q_ASOF: {
            int best = -1, bt = -1;
            for (int i = 0; i < F->log.n; i++) {
                const Event *e = &F->log.ev[i];
                if (e->kind != K_ASSERT || e->sr != q->sr || e->t > q->t) continue;
                if (!is_active_at(&F->log, i, q->t)) continue;
                if (e->t > bt) { bt = e->t; best = e->obj; }
            }
            return best;
        }
        case Q_STATUS: return fab_status(F, q->sr, q->obj);
        case Q_CONFLICT: return fab_status(F, q->sr, q->obj) == ST_DISPUTED ? 1 : 0;
        case Q_PROVENANCE: { int mask = 0; for (int s = 0; s < NSRC; s++) if (F->pos[q->sr][q->obj][s] > 0) mask |= 1 << s; return mask; }
        case Q_HISTORY: { int c = 0; for (int o = 0; o < NOBJ; o++) c += (F->ever[q->sr] >> o) & 1; return c; }
    }
    return -2;
}

/* ================= baseline: plain overwrite memory ================= */
typedef struct { int has[NSLOT]; int obj[NSLOT]; } Overwrite;
static void ow_apply(Overwrite *m, const Event *e) { if (e->kind == K_ASSERT) { m->has[e->sr] = 1; m->obj[e->sr] = e->obj; } }
static int ow_answer(const Overwrite *m, const Query *q) {
    switch (q->type) {
        case Q_CURRENT: return m->has[q->sr] ? m->obj[q->sr] : -1;
        case Q_ASOF: return m->has[q->sr] ? m->obj[q->sr] : -1;   /* no history */
        case Q_STATUS: return ST_PROVISIONAL;                    /* no epistemic state */
        case Q_CONFLICT: return 0;                               /* cannot see conflicts */
        case Q_PROVENANCE: return 1;                             /* assumes one source */
        case Q_HISTORY: return m->has[q->sr] ? 1 : 0;            /* no history */
    }
    return -2;
}

int main(void) {
    int trials = 300, NEV = 40;
    int ok_fab[6] = {0}, ok_ow[6] = {0}, total[6] = {0};
    double ns_fab = 0, ns_ow = 0; long bytes_fab = 0, bytes_ow = 0;
    rng_t rng; rng_seed(&rng, 20261226);

    for (int tr = 0; tr < trials; tr++) {
        Fabric F; fab_init(&F);
        /* initial assertion for each slot from source 0 */
        for (int s = 0; s < NSLOT; s++) fab_append(&F, F.log.n, s, (int)(rng_next(&rng) % NOBJ), +1, 0, K_ASSERT, -1);
        while (F.log.n < NEV) {
            int type = (int)(rng_next(&rng) % 100), sr = (int)(rng_next(&rng) % NSLOT);
            int src = (int)(rng_next(&rng) % NSRC), obj = (int)(rng_next(&rng) % NOBJ);
            int t = F.log.n;
            if (type < 35) fab_append(&F, t, sr, obj, +1, src, K_ASSERT, -1);
            else if (type < 50) { int li = latest_assert_ref(&F.log, sr, F.log.n - 1); int co = li >= 0 ? F.log.ev[li].obj : obj; fab_append(&F, t, sr, co, +1, src, K_ASSERT, -1); }
            else if (type < 65) { int li = latest_assert_ref(&F.log, sr, F.log.n - 1); int co = li >= 0 ? F.log.ev[li].obj : obj; fab_append(&F, t, sr, co, -1, src, K_DENY, -1); }
            else if (type < 80) {
                int cand[MAXEV], nc = 0;
                for (int i = 0; i < F.log.n; i++) if (F.active[i] && F.log.ev[i].sr == sr && (F.log.ev[i].kind == K_ASSERT || F.log.ev[i].kind == K_DENY)) cand[nc++] = i;
                if (nc > 0) fab_append(&F, t, sr, -1, 0, src, K_RETRACT, cand[rng_next(&rng) % (uint64_t)nc]);
                else fab_append(&F, t, sr, obj, +1, src, K_ASSERT, -1);
            } else {
                int cand[MAXEV], nc = 0;
                for (int i = 0; i < F.log.n; i++) if (F.active[i] && F.log.ev[i].src == src && F.log.ev[i].kind == K_ASSERT) cand[nc++] = i;
                if (nc > 0) { int di = cand[rng_next(&rng) % (uint64_t)nc]; const Event *d = &F.log.ev[di]; fab_append(&F, t, d->sr, d->obj, d->pol, src, d->kind, -1); }
                else fab_append(&F, t, sr, obj, +1, src, K_ASSERT, -1);
            }
        }
        /* make the log active flags consistent for the reference */
        for (int i = 0; i < F.log.n; i++) F.log.ev[i].active = (signed char)F.active[i];

        Overwrite mem; memset(&mem, 0, sizeof(mem));
        for (int i = 0; i < F.log.n; i++) ow_apply(&mem, &F.log.ev[i]);
        bytes_fab += (long)sizeof(Fabric);
        bytes_ow += (long)sizeof(Overwrite);

        int nq = 60;
        for (int qi = 0; qi < nq; qi++) {
            Query q; q.type = (int)(rng_next(&rng) % 6); q.sr = (int)(rng_next(&rng) % NSLOT);
            q.obj = (int)(rng_next(&rng) % NOBJ); q.t = (int)(rng_next(&rng) % (uint64_t)F.log.n);
            int a_ref = ref_answer(&F.log, &q);
            double t0 = now_sec(); int a_fab = fab_answer(&F, &q); ns_fab += now_sec() - t0;
            t0 = now_sec(); int a_ow = ow_answer(&mem, &q); ns_ow += now_sec() - t0;
            total[q.type]++;
            if (a_fab == a_ref) ok_fab[q.type]++;
            if (a_ow == a_ref) ok_ow[q.type]++;
        }
    }
    const char *qn[6] = {"CURRENT", "AS_OF", "STATUS", "CONFLICT", "PROVENANCE", "HISTORY"};
    printf("{\n  \"task\": \"epistemic/versioned Memory Fabric semantics: 300 streams x 40 events, 60 queries each\",\n  \"trials\": %d,\n  \"results_by_query_type\": [\n", trials);
    for (int i = 0; i < 6; i++)
        printf("    {\"query\": \"%s\", \"fabric_accuracy\": %.3f, \"overwrite_accuracy\": %.3f, \"queries\": %d}%s\n",
               qn[i], (double)ok_fab[i] / total[i], (double)ok_ow[i] / total[i], total[i], i < 5 ? "," : "");
    printf("  ],\n  \"fabric_bytes\": %.0f,\n  \"overwrite_bytes\": %.0f,\n  \"fabric_ns_per_query\": %.0f,\n  \"overwrite_ns_per_query\": %.0f,\n",
           (double)bytes_fab / trials, (double)bytes_ow / trials, ns_fab / (trials * 60.0) * 1e9, ns_ow / (trials * 60.0) * 1e9);

    /* deterministic semantic walkthrough: source independence + retraction */
    const char *stn[5] = {"unknown", "provisional", "verified", "disputed", "disfavoured"};
    Fabric W; fab_init(&W);
    int wstat[8]; int wn = 0;
    fab_append(&W, W.log.n, 0, 1, +1, 0, K_ASSERT, -1); wstat[wn++] = fab_status(&W, 0, 1);  /* one source: provisional */
    fab_append(&W, W.log.n, 0, 1, +1, 0, K_ASSERT, -1); wstat[wn++] = fab_status(&W, 0, 1);  /* same source duplicate: still provisional */
    fab_append(&W, W.log.n, 0, 1, +1, 1, K_ASSERT, -1); wstat[wn++] = fab_status(&W, 0, 1);  /* second independent source: verified */
    fab_append(&W, W.log.n, 0, 1, -1, 2, K_DENY,  -1); wstat[wn++] = fab_status(&W, 0, 1);  /* denial from source 2: disputed */
    fab_append(&W, W.log.n, 0, 1, 0, 2, K_RETRACT, 3); wstat[wn++] = fab_status(&W, 0, 1);  /* retract the denial: verified again */
    fab_append(&W, W.log.n, 0, 1, 0, 1, K_RETRACT, 2); wstat[wn++] = fab_status(&W, 0, 1);  /* retract source 1's support: provisional */
    printf("  \"semantic_walkthrough\": [");
    for (int i = 0; i < wn; i++) printf("%s\"%s\"", i ? ", " : "", stn[wstat[i]]);
    printf("],\n  \"walkthrough_expected\": [\"provisional\", \"provisional\", \"verified\", \"disputed\", \"verified\", \"provisional\"]\n}\n");
    return 0;
}
