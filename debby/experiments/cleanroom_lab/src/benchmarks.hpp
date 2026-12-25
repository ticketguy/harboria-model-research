#ifndef CLEANROOM_BENCHMARKS_HPP
#define CLEANROOM_BENCHMARKS_HPP

#include <vector>
#include <cstdint>
#include <random>
#include <algorithm>
#include <numeric>

struct Episode {
    std::vector<int> tokens;
    std::vector<int> targets;       /* -1 = ignore in loss */
    std::vector<int> query_pos;     /* positions of factual queries */
    std::vector<int> query_target;  /* ground-truth target at query_pos */
    std::vector<int> query_is_sup;  /* 1 if superseded fact, 0 if unchanged */
    std::vector<int> query_old_val; /* old value if superseded, else -1 */
    std::vector<int> query_sib_val; /* value of a correlated sibling entity, else -1 */
};

/* =========================================================================
 *  GATE A: Non-Commutative Group State Tracking (S5 Transpositions)
 *  Vocab V_in = 12: 0=[BOS], 1..10=swap(i,j) for 0<=i<j<5, 11=noop
 *  Output V_out = 5: current occupant of register 0 at every step t
 * ========================================================================= */
inline Episode gen_gate_a_s5(int L, std::mt19937_64 &rng) {
    static constexpr int SWAP_I[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
    static constexpr int SWAP_J[10] = {1, 2, 3, 4, 2, 3, 4, 3, 4, 4};

    Episode ep;
    ep.tokens.resize(L);
    ep.targets.resize(L);

    int reg[5] = {0, 1, 2, 3, 4};
    std::uniform_int_distribution<int> op_dist(1, 11);

    ep.tokens[0]  = 0; /* [BOS] */
    ep.targets[0] = reg[0];

    for (int t = 1; t < L; ++t) {
        int op = op_dist(rng);
        ep.tokens[t] = op;
        if (op >= 1 && op <= 10) {
            int a = SWAP_I[op - 1];
            int b = SWAP_J[op - 1];
            std::swap(reg[a], reg[b]);
        }
        ep.targets[t] = reg[0];
    }

    /* Record tail 4 steps as the hard extrapolation query positions */
    int tail_start = std::max(1, L - 4);
    for (int t = tail_start; t < L; ++t) {
        ep.query_pos.push_back(t);
        ep.query_target.push_back(ep.targets[t]);
        ep.query_is_sup.push_back(0);
        ep.query_old_val.push_back(-1);
        ep.query_sib_val.push_back(-1);
    }
    return ep;
}

/* =========================================================================
 *  GATE B: Correlated-Key Compositional Recall, Aliasing & Supersession
 *  Vocab V = 48:
 *    0      : [BOS]
 *    1..4   : 4 colors
 *    5..8   : 4 objects
 *    9..24  : 16 unique locations
 *    25     : [IS_AT]
 *    26     : [MOVED_TO]
 *    27     : [QUERY]
 *    28..47 : 20 distractor filler tokens
 * ========================================================================= */
inline Episode gen_gate_b_compositional(int n_dist_mid, int n_dist_end, std::mt19937_64 &rng) {
    /* Pick 6 entities guaranteed to have correlated color/object overlap:
     * Pick 2 active colors (c0, c1) and 3 active objects (o0, o1, o2) -> 2x3 = 6 overlapping pairs!
     * Every entity shares its color with 2 others and its object with 1 other! */
    int colors[4]  = {1, 2, 3, 4};
    int objects[4] = {5, 6, 7, 8};
    int locs[16];
    std::iota(locs, locs + 16, 9);

    std::shuffle(colors,  colors + 4,  rng);
    std::shuffle(objects, objects + 4, rng);
    std::shuffle(locs,    locs + 16,   rng);

    struct Fact {
        int col, obj;
        int init_loc;
        int curr_loc;
        bool superseded;
    };

    std::vector<Fact> facts;
    for (int ci = 0; ci < 2; ++ci) {
        for (int oi = 0; oi < 3; ++oi) {
            int idx = ci * 3 + oi;
            facts.push_back({colors[ci], objects[oi], locs[idx], locs[idx], false});
        }
    }
    std::shuffle(facts.begin(), facts.end(), rng);

    Episode ep;
    auto push_tok = [&](int tok, int tgt) {
        ep.tokens.push_back(tok);
        ep.targets.push_back(tgt);
    };

    push_tok(0, -1); /* [BOS] */

    /* 1. Initial writes */
    for (const auto &f : facts) {
        push_tok(f.col, -1);
        push_tok(f.obj, -1);
        push_tok(25, -1); /* [IS_AT] */
        push_tok(f.init_loc, -1);
    }

    /* 2. Mid distractors */
    std::uniform_int_distribution<int> dist_tok(28, 47);
    for (int i = 0; i < n_dist_mid; ++i) push_tok(dist_tok(rng), -1);

    /* 3. Supersede 3 of the 6 facts with brand-new unique locations (locs[6..8]) */
    std::vector<int> sup_idx = {0, 1, 2, 3, 4, 5};
    std::shuffle(sup_idx.begin(), sup_idx.end(), rng);
    for (int k = 0; k < 3; ++k) {
        Fact &f = facts[sup_idx[k]];
        f.curr_loc = locs[6 + k];
        f.superseded = true;
        push_tok(f.col, -1);
        push_tok(f.obj, -1);
        push_tok(26, -1); /* [MOVED_TO] */
        push_tok(f.curr_loc, -1);
    }

    /* 4. End distractors */
    for (int i = 0; i < n_dist_end; ++i) push_tok(dist_tok(rng), -1);

    /* 5. Queries in shuffled order */
    std::vector<int> q_ord = {0, 1, 2, 3, 4, 5};
    std::shuffle(q_ord.begin(), q_ord.end(), rng);
    for (int qi : q_ord) {
        const Fact &f = facts[qi];
        push_tok(27, -1); /* [QUERY] */
        push_tok(f.col, -1);
        int qpos = (int)ep.tokens.size();
        push_tok(f.obj, f.curr_loc); /* predict location right after seeing [QUERY, col, obj] */

        /* Find a correlated sibling (same color or same object) */
        int sib_loc = -1;
        for (int j = 0; j < 6; ++j) {
            if (j != qi && (facts[j].col == f.col || facts[j].obj == f.obj)) {
                sib_loc = facts[j].curr_loc;
                break;
            }
        }
        ep.query_pos.push_back(qpos);
        ep.query_target.push_back(f.curr_loc);
        ep.query_is_sup.push_back(f.superseded ? 1 : 0);
        ep.query_old_val.push_back(f.superseded ? f.init_loc : -1);
        ep.query_sib_val.push_back(sib_loc);
    }
    return ep;
}

/* =========================================================================
 *  GATE C: Full Autoregressive Stateful Language Modeling (All-Token CE)
 *  Same V = 48 vocabulary; predicts next token everywhere (story + Q&A),
 *  while tracking exact Answer-Token-Only NLL and Unchanged/Superseded EAV.
 * ========================================================================= */
inline Episode gen_gate_c_lm(int n_filler_clauses_mid, int n_filler_clauses_end, std::mt19937_64 &rng) {
    /* Structured narrative filler templates using tokens 28..47 (4-token clauses) */
    int colors[4]  = {1, 2, 3, 4};
    int objects[4] = {5, 6, 7, 8};
    int locs[16];
    std::iota(locs, locs + 16, 9);

    std::shuffle(colors,  colors + 4,  rng);
    std::shuffle(objects, objects + 4, rng);
    std::shuffle(locs,    locs + 16,   rng);

    struct Fact {
        int col, obj;
        int init_loc;
        int curr_loc;
        bool superseded;
    };

    /* 4 entities = 2 colors x 2 objects (100% correlated compositional overlap!) */
    std::vector<Fact> facts;
    for (int ci = 0; ci < 2; ++ci) {
        for (int oi = 0; oi < 2; ++oi) {
            int idx = ci * 2 + oi;
            facts.push_back({colors[ci], objects[oi], locs[idx], locs[idx], false});
        }
    }
    std::shuffle(facts.begin(), facts.end(), rng);

    std::vector<int> seq;
    seq.push_back(0); /* [BOS] */

    /* Initial facts: col obj IS_AT loc */
    for (const auto &f : facts) {
        seq.push_back(f.col);
        seq.push_back(f.obj);
        seq.push_back(25);
        seq.push_back(f.init_loc);
    }

    /* Narrative filler clauses: structured 4-token grammar (sub verb adj noun) */
    std::uniform_int_distribution<int> sub_d(28, 32);
    std::uniform_int_distribution<int> vrb_d(33, 37);
    std::uniform_int_distribution<int> adj_d(38, 42);
    std::uniform_int_distribution<int> nun_d(43, 47);

    auto append_filler = [&](int n_clauses) {
        for (int c = 0; c < n_clauses; ++c) {
            seq.push_back(sub_d(rng));
            seq.push_back(vrb_d(rng));
            seq.push_back(adj_d(rng));
            seq.push_back(nun_d(rng));
        }
    };

    append_filler(n_filler_clauses_mid);

    /* Supersede 2 of the 4 facts with fresh locations locs[4..5] */
    std::vector<int> sup_idx = {0, 1, 2, 3};
    std::shuffle(sup_idx.begin(), sup_idx.end(), rng);
    for (int k = 0; k < 2; ++k) {
        Fact &f = facts[sup_idx[k]];
        f.curr_loc = locs[4 + k];
        f.superseded = true;
        seq.push_back(f.col);
        seq.push_back(f.obj);
        seq.push_back(26); /* [MOVED_TO] */
        seq.push_back(f.curr_loc);
    }

    append_filler(n_filler_clauses_end);

    /* Q&A tail: [QUERY, col, obj, IS_AT, curr_loc] for all 4 entities */
    struct QRecord { int pos; int tgt; int is_sup; int old_val; int sib_val; };
    std::vector<QRecord> qrecs;

    std::vector<int> q_ord = {0, 1, 2, 3};
    std::shuffle(q_ord.begin(), q_ord.end(), rng);
    for (int qi : q_ord) {
        const Fact &f = facts[qi];
        seq.push_back(27);    /* [QUERY] */
        seq.push_back(f.col);
        seq.push_back(f.obj);
        int ans_input_pos = (int)seq.size();
        seq.push_back(25);    /* [IS_AT] -> next token is f.curr_loc! */
        seq.push_back(f.curr_loc);

        int sib_loc = -1;
        for (int j = 0; j < 4; ++j) {
            if (j != qi && (facts[j].col == f.col || facts[j].obj == f.obj)) {
                sib_loc = facts[j].curr_loc;
                break;
            }
        }
        qrecs.push_back({ans_input_pos, f.curr_loc, f.superseded ? 1 : 0,
                         f.superseded ? f.init_loc : -1, sib_loc});
    }

    /* Autoregressive shift: input = seq[0..N-2], target = seq[1..N-1] */
    Episode ep;
    int L = (int)seq.size() - 1;
    ep.tokens.resize(L);
    ep.targets.resize(L);
    for (int t = 0; t < L; ++t) {
        ep.tokens[t]  = seq[t];
        ep.targets[t] = seq[t + 1];
    }
    for (const auto &qr : qrecs) {
        ep.query_pos.push_back(qr.pos);
        ep.query_target.push_back(qr.tgt);
        ep.query_is_sup.push_back(qr.is_sup);
        ep.query_old_val.push_back(qr.old_val);
        ep.query_sib_val.push_back(qr.sib_val);
    }
    return ep;
}

#endif /* CLEANROOM_BENCHMARKS_HPP */
