#ifndef CAP_COMMON_HPP
#define CAP_COMMON_HPP

#include "p5_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  PHASE 7B: EXTENDED KHL-v3 MEMORY CAPACITY, SATURATION & INTERFERENCE
 *  Shared vocabulary (V=260), held-out fact-pair split, configs, atomic
 *  checkpoints, exact O(1) KHL-v3 & KV-cache RoPE streaming evaluators,
 *  and numerical equivalence self-test against unmodified p5_engine.c.
 * ========================================================================= */

namespace cap {

static constexpr int NV_VOCAB    = 260;
static constexpr int N_BOOK      = 64;   /* 0..63 */
static constexpr int KEY_BASE    = 64;   /* 64..191 */
static constexpr int N_KEYS      = 128;
static constexpr int VAL_BASE    = 192;  /* 192..255 */
static constexpr int N_VALS      = 64;
static constexpr int OP_WRITE    = 256;
static constexpr int OP_UPDATE   = 257;
static constexpr int OP_QUERY    = 258;
static constexpr int OP_RESERVED = 259;

static constexpr size_t BASELINE_KHL3_PARAMS = 126254; /* V=260, D=64, H=4, d=16, L=2, D_ff=128 */

/* Full-rank pseudorandom 25% held-out (key, value) split (zero residue structure).
 * For each key k in 0..127, shuffle 0..63 with key-specific SplitMix64 PRNG;
 * first 16 are held-out (mask=1), remaining 48 are train (mask=0). */
inline uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct HeldoutTable {
    uint8_t mask[N_KEYS][N_VALS];
    int ho_vals[N_KEYS][16];
    int tr_vals[N_KEYS][48];

    HeldoutTable() {
        for (int k = 0; k < N_KEYS; ++k) {
            int perm[N_VALS];
            for (int v = 0; v < N_VALS; ++v) { perm[v] = v; mask[k][v] = 0; }
            uint64_t st = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL);
            for (int i = N_VALS - 1; i > 0; --i) {
                int j = (int)(splitmix64(st) % (uint64_t)(i + 1));
                std::swap(perm[i], perm[j]);
            }
            for (int i = 0; i < 16; ++i) {
                mask[k][perm[i]] = 1;
                ho_vals[k][i] = perm[i];
            }
            for (int i = 0; i < 48; ++i) tr_vals[k][i] = perm[16 + i];
        }
    }
};

inline const HeldoutTable &heldout_table() {
    static const HeldoutTable tbl;
    return tbl;
}

inline bool is_heldout_pair(int k_idx, int v_idx) {
    return heldout_table().mask[k_idx][v_idx] != 0;
}

inline int pick_value_for_key(int k_idx, const std::vector<int> &val_perm, bool heldout_only, int cursor) {
    int matches[N_VALS];
    int nm = 0;
    for (int vi : val_perm) {
        if (is_heldout_pair(k_idx, vi) == heldout_only) matches[nm++] = vi;
    }
    return matches[cursor % nm];
}

/* Uniform random sampling of n_pass unique keys without replacement (no residue buckets). */
inline std::vector<int> sample_balanced_keys(int n_pass, std::mt19937_64 &rng,
                                             const std::vector<int> *allowed = nullptr) {
    std::vector<int> pool;
    if (allowed) pool = *allowed;
    else {
        pool.resize(N_KEYS);
        std::iota(pool.begin(), pool.end(), 0);
    }
    std::shuffle(pool.begin(), pool.end(), rng);
    if ((int)pool.size() > n_pass) pool.resize((size_t)n_pass);
    return pool;
}

/* Kuhn augmenting-path bipartite matching to guarantee 100% unique values for N <= 64
 * strictly inside the requested split; keys beyond 64 pick least-used allowed value. */
inline std::vector<int> assign_values_for_keys(const std::vector<int> &keys, bool heldout_only,
                                               std::mt19937_64 &rng) {
    const auto &ht = heldout_table();
    int N = (int)keys.size();
    int n_match = std::min(N, N_VALS);
    std::vector<std::vector<int>> adj((size_t)n_match);
    for (int i = 0; i < n_match; ++i) {
        int k = keys[(size_t)i];
        if (heldout_only) adj[(size_t)i].assign(ht.ho_vals[k], ht.ho_vals[k] + 16);
        else              adj[(size_t)i].assign(ht.tr_vals[k], ht.tr_vals[k] + 48);
        std::shuffle(adj[(size_t)i].begin(), adj[(size_t)i].end(), rng);
    }
    std::vector<int> match_v(N_VALS, -1), match_k((size_t)n_match, -1);
    std::vector<int> seen(N_VALS, 0);
    int stamp = 0;
    auto dfs = [&](auto &&self, int u) -> bool {
        for (int v : adj[(size_t)u]) {
            if (seen[(size_t)v] == stamp) continue;
            seen[(size_t)v] = stamp;
            if (match_v[(size_t)v] < 0 || self(self, match_v[(size_t)v])) {
                match_v[(size_t)v] = u;
                match_k[(size_t)u] = v;
                return true;
            }
        }
        return false;
    };
    std::vector<int> vcnt(N_VALS, 0);
    std::vector<int> out((size_t)N, 0);
    std::vector<uint8_t> matched((size_t)n_match, 0);
    for (int i = 0; i < n_match; ++i) {
        stamp++;
        if (dfs(dfs, i)) matched[(size_t)i] = 1;
    }
    for (int i = 0; i < n_match; ++i) {
        if (matched[(size_t)i]) {
            out[(size_t)i] = match_k[(size_t)i];
            vcnt[(size_t)out[(size_t)i]]++;
        }
    }
    for (int i = 0; i < n_match; ++i) {
        if (!matched[(size_t)i]) {
            int best_v = adj[(size_t)i][0];
            for (int v : adj[(size_t)i]) if (vcnt[(size_t)v] < vcnt[(size_t)best_v]) best_v = v;
            out[(size_t)i] = best_v;
            vcnt[(size_t)best_v]++;
        }
    }
    for (int i = n_match; i < N; ++i) {
        int k = keys[(size_t)i];
        int cnt = heldout_only ? 16 : 48;
        const int *lst = heldout_only ? ht.ho_vals[k] : ht.tr_vals[k];
        int off = (int)(rng() % (uint64_t)cnt);
        int best_v = lst[off];
        for (int t = 1; t < cnt; ++t) {
            int v = lst[(off + t) % cnt];
            if (vcnt[(size_t)v] < vcnt[(size_t)best_v]) best_v = v;
        }
        out[(size_t)i] = best_v;
        vcnt[(size_t)best_v]++;
    }
    return out;
}

/* Pick an update value distinct from old_v respecting heldout_only split. */
inline int pick_alt_value(int k_idx, int old_v, bool heldout_only, std::mt19937_64 &rng) {
    const auto &ht = heldout_table();
    int cnt = heldout_only ? 16 : 48;
    const int *lst = heldout_only ? ht.ho_vals[k_idx] : ht.tr_vals[k_idx];
    int idx = (int)(rng() % (uint64_t)cnt);
    if (lst[idx] == old_v) idx = (idx + 1) % cnt;
    return lst[idx];
}

inline int argmax_range(const f32 *v, int lo, int hi) {
    int best = lo;
    f32 bv = v[lo];
    for (int i = lo + 1; i < hi; ++i) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

inline P5Config make_cap_cfg(P5Arch arch, int D, int H, int n_layers, int max_L,
                             int fixed_dff = 0, size_t target_params = 0) {
    if (fixed_dff > 0) {
        return { arch, NV_VOCAB, D, fixed_dff, H, n_layers, max_L };
    }
    if (target_params == 0) {
        /* Default matched baselines for V=260, D=64, H=4, L=2 */
        if (D == 64 && H == 4 && n_layers == 2) {
            if (arch == P5_KHL_V3) return { arch, NV_VOCAB, 64, 128, 4, 2, max_L };
            if (arch == P5_ROPE_TRANSFORMER) return { arch, NV_VOCAB, 64, 156, 4, 2, max_L };
        }
        target_params = BASELINE_KHL3_PARAMS;
    }
    P5Config c = { arch, NV_VOCAB, D, 128, H, n_layers, max_L };
    size_t n0 = p5_count_params(c);
    c.D_ff = 129;
    size_t n1 = p5_count_params(c);
    double per = (double)n1 - (double)n0;
    int dff = 128 + (int)std::lround(((double)target_params - (double)n0) / per);
    c.D_ff = std::max(16, dff);
    return c;
}

inline void apply_khl_init(P5Model *m, const std::string &mode) {
    if (m->cfg.arch != P5_KHL_V3 || mode == "uniform" || mode.empty()) return;
    int H = m->cfg.H;
    for (int l = 0; l < m->cfg.n_layers; ++l) {
        if (mode == "stagger") {
            for (int h = 0; h < H; ++h) {
                double frac = (H > 1) ? ((double)h / (double)(H - 1)) : 0.5;
                m->layers[l].b_g3[h] = (f32)(1.5 + 4.5 * frac);
            }
        } else if (mode == "high_ret") {
            for (int h = 0; h < H; ++h) m->layers[l].b_g3[h] = (f32)5.0;
        } else if (mode == "low_tau") {
            for (int h = 0; h < H; ++h) m->layers[l].b_g4[h] = (f32)(-3.0);
        } else {
            std::fprintf(stderr, "ERROR: Unknown --init mode '%s'\n", mode.c_str());
            std::exit(1);
        }
    }
}

inline size_t persistent_state_bytes(P5Config c, int eval_L) {
    size_t D = (size_t)c.D, H = (size_t)c.H, d = D / H, nl = (size_t)c.n_layers;
    size_t fl = 0;
    if (c.arch == P5_ROPE_TRANSFORMER) fl = 2 * (size_t)eval_L * D;
    else if (c.arch == P5_KHL_V3)      fl = 2 * D + 2 * H * d * d;
    return nl * fl * sizeof(float);
}

/* ---------- Episode Structure & Generators ---------- */

struct CapEpisode {
    std::vector<int> tokens;
    std::vector<int> targets;
    std::vector<int> write_keys;   /* key idx (0..N_KEYS-1) in write order */
    std::vector<int> write_vals;   /* final or initial val idx */
    std::vector<int> write_pos;    /* token index of val in OP_WRITE k v */
    std::vector<int> q_pos;        /* token index of query key */
    std::vector<int> q_key;        /* key idx (0..N_KEYS-1) */
    std::vector<int> q_tgt_val;    /* target val idx (0..N_VALS-1) */
    std::vector<int> q_tgt_tok;    /* VAL_BASE + q_tgt_val */
    std::vector<int> q_stale_val;  /* -1 if never updated, else initial val idx */
    std::vector<int> q_is_upd;     /* 1 if updated */
    std::vector<int> q_write_idx;  /* write-order index (0..n_pass-1) */
};

inline CapEpisode gen_ep_gap(const std::vector<uint16_t> &book, int n_pass, int n_upd,
                             int gap1, int gap2, std::mt19937_64 &rng, bool heldout_only,
                             int active_keys = N_KEYS, int active_vals = N_VALS) {
    CapEpisode ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    std::vector<int> keys, init_vals;
    if (active_keys == N_KEYS && active_vals == N_VALS) {
        keys = sample_balanced_keys(n_pass, rng);
        init_vals = assign_values_for_keys(keys, heldout_only, rng);
    } else {
        std::vector<int> kpool((size_t)active_keys);
        std::iota(kpool.begin(), kpool.end(), 0);
        std::shuffle(kpool.begin(), kpool.end(), rng);
        keys.assign(kpool.begin(), kpool.begin() + n_pass);
        init_vals.resize((size_t)n_pass);
        std::vector<uint8_t> vused((size_t)active_vals, 0);
        for (int i = 0; i < n_pass; ++i) {
            std::vector<int> cands;
            for (int v = 0; v < active_vals; ++v)
                if (!vused[(size_t)v] && is_heldout_pair(keys[(size_t)i], v) == heldout_only)
                    cands.push_back(v);
            if (cands.empty()) {
                for (int v = 0; v < active_vals; ++v)
                    if (is_heldout_pair(keys[(size_t)i], v) == heldout_only) cands.push_back(v);
            }
            int chosen = cands[(size_t)(rng() % cands.size())];
            init_vals[(size_t)i] = chosen;
            vused[(size_t)chosen] = 1;
        }
    }
    std::vector<int> curr = init_vals;
    std::vector<int> stale(n_pass, -1), is_upd(n_pass, 0);

    for (int i = 0; i < n_pass; ++i) {
        push(OP_WRITE, -1);
        push(KEY_BASE + keys[i], -1);
        ep.write_pos.push_back((int)ep.tokens.size());
        push(VAL_BASE + curr[i], -1);
        ep.write_keys.push_back(keys[i]);
        ep.write_vals.push_back(curr[i]);
    }
    int tot_gap = std::max(0, gap1 + gap2);
    std::uniform_int_distribution<size_t> pos_d(0, book.size() - (size_t)(tot_gap + 16));
    size_t st = pos_d(rng);
    for (int i = 0; i < gap1; ++i) push((int)(book[st + (size_t)i] % N_BOOK), -1);

    if (n_upd > 0) {
        std::vector<int> idx(n_pass);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        int nu = std::min(n_upd, n_pass);
        for (int u = 0; u < nu; ++u) {
            int id = idx[(size_t)u];
            stale[id] = curr[id];
            curr[id] = pick_alt_value(keys[id], curr[id], heldout_only, rng);
            is_upd[id] = 1;
            push(OP_UPDATE, -1);
            push(KEY_BASE + keys[id], -1);
            push(VAL_BASE + curr[id], -1);
        }
    }
    for (int i = 0; i < gap2; ++i) push((int)(book[st + (size_t)gap1 + (size_t)i] % N_BOOK), -1);

    std::vector<int> qidx(n_pass);
    std::iota(qidx.begin(), qidx.end(), 0);
    std::shuffle(qidx.begin(), qidx.end(), rng);
    for (int k = 0; k < n_pass; ++k) {
        int id = qidx[(size_t)k];
        push(OP_QUERY, -1);
        int qp = (int)ep.tokens.size();
        push(KEY_BASE + keys[id], VAL_BASE + curr[id]);
        ep.q_pos.push_back(qp);
        ep.q_key.push_back(keys[id]);
        ep.q_tgt_val.push_back(curr[id]);
        ep.q_tgt_tok.push_back(VAL_BASE + curr[id]);
        ep.q_stale_val.push_back(stale[id]);
        ep.q_is_upd.push_back(is_upd[id]);
        ep.q_write_idx.push_back(id);
    }
    return ep;
}

inline CapEpisode gen_ep_fixed_len(const std::vector<uint16_t> &book, int n_pass, int n_upd,
                                   int total_len, std::mt19937_64 &rng, bool heldout_only) {
    int fixed_toks = 3 * n_pass + 3 * n_upd + 2 * n_pass;
    int gap = total_len - fixed_toks;
    if (gap < 0) {
        std::fprintf(stderr, "ERROR: total_len=%d too small for n_pass=%d, n_upd=%d (need %d)\n",
                     total_len, n_pass, n_upd, fixed_toks);
        std::exit(1);
    }
    int g1 = (n_upd > 0) ? (gap / 2) : gap;
    int g2 = gap - g1;
    return gen_ep_gap(book, n_pass, n_upd, g1, g2, rng, heldout_only);
}

/* ---------- Atomic Binary Checkpoints ---------- */

struct CkptHeader {
    char magic[4];
    int32_t version;
    P5Config cfg;
    uint64_t n_params;
    int32_t step;
    int32_t adam_step;
    uint64_t total_toks;
    uint64_t rng_state;
    int32_t has_opt;
    int32_t reserved;
};

inline bool save_ckpt(const std::string &path, const P5Model *m, int step,
                      uint64_t total_toks, uint64_t rng_state, bool save_opt = true) {
    std::string tmp = path + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot write %s\n", tmp.c_str()); return false; }
    CkptHeader h{};
    std::memcpy(h.magic, "P7BC", 4);
    h.version = 1;
    h.cfg = m->cfg;
    h.n_params = (uint64_t)m->n_params;
    h.step = step;
    h.adam_step = m->adam_step;
    h.total_toks = total_toks;
    h.rng_state = rng_state;
    h.has_opt = (save_opt && m->m_adam && m->v_adam) ? 1 : 0;
    bool ok = (std::fwrite(&h, sizeof(h), 1, f) == 1) &&
              (std::fwrite(m->params, sizeof(f32), m->n_params, f) == m->n_params);
    if (ok && h.has_opt) {
        ok = (std::fwrite(m->m_adam, sizeof(f32), m->n_params, f) == m->n_params) &&
             (std::fwrite(m->v_adam, sizeof(f32), m->n_params, f) == m->n_params);
    }
    std::fclose(f);
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::fprintf(stderr, "ERROR: rename %s -> %s failed\n", tmp.c_str(), path.c_str());
        return false;
    }
    return true;
}

inline bool load_ckpt(const std::string &path, P5Model *m, int alloc_train,
                      int *step_out = nullptr, uint64_t *toks_out = nullptr,
                      uint64_t *rng_out = nullptr, int override_max_L = 0) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return false; }
    CkptHeader h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1 || std::memcmp(h.magic, "P7BC", 4) != 0 || h.version != 1) {
        std::fprintf(stderr, "ERROR: bad checkpoint header %s\n", path.c_str());
        std::fclose(f); return false;
    }
    P5Config cfg = h.cfg;
    if (override_max_L > 0) cfg.max_L = override_max_L;
    p5_model_init(m, cfg, 1ULL, alloc_train);
    if ((uint64_t)m->n_params != h.n_params) {
        std::fprintf(stderr, "ERROR: param count mismatch %zu vs %llu in %s\n",
                     m->n_params, (unsigned long long)h.n_params, path.c_str());
        std::fclose(f); p5_model_free(m); return false;
    }
    bool ok = (std::fread(m->params, sizeof(f32), m->n_params, f) == m->n_params);
    if (ok && alloc_train && h.has_opt) {
        ok = (std::fread(m->m_adam, sizeof(f32), m->n_params, f) == m->n_params) &&
             (std::fread(m->v_adam, sizeof(f32), m->n_params, f) == m->n_params);
    }
    std::fclose(f);
    if (!ok) { p5_model_free(m); return false; }
    m->adam_step = h.adam_step;
    if (step_out) *step_out = h.step;
    if (toks_out) *toks_out = h.total_toks;
    if (rng_out) *rng_out = h.rng_state;
    return true;
}

/* ---------- Math Helpers for Streaming & Probes ---------- */

inline f32 s_sig(f32 x) {
    if (x >= 0.0f) { f32 z = std::exp(-x); return 1.0f / (1.0f + z); }
    f32 z = std::exp(x); return z / (1.0f + z);
}

inline f32 s_softplus(f32 x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log(1.0f + std::exp(x));
}

inline void s_matvec(const f32 *W, const f32 *x, const f32 *b, f32 *y, int M, int K) {
    for (int m = 0; m < M; ++m) {
        const f32 *wr = W + (size_t)m * K;
        f32 acc = b ? b[m] : 0.0f;
        for (int k = 0; k < K; ++k) acc += wr[k] * x[k];
        y[m] = acc;
    }
}

inline void s_rmsnorm(const f32 *x, const f32 *g, f32 *y, int D) {
    f32 ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    f32 ir = 1.0f / std::sqrt(ss / (f32)D + 1e-5f);
    for (int i = 0; i < D; ++i) y[i] = x[i] * ir * g[i];
}

inline void s_bind_norm(const f32 *v0, const f32 *m, f32 *vo, int D, int H, int d) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        vo[i] = v0[i] * (1.0f + m[i]) + v0[ip] * m[i];
    }
    for (int h = 0; h < H; ++h) {
        f32 ss = 0.0f;
        for (int i = 0; i < d; ++i) { f32 val = vo[h * d + i]; ss += val * val; }
        f32 inv = 1.0f / std::sqrt(ss + 1e-5f);
        for (int i = 0; i < d; ++i) vo[h * d + i] *= inv;
    }
}

/* ---------- Exact O(1)-State Streaming Evaluator for KHL-v3 ---------- */

struct KhlStepTrace {
    int nl = 0, D = 0, H = 0, d = 0;
    std::vector<f32> k, q, v, o_khl;             /* [nl * D] */
    std::vector<f32> lam, w_gate, gam, tau, eta; /* [nl * H] */
    std::vector<f32> tr_P, S_frob;               /* [nl * H] */
    void resize(P5Config c) {
        nl = c.n_layers; D = c.D; H = c.H; d = D / H;
        k.assign((size_t)nl * D, 0.0f); q.assign((size_t)nl * D, 0.0f);
        v.assign((size_t)nl * D, 0.0f); o_khl.assign((size_t)nl * D, 0.0f);
        lam.assign((size_t)nl * H, 0.0f); w_gate.assign((size_t)nl * H, 0.0f);
        gam.assign((size_t)nl * H, 0.0f); tau.assign((size_t)nl * H, 0.0f);
        eta.assign((size_t)nl * H, 0.0f); tr_P.assign((size_t)nl * H, 0.0f);
        S_frob.assign((size_t)nl * H, 0.0f);
    }
};

struct KhlStreamState {
    P5Config cfg{};
    int nl = 0, D = 0, H = 0, d = 0, dd = 0, C = 0, D_ff = 0;
    std::vector<f32> c_st, lap_re, lap_im, S_st, P_st;
    /* Scratch (not part of persistent state) */
    std::vector<f32> x, xn, m_vec, q0, k0, q, k, v, o_tot, y, ff_g, ff_u, ff_h;
    std::vector<f32> lam, wg, gam, tau, u, p, qS, z;

    void init(const P5Model *mod) {
        cfg = mod->cfg;
        nl = cfg.n_layers; D = cfg.D; H = cfg.H; d = D / H; dd = d * d; C = D / 2; D_ff = cfg.D_ff;
        c_st.resize((size_t)nl * D);
        lap_re.resize((size_t)nl * C);
        lap_im.resize((size_t)nl * C);
        S_st.resize((size_t)nl * H * dd);
        P_st.resize((size_t)nl * H * dd);
        x.resize(D); xn.resize(D); m_vec.resize(D); q0.resize(D); k0.resize(D);
        q.resize(D); k.resize(D); v.resize(D); o_tot.resize(D); y.resize(D);
        ff_g.resize(D_ff); ff_u.resize(D_ff); ff_h.resize(D_ff);
        lam.resize(H); wg.resize(H); gam.resize(H); tau.resize(H);
        u.resize(d); p.resize(d); qS.resize(d); z.resize(d);
        reset(mod);
    }

    void reset(const P5Model *mod) {
        std::fill(c_st.begin(), c_st.end(), 0.0f);
        std::fill(lap_re.begin(), lap_re.end(), 0.0f);
        std::fill(lap_im.begin(), lap_im.end(), 0.0f);
        std::fill(S_st.begin(), S_st.end(), 0.0f);
        std::fill(P_st.begin(), P_st.end(), 0.0f);
        for (int l = 0; l < nl; ++l) {
            for (int h = 0; h < H; ++h) {
                f32 s0 = mod->layers[l].scalars[1 + h];
                f32 *Sh = S_st.data() + ((size_t)l * H + h) * dd;
                f32 *Ph = P_st.data() + ((size_t)l * H + h) * dd;
                for (int i = 0; i < d; ++i) { Sh[i * d + i] = s0; Ph[i * d + i] = 1.0f; }
            }
        }
    }

    void clone_from(const KhlStreamState &src) {
        if (S_st.size() != src.S_st.size()) {
            cfg = src.cfg; nl = src.nl; D = src.D; H = src.H; d = src.d; dd = src.dd; C = src.C; D_ff = src.D_ff;
            c_st = src.c_st; lap_re = src.lap_re; lap_im = src.lap_im; S_st = src.S_st; P_st = src.P_st;
            x.resize(D); xn.resize(D); m_vec.resize(D); q0.resize(D); k0.resize(D);
            q.resize(D); k.resize(D); v.resize(D); o_tot.resize(D); y.resize(D);
            ff_g.resize(D_ff); ff_u.resize(D_ff); ff_h.resize(D_ff);
            lam.resize(H); wg.resize(H); gam.resize(H); tau.resize(H);
            u.resize(d); p.resize(d); qS.resize(d); z.resize(d);
            return;
        }
        std::memcpy(c_st.data(), src.c_st.data(), c_st.size() * sizeof(f32));
        std::memcpy(lap_re.data(), src.lap_re.data(), lap_re.size() * sizeof(f32));
        std::memcpy(lap_im.data(), src.lap_im.data(), lap_im.size() * sizeof(f32));
        std::memcpy(S_st.data(), src.S_st.data(), S_st.size() * sizeof(f32));
        std::memcpy(P_st.data(), src.P_st.data(), P_st.size() * sizeof(f32));
    }

    size_t state_bytes() const {
        return (c_st.size() + lap_re.size() + lap_im.size() + S_st.size() + P_st.size()) * sizeof(float);
    }

    void step_token(const P5Model *mod, int tok, f32 *logits_out, KhlStepTrace *trace = nullptr) {
        std::memcpy(x.data(), mod->emb + (size_t)tok * D, (size_t)D * sizeof(f32));
        for (int l = 0; l < nl; ++l) {
            const P5Layer *ly = &mod->layers[l];
            s_rmsnorm(x.data(), ly->gamma1, xn.data(), D);

            /* 1. Read PREVIOUS c_st[l] for W_bind BEFORE updating c_st[l] (matches p5_engine.c:880-887) */
            f32 *cl = c_st.data() + (size_t)l * D;
            s_matvec(ly->W_bind, cl, nullptr, m_vec.data(), D, D);
            for (int i = 0; i < D; ++i) m_vec[i] = std::tanh(m_vec[i]);
            f32 rho_c = s_sig(ly->scalars[0]);
            for (int i = 0; i < D; ++i) cl[i] = rho_c * cl[i] + (1.0f - rho_c) * xn[i];

            /* 2. Projections & gates */
            s_matvec(ly->Wq, xn.data(), nullptr, q0.data(), D, D);
            s_matvec(ly->Wk, xn.data(), nullptr, k0.data(), D, D);
            s_matvec(ly->Wv, xn.data(), nullptr, v.data(),  D, D);
            s_matvec(ly->W_g1, xn.data(), ly->b_g1, lam.data(), H, D);
            s_matvec(ly->W_g2, xn.data(), ly->b_g2, wg.data(),  H, D);
            s_matvec(ly->W_g3, xn.data(), ly->b_g3, gam.data(), H, D);
            s_matvec(ly->W_g4, xn.data(), ly->b_g4, tau.data(), H, D);
            for (int h = 0; h < H; ++h) {
                lam[h] = s_sig(lam[h]);
                wg[h]  = s_sig(wg[h]);
                gam[h] = s_sig(gam[h]);
                tau[h] = 2.0f * s_sig(tau[h]);
            }
            s_bind_norm(q0.data(), m_vec.data(), q.data(), D, H, d);
            s_bind_norm(k0.data(), m_vec.data(), k.data(), D, H, d);

            /* 3. Update 1D Laplace bank BEFORE adding to o_khl (matches p5_engine.c:909-987) */
            const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
            f32 *lr = lap_re.data() + (size_t)l * C, *li = lap_im.data() + (size_t)l * C;
            for (int ci = 0; ci < C; ++ci) {
                f32 r = std::exp(-(s_softplus(lap_a_raw[ci]) + 1e-4f));
                f32 a_re = r * std::cos(lap_w[ci]), a_im = r * std::sin(lap_w[ci]), b_sc = 1.0f - r;
                f32 nr = a_re * lr[ci] - a_im * li[ci] + b_sc * xn[2 * ci];
                f32 ni = a_im * lr[ci] + a_re * li[ci] + b_sc * xn[2 * ci + 1];
                lr[ci] = nr; li[ci] = ni;
            }

            /* 4. Per-head KHL-v3 Kalman + Householder update & read */
            for (int h = 0; h < H; ++h) {
                f32 lt = lam[h], wt = wg[h], gt = gam[h], tt = tau[h];
                f32 *Sh = S_st.data() + ((size_t)l * H + h) * dd;
                f32 *Ph = P_st.data() + ((size_t)l * H + h) * dd;
                const f32 *kh = k.data() + h * d, *qh = q.data() + h * d, *vh = v.data() + h * d;
                f32 *oh = o_tot.data() + h * d;

                f32 alpha = 0.0f;
                for (int i = 0; i < d; ++i) {
                    f32 *pr = Ph + i * d, *sr = Sh + i * d;
                    f32 ua = 0.0f, pa = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 ptv = lt * pr[j] + (i == j ? (1.0f - lt) : 0.0f);
                        pr[j] = ptv;
                        ua += ptv * kh[j];
                        pa += sr[j] * kh[j];
                    }
                    u[i] = ua; p[i] = pa; alpha += kh[i] * ua;
                }
                f32 et = wt / (1.0f + wt * alpha);
                for (int i = 0; i < d; ++i) {
                    f32 e_et = (vh[i] - gt * p[i]) * et, u_et = u[i] * et;
                    f32 *sr = Sh + i * d, *pr = Ph + i * d;
                    f32 qsa = 0.0f, za = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 smv = gt * sr[j] + e_et * u[j];
                        f32 pmv = pr[j] - u_et * u[j];
                        sr[j] = smv; pr[j] = pmv;
                        qsa += smv * kh[j]; za += pmv * kh[j];
                    }
                    qS[i] = qsa; z[i] = za;
                }
                f32 zeta = 0.0f;
                for (int i = 0; i < d; ++i) zeta += kh[i] * z[i];
                f32 t2_zeta = tt * tt * zeta;
                for (int i = 0; i < d; ++i) {
                    f32 *sr = Sh + i * d, *pr = Ph + i * d;
                    f32 oa = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        f32 scv = sr[j] - tt * qS[i] * kh[j];
                        f32 pcv = pr[j] - tt * (z[i] * kh[j] + kh[i] * z[j]) + t2_zeta * kh[i] * kh[j];
                        sr[j] = scv; pr[j] = pcv; oa += scv * qh[j];
                    }
                    oh[i] = oa;
                }
                if (trace) {
                    size_t lh = (size_t)l * H + h;
                    std::memcpy(trace->k.data() + lh * d, kh, (size_t)d * sizeof(f32));
                    std::memcpy(trace->q.data() + lh * d, qh, (size_t)d * sizeof(f32));
                    std::memcpy(trace->v.data() + lh * d, vh, (size_t)d * sizeof(f32));
                    std::memcpy(trace->o_khl.data() + lh * d, oh, (size_t)d * sizeof(f32));
                    trace->lam[lh] = lt; trace->w_gate[lh] = wt; trace->gam[lh] = gt;
                    trace->tau[lh] = tt; trace->eta[lh] = et;
                    f32 trp = 0.0f, sf = 0.0f;
                    for (int i = 0; i < d; ++i) trp += Ph[i * d + i];
                    for (int i = 0; i < dd; ++i) sf += Sh[i] * Sh[i];
                    trace->tr_P[lh] = trp; trace->S_frob[lh] = std::sqrt(sf);
                }
            }
            for (int ci = 0; ci < C; ++ci) {
                o_tot[2 * ci]     += lap_mix[ci] * lr[ci];
                o_tot[2 * ci + 1] += lap_mix[ci] * li[ci];
            }
            s_matvec(ly->Wo, o_tot.data(), nullptr, y.data(), D, D);
            for (int i = 0; i < D; ++i) x[i] += y[i];

            /* SwiGLU FFN */
            s_rmsnorm(x.data(), ly->gamma2, xn.data(), D);
            s_matvec(ly->W_gate, xn.data(), nullptr, ff_g.data(), D_ff, D);
            s_matvec(ly->W_up,   xn.data(), nullptr, ff_u.data(), D_ff, D);
            for (int i = 0; i < D_ff; ++i) ff_h[i] = (ff_g[i] * s_sig(ff_g[i])) * ff_u[i];
            s_matvec(ly->W_down, ff_h.data(), nullptr, y.data(), D, D_ff);
            for (int i = 0; i < D; ++i) x[i] += y[i];
        }
        if (logits_out) {
            s_rmsnorm(x.data(), mod->gamma_final, xn.data(), D);
            s_matvec(mod->W_head, xn.data(), mod->b_head, logits_out, mod->cfg.V, D);
        }
    }
};

/* ---------- Exact KV-Cache Streaming Evaluator for RoPE-Transformer ---------- */

struct RopeKvState {
    P5Config cfg{};
    int nl = 0, D = 0, H = 0, d = 0, half_d = 0, D_ff = 0, cap_L = 0, pos = 0;
    std::vector<f32> K_cache, V_cache; /* [nl * H * cap_L * d] */
    std::vector<f32> x, xn, q_raw, k_raw, v_raw, q_rot, o_raw, y, ff_g, ff_u, ff_h, scores;
    std::vector<f32> ext_cos, ext_sin; /* precomputed up to cap_L */

    void init(const P5Model *mod, int max_eval_L) {
        cfg = mod->cfg;
        nl = cfg.n_layers; D = cfg.D; H = cfg.H; d = D / H; half_d = d / 2; D_ff = cfg.D_ff;
        cap_L = max_eval_L; pos = 0;
        K_cache.assign((size_t)nl * H * cap_L * d, 0.0f);
        V_cache.assign((size_t)nl * H * cap_L * d, 0.0f);
        x.resize(D); xn.resize(D); q_raw.resize(D); k_raw.resize(D); v_raw.resize(D);
        q_rot.resize(d); o_raw.resize(D); y.resize(D);
        ff_g.resize(D_ff); ff_u.resize(D_ff); ff_h.resize(D_ff);
        scores.resize(cap_L);
        ext_cos.resize((size_t)cap_L * half_d);
        ext_sin.resize((size_t)cap_L * half_d);
        for (int p = 0; p < half_d; ++p) {
            double freq = std::pow(10000.0, -2.0 * (double)p / (double)d);
            for (int t = 0; t < cap_L; ++t) {
                double th = (double)t * freq;
                ext_cos[(size_t)t * half_d + p] = (f32)std::cos(th);
                ext_sin[(size_t)t * half_d + p] = (f32)std::sin(th);
            }
        }
    }

    void reset() { pos = 0; }

    void clone_from(const RopeKvState &src) {
        if (cap_L != src.cap_L || nl != src.nl || D != src.D || H != src.H) {
            *this = src;
            return;
        }
        pos = src.pos;
        size_t row = (size_t)pos * d;
        for (int lh = 0; lh < nl * H; ++lh) {
            size_t off = (size_t)lh * cap_L * d;
            std::memcpy(K_cache.data() + off, src.K_cache.data() + off, row * sizeof(f32));
            std::memcpy(V_cache.data() + off, src.V_cache.data() + off, row * sizeof(f32));
        }
    }

    size_t state_bytes(int eval_L) const {
        return (size_t)nl * 2 * (size_t)eval_L * D * sizeof(float);
    }

    void step_token(const P5Model *mod, int tok, f32 *logits_out) {
        assert(pos < cap_L);
        int t = pos;
        f32 scale = 1.0f / std::sqrt((f32)d);
        const f32 *ct = ext_cos.data() + (size_t)t * half_d;
        const f32 *st = ext_sin.data() + (size_t)t * half_d;
        std::memcpy(x.data(), mod->emb + (size_t)tok * D, (size_t)D * sizeof(f32));
        for (int l = 0; l < nl; ++l) {
            const P5Layer *ly = &mod->layers[l];
            s_rmsnorm(x.data(), ly->gamma1, xn.data(), D);
            s_matvec(ly->Wq, xn.data(), nullptr, q_raw.data(), D, D);
            s_matvec(ly->Wk, xn.data(), nullptr, k_raw.data(), D, D);
            s_matvec(ly->Wv, xn.data(), nullptr, v_raw.data(), D, D);
            for (int h = 0; h < H; ++h) {
                f32 *kh = K_cache.data() + ((size_t)l * H + h) * cap_L * d;
                f32 *vh = V_cache.data() + ((size_t)l * H + h) * cap_L * d;
                const f32 *qs = q_raw.data() + h * d, *ks = k_raw.data() + h * d;
                f32 *kd = kh + (size_t)t * d;
                for (int p = 0; p < half_d; ++p) {
                    f32 q0 = qs[2 * p], q1 = qs[2 * p + 1];
                    q_rot[2 * p]     = ct[p] * q0 - st[p] * q1;
                    q_rot[2 * p + 1] = st[p] * q0 + ct[p] * q1;
                    f32 k0 = ks[2 * p], k1 = ks[2 * p + 1];
                    kd[2 * p]     = ct[p] * k0 - st[p] * k1;
                    kd[2 * p + 1] = st[p] * k0 + ct[p] * k1;
                }
                std::memcpy(vh + (size_t)t * d, v_raw.data() + h * d, (size_t)d * sizeof(f32));
                f32 mx = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    const f32 *kj = kh + (size_t)j * d;
                    f32 dot = 0.0f;
                    for (int i = 0; i < d; ++i) dot += q_rot[i] * kj[i];
                    f32 sc = dot * scale;
                    scores[j] = sc;
                    if (sc > mx) mx = sc;
                }
                f32 sum = 0.0f;
                for (int j = 0; j <= t; ++j) { f32 e = std::exp(scores[j] - mx); scores[j] = e; sum += e; }
                f32 inv_s = 1.0f / sum;
                f32 *od = o_raw.data() + h * d;
                for (int i = 0; i < d; ++i) od[i] = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    f32 w = scores[j] * inv_s;
                    const f32 *vj = vh + (size_t)j * d;
                    for (int i = 0; i < d; ++i) od[i] += w * vj[i];
                }
            }
            s_matvec(ly->Wo, o_raw.data(), nullptr, y.data(), D, D);
            for (int i = 0; i < D; ++i) x[i] += y[i];

            s_rmsnorm(x.data(), ly->gamma2, xn.data(), D);
            s_matvec(ly->W_gate, xn.data(), nullptr, ff_g.data(), D_ff, D);
            s_matvec(ly->W_up,   xn.data(), nullptr, ff_u.data(), D_ff, D);
            for (int i = 0; i < D_ff; ++i) ff_h[i] = (ff_g[i] * s_sig(ff_g[i])) * ff_u[i];
            s_matvec(ly->W_down, ff_h.data(), nullptr, y.data(), D, D_ff);
            for (int i = 0; i < D; ++i) x[i] += y[i];
        }
        pos++;
        if (logits_out) {
            s_rmsnorm(x.data(), mod->gamma_final, xn.data(), D);
            s_matvec(mod->W_head, xn.data(), mod->b_head, logits_out, mod->cfg.V, D);
        }
    }
};

/* Unified wrapper over KhlStreamState / RopeKvState for Eval C & D */
struct StreamRunner {
    P5Arch arch = P5_KHL_V3;
    KhlStreamState khl;
    RopeKvState rope;

    void init(const P5Model *m, int max_eval_L) {
        arch = m->cfg.arch;
        if (arch == P5_KHL_V3) khl.init(m);
        else if (arch == P5_ROPE_TRANSFORMER) rope.init(m, max_eval_L);
        else { std::fprintf(stderr, "ERROR: StreamRunner unsupported arch %d\n", (int)arch); std::exit(1); }
    }
    void reset(const P5Model *m) {
        if (arch == P5_KHL_V3) khl.reset(m);
        else rope.reset();
    }
    void clone_from(const StreamRunner &src) {
        arch = src.arch;
        if (arch == P5_KHL_V3) khl.clone_from(src.khl);
        else rope.clone_from(src.rope);
    }
    size_t state_bytes(int eval_L) const {
        return (arch == P5_KHL_V3) ? khl.state_bytes() : rope.state_bytes(eval_L);
    }
    void step(const P5Model *m, int tok, f32 *logits_out) {
        if (arch == P5_KHL_V3) khl.step_token(m, tok, logits_out, nullptr);
        else rope.step_token(m, tok, logits_out);
    }
};

/* ---------- Mandatory Streaming == p5_forward Self-Test ---------- */

inline bool verify_streaming_equivalence(P5Arch arch) {
    const int L = 128;
    P5Config cfg = make_cap_cfg(arch, 64, 4, 2, L + 16);
    P5Model m;
    p5_model_init(&m, cfg, 12345ULL + (uint64_t)arch * 31ULL, 1);
    if (arch == P5_KHL_V3) apply_khl_init(&m, "stagger");

    std::mt19937_64 rng(999ULL + (uint64_t)arch);
    std::vector<int> toks(L);
    for (int i = 0; i < L; ++i) toks[i] = (int)(rng() % NV_VOCAB);

    std::vector<f32> ref((size_t)L * NV_VOCAB), got((size_t)L * NV_VOCAB);
    p5_forward(&m, toks.data(), nullptr, L, ref.data());

    StreamRunner sr;
    sr.init(&m, L + 16);
    for (int t = 0; t < L; ++t) sr.step(&m, toks[t], got.data() + (size_t)t * NV_VOCAB);

    f32 max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        f32 d = std::fabs(ref[i] - got[i]);
        if (d > max_diff) max_diff = d;
    }
    p5_model_free(&m);
    /* Verify full-rank HeldoutTable (exact 25% density) & unique matching at N=64 */
    int ho_tot = 0;
    for (int k = 0; k < N_KEYS; ++k)
        for (int v = 0; v < N_VALS; ++v) ho_tot += is_heldout_pair(k, v) ? 1 : 0;
    auto k64 = sample_balanced_keys(64, rng);
    auto v64 = assign_values_for_keys(k64, true, rng);
    std::vector<uint8_t> vseen(N_VALS, 0);
    int vuniq = 0;
    bool all_ho = true;
    for (int i = 0; i < 64; ++i) {
        if (!is_heldout_pair(k64[(size_t)i], v64[(size_t)i])) all_ho = false;
        if (!vseen[(size_t)v64[(size_t)i]]) { vseen[(size_t)v64[(size_t)i]] = 1; vuniq++; }
    }
    bool ho_ok = (ho_tot == N_KEYS * 16) && (vuniq == 64) && all_ho;
    std::printf("[SELF-TEST] %s streaming vs p5_forward (L=%d): max_abs_logit_diff=%.3e | heldout=%d/%d uniq64=%d/64 %s\n",
                p5_arch_name(arch), L, (double)max_diff, ho_tot, N_KEYS * N_VALS, vuniq,
                (max_diff < 1e-4f && ho_ok) ? "PASS" : "FAIL");
    std::fflush(stdout);
    return (max_diff < 1e-4f) && ho_ok;
}

/* ---------- Exact Cyclic Jacobi Eigensolver for Symmetric n x n (n <= 32) ---------- */

inline std::vector<double> jacobi_sym_eigenvalues(std::vector<double> A, int n) {
    for (int iter = 0; iter < 60; ++iter) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) off += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        if (off < 1e-24) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[(size_t)p * n + q];
                if (std::fabs(apq) < 1e-15) continue;
                double app = A[(size_t)p * n + p], aqq = A[(size_t)q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                A[(size_t)p * n + p] = app - t * apq;
                A[(size_t)q * n + q] = aqq + t * apq;
                A[(size_t)p * n + q] = 0.0;
                A[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * n + p], arq = A[(size_t)r * n + q];
                    double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
                    A[(size_t)r * n + p] = A[(size_t)p * n + r] = nrp;
                    A[(size_t)r * n + q] = A[(size_t)q * n + r] = nrq;
                }
            }
        }
    }
    std::vector<double> ev(n);
    for (int i = 0; i < n; ++i) ev[i] = std::max(0.0, A[(size_t)i * n + i]);
    std::sort(ev.begin(), ev.end(), std::greater<double>());
    return ev;
}

/* Effective rank = exp(H(ev_i / sum ev)) and top-1 / top-4 energy shares */
inline void spectrum_stats(const std::vector<double> &ev, double *erank, double *top1, double *top4) {
    double sum = 0.0;
    for (double v : ev) sum += v;
    if (sum <= 1e-18) { *erank = 0.0; *top1 = 0.0; *top4 = 0.0; return; }
    double H = 0.0;
    for (double v : ev) {
        double p = v / sum;
        if (p > 1e-18) H -= p * std::log(p);
    }
    *erank = std::exp(H);
    *top1 = ev[0] / sum;
    double s4 = 0.0;
    for (int i = 0; i < std::min(4, (int)ev.size()); ++i) s4 += ev[i];
    *top4 = s4 / sum;
}

} /* namespace cap */

#endif /* CAP_COMMON_HPP */
