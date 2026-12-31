#include "p8v2.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int NV_VOCAB   = 260;
static constexpr int N_BOOK     = 64;
static constexpr int KEY_BASE   = 64;
static constexpr int N_KEYS     = 128;
static constexpr int VAL_BASE   = 192;
static constexpr int N_VALS     = 64;
static constexpr int OP_WRITE   = 256;
static constexpr int OP_UPDATE  = 257;
static constexpr int OP_QUERY   = 258;
static constexpr int MAX_EP_LEN = 544;

static inline uint64_t splitmix64(uint64_t &x) {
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
            for (int i = 0; i < 16; ++i) { mask[k][perm[i]] = 1; ho_vals[k][i] = perm[i]; }
            for (int i = 0; i < 48; ++i) tr_vals[k][i] = perm[16 + i];
        }
    }
};

static const HeldoutTable &heldout_table() { static const HeldoutTable tbl; return tbl; }
static inline bool is_heldout_pair(int k, int v) { return heldout_table().mask[k][v] != 0; }

static std::vector<int> sample_keys(int n_pass, std::mt19937_64 &rng, int active_keys = N_KEYS) {
    std::vector<int> pool((size_t)active_keys);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize((size_t)n_pass);
    return pool;
}

static std::vector<int> assign_unique_values(const std::vector<int> &keys, bool heldout_only,
                                             std::mt19937_64 &rng, int active_vals = N_VALS) {
    const auto &ht = heldout_table();
    int N = (int)keys.size();
    if (active_vals < N_VALS) {
        std::vector<int> out((size_t)N, 0);
        std::vector<uint8_t> used((size_t)active_vals, 0);
        for (int i = 0; i < N; ++i) {
            std::vector<int> cands;
            for (int v = 0; v < active_vals; ++v)
                if (!used[(size_t)v] && is_heldout_pair(keys[(size_t)i], v) == heldout_only)
                    cands.push_back(v);
            if (cands.empty()) {
                for (int v = 0; v < active_vals; ++v)
                    if (is_heldout_pair(keys[(size_t)i], v) == heldout_only) cands.push_back(v);
            }
            int ch = cands[(size_t)(rng() % cands.size())];
            out[(size_t)i] = ch; used[(size_t)ch] = 1;
        }
        return out;
    }
    int n_match = std::min(N, N_VALS);
    std::vector<std::vector<int>> adj((size_t)n_match);
    for (int i = 0; i < n_match; ++i) {
        int k = keys[(size_t)i];
        if (heldout_only) adj[(size_t)i].assign(ht.ho_vals[k], ht.ho_vals[k] + 16);
        else              adj[(size_t)i].assign(ht.tr_vals[k], ht.tr_vals[k] + 48);
        std::shuffle(adj[(size_t)i].begin(), adj[(size_t)i].end(), rng);
    }
    std::vector<int> match_v(N_VALS, -1), match_k((size_t)n_match, -1), seen(N_VALS, 0);
    int stamp = 0;
    auto dfs = [&](auto &&self, int u) -> bool {
        for (int v : adj[(size_t)u]) {
            if (seen[(size_t)v] == stamp) continue;
            seen[(size_t)v] = stamp;
            if (match_v[(size_t)v] < 0 || self(self, match_v[(size_t)v])) {
                match_v[(size_t)v] = u; match_k[(size_t)u] = v; return true;
            }
        }
        return false;
    };
    std::vector<int> out((size_t)N, 0), vcnt(N_VALS, 0);
    for (int i = 0; i < n_match; ++i) {
        stamp++;
        if (dfs(dfs, i)) { out[(size_t)i] = match_k[(size_t)i]; vcnt[(size_t)out[(size_t)i]]++; }
        else {
            int best_v = adj[(size_t)i][0];
            for (int v : adj[(size_t)i]) if (vcnt[(size_t)v] < vcnt[(size_t)best_v]) best_v = v;
            out[(size_t)i] = best_v; vcnt[(size_t)best_v]++;
        }
    }
    return out;
}

static int pick_alt_value(int k, int old_v, bool heldout_only, std::mt19937_64 &rng) {
    const auto &ht = heldout_table();
    int cnt = heldout_only ? 16 : 48;
    const int *lst = heldout_only ? ht.ho_vals[k] : ht.tr_vals[k];
    int idx = (int)(rng() % (uint64_t)cnt);
    if (lst[idx] == old_v) idx = (idx + 1) % cnt;
    return lst[idx];
}

struct Episode {
    std::vector<int> tokens, targets, q_pos, q_tgt_val;
    std::vector<uint8_t> stored_vals;
};

static Episode gen_train_episode(const std::vector<uint16_t> &book, int n_pass, int n_upd,
                                 int gap1, int gap2, std::mt19937_64 &rng,
                                 int act_k = N_KEYS, int act_v = N_VALS) {
    Episode ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    auto keys = sample_keys(n_pass, rng, act_k);
    auto vals = assign_unique_values(keys, false, rng, act_v);
    for (int i = 0; i < n_pass; ++i) { push(OP_WRITE, -1); push(KEY_BASE + keys[(size_t)i], -1); push(VAL_BASE + vals[(size_t)i], -1); }
    int tot_gap = std::max(0, gap1 + gap2);
    size_t st = rng() % (book.size() - (size_t)(tot_gap + 16));
    for (int i = 0; i < gap1; ++i) push((int)(book[st + (size_t)i] % N_BOOK), -1);
    if (n_upd > 0) {
        std::vector<int> idx(n_pass); std::iota(idx.begin(), idx.end(), 0); std::shuffle(idx.begin(), idx.end(), rng);
        int nu = std::min(n_upd, n_pass);
        for (int u = 0; u < nu; ++u) {
            int id = idx[(size_t)u];
            vals[(size_t)id] = pick_alt_value(keys[(size_t)id], vals[(size_t)id], false, rng);
            push(OP_UPDATE, -1); push(KEY_BASE + keys[(size_t)id], -1); push(VAL_BASE + vals[(size_t)id], -1);
        }
    }
    for (int i = 0; i < gap2; ++i) push((int)(book[st + (size_t)gap1 + (size_t)i] % N_BOOK), -1);
    std::vector<int> qidx(n_pass); std::iota(qidx.begin(), qidx.end(), 0); std::shuffle(qidx.begin(), qidx.end(), rng);
    for (int id : qidx) {
        push(OP_QUERY, -1);
        ep.q_pos.push_back((int)ep.tokens.size());
        ep.q_tgt_val.push_back(vals[(size_t)id]);
        push(KEY_BASE + keys[(size_t)id], VAL_BASE + vals[(size_t)id]);
    }
    return ep;
}

static Episode gen_eval_episode(const std::vector<uint16_t> &book, int n_pass, int gap,
                                bool c3b_overlap, std::mt19937_64 &rng) {
    Episode ep; ep.stored_vals.assign(N_VALS, 0);
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    std::vector<int> keys, vals;
    if (!c3b_overlap) {
        keys = sample_keys(n_pass, rng, N_KEYS);
        vals = assign_unique_values(keys, true, rng, N_VALS);
    } else {
        std::vector<int> v_ord(N_VALS); std::iota(v_ord.begin(), v_ord.end(), 0); std::shuffle(v_ord.begin(), v_ord.end(), rng);
        std::vector<uint8_t> kused(N_KEYS, 0);
        int groups = 0, target_groups = n_pass / 4;
        for (int sv : v_ord) {
            if (groups >= target_groups) break;
            std::vector<int> cands;
            for (int k = 0; k < N_KEYS; ++k) if (!kused[(size_t)k] && is_heldout_pair(k, sv)) cands.push_back(k);
            if ((int)cands.size() < 4) continue;
            std::shuffle(cands.begin(), cands.end(), rng);
            for (int j = 0; j < 4; ++j) { kused[(size_t)cands[(size_t)j]] = 1; keys.push_back(cands[(size_t)j]); vals.push_back(sv); }
            groups++;
        }
        assert((int)keys.size() == n_pass);
    }
    for (int i = 0; i < n_pass; ++i) {
        push(OP_WRITE, -1); push(KEY_BASE + keys[(size_t)i], -1); push(VAL_BASE + vals[(size_t)i], -1);
        ep.stored_vals[(size_t)vals[(size_t)i]] = 1;
    }
    size_t st = rng() % (book.size() - (size_t)(gap + 16));
    for (int i = 0; i < gap; ++i) push((int)(book[st + (size_t)i] % N_BOOK), -1);
    std::vector<int> qidx(n_pass); std::iota(qidx.begin(), qidx.end(), 0); std::shuffle(qidx.begin(), qidx.end(), rng);
    for (int id : qidx) {
        push(OP_QUERY, -1);
        ep.q_pos.push_back((int)ep.tokens.size());
        ep.q_tgt_val.push_back(vals[(size_t)id]);
        push(KEY_BASE + keys[(size_t)id], VAL_BASE + vals[(size_t)id]);
    }
    return ep;
}

struct EvalResult { double acc_pct, cf_pct; };

static EvalResult eval_cond(P8v2Model *m, const std::vector<uint16_t> &test_toks,
                            int n_pass, int gap, bool c3b, int n_eps, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<f32> logits((size_t)MAX_EP_LEN * NV_VOCAB);
    int tot = 0, ok = 0, cf = 0;
    for (int e = 0; e < n_eps; ++e) {
        Episode ep = gen_eval_episode(test_toks, n_pass, gap, c3b, rng);
        int L = (int)ep.tokens.size();
        p8v2_forward(m, ep.tokens.data(), nullptr, L, logits.data());
        for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) {
            const f32 *row = logits.data() + (size_t)ep.q_pos[qi] * NV_VOCAB;
            int pred = 0; f32 bv = row[0];
            for (int v = 1; v < NV_VOCAB; ++v) if (row[v] > bv) { bv = row[v]; pred = v; }
            tot++;
            if (pred == VAL_BASE + ep.q_tgt_val[qi]) ok++;
            else if (pred >= VAL_BASE && pred < VAL_BASE + N_VALS) {
                int pv = pred - VAL_BASE;
                if (ep.stored_vals[(size_t)pv] && pv != ep.q_tgt_val[qi]) cf++;
            }
        }
    }
    return { 100.0 * ok / std::max(1, tot), 100.0 * cf / std::max(1, tot) };
}

static float cosine_lr(int step, int total_steps) {
    int warmup = std::max(1, (total_steps * 6) / 100);
    float lr_max = 1.5e-3f, lr_min = 0.15f * lr_max;
    if (step < warmup) return lr_max * (float)(step + 1) / (float)warmup;
    float p = std::min(1.0f, (float)(step - warmup) / (float)std::max(1, total_steps - warmup));
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

int main(int argc, char **argv) {
    std::string var_name = "combo_a_swiglu";
    int seed = 7, n_steps = 3000, n_eval_eps = 24;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var_name = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--eval-eps" && i + 1 < argc) n_eval_eps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    P8v2Variant v;
    if (!p8v2_variant_from_name(var_name.c_str(), &v)) {
        std::fprintf(stderr, "ERROR: unknown variant '%s'\n", var_name.c_str());
        return 1;
    }
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) return 1;

    P8v2Model m;
    p8v2_model_init(&m, p8v2_cfg_passcode(v), 40000ULL + (uint64_t)seed * 137ULL, 1);

    auto t0 = std::chrono::steady_clock::now();
    double loss_acc = 0.0; int loss_cnt = 0, loss_win = std::max(1, std::min(50, n_steps));
    for (int step = 0; step < n_steps; ++step) {
        std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL + (uint64_t)step * 1000003ULL);
        double frac = (double)step / (double)std::max(1, n_steps);
        int B = (frac < 0.52) ? 8 : ((frac < 0.70) ? 6 : 4);
        p8v2_model_zero_grad(&m);
        double step_loss = 0.0;
        for (int b = 0; b < B; ++b) {
            int n_p = 2, n_u = 0, tot_gap = 0, act_k = N_KEYS, act_v = N_VALS;
            if (frac < 0.20)      { act_k = 16; act_v = 16; n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5); }
            else if (frac < 0.38) { n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5); }
            else if (frac < 0.52) { n_p = 4; n_u = 1; tot_gap = (int)(rng() % 17); }
            else if (frac < 0.70) { n_p = 2 + (int)(rng() % 15); n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4); tot_gap = 8 + (int)(rng() % 89); }
            else {
                n_p = 4 + (int)(rng() % 29); n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                tot_gap = 16 + (int)(rng() % 177);
                int fixed = 5 * n_p + 3 * n_u;
                if (fixed + tot_gap > MAX_EP_LEN - 16) tot_gap = std::max(0, MAX_EP_LEN - 16 - fixed);
            }
            int g1 = (n_u > 0) ? (tot_gap / 2) : tot_gap;
            Episode ep = gen_train_episode(train_toks, n_p, n_u, g1, tot_gap - g1, rng, act_k, act_v);
            step_loss += p8v2_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
        p8v2_adamw_step(&m, cosine_lr(step, n_steps), 1e-4f, 1.0f);
        step_loss /= (double)B;
        if (step >= n_steps - loss_win) { loss_acc += step_loss; loss_cnt++; }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EvalResult r32  = eval_cond(&m, test_toks, 32, 64, false, n_eval_eps, 900101ULL + (uint64_t)seed * 31ULL);
    EvalResult r64  = eval_cond(&m, test_toks, 64, 64, false, n_eval_eps, 900203ULL + (uint64_t)seed * 31ULL);
    EvalResult rc3b = eval_cond(&m, test_toks, 64, 64, true,  n_eval_eps, 900307ULL + (uint64_t)seed * 31ULL);

    if (!no_header) std::printf("variant,seed,params,norm_params,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop\n");
    std::printf("%s,%d,%zu,%zu,%.2f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%+.2f\n",
                p8v2_variant_name(v), seed, m.n_params, m.norm_params_total, secs,
                loss_acc / std::max(1, loss_cnt), r32.acc_pct, r32.cf_pct, r64.acc_pct, r64.cf_pct,
                rc3b.acc_pct, rc3b.cf_pct, rc3b.acc_pct - r64.acc_pct);
    p8v2_model_free(&m);
    return 0;
}
