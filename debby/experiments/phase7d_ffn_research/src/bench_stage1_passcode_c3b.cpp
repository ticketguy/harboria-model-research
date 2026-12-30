#include "p7d_ffn.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/* =========================================================================
 *  PHASE 7D STAGE 1: PASSCODE LINEAR-READOUT DENOISING & C3b OVERLAP TEST
 *  Directly tests Q-FFN-1 (Denoising vs. World Knowledge) & Q-FFN-5 (C3b
 *  Shared-Value Overlap) from 14_khl_native_ffn_research_foundation.md.
 *
 *  Reuses exact Phase 7B vocabulary & held-out split (V=260, D=64, H=4 [d=16],
 *  L=2, ~126,254 matched params):
 *    - 0..63   : book distractor tokens
 *    - 64..191 : 128 keys
 *    - 192..255: 64 values (25% full-rank pseudorandom held-out pairs/key)
 *    - 256..259: OP_WRITE, OP_UPDATE, OP_QUERY, OP_RESERVED
 *
 *  Evaluates strictly on disjoint held-out (key, value) pairs:
 *    (a) N=32 disjoint recall
 *    (b) N=64 crowded disjoint recall
 *    (c) C3b shared-value overlap (16 groups x 4 unique keys sharing 1 value)
 * ========================================================================= */

static constexpr int NV_VOCAB    = 260;
static constexpr int N_BOOK      = 64;
static constexpr int KEY_BASE    = 64;
static constexpr int N_KEYS      = 128;
static constexpr int VAL_BASE    = 192;
static constexpr int N_VALS      = 64;
static constexpr int OP_WRITE    = 256;
static constexpr int OP_UPDATE   = 257;
static constexpr int OP_QUERY    = 258;

static constexpr int D_MOD       = 64;
static constexpr int H_MOD       = 4;
static constexpr int N_LAYERS    = 2;
static constexpr int MAX_EP_LEN  = 544;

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

static const HeldoutTable &heldout_table() {
    static const HeldoutTable tbl;
    return tbl;
}

static inline bool is_heldout_pair(int k, int v) {
    return heldout_table().mask[k][v] != 0;
}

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
            out[(size_t)i] = ch;
            used[(size_t)ch] = 1;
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
    std::vector<int> tokens;
    std::vector<int> targets;
    std::vector<int> q_pos;
    std::vector<int> q_tgt_val;
    std::vector<uint8_t> stored_vals;
};

static Episode gen_train_episode(const std::vector<uint16_t> &book, int n_pass, int n_upd,
                                 int gap1, int gap2, std::mt19937_64 &rng,
                                 int act_k = N_KEYS, int act_v = N_VALS) {
    Episode ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    auto keys = sample_keys(n_pass, rng, act_k);
    auto vals = assign_unique_values(keys, false, rng, act_v);
    for (int i = 0; i < n_pass; ++i) {
        push(OP_WRITE, -1); push(KEY_BASE + keys[(size_t)i], -1); push(VAL_BASE + vals[(size_t)i], -1);
    }
    int tot_gap = std::max(0, gap1 + gap2);
    size_t st = rng() % (book.size() - (size_t)(tot_gap + 16));
    for (int i = 0; i < gap1; ++i) push((int)(book[st + (size_t)i] % N_BOOK), -1);

    if (n_upd > 0) {
        std::vector<int> idx(n_pass);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        int nu = std::min(n_upd, n_pass);
        for (int u = 0; u < nu; ++u) {
            int id = idx[(size_t)u];
            vals[(size_t)id] = pick_alt_value(keys[(size_t)id], vals[(size_t)id], false, rng);
            push(OP_UPDATE, -1); push(KEY_BASE + keys[(size_t)id], -1); push(VAL_BASE + vals[(size_t)id], -1);
        }
    }
    for (int i = 0; i < gap2; ++i) push((int)(book[st + (size_t)gap1 + (size_t)i] % N_BOOK), -1);

    std::vector<int> qidx(n_pass);
    std::iota(qidx.begin(), qidx.end(), 0);
    std::shuffle(qidx.begin(), qidx.end(), rng);
    for (int id : qidx) {
        push(OP_QUERY, -1);
        ep.q_pos.push_back((int)ep.tokens.size());
        ep.q_tgt_val.push_back(vals[(size_t)id]);
        push(KEY_BASE + keys[(size_t)id], VAL_BASE + vals[(size_t)id]);
    }
    return ep;
}

/* Held-out eval episodes:
 * c3b_overlap=false -> N unique keys -> N unique held-out values + 64 book distractors
 * c3b_overlap=true  -> 16 groups of 4 unique keys sharing 1 identical held-out value (N=64) */
static Episode gen_eval_episode(const std::vector<uint16_t> &book, int n_pass, int gap,
                                bool c3b_overlap, std::mt19937_64 &rng) {
    Episode ep;
    ep.stored_vals.assign(N_VALS, 0);
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    std::vector<int> keys, vals;

    if (!c3b_overlap) {
        keys = sample_keys(n_pass, rng, N_KEYS);
        vals = assign_unique_values(keys, true, rng, N_VALS);
    } else {
        /* Exact Phase 7B C3b: 16 groups of 4 unique keys sharing identical held-out value */
        std::vector<int> v_ord(N_VALS);
        std::iota(v_ord.begin(), v_ord.end(), 0);
        std::shuffle(v_ord.begin(), v_ord.end(), rng);
        std::vector<uint8_t> kused(N_KEYS, 0);
        int groups = 0, target_groups = n_pass / 4;
        for (int sv : v_ord) {
            if (groups >= target_groups) break;
            std::vector<int> cands;
            for (int k = 0; k < N_KEYS; ++k)
                if (!kused[(size_t)k] && is_heldout_pair(k, sv)) cands.push_back(k);
            if ((int)cands.size() < 4) continue;
            std::shuffle(cands.begin(), cands.end(), rng);
            for (int j = 0; j < 4; ++j) {
                int kk = cands[(size_t)j];
                kused[(size_t)kk] = 1;
                keys.push_back(kk);
                vals.push_back(sv);
            }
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

    std::vector<int> qidx(n_pass);
    std::iota(qidx.begin(), qidx.end(), 0);
    std::shuffle(qidx.begin(), qidx.end(), rng);
    for (int id : qidx) {
        push(OP_QUERY, -1);
        ep.q_pos.push_back((int)ep.tokens.size());
        ep.q_tgt_val.push_back(vals[(size_t)id]);
        push(KEY_BASE + keys[(size_t)id], VAL_BASE + vals[(size_t)id]);
    }
    return ep;
}

struct EvalResult { double acc_pct, cf_pct; };

static EvalResult eval_condition(P7dModel *m, const std::vector<uint16_t> &test_toks,
                                 int n_pass, int gap, bool c3b_overlap, int n_eps, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<f32> logits((size_t)MAX_EP_LEN * NV_VOCAB);
    int tot = 0, ok = 0, cf = 0;
    for (int e = 0; e < n_eps; ++e) {
        Episode ep = gen_eval_episode(test_toks, n_pass, gap, c3b_overlap, rng);
        int L = (int)ep.tokens.size();
        assert(L <= m->cfg.max_L);
        p7d_forward(m, ep.tokens.data(), nullptr, L, logits.data());
        for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) {
            int pos = ep.q_pos[qi];
            int tgt_v = ep.q_tgt_val[qi];
            const f32 *row = logits.data() + (size_t)pos * NV_VOCAB;
            int pred = 0;
            f32 bv = row[0];
            for (int v = 1; v < NV_VOCAB; ++v) if (row[v] > bv) { bv = row[v]; pred = v; }
            tot++;
            if (pred == VAL_BASE + tgt_v) {
                ok++;
            } else if (pred >= VAL_BASE && pred < VAL_BASE + N_VALS) {
                int pv = pred - VAL_BASE;
                if (ep.stored_vals[(size_t)pv] && pv != tgt_v) cf++;
            }
        }
    }
    return { 100.0 * ok / std::max(1, tot), 100.0 * cf / std::max(1, tot) };
}

static float cosine_lr(int step, int total_steps) {
    int warmup = std::max(1, (total_steps * 6) / 100);
    float lr_max = 1.5e-3f, lr_min = 0.15f * lr_max;
    if (step < warmup) return lr_max * (float)(step + 1) / (float)warmup;
    float p = (float)(step - warmup) / (float)std::max(1, total_steps - warmup);
    if (p > 1.0f) p = 1.0f;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

static bool file_needs_header(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "r");
    if (!f) return true;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fclose(f);
    return sz <= 0;
}

static int print_param_table() {
    P7dModelConfig anchor = { P7D_SEQ_KHL_V3, p7d_ffn_config_passcode(P7D_FFN_SWIGLU, D_MOD, H_MOD),
                              NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };
    size_t anchor_tot = p7d_count_params(anchor);
    size_t anchor_ffn = p7d_ffn_param_count(anchor.ffn);

    std::printf("============================================================================================================\n");
    std::printf("  PHASE 7D PASSCODE / C3b PARAMETER TABLE (126K Scale: V=%d, D=%d, H=%d [d=%d], L=%d)\n",
                NV_VOCAB, D_MOD, H_MOD, D_MOD / H_MOD, N_LAYERS);
    std::printf("  Anchor A (SwiGLU D_ff=128): FFN/layer = %zu | Total Model = %zu | Criterion: +/-1.50%%\n",
                anchor_ffn, anchor_tot);
    std::printf("============================================================================================================\n");
    std::printf("%-28s | %-17s | %10s | %11s | %8s | %s\n",
                "FFN Variant", "Group", "FFN/Layer", "TotalModel", "Delta%", "Status");
    std::printf("-----------------------------+-------------------+------------+-------------+----------+-------\n");

    int all_ok = 1;
    for (int i = 0; i < P7D_FFN_COUNT; ++i) {
        P7dFfnType t = static_cast<P7dFfnType>(i);
        P7dFfnConfig fcfg = p7d_ffn_config_passcode(t, D_MOD, H_MOD);
        P7dModelConfig mcfg = { P7D_SEQ_KHL_V3, fcfg, NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };
        size_t fp = p7d_ffn_param_count(fcfg);
        size_t tp = p7d_count_params(mcfg);
        double pct = 100.0 * ((double)tp - (double)anchor_tot) / (double)anchor_tot;
        bool ok = (std::fabs(pct) <= 1.50);
        if (!ok) all_ok = 0;
        std::printf("%-28s | %-17s | %10zu | %11zu | %+7.2f%% | %s\n",
                    p7d_ffn_name(t), p7d_ffn_group(t), fp, tp, pct, ok ? "PASS" : "FAIL");
    }

    std::printf("\n  Stage 0 Passcode SwiGLU Width Ablation (KHL-v3 vs RoPE, L=%d):\n", N_LAYERS);
    const int pcts[4] = { 100, 50, 25, 0 };
    for (int k = 0; k < 4; ++k) {
        P7dFfnConfig fk = p7d_ffn_config_passcode(P7D_FFN_SWIGLU, D_MOD, H_MOD); fk.M = (128 * pcts[k]) / 100;
        P7dFfnConfig fr = p7d_ffn_config_passcode(P7D_FFN_SWIGLU, D_MOD, H_MOD); fr.M = (156 * pcts[k]) / 100;
        P7dModelConfig mk = { P7D_SEQ_KHL_V3, fk, NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };
        P7dModelConfig mr = { P7D_SEQ_ROPE,   fr, NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };
        std::printf("    Width=%3d%% | KHL-v3 (D_ff=%3d): %6zu params | RoPE (D_ff=%3d): %6zu params\n",
                    pcts[k], fk.M, p7d_count_params(mk), fr.M, p7d_count_params(mr));
    }
    return all_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    std::string ffn_arg = "swiglu";
    std::string arch_arg = "khl";
    std::string out_csv = "";
    int width_pct = 100;
    int seed = 1;
    int n_steps = 3600;
    int n_eval_eps = 24;
    double trop_tau = -1.0;
    bool check_params = false;
    bool no_header = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ffn" && i + 1 < argc) ffn_arg = argv[++i];
        else if (a == "--arch" && i + 1 < argc) arch_arg = argv[++i];
        else if ((a == "--width" || a == "--scale-pct") && i + 1 < argc) width_pct = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--eval-eps" && i + 1 < argc) n_eval_eps = std::atoi(argv[++i]);
        else if (a == "--trop-tau" && i + 1 < argc) trop_tau = std::atof(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--check-params") check_params = true;
        else if (a == "--no-header") no_header = true;
        else if (a == "--smoke") { n_steps = 2; n_eval_eps = 2; }
    }

    if (check_params) return print_param_table();

    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files in ../phase3_scale/data/\n");
        return 1;
    }

    P7dSeqArch seq_arch = (arch_arg == "rope") ? P7D_SEQ_ROPE : P7D_SEQ_KHL_V3;

    std::vector<P7dFfnType> targets;
    if (ffn_arg == "all") {
        for (int i = 0; i < P7D_FFN_COUNT; ++i) targets.push_back(static_cast<P7dFfnType>(i));
    } else if (ffn_arg == "anchors") {
        targets = { P7D_FFN_SWIGLU, P7D_FFN_SLOANE_GIVENS_CRF };
    } else if (ffn_arg == "wave1a") {
        for (int i = P7D_FFN_F1_SPARSE_HOPFIELD; i <= P7D_FFN_F5_POLAR_HOUSEHOLDER; ++i)
            targets.push_back(static_cast<P7dFfnType>(i));
    } else if (ffn_arg == "wave1b") {
        for (int i = P7D_FFN_F6_WAVELET_SHRINK; i <= P7D_FFN_F11_CLIFFORD_CL3; ++i)
            targets.push_back(static_cast<P7dFfnType>(i));
    } else {
        P7dFfnType parsed;
        if (!p7d_ffn_from_name(ffn_arg.c_str(), &parsed)) {
            std::fprintf(stderr, "ERROR: Unknown --ffn '%s'\n", ffn_arg.c_str());
            return 1;
        }
        targets.push_back(parsed);
    }

    P7dModelConfig anchor_cfg = { P7D_SEQ_KHL_V3, p7d_ffn_config_passcode(P7D_FFN_SWIGLU, D_MOD, H_MOD),
                                  NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };
    size_t anchor_params = p7d_count_params(anchor_cfg);

    const char *csv_hdr = "arch,ffn,group,width_pct,seed,params,param_delta_pct,steps,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop,ffn_ms_per_step";
    FILE *fp = nullptr;
    if (!out_csv.empty()) {
        fs::path p(out_csv);
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
        bool need_h = file_needs_header(out_csv);
        fp = std::fopen(out_csv.c_str(), "a");
        if (!fp) { std::fprintf(stderr, "ERROR: cannot open %s\n", out_csv.c_str()); return 1; }
        if (need_h) { std::fprintf(fp, "%s\n", csv_hdr); std::fflush(fp); }
    }
    if (!no_header) {
        std::printf("%s\n", csv_hdr);
        std::fflush(stdout);
    }

    for (P7dFfnType ft : targets) {
        P7dFfnConfig fcfg = p7d_ffn_config_passcode(ft, D_MOD, H_MOD);
        if (ft == P7D_FFN_SWIGLU) {
            int base_dff = (seq_arch == P7D_SEQ_ROPE) ? 156 : 128;
            fcfg.M = (base_dff * width_pct) / 100;
        } else if (width_pct != 100) {
            fcfg = p7d_ffn_scale_config(fcfg, width_pct);
        }
        if (ft == P7D_FFN_F10_TROPICAL_POLY && trop_tau >= 0.0) fcfg.tau = trop_tau;
        P7dModelConfig cfg = { seq_arch, fcfg, NV_VOCAB, D_MOD, H_MOD, N_LAYERS, MAX_EP_LEN };

        P7dModel m;
        p7d_model_init(&m, cfg, 40000ULL + (uint64_t)seed * 137ULL + (uint64_t)ft * 19ULL, 1);
        p7d_model_reset_timers(&m);

        auto t0 = std::chrono::steady_clock::now();
        double last_loss = 0.0;
        int loss_win = std::max(1, std::min(50, n_steps));
        double loss_acc = 0.0;
        int loss_cnt = 0;

        for (int step = 0; step < n_steps; ++step) {
            std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL + (uint64_t)step * 1000003ULL);
            double frac = (double)step / (double)std::max(1, n_steps);
            int B = (frac < 0.52) ? 8 : ((frac < 0.70) ? 6 : 4);

            p7d_model_zero_grad(&m);
            double step_loss = 0.0;
            for (int b = 0; b < B; ++b) {
                int n_p = 2, n_u = 0, tot_gap = 0, act_k = N_KEYS, act_v = N_VALS;
                if (frac < 0.20) {
                    /* Stage A: 16x16 2p induction bootstrap */
                    act_k = 16; act_v = 16; n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5);
                } else if (frac < 0.38) {
                    /* Stage B: unlock all 128 keys & 64 values */
                    n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5);
                } else if (frac < 0.52) {
                    /* Stage C: introduce OP_UPDATE + short distractors */
                    n_p = 4; n_u = 1; tot_gap = (int)(rng() % 17);
                } else if (frac < 0.70) {
                    /* Stage D: smooth density & distance ramp up to N=16 */
                    n_p = 2 + (int)(rng() % 15);
                    n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                    tot_gap = 8 + (int)(rng() % 89);
                } else {
                    /* Stage E: crowded curriculum up to N=32 facts */
                    n_p = 4 + (int)(rng() % 29); /* 4..32 */
                    n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                    tot_gap = 16 + (int)(rng() % 177); /* 16..192 */
                    int fixed = 5 * n_p + 3 * n_u;
                    if (fixed + tot_gap > MAX_EP_LEN - 16)
                        tot_gap = std::max(0, MAX_EP_LEN - 16 - fixed);
                }
                int g1 = (n_u > 0) ? (tot_gap / 2) : tot_gap;
                int g2 = tot_gap - g1;
                Episode ep = gen_train_episode(train_toks, n_p, n_u, g1, g2, rng, act_k, act_v);
                step_loss += p7d_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
            p7d_adamw_step(&m, cosine_lr(step, n_steps), 1e-4f, 1.0f);
            step_loss /= (double)B;
            if (step >= n_steps - loss_win) { loss_acc += step_loss; loss_cnt++; }
        }
        last_loss = loss_acc / std::max(1, loss_cnt);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double ffn_ms_step = (n_steps > 0) ? (1000.0 * (m.ffn_fwd_sec + m.ffn_bwd_sec) / (double)n_steps) : 0.0;
        double pdelta = 100.0 * ((double)m.n_params - (double)anchor_params) / (double)anchor_params;

        /* Strictly held-out evaluations: N=32 disjoint, N=64 crowded, C3b shared-value overlap */
        EvalResult r32  = eval_condition(&m, test_toks, 32, 64, false, n_eval_eps, 900101ULL + (uint64_t)seed * 31ULL);
        EvalResult r64  = eval_condition(&m, test_toks, 64, 64, false, n_eval_eps, 900203ULL + (uint64_t)seed * 31ULL);
        EvalResult rc3b = eval_condition(&m, test_toks, 64, 64, true,  n_eval_eps, 900307ULL + (uint64_t)seed * 31ULL);
        double c3b_drop = rc3b.acc_pct - r64.acc_pct;

        char row[1024];
        std::snprintf(row, sizeof(row),
            "%s,%s,%s,%d,%d,%zu,%+.2f,%d,%.3f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%+.2f,%.3f",
            (seq_arch == P7D_SEQ_ROPE) ? "rope" : "khl_v3",
            p7d_ffn_cli_name(ft), p7d_ffn_group(ft),
            width_pct,
            seed, m.n_params, pdelta, n_steps, secs, last_loss,
            r32.acc_pct, r32.cf_pct, r64.acc_pct, r64.cf_pct,
            rc3b.acc_pct, rc3b.cf_pct, c3b_drop, ffn_ms_step);
        std::printf("%s\n", row);
        std::fflush(stdout);
        if (fp) { std::fprintf(fp, "%s\n", row); std::fflush(fp); }
        p7d_model_free(&m);
    }

    if (fp) std::fclose(fp);
    return 0;
}
