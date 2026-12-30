#include "p8b_blocks.h"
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

/* =========================================================================
 *  PHASE 8B MEMORY STRESS SUITE (126K scale, V=260, D=64, H=4, L=2)
 *  Evaluates strictly on held-out (key, val) pairs across:
 *    1) N=32 disjoint recall
 *    2) N=64 crowded disjoint recall
 *    3) C3b shared-value overlap (16 groups x 4 keys sharing 1 value)
 *    4) C4b UNFLAGGED overwrite (second OP_WRITE overwrites existing key
 *       WITHOUT explicit OP_UPDATE token! Tests surprise write gating B3!)
 * ========================================================================= */

static constexpr int NV_VOCAB   = 260;
static constexpr int N_BOOK     = 64;
static constexpr int KEY_BASE   = 64;
static constexpr int N_KEYS     = 128;
static constexpr int VAL_BASE   = 192;
static constexpr int N_VALS     = 64;
static constexpr int OP_WRITE   = 256;
static constexpr int OP_UPDATE  = 257;
static constexpr int OP_QUERY   = 258;
static constexpr int D_MOD      = 64;
static constexpr int H_MOD      = 4;
static constexpr int N_LAYERS   = 2;
static constexpr int MAX_EP_LEN = 544;

static inline uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct SplitMask {
    uint8_t ho[N_KEYS][N_VALS];
    SplitMask() {
        for (int k = 0; k < N_KEYS; ++k) {
            std::vector<int> vals(N_VALS); std::iota(vals.begin(), vals.end(), 0);
            uint64_t s = 0x51A7C0DEULL + (uint64_t)k * 9973ULL;
            for (int i = N_VALS - 1; i > 0; --i) { int j = (int)(splitmix64(s) % (uint64_t)(i + 1)); std::swap(vals[i], vals[j]); }
            for (int i = 0; i < N_VALS; ++i) ho[k][vals[i]] = (i < 16) ? 1 : 0;
        }
    }
    int pick(int k, bool want_ho, std::mt19937_64 &rng, int max_v = N_VALS, int forbid = -1) const {
        int c[N_VALS], n = 0;
        for (int v = 0; v < max_v; ++v) if ((bool)ho[k][v] == want_ho && v != forbid) c[n++] = v;
        if (!n) return (int)(rng() % (uint64_t)max_v);
        return c[rng() % (uint64_t)n];
    }
};
static const SplitMask SPLIT;

struct Ep { std::vector<int> tok, tgt, qp, qt, old_v; };

static Ep gen_ep(const std::vector<uint16_t> &bt, int n_p, int n_u, int g1, int g2,
                 std::mt19937_64 &rng, bool eval_ho, bool c3b, bool c4b_unflagged,
                 int act_k = N_KEYS, int act_v = N_VALS) {
    Ep ep; auto push = [&](int t, int g) { ep.tok.push_back(t); ep.tgt.push_back(g); };
    std::vector<int> keys(act_k); std::iota(keys.begin(), keys.end(), 0);
    std::shuffle(keys.begin(), keys.end(), rng);
    std::vector<int> vals(n_p), init_v(n_p);
    if (c3b) {
        int n_grp = std::max(1, n_p / 4);
        std::vector<int> vpool(act_v); std::iota(vpool.begin(), vpool.end(), 0);
        std::shuffle(vpool.begin(), vpool.end(), rng);
        for (int i = 0; i < n_p; ++i) vals[i] = vpool[i % n_grp];
    } else {
        for (int i = 0; i < n_p; ++i) vals[i] = SPLIT.pick(keys[i], eval_ho, rng, act_v);
    }
    init_v = vals;
    std::uniform_int_distribution<size_t> pos(0, bt.size() - 8);
    for (int i = 0; i < n_p; ++i) { push(OP_WRITE, -1); push(KEY_BASE + keys[i], -1); push(VAL_BASE + vals[i], -1); }
    size_t p1 = pos(rng);
    for (int i = 0; i < g1; ++i) push((int)(bt[(p1 + i) % bt.size()] % N_BOOK), -1);
    std::vector<int> upd_idx(n_p); std::iota(upd_idx.begin(), upd_idx.end(), 0);
    std::shuffle(upd_idx.begin(), upd_idx.end(), rng);
    int op_u = c4b_unflagged ? OP_WRITE : OP_UPDATE;
    for (int u = 0; u < n_u; ++u) {
        int idx = upd_idx[u];
        int nv = SPLIT.pick(keys[idx], eval_ho, rng, act_v, vals[idx]);
        vals[idx] = nv;
        push(op_u, -1); push(KEY_BASE + keys[idx], -1); push(VAL_BASE + nv, -1);
    }
    size_t p2 = pos(rng);
    for (int i = 0; i < g2; ++i) push((int)(bt[(p2 + i) % bt.size()] % N_BOOK), -1);
    std::vector<int> qord(n_p); std::iota(qord.begin(), qord.end(), 0);
    std::shuffle(qord.begin(), qord.end(), rng);
    int nq = c4b_unflagged ? n_u : n_p;
    for (int qi = 0; qi < nq; ++qi) {
        int idx = c4b_unflagged ? upd_idx[qi] : qord[qi];
        push(OP_QUERY, -1);
        ep.qp.push_back((int)ep.tok.size());
        ep.qt.push_back(VAL_BASE + vals[idx]);
        ep.old_v.push_back(VAL_BASE + init_v[idx]);
        push(KEY_BASE + keys[idx], VAL_BASE + vals[idx]);
    }
    return ep;
}

static float cosine_lr(int st, int tot, float lrm = 1.5e-3f) {
    int wu = std::max(1, tot / 10);
    if (st < wu) return lrm * (float)(st + 1) / (float)wu;
    double p = (double)(st - wu) / std::max(1, tot - wu);
    return (0.05f * lrm) + 0.5f * (0.95f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

struct Res { double acc, stale; };
static Res eval_cond(P8bModel *m, const std::vector<uint16_t> &bt, int n_p, int n_u, int gap,
                     bool c3b, bool c4b, int n_ep, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int ok = 0, st = 0, tot = 0;
    std::vector<f32> lg((size_t)MAX_EP_LEN * NV_VOCAB);
    for (int e = 0; e < n_ep; ++e) {
        Ep ep = gen_ep(bt, n_p, n_u, n_u ? gap / 2 : gap, n_u ? gap - gap / 2 : 0, rng, true, c3b, c4b);
        int L = (int)ep.tok.size();
        p8b_forward(m, ep.tok.data(), nullptr, L, lg.data());
        for (size_t q = 0; q < ep.qp.size(); ++q) {
            const f32 *row = lg.data() + (size_t)ep.qp[q] * NV_VOCAB;
            int bi = VAL_BASE; f32 bv = row[VAL_BASE];
            for (int v = VAL_BASE + 1; v < VAL_BASE + N_VALS; ++v) if (row[v] > bv) { bv = row[v]; bi = v; }
            if (bi == ep.qt[q]) ok++;
            else if (c4b && bi == ep.old_v[q]) st++;
            tot++;
        }
    }
    return { 100.0 * ok / std::max(1, tot), 100.0 * st / std::max(1, tot) };
}

static P8bModelConfig make_pc_cfg(const std::string &var, P7dFfnType nft) {
    P7dFfnConfig f = p7d_ffn_config_passcode(nft, D_MOD, H_MOD);
    if (var == "rope_base") {
        f = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 0, 156, 0,0,0,0,0.0 };
        return { P8B_ROPE_BASE, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 0, 0 };
    }
    if (var == "khl_v3_base") {
        f = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 12, 128, 0,0,0,0,0.0 };
        return { P8B_KHL_V3_BASE, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 0, 0 };
    }
    if (var == "b1_consolidated_lean") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B1_UNIFIED_NOFFN, none, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    if (var == "b4_consolidated_surp") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B4_CONSOLIDATED_SURP, none, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    if (var == "b1_unified_noffn") {
        P7dFfnConfig none = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 0, 0, 0,0,0,0,0.0 };
        return { P8B_B1_UNIFIED_NOFFN, none, NV_VOCAB, D_MOD, H_MOD, 29, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    if (var == "b2_swiglu") {
        f = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 12, 128, 0,0,0,0,0.0 };
        return { P8B_B2_NATIVE_V4, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    if (var == "b2_native") {
        if (nft == P7D_FFN_SWIGLU) f.M = 128;
        return { P8B_B2_NATIVE_V4, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    if (var == "b2_native_50") {
        if (nft == P7D_FFN_SWIGLU) f.M = 128;
        f = p7d_ffn_scale_config(f, 50);
        return { P8B_B2_NATIVE_V4, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
    }
    f = { P7D_FFN_SWIGLU, D_MOD, H_MOD, 12, 117, 0,0,0,0,0.0 };
    return { P8B_B3_SURPRISE_ROUTED, f, NV_VOCAB, D_MOD, H_MOD, 16, N_LAYERS, MAX_EP_LEN, 1, 1 };
}

int main(int argc, char **argv) {
    std::string var = "khl_v3_base", native_ffn = "swiglu";
    int seed = 1, n_steps = 3000, n_eval_ep = 20;
    bool no_header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var = argv[++i];
        else if (a == "--native-ffn" && i + 1 < argc) native_ffn = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
    }
    P7dFfnType nft = P7D_FFN_SWIGLU; p7d_ffn_from_name(native_ffn.c_str(), &nft);
    auto tr = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto te = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (!no_header) std::printf("variant,ffn,seed,params,steps,secs,acc_n32,acc_n64,acc_c3b,acc_c4b,stale_c4b\n");

    P8bModel m;
    p8b_model_init(&m, make_pc_cfg(var, nft), 40000ULL + (uint64_t)seed * 137ULL, 1);
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < n_steps; ++step) {
        std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL + (uint64_t)step * 1000003ULL);
        double frac = (double)step / std::max(1, n_steps);
        int B = (frac < 0.52) ? 8 : ((frac < 0.70) ? 6 : 4);
        p8b_model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            int np = 2, nu = 0, gap = 0, ak = N_KEYS, av = N_VALS;
            if (frac < 0.20) { ak = 16; av = 16; gap = (int)(rng() % 5); }
            else if (frac < 0.38) { gap = (int)(rng() % 5); }
            else if (frac < 0.52) { np = 4; nu = 1; gap = (int)(rng() % 17); }
            else if (frac < 0.70) { np = 2 + (int)(rng() % 15); nu = (rng()%10<3) ? 0 : np/4; gap = 8 + (int)(rng() % 89); }
            else {
                np = 4 + (int)(rng() % 29); nu = (rng()%10<3) ? 0 : np/4; gap = 16 + (int)(rng() % 177);
                int fixed = 5 * np + 3 * nu; if (fixed + gap > MAX_EP_LEN - 16) gap = std::max(0, MAX_EP_LEN - 16 - fixed);
            }
            Ep ep = gen_ep(tr, np, nu, nu ? gap/2 : gap, nu ? gap - gap/2 : 0, rng, false, false, false, ak, av);
            p8b_forward_backward(&m, ep.tok.data(), ep.tgt.data(), (int)ep.tok.size());
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
        p8b_adamw_step(&m, cosine_lr(step, n_steps), 1e-4f, 1.0f);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Res r32  = eval_cond(&m, te, 32, 0, 64, false, false, n_eval_ep, 900101ULL + seed * 31ULL);
    Res r64  = eval_cond(&m, te, 64, 0, 64, false, false, n_eval_ep, 900203ULL + seed * 31ULL);
    Res rc3b = eval_cond(&m, te, 64, 0, 64, true,  false, n_eval_ep, 900307ULL + seed * 31ULL);
    Res rc4b = eval_cond(&m, te, 24, 12, 64, false, true, n_eval_ep, 900409ULL + seed * 31ULL);
    std::string ffn_lbl = (var == "b1_unified_noffn" || var == "b1_consolidated_lean" || var == "b4_consolidated_surp")
        ? "none" : ((var == "b2_native") ? native_ffn : ((var == "b2_native_50") ? (native_ffn + "@50") : "swiglu"));
    std::printf("%s,%s,%d,%zu,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                var.c_str(), ffn_lbl.c_str(),
                seed, m.n_params, n_steps, secs, r32.acc, r64.acc, rc3b.acc, rc4b.acc, rc4b.stale);
    p8b_model_free(&m);
    return 0;
}
