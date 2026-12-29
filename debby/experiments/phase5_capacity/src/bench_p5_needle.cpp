#include "p5_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  PHASE 5 STAGE 1A: 5-WAY MATHEMATICAL HEAD-TO-HEAD ON 512->2K & 16-PASSCODE WALL
 *  Baselines: RoPE-Transformer, KHL-v3 (HPH^T)
 *  Candidates (Sets -> Laplace Distance -> Thermodynamics Physics):
 *    1. Comb-Set-Delta     (k-of-M Sparse Sets: r=6 of M=64, 74.9M combinations)
 *    2. Spectral-Laplace   (Bochner Theorem: Cauchy-Laplace/RBF spectral lifting M=64)
 *    3. Thermo-Metric-Slot (Statistical Physics: Fixed-M=32 Helmholtz Free-Energy slots)
 *
 *  Identical Phase 4B Protocol (fixed 3,600 steps, lr=1.0e-3, mixed continuous
 *  distances up to 512, parameter-matched ~105K params):
 *    - Tests Distance Scaling: @16, @64, @256, @512 ID | @1K, @2K OOD
 *    - Tests High-Density Capacity at @512 ID: 2, 4, 8, 12, 16 passcodes
 *    - Tests High-Density Capacity at @1K OOD: 2, 4, 8, 12, 16 passcodes
 * ========================================================================= */

static constexpr int NV_VOCAB  = 100;
static constexpr int N_BOOK    = 64;
static constexpr int KEY_BASE  = 64;
static constexpr int N_KEYS    = 16;
static constexpr int VAL_BASE  = 80;
static constexpr int N_VALS    = 16;
static constexpr int OP_WRITE  = 96;
static constexpr int OP_UPDATE = 97;
static constexpr int OP_QUERY  = 98;

static P5Config make_cfg(P5Arch arch, int d32_mode = 0) {
    const int dff_map[9] = { 156, 128, 108, 120, 130, 120, 131, 124, 113 };
    if (d32_mode == 1 && arch == P5_GATED_DELTANET) return { arch, NV_VOCAB, 64, 133, 2, 2, 2160 };
    if (d32_mode == 2 && arch == P5_KHL_V3)         return { arch, NV_VOCAB, 64, 131, 2, 2, 2160 };
    return { arch, NV_VOCAB, 64, dff_map[arch], 4, 2, 2160 };
}

static size_t persistent_state_bytes(P5Config c, int eval_L) {
    size_t D = (size_t)c.D, H = (size_t)c.H, d = D / H, nl = (size_t)c.n_layers;
    size_t floats_per_l = 0;
    switch (c.arch) {
        case P5_ROPE_TRANSFORMER: floats_per_l = 2 * (size_t)eval_L * D; break;
        case P5_KHL_V3:           floats_per_l = 2 * D + 2 * H * d * d; break;
        case P5_COMB_SET_DELTA:   floats_per_l = D + H * d * P5_SET_M; break;
        case P5_SPECTRAL_LAPLACE: floats_per_l = D + H * d * P5_SPEC_M; break;
        case P5_THERMO_METRIC:    floats_per_l = D + H * (2 * P5_THERMO_M * d + P5_THERMO_M); break;
        case P5_KHL_V4_SPECTRAL:  floats_per_l = 2 * D + H * (d + 1) * P5_KHL4_M; break;
        case P5_GATED_DELTANET:   floats_per_l = D + H * d * d; break;
        case P5_KHL_HYBRID:       floats_per_l = 2 * D + 2 * (H / 2) * d * d + (H - H / 2) * d * P5_SPEC_M; break;
        case P5_KHL_V3_SPECADD:   floats_per_l = 2 * D + 2 * H * d * d + H * d * P5_SPEC_M; break;
        default: break;
    }
    return nl * floats_per_l * sizeof(float);
}

static int argmax_range(const f32 *v, int lo, int hi) {
    int best = lo; f32 bv = v[lo];
    for (int i = lo + 1; i < hi; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

static float cosine_lr(int step, int total, float lr_max) {
    int w = std::max(1, total / 25);
    if (step < w) return lr_max * (float)(step + 1) / (float)w;
    float p = (float)(step - w) / (float)std::max(1, total - w);
    float lr_min = 0.15f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

struct PasscodeEp {
    std::vector<int> tokens, targets, q_pos, q_tgt, q_upd;
};

static PasscodeEp gen_passcode_ep(const std::vector<uint16_t> &book,
                                  int n_pass, int n_upd, int gap1, int gap2,
                                  std::mt19937_64 &rng) {
    PasscodeEp ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    int keys[N_KEYS], vals[N_VALS];
    for (int i = 0; i < N_KEYS; ++i) keys[i] = KEY_BASE + i;
    for (int i = 0; i < N_VALS; ++i) vals[i] = VAL_BASE + i;
    std::shuffle(keys, keys + N_KEYS, rng);
    std::shuffle(vals, vals + N_VALS, rng);

    std::vector<int> curr(n_pass), is_upd(n_pass, 0);
    for (int i = 0; i < n_pass; ++i) {
        curr[i] = vals[i % N_VALS];
        push(OP_WRITE, -1); push(keys[i], -1); push(curr[i], -1);
    }
    std::uniform_int_distribution<size_t> pos_d(0, book.size() - (size_t)(gap1 + gap2 + 16));
    size_t st = pos_d(rng);
    for (int i = 0; i < gap1; ++i) push((int)(book[st + (size_t)i] % N_BOOK), -1);

    std::vector<int> idx(n_pass);
    for (int i = 0; i < n_pass; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int u = 0; u < n_upd; ++u) {
        int id = idx[u];
        int nv = vals[(n_pass + u) % N_VALS];
        if (nv == curr[id]) nv = vals[(n_pass + u + 1) % N_VALS];
        curr[id] = nv; is_upd[id] = 1;
        push(OP_UPDATE, -1); push(keys[id], -1); push(curr[id], -1);
    }
    for (int i = 0; i < gap2; ++i) push((int)(book[st + (size_t)gap1 + (size_t)i] % N_BOOK), -1);

    std::shuffle(idx.begin(), idx.end(), rng);
    for (int k = 0; k < n_pass; ++k) {
        int id = idx[k];
        push(OP_QUERY, -1);
        int qp = (int)ep.tokens.size();
        push(keys[id], curr[id]);
        ep.q_pos.push_back(qp); ep.q_tgt.push_back(curr[id]); ep.q_upd.push_back(is_upd[id]);
    }
    return ep;
}

struct NeedleScore { double all_unc, upd_unc; };

static NeedleScore eval_setting(P5Model *m, const std::vector<uint16_t> &test_toks,
                                int n_pass, int n_upd, int gap1, int gap2, int n_eps,
                                uint64_t eval_seed) {
    std::mt19937_64 erng(eval_seed);
    int ok = 0, tot = 0, uo = 0, ut = 0;
    std::vector<f32> lg;
    for (int e = 0; e < n_eps; ++e) {
        PasscodeEp ep = gen_passcode_ep(test_toks, n_pass, n_upd, gap1, gap2, erng);
        int L = (int)ep.tokens.size();
        lg.resize((size_t)L * NV_VOCAB);
        p5_forward(m, ep.tokens.data(), nullptr, L, lg.data());
        for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) {
            int pred = argmax_range(lg.data() + (size_t)ep.q_pos[qi] * NV_VOCAB, 0, NV_VOCAB);
            bool g = (pred == ep.q_tgt[qi]);
            tot++; if (g) ok++;
            if (ep.q_upd[qi]) { ut++; if (g) uo++; }
        }
    }
    return { 100.0 * ok / std::max(1, tot), 100.0 * uo / std::max(1, ut) };
}

int main(int argc, char **argv) {
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files\n");
        return 1;
    }

    int seed = 1, a_lo = 0, a_hi = P5_ARCH_COUNT - 1, d32_mode = 0;
    bool dense_train = false, stagger_decay = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (arg == "--baselines") { a_lo = 0; a_hi = 1; }
        else if (arg == "--candidates") { a_lo = 2; a_hi = 4; }
        else if (arg == "--arch" && i + 1 < argc) { a_lo = a_hi = std::atoi(argv[++i]); }
        else if (arg == "--gdn-d32") { a_lo = a_hi = P5_GATED_DELTANET; d32_mode = 1; }
        else if (arg == "--khl3-d32") { a_lo = a_hi = P5_KHL_V3; d32_mode = 2; }
        else if (arg == "--dense-train") { dense_train = true; }
        else if (arg == "--stagger-decay") { stagger_decay = true; }
    }

    const int n_steps = 3600;
    const float lr_max = 1.0e-3f;
    const int DIST_GAPS[6] = { 16, 64, 256, 512, 1024, 2048 };
    const int CAP_N[5]     = { 2, 4, 8, 12, 16 };

    std::string tag;
    if (d32_mode == 1) tag += ", GDN d=32";
    else if (d32_mode == 2) tag += ", KHL-v3 d=32";
    if (dense_train) tag += ", DenseTrain 2..12p";
    if (stagger_decay) tag += ", StagDec b_g3 1.5..6.0";

    std::printf("==============================================================================================================\n");
    std::printf("  PHASE 7A-1 PASSCODE CURRICULUM CONTROL ON 512->2K & 16-PASSCODE WALL (Seed %d, Archs %d..%d%s)\n",
                seed, a_lo, a_hi, tag.c_str());
    std::printf("  Protocol: Mixed-Distance Up To 512 (3,600 steps, lr=1.0e-3, ~105K matched params | %s)\n",
                dense_train ? "Train 2-8p -> 2-12p" : "Baseline Train 2-4p");
    std::printf("==============================================================================================================\n\n");
    std::fflush(stdout);

    for (int a = a_lo; a <= a_hi; ++a) {
        P5Config cfg = make_cfg(static_cast<P5Arch>(a), d32_mode);
        P5Model m;
        p5_model_init(&m, cfg, 40000ULL + (uint64_t)seed * 137ULL + (uint64_t)a * 19ULL, 1);

        if (stagger_decay && cfg.arch == P5_KHL_V3) {
            for (int l = 0; l < cfg.n_layers; ++l) {
                for (int h = 0; h < cfg.H; ++h) {
                    double frac = (cfg.H > 1) ? ((double)h / (double)(cfg.H - 1)) : 0.5;
                    m.layers[l].b_g3[h] = (f32)(1.5 + 4.5 * frac); /* same init as bench_p5_books --stagger-decay */
                }
            }
        }

        std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL);
        auto t0 = std::chrono::steady_clock::now();
        size_t total_toks = 0;

        for (int step = 0; step < n_steps; ++step) {
            int B = (step < 1500) ? 8 : ((step < 2100) ? 6 : 4);
            p5_model_zero_grad(&m);
            for (int b = 0; b < B; ++b) {
                int n_p, n_u, tot_gap;
                if (step < 1500) {
                    n_p = 2; n_u = (step >= 1000) ? 1 : 0; tot_gap = (int)(rng() % 5);
                } else if (step < 2100) {
                    n_p = dense_train ? (2 + (int)(rng() % 7)) : (2 + (int)(rng() % 3));
                    n_u = n_p / 2; tot_gap = 16 + (int)(rng() % 241);
                } else {
                    n_p = dense_train ? (2 + (int)(rng() % 11)) : (2 + (int)(rng() % 3));
                    n_u = n_p / 2;
                    if (rng() & 1ULL) tot_gap = 16  + (int)(rng() % 241);
                    else              tot_gap = 256 + (int)(rng() % 257);
                }
                int g1 = tot_gap / 2, g2 = tot_gap - g1;
                PasscodeEp ep = gen_passcode_ep(train_toks, n_p, n_u, g1, g2, rng);
                total_toks += ep.tokens.size();
                p5_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
            p5_adamw_step(&m, cosine_lr(step, n_steps, lr_max), 1e-4f, 1.0f);

            if (step == 1499 || step == 2099 || step == 2699 || step == 3599) {
                auto s16  = eval_setting(&m, test_toks, 4, 2,   8,   8, 40, 95001ULL);
                auto s512 = eval_setting(&m, test_toks, 4, 2, 256, 256, 25, 95003ULL);
                std::printf("  %-18s | step %4d/%d (%7zu toks) | Unseen 4p+2u: @16=%5.1f%% @512=%5.1f%% (upd=%5.1f%%)\n",
                            p5_arch_name(cfg.arch), step + 1, n_steps, total_toks,
                            s16.all_unc, s512.all_unc, s512.upd_unc);
                std::fflush(stdout);
            }
        }
        double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tps = (double)total_toks / std::max(1e-6, tr_sec);

        double dist_all[6], dist_upd[6], cap512[5], cap1k[5];
        for (int di = 0; di < 6; ++di) {
            int g = DIST_GAPS[di];
            int n_eps = (g <= 256) ? 60 : ((g <= 512) ? 50 : ((g == 1024) ? 35 : 25));
            auto sc = eval_setting(&m, test_toks, 4, 2, g / 2, g / 2, n_eps, 96000ULL + (uint64_t)di * 37ULL);
            dist_all[di] = sc.all_unc; dist_upd[di] = sc.upd_unc;
        }
        for (int ci = 0; ci < 5; ++ci) {
            int np = CAP_N[ci], nu = np / 2;
            cap512[ci] = eval_setting(&m, test_toks, np, nu, 256, 256, 40, 97000ULL + (uint64_t)ci * 41ULL).all_unc;
            cap1k[ci]  = eval_setting(&m, test_toks, np, nu, 512, 512, 25, 98000ULL + (uint64_t)ci * 43ULL).all_unc;
        }

        double st_kb = (double)persistent_state_bytes(cfg, 2048) / 1024.0;
        const char *nm = (d32_mode == 1 && a == P5_GATED_DELTANET) ? "Gated-DeltaNet-d32"
                       : ((d32_mode == 2 && a == P5_KHL_V3)        ? "KHL-v3 (d=32)"
                                                                    : p5_arch_name(cfg.arch));
        std::printf("  >> %-18s (params=%zu, state=%.1f KB, %.1fs, %.0f tok/s):\n",
                    nm, m.n_params, st_kb, tr_sec, tps);
        std::printf("     Dist [ID: 16/64/256/512 | OOD: 1K/2K] = %5.1f / %5.1f / %5.1f / %5.1f | %5.1f / %5.1f%%\n",
                    dist_all[0], dist_all[1], dist_all[2], dist_all[3], dist_all[4], dist_all[5]);
        std::printf("     Upd  [ID: 16/64/256/512 | OOD: 1K/2K] = %5.1f / %5.1f / %5.1f / %5.1f | %5.1f / %5.1f%%\n",
                    dist_upd[0], dist_upd[1], dist_upd[2], dist_upd[3], dist_upd[4], dist_upd[5]);
        std::printf("     Cap@512 ID [2/4/8/12/16]              = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n",
                    cap512[0], cap512[1], cap512[2], cap512[3], cap512[4]);
        std::printf("     Cap@1K OOD [2/4/8/12/16]              = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n\n",
                    cap1k[0], cap1k[1], cap1k[2], cap1k[3], cap1k[4]);
        std::fflush(stdout);
        p5_model_free(&m);
    }
    return 0;
}
