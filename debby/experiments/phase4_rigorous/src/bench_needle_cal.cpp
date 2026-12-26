#include "p4_engine.h"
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
 *  PHASE 4: CALIBRATED PASSCODE-NEEDLE MEMORY LADDER (FAIR LR = 1.0e-3)
 *
 *  Pre-registered Protocol (written down BEFORE running):
 *    - Task-tuned fair LR: 1.0e-3 for ALL 3 models (verified via --rope-probe:
 *      RoPE snaps to 100.0% at lr=1e-3, whereas book-text lr=3.5e-3..5e-3
 *      destabilized RoPE's 2-layer induction head at ~45-50%).
 *    - Pre-registered Stage-1 Pass Mark: >= 95.0% unconstrained accuracy on
 *      4 passcodes + 2 updates inside unseen Project Gutenberg text at @16 ID.
 *    - Pre-registered Fixed Training Cap: 5,000 steps x B=8 (IDENTICAL for
 *      all 3 architectures; we record exact tokens/steps to first reach 95%
 *      to separate "faster learning" from "better memory").
 *    - Varied distances during training (gap 0..24) with fresh random passcodes
 *      and keys on every single episode.
 *    - Stress Ladder on UNSEEN books (3 seeds):
 *        Ladder A (Distance): 4 passcodes + 2 updates at 1x(@16) -> 2x(@32)
 *                             -> 4x(@64) -> 8x(@128) -> 16x(@256) -> 32x(@512)
 *        Ladder B (Capacity @16 ID):   2 -> 4 -> 8 -> 12 -> 16 passcodes
 *        Ladder C (Capacity @128 8x):  2 -> 4 -> 8 -> 12 -> 16 passcodes
 *    - Reports BOTH Unconstrained V-way (chance=1.00%) & Constrained 16-way (6.25%).
 * ========================================================================= */

static constexpr int NV_VOCAB  = 100;
static constexpr int N_BOOK    = 64;  /* 0..63: real Gutenberg BPE subwords mod 64 */
static constexpr int KEY_BASE  = 64;  /* 64..79: 16 unique Key IDs */
static constexpr int N_KEYS    = 16;
static constexpr int VAL_BASE  = 80;  /* 80..95: 16 unique Passcode IDs */
static constexpr int N_VALS    = 16;
static constexpr int OP_WRITE  = 96;
static constexpr int OP_UPDATE = 97;
static constexpr int OP_QUERY  = 98;

static P4Config make_needle_cfg(P4Arch arch) {
    /* Parameter-matched 2-layer models (~105K params; RoPE slightly largest) */
    const int dff_map[3] = { 156, 130, 128 };
    return { arch, NV_VOCAB, 64, dff_map[arch], 4, 2, 640 };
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
    float lr_min = 0.10f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

struct PasscodeEp {
    std::vector<int> tokens;
    std::vector<int> targets;
    std::vector<int> q_pos, q_tgt, q_upd;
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

    std::vector<int> curr(n_pass);
    std::vector<int> is_upd(n_pass, 0);
    for (int i = 0; i < n_pass; ++i) {
        curr[i] = vals[i % N_VALS];
        push(OP_WRITE, -1); push(keys[i], -1); push(curr[i], -1);
    }

    std::uniform_int_distribution<size_t> pos_d(0, book.size() - (size_t)(gap1 + gap2 + 16));
    size_t st = pos_d(rng);
    for (int i = 0; i < gap1; ++i) {
        push((int)(book[st + (size_t)i] % N_BOOK), -1);
    }

    std::vector<int> idx(n_pass);
    for (int i = 0; i < n_pass; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int u = 0; u < n_upd; ++u) {
        int id = idx[u];
        int nv = vals[(n_pass + u) % N_VALS];
        if (nv == curr[id]) nv = vals[(n_pass + u + 1) % N_VALS];
        curr[id] = nv;
        is_upd[id] = 1;
        push(OP_UPDATE, -1); push(keys[id], -1); push(curr[id], -1);
    }

    for (int i = 0; i < gap2; ++i) {
        push((int)(book[st + (size_t)gap1 + (size_t)i] % N_BOOK), -1);
    }

    std::shuffle(idx.begin(), idx.end(), rng);
    for (int k = 0; k < n_pass; ++k) {
        int id = idx[k];
        push(OP_QUERY, -1);
        int qp = (int)ep.tokens.size();
        push(keys[id], curr[id]);
        ep.q_pos.push_back(qp);
        ep.q_tgt.push_back(curr[id]);
        ep.q_upd.push_back(is_upd[id]);
    }
    return ep;
}

struct NeedleScore {
    double all_unc;  /* Unconstrained V-way argmax (chance = 1.00%) */
    double all_con;  /* Constrained 16-passcode argmax (chance = 6.25%) */
    double upd_unc;  /* Updated/overwritten passcodes (unconstrained) */
};

static NeedleScore eval_setting(P4Model *m, const std::vector<uint16_t> &test_toks,
                                int n_pass, int n_upd, int gap1, int gap2, int n_eps,
                                uint64_t eval_seed) {
    std::mt19937_64 erng(eval_seed);
    int ok_u = 0, ok_c = 0, tot = 0, uo = 0, ut = 0;
    std::vector<f32> lg;
    for (int e = 0; e < n_eps; ++e) {
        PasscodeEp ep = gen_passcode_ep(test_toks, n_pass, n_upd, gap1, gap2, erng);
        int L = (int)ep.tokens.size();
        lg.resize((size_t)L * NV_VOCAB);
        p4_forward(m, ep.tokens.data(), nullptr, L, lg.data());
        for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) {
            const f32 *row = lg.data() + (size_t)ep.q_pos[qi] * NV_VOCAB;
            int pred_u = argmax_range(row, 0, NV_VOCAB);
            int pred_c = argmax_range(row, VAL_BASE, VAL_BASE + N_VALS);
            bool gu = (pred_u == ep.q_tgt[qi]);
            bool gc = (pred_c == ep.q_tgt[qi]);
            tot++;
            if (gu) ok_u++;
            if (gc) ok_c++;
            if (ep.q_upd[qi]) { ut++; if (gu) uo++; }
        }
    }
    return {
        100.0 * (double)ok_u / (double)std::max(1, tot),
        100.0 * (double)ok_c / (double)std::max(1, tot),
        100.0 * (double)uo   / (double)std::max(1, ut)
    };
}

static void mean_std(const double *v, int n, double &mu, double &sd) {
    mu = 0.0; for (int i = 0; i < n; ++i) mu += v[i]; mu /= (double)n;
    double acc = 0.0; for (int i = 0; i < n; ++i) { double d = v[i] - mu; acc += d * d; }
    sd = std::sqrt(acc / (double)n);
}

int main(int argc, char **argv) {
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing ../phase3_scale/data/{train,test}_tokens.bin\n");
        return 1;
    }

    int seed_start = 1, seed_end = 3;
    if (argc > 1 && std::string(argv[1]) == "--calibrate") {
        seed_start = 1; seed_end = 1;
    } else if (argc > 2 && std::string(argv[1]) == "--seed") {
        seed_start = seed_end = std::atoi(argv[2]);
    }
    int n_seeds = seed_end - seed_start + 1;
    const int n_steps = 5000;
    const int B = 8;
    const float lr_max = 1.0e-3f;

    std::printf("==============================================================================================================\n");
    std::printf("  PHASE 4: CALIBRATED PASSCODE-NEEDLE MEMORY LADDER (Seeds %d..%d, Identical Fixed Cap = %d Steps x B=%d)\n",
                seed_start, seed_end, n_steps, B);
    std::printf("  Task-Tuned Fair LR: %.1e for ALL 3 Models (verified RoPE=100%% on 2p@0; book LR 3.5e-3 broke RoPE)\n", lr_max);
    std::printf("  Pre-Registered Stage-1 Pass Mark: >= 95.0%% on 4 passcodes + 2 updates @16 unseen book tokens\n");
    std::printf("  Tracks exact tokens to reach 95%% (learning speed) vs final ladder accuracy (true memory capacity)\n");
    std::printf("  Chance baselines: Unconstrained V-way (V=100) = 1.00%% | Constrained 16-passcode = 6.25%%\n");
    std::printf("==============================================================================================================\n\n");
    std::fflush(stdout);

    const int DIST_GAPS[6] = { 16, 32, 64, 128, 256, 512 };
    const int CAP_N[5]     = { 2, 4, 8, 12, 16 };

    double dist_all[3][3][6] = {};
    double dist_con[3][3][6] = {};
    double dist_upd[3][3][6] = {};
    double cap16_all[3][3][5]  = {};
    double cap128_all[3][3][5] = {};
    size_t toks_to_95[3][3]    = {};
    int    steps_to_95[3][3]   = {};

    for (int s = 0; s < n_seeds; ++s) {
        int seed = seed_start + s;
        std::printf("--- Seed %d ---\n", seed);
        for (int a = 0; a < P4_ARCH_COUNT; ++a) {
            P4Config cfg = make_needle_cfg(static_cast<P4Arch>(a));
            P4Model m;
            p4_model_init(&m, cfg, 30000ULL + (uint64_t)seed * 131ULL + (uint64_t)a * 17ULL, 1);

            /* Exact same episode stream across all 3 models for this seed */
            std::mt19937_64 rng(55500ULL + (uint64_t)seed * 773ULL);
            auto t0 = std::chrono::steady_clock::now();

            size_t seen_toks = 0;
            toks_to_95[a][s]  = 0;
            steps_to_95[a][s] = -1;

            for (int step = 0; step < n_steps; ++step) {
                p4_model_zero_grad(&m);
                for (int b = 0; b < B; ++b) {
                    int n_p, n_u, g1, g2;
                    if (step < 1500) {
                        /* Stage 1a: 2 passcodes, tiny gap (0..2) -> lets RoPE lock induction head cleanly */
                        n_p = 2; n_u = (step >= 1000) ? 1 : 0;
                        g1 = (int)(rng() % 3); g2 = (int)(rng() % 3);
                    } else if (step < 2800) {
                        /* Stage 1b: 2-4 passcodes + updates, varied book gaps (2..12) */
                        n_p = 2 + (int)(rng() % 3); n_u = n_p / 2;
                        g1 = 1 + (int)(rng() % 7); g2 = 1 + (int)(rng() % 7);
                    } else {
                        /* Stage 1c: 2-4 passcodes + updates, full varied ID gaps (4..24, mean ~16) */
                        n_p = 2 + (int)(rng() % 3); n_u = n_p / 2;
                        g1 = 2 + (int)(rng() % 11); g2 = 2 + (int)(rng() % 11);
                    }
                    PasscodeEp ep = gen_passcode_ep(train_toks, n_p, n_u, g1, g2, rng);
                    seen_toks += ep.tokens.size();
                    p4_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
                }
                for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
                p4_adamw_step(&m, cosine_lr(step, n_steps, lr_max), 1e-4f, 1.0f);

                if ((step + 1) % 500 == 0) {
                    NeedleScore sc2 = eval_setting(&m, test_toks, 2, 1, 8, 8, 60, 90001ULL);
                    NeedleScore sc4 = eval_setting(&m, test_toks, 4, 2, 8, 8, 60, 90002ULL);
                    if (steps_to_95[a][s] < 0 && sc4.all_unc >= 95.0) {
                        steps_to_95[a][s] = step + 1;
                        toks_to_95[a][s]  = seen_toks;
                    }
                    std::printf("  %-18s | step %4d/%d (%7zu toks) | Unseen@16: 2p=%5.1f%% | 4p+2u: unc=%5.1f%% con=%5.1f%% upd=%5.1f%%\n",
                                p4_arch_name(cfg.arch), step + 1, n_steps, seen_toks,
                                sc2.all_unc, sc4.all_unc, sc4.all_con, sc4.upd_unc);
                    std::fflush(stdout);
                }
            }
            double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            for (int di = 0; di < 6; ++di) {
                int g = DIST_GAPS[di];
                int n_eps = (g <= 128) ? 80 : 40;
                NeedleScore sc = eval_setting(&m, test_toks, 4, 2, g / 2, g / 2, n_eps,
                                              91000ULL + (uint64_t)di * 37ULL);
                dist_all[a][s][di] = sc.all_unc;
                dist_con[a][s][di] = sc.all_con;
                dist_upd[a][s][di] = sc.upd_unc;
            }
            for (int ci = 0; ci < 5; ++ci) {
                int np = CAP_N[ci], nu = np / 2;
                cap16_all[a][s][ci]  = eval_setting(&m, test_toks, np, nu, 8, 8, 60,
                                                    92000ULL + (uint64_t)ci * 41ULL).all_unc;
                cap128_all[a][s][ci] = eval_setting(&m, test_toks, np, nu, 64, 64, 50,
                                                    93000ULL + (uint64_t)ci * 43ULL).all_unc;
            }

            std::printf("  >> %-18s (params=%zu, %.1fs, reached95=%s%d/%zu toks):\n",
                        p4_arch_name(cfg.arch), m.n_params, tr_sec,
                        steps_to_95[a][s] > 0 ? "step " : "NO(",
                        steps_to_95[a][s], toks_to_95[a][s]);
            std::printf("     Dist[16/32/64/128/256/512] = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n",
                        dist_all[a][s][0], dist_all[a][s][1], dist_all[a][s][2],
                        dist_all[a][s][3], dist_all[a][s][4], dist_all[a][s][5]);
            std::printf("     Cap@16  [2/4/8/12/16] = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n",
                        cap16_all[a][s][0], cap16_all[a][s][1], cap16_all[a][s][2], cap16_all[a][s][3], cap16_all[a][s][4]);
            std::printf("     Cap@128 [2/4/8/12/16] = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n\n",
                        cap128_all[a][s][0], cap128_all[a][s][1], cap128_all[a][s][2], cap128_all[a][s][3], cap128_all[a][s][4]);
            std::fflush(stdout);
            p4_model_free(&m);
        }
    }

    std::printf("==============================================================================================================\n");
    std::printf("  LEARNING SPEED: TOKENS TO REACH 95%% STAGE-1 PASS MARK (4p+2u @16 Unseen Books)\n");
    std::printf("==============================================================================================================\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("  %-18s :", p4_arch_name(static_cast<P4Arch>(a)));
        for (int s = 0; s < n_seeds; ++s) {
            if (steps_to_95[a][s] > 0)
                std::printf("  S%d=step %d (%zu toks)", s + 1, steps_to_95[a][s], toks_to_95[a][s]);
            else
                std::printf("  S%d=NOT_REACHED", s + 1);
        }
        std::printf("\n");
    }

    std::printf("\n==============================================================================================================\n");
    std::printf("  LADDER A: DISTANCE SCALING SUMMARY (%d-Seed Mean +/- Std, 4 Passcodes + 2 Updates, Unconstrained V-way)\n", n_seeds);
    std::printf("==============================================================================================================\n");
    std::printf("%-18s | %12s | %12s | %12s | %12s | %12s | %12s\n",
                "Architecture", "1x (@16 ID)", "2x (@32)", "4x (@64)", "8x (@128)", "16x (@256)", "32x (@512)");
    std::printf("-------------------+--------------+--------------+--------------+--------------+--------------+-------------\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s", p4_arch_name(static_cast<P4Arch>(a)));
        for (int di = 0; di < 6; ++di) {
            double vals[3], mu, sd;
            for (int s = 0; s < n_seeds; ++s) vals[s] = dist_all[a][s][di];
            mean_std(vals, n_seeds, mu, sd);
            std::printf(" | %5.1f+/-%4.1f", mu, sd);
        }
        std::printf("\n");
    }

    std::printf("\n--- LADDER A (CONSTRAINED 16-PASSCODE ARGMAX, chance=6.25%%) ---\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s", p4_arch_name(static_cast<P4Arch>(a)));
        for (int di = 0; di < 6; ++di) {
            double vals[3], mu, sd;
            for (int s = 0; s < n_seeds; ++s) vals[s] = dist_con[a][s][di];
            mean_std(vals, n_seeds, mu, sd);
            std::printf(" | %5.1f+/-%4.1f", mu, sd);
        }
        std::printf("\n");
    }

    std::printf("\n--- LADDER A (UPDATED/OVERWRITTEN PASSCODES ONLY, Unconstrained) ---\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s", p4_arch_name(static_cast<P4Arch>(a)));
        for (int di = 0; di < 6; ++di) {
            double vals[3], mu, sd;
            for (int s = 0; s < n_seeds; ++s) vals[s] = dist_upd[a][s][di];
            mean_std(vals, n_seeds, mu, sd);
            std::printf(" | %5.1f+/-%4.1f", mu, sd);
        }
        std::printf("\n");
    }

    std::printf("\n=====================================================================================================\n");
    std::printf("  LADDER B: PASSCODE COUNT SCALING AT 1x DISTANCE (@16 Book Tokens, %d-Seed Mean +/- Std)\n", n_seeds);
    std::printf("=====================================================================================================\n");
    std::printf("%-18s | %13s | %13s | %13s | %13s | %13s\n",
                "Architecture", "2 Passcodes", "4 Passcodes", "8 Passcodes", "12 Passcodes", "16 Passcodes");
    std::printf("-------------------+---------------+---------------+---------------+---------------+--------------\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s", p4_arch_name(static_cast<P4Arch>(a)));
        for (int ci = 0; ci < 5; ++ci) {
            double vals[3], mu, sd;
            for (int s = 0; s < n_seeds; ++s) vals[s] = cap16_all[a][s][ci];
            mean_std(vals, n_seeds, mu, sd);
            std::printf(" | %5.1f +/-%4.1f", mu, sd);
        }
        std::printf("\n");
    }

    std::printf("\n=====================================================================================================\n");
    std::printf("  LADDER C: PASSCODE COUNT SCALING AT 8x DISTANCE (@128 Book Tokens, %d-Seed Mean +/- Std)\n", n_seeds);
    std::printf("=====================================================================================================\n");
    std::printf("%-18s | %13s | %13s | %13s | %13s | %13s\n",
                "Architecture", "2 Passcodes", "4 Passcodes", "8 Passcodes", "12 Passcodes", "16 Passcodes");
    std::printf("-------------------+---------------+---------------+---------------+---------------+--------------\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s", p4_arch_name(static_cast<P4Arch>(a)));
        for (int ci = 0; ci < 5; ++ci) {
            double vals[3], mu, sd;
            for (int s = 0; s < n_seeds; ++s) vals[s] = cap128_all[a][s][ci];
            mean_std(vals, n_seeds, mu, sd);
            std::printf(" | %5.1f +/-%4.1f", mu, sd);
        }
        std::printf("\n");
    }
    std::printf("\nCalibrated Passcode-Needle Ladder Complete.\n");
    return 0;
}
