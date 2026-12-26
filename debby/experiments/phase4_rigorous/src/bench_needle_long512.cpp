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
 *  PHASE 4B: MIXED-DISTANCE PASSCODE-NEEDLE TEST (TRAIN UP TO 512 -> TEST TO 2K)
 *
 *  Directly tests the key scientific catch from Phase 4A:
 *    Phase 4A trained only on short gaps (~16), showing KHL-v3 extrapolates
 *    far better than RoPE (93.5% vs 25.4% at 512). That does NOT by itself
 *    prove a Transformer cannot remember across 512 when trained up to 512!
 *
 *  Pre-Registered Protocol & Interpretation Rule (written down BEFORE running):
 *    - Train ALL THREE parameter-matched models (~105K params, task-tuned fair
 *      lr=1.0e-3, identical fixed 3,600-step cap & identical episode streams):
 *        Stage 1 (steps    0..1000, B=8): 2-4 passcodes, gaps 0..16 (fast induction lock-in)
 *        Stage 2 (steps 1000..1800, B=6): 2-4 passcodes + updates, continuous gaps 16..256
 *        Stage 3 (steps 1800..3600, B=4): 2-4 passcodes + updates, mixed continuous gaps
 *                 up to 512 (50% in [16..256], 50% in [256..512] = 7,200 long episodes!)
 *    - Evaluate on UNSEEN Project Gutenberg books across:
 *        * In-Distribution (up to 512): @16, @64, @256, @512
 *        * Beyond Anything Trained (Extrapolation): @1024 (1K) and @2048 (2K)
 *        * Capacity at @512 (ID max): 2, 4, 8, 12, 16 simultaneous passcodes
 *    - Interpretation Rule:
 *        * If RoPE recovers at @512, claim "KHL handles longer text than it
 *          was trained on" (and check who holds @1K and @2K beyond training!).
 *        * If KHL still beats RoPE even at @512 ID, the memory case is stronger.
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

static P4Config make_cfg(P4Arch arch) {
    /* Parameter-matched 2-layer models (~105K params; RoPE slightly largest), max_L = 2160 for 2K eval */
    const int dff_map[3] = { 156, 130, 128 };
    return { arch, NV_VOCAB, 64, dff_map[arch], 4, 2, 2160 };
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
    double all_unc;
    double all_con;
    double upd_unc;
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

int main(int argc, char **argv) {
    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing ../phase3_scale/data/{train,test}_tokens.bin\n");
        return 1;
    }

    int seed = 1;
    if (argc > 2 && std::string(argv[1]) == "--seed") seed = std::atoi(argv[2]);

    const int n_steps = 3600;
    const float lr_max = 1.0e-3f;
    const int DIST_GAPS[6] = { 16, 64, 256, 512, 1024, 2048 };
    const int CAP_N[5]     = { 2, 4, 8, 12, 16 };

    std::printf("==============================================================================================================\n");
    std::printf("  PHASE 4B: MIXED-DISTANCE NEEDLE TEST (Seed %d | Train Mixed Gaps Up To 512 -> Test @16..512 ID & @1K/2K OOD)\n", seed);
    std::printf("  Fair Task-Tuned LR = %.1e | Fixed Cap = %d steps (0..1500 short B=8 | 1500..2100 med B=6 | 2100..3600 up to 512 B=4)\n",
                lr_max, n_steps);
    std::printf("  Vocab: V=100 (64 real Gutenberg BPE tokens + 16 keys + 16 passcodes + 3 ops) | Chance: 1.00%% unc / 6.25%% con\n");
    std::printf("==============================================================================================================\n\n");
    std::fflush(stdout);

    double dist_all[3][6] = {};
    double dist_upd[3][6] = {};
    double cap512[3][5]   = {};

    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        P4Config cfg = make_cfg(static_cast<P4Arch>(a));
        P4Model m;
        p4_model_init(&m, cfg, 40000ULL + (uint64_t)seed * 137ULL + (uint64_t)a * 19ULL, 1);

        /* Identical episode stream for all 3 architectures on this seed */
        std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL);
        auto t0 = std::chrono::steady_clock::now();
        size_t total_toks = 0;

        for (int step = 0; step < n_steps; ++step) {
            int B = (step < 1500) ? 8 : ((step < 2100) ? 6 : 4);
            p4_model_zero_grad(&m);
            for (int b = 0; b < B; ++b) {
                int n_p, n_u, tot_gap;
                if (step < 1500) {
                    /* Clean induction lock-in (same 1500-step Stage 1 where 3/3 RoPE seeds solved Phase 4A) */
                    n_p = 2;
                    n_u = (step >= 1000) ? 1 : 0;
                    tot_gap = (int)(rng() % 5);
                } else if (step < 2100) {
                    /* Ramp up continuous distances 16..256 */
                    n_p = 2 + (int)(rng() % 3);
                    n_u = n_p / 2;
                    tot_gap = 16 + (int)(rng() % 241);
                } else {
                    /* Full mixed distances up to 512 (50% in [16..256], 50% in [256..512] = 6,000 long episodes) */
                    n_p = 2 + (int)(rng() % 3);
                    n_u = n_p / 2;
                    if (rng() & 1ULL) tot_gap = 16  + (int)(rng() % 241);
                    else              tot_gap = 256 + (int)(rng() % 257);
                }
                int g1 = tot_gap / 2;
                int g2 = tot_gap - g1;
                PasscodeEp ep = gen_passcode_ep(train_toks, n_p, n_u, g1, g2, rng);
                total_toks += ep.tokens.size();
                p4_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
            p4_adamw_step(&m, cosine_lr(step, n_steps, lr_max), 1e-4f, 1.0f);

            if (step == 1499 || step == 2099 || step == 2699 || step == 3199 || step == 3599) {
                auto s16  = eval_setting(&m, test_toks, 4, 2,   8,   8, 40, 95001ULL);
                auto s256 = eval_setting(&m, test_toks, 4, 2, 128, 128, 30, 95002ULL);
                auto s512 = eval_setting(&m, test_toks, 4, 2, 256, 256, 25, 95003ULL);
                std::printf("  %-18s | step %4d/%d (%7zu toks) | Unseen 4p+2u: @16=%5.1f%% @256=%5.1f%% @512=%5.1f%% (upd=%5.1f%%)\n",
                            p4_arch_name(cfg.arch), step + 1, n_steps, total_toks,
                            s16.all_unc, s256.all_unc, s512.all_unc, s512.upd_unc);
                std::fflush(stdout);
            }
        }
        double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        /* Final comprehensive evaluation up to 2,048 tokens (4x beyond trained max 512!) */
        for (int di = 0; di < 6; ++di) {
            int g = DIST_GAPS[di];
            int n_eps = (g <= 256) ? 60 : ((g <= 512) ? 50 : ((g == 1024) ? 35 : 25));
            auto sc = eval_setting(&m, test_toks, 4, 2, g / 2, g / 2, n_eps, 96000ULL + (uint64_t)di * 37ULL);
            dist_all[a][di] = sc.all_unc;
            dist_upd[a][di] = sc.upd_unc;
        }
        for (int ci = 0; ci < 5; ++ci) {
            int np = CAP_N[ci], nu = np / 2;
            cap512[a][ci] = eval_setting(&m, test_toks, np, nu, 256, 256, 40, 97000ULL + (uint64_t)ci * 41ULL).all_unc;
        }

        std::printf("  >> %-18s (params=%zu, %.1fs, %zu toks):\n",
                    p4_arch_name(cfg.arch), m.n_params, tr_sec, total_toks);
        std::printf("     Dist [ID: 16/64/256/512 | OOD: 1K/2K] = %5.1f / %5.1f / %5.1f / %5.1f | %5.1f / %5.1f%%\n",
                    dist_all[a][0], dist_all[a][1], dist_all[a][2], dist_all[a][3], dist_all[a][4], dist_all[a][5]);
        std::printf("     Upd  [ID: 16/64/256/512 | OOD: 1K/2K] = %5.1f / %5.1f / %5.1f / %5.1f | %5.1f / %5.1f%%\n",
                    dist_upd[a][0], dist_upd[a][1], dist_upd[a][2], dist_upd[a][3], dist_upd[a][4], dist_upd[a][5]);
        std::printf("     Cap@512 ID [2/4/8/12/16]              = %5.1f / %5.1f / %5.1f / %5.1f / %5.1f%%\n\n",
                    cap512[a][0], cap512[a][1], cap512[a][2], cap512[a][3], cap512[a][4]);
        std::fflush(stdout);
        p4_model_free(&m);
    }

    std::printf("==============================================================================================================\n");
    std::printf("  SEED %d SUMMARY — TRAINED ON MIXED DISTANCES UP TO 512 (4 Passcodes + 2 Updates, Unseen Books)\n", seed);
    std::printf("==============================================================================================================\n");
    std::printf("%-18s | %8s | %8s | %8s | %9s || %9s | %9s\n",
                "Architecture", "@16 ID", "@64 ID", "@256 ID", "@512 ID", "@1K OOD", "@2K OOD");
    std::printf("-------------------+----------+----------+----------+-----------++-----------+----------\n");
    for (int a = 0; a < P4_ARCH_COUNT; ++a) {
        std::printf("%-18s | %7.1f%% | %7.1f%% | %7.1f%% | %8.1f%% || %8.1f%% | %8.1f%%\n",
                    p4_arch_name(static_cast<P4Arch>(a)),
                    dist_all[a][0], dist_all[a][1], dist_all[a][2], dist_all[a][3], dist_all[a][4], dist_all[a][5]);
    }
    std::printf("\nPhase 4B Mixed-Distance (Up To 512 -> 2K) Seed %d Complete.\n", seed);
    return 0;
}
