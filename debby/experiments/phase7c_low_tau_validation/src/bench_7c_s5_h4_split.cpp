#include "model.h"
#include "benchmarks.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

/* =========================================================================
 *  PHASE 7C-5: H=4 MULTI-HEAD SPLIT-TAU TRADE-OFF RESOLUTION
 *  Tests whether realistic head count H=4 (D=64, d=16, L=2, D_ff=96)
 *  resolves the uniform low_tau S5 collapse discovered in Exp 7C-2 (H=2):
 *    1) default_H4   : b_g4 = [ 0.0,  0.0,  0.0,  0.0]
 *    2) low_tau_H4   : b_g4 = [-3.0, -3.0, -3.0, -3.0]
 *    3) split_2_2_H4 : b_g4 = [-3.0, -3.0,  0.0,  0.0]  (2 storage, 2 swap)
 *    4) split_3_1_H4 : b_g4 = [-3.0, -3.0, -3.0,  0.0]  (3 storage, 1 swap)
 *  Evaluates S5 Shell Game (L=12, 32, 64, 128) and Combined Swap+Memory
 *  (Ex PostUpd) across 3 seeds (101, 202, 303).
 * ========================================================================= */

static int argmax_vec(const real_t *v, int n) {
    int best = 0; real_t bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

static real_t cosine_lr(int step, int total_steps, real_t lr_max) {
    int warmup = std::max(1, total_steps / 10);
    if (step < warmup) return lr_max * (real_t)(step + 1) / (real_t)warmup;
    real_t prog = (real_t)(step - warmup) / (real_t)std::max(1, total_steps - warmup);
    real_t lr_min = 0.05 * lr_max;
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + std::cos(3.14159265358979323846 * prog));
}

static Episode gen_combined_swap_memory(int n_swaps, int n_dist, std::mt19937_64 &rng) {
    int colors[4]  = {1, 2, 3, 4};
    int objects[4] = {5, 6, 7, 8};
    int locs[16];
    std::iota(locs, locs + 16, 9);
    std::shuffle(colors,  colors + 4,  rng);
    std::shuffle(objects, objects + 4, rng);
    std::shuffle(locs,    locs + 16,   rng);

    int grid[2][2];
    grid[0][0] = locs[0]; grid[0][1] = locs[1];
    grid[1][0] = locs[2]; grid[1][1] = locs[3];

    Episode ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    push(0, -1);

    int order[4] = {0, 1, 2, 3};
    std::shuffle(order, order + 4, rng);
    for (int k = 0; k < 4; ++k) {
        int ci = order[k] / 2, oi = order[k] % 2;
        push(colors[ci], -1); push(objects[oi], -1); push(25, -1); push(grid[ci][oi], -1);
    }

    std::uniform_int_distribution<int> dist_tok(30, 47);
    std::uniform_int_distribution<int> swap_d(0, 1);

    for (int s = 0; s < n_swaps; ++s) {
        for (int d = 0; d < n_dist / 2; ++d) push(dist_tok(rng), -1);
        int sw = swap_d(rng);
        if (sw == 0) {
            push(28, -1);
            std::swap(grid[0][0], grid[1][0]);
            std::swap(grid[0][1], grid[1][1]);
        } else {
            push(29, -1);
            std::swap(grid[0][0], grid[0][1]);
            std::swap(grid[1][0], grid[1][1]);
        }
    }
    for (int d = 0; d < n_dist; ++d) push(dist_tok(rng), -1);

    int ui = order[0] / 2, uo = order[0] % 2;
    grid[ui][uo] = locs[4];
    push(colors[ui], -1); push(objects[uo], -1); push(26, -1); push(grid[ui][uo], -1);

    for (int d = 0; d < n_dist; ++d) push(dist_tok(rng), -1);

    std::shuffle(order, order + 4, rng);
    for (int k = 0; k < 4; ++k) {
        int ci = order[k] / 2, oi = order[k] % 2;
        push(27, -1);
        push(colors[ci], -1);
        int qpos = (int)ep.tokens.size();
        push(objects[oi], grid[ci][oi]);
        ep.query_pos.push_back(qpos);
        ep.query_target.push_back(grid[ci][oi]);
        ep.query_is_sup.push_back((ci == ui && oi == uo) ? 1 : 0);
    }
    return ep;
}

struct VariantH4 {
    const char *name;
    double b[4];
};

static const VariantH4 VARIANTS[] = {
    { "default_H4",   {  0.0,  0.0,  0.0,  0.0 } },
    { "low_tau_H4",   { -3.0, -3.0, -3.0, -3.0 } },
    { "split_2_2_H4", { -3.0, -3.0,  0.0,  0.0 } },
    { "split_3_1_H4", { -3.0, -3.0, -3.0,  0.0 } }
};
static constexpr int N_VARS = (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]));

static void apply_b4_h4(SeqModel *m, const VariantH4 &v) {
    for (int l = 0; l < m->n_layers; ++l)
        for (int h = 0; h < m->H; ++h)
            m->blocks[l].seq.b_gate4[h] = v.b[h % 4];
}

struct S5Res {
    size_t np = 0;
    double final_loss = 0, a12 = 0, a32 = 0, a64 = 0, a128 = 0;
    double fb4[2][4] = {{0}};
};

struct CombRes {
    size_t np = 0;
    double final_loss = 0, id_sw = 0, id_up = 0, ex_sw = 0, ex_up = 0;
    double fb4[2][4] = {{0}};
};

static S5Res run_s5_h4(const VariantH4 &v, uint64_t seed) {
    SeqModel m;
    model_init(&m, ARCH_KHL_V2, 12, 5, 64, 96, 4, 16, 2, 160, seed);
    apply_b4_h4(&m, v);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 101ULL);
    const int n_steps = 1000, B = 8;
    double last_loss = 0.0;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        double ls = 0.0;
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_gate_a_s5(12, rng);
            real_t ce = 0.0;
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), 12, &ce, nullptr);
            ls += ce;
        }
        last_loss = ls / B;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (real_t)B;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }

    auto ev = [&](int L) {
        std::mt19937_64 erng(900000ULL + (uint64_t)L * 131ULL);
        int ok = 0, tot = 0;
        std::vector<real_t> lg((size_t)L * 5);
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_a_s5(L, erng);
            model_forward(&m, ep.tokens.data(), L, lg.data());
            for (size_t q = 0; q < ep.query_pos.size(); ++q) {
                if (argmax_vec(lg.data() + (size_t)ep.query_pos[q] * 5, 5) == ep.query_target[q]) ok++;
                tot++;
            }
        }
        return 100.0 * ok / tot;
    };

    S5Res r;
    r.np = m.n_params;
    r.final_loss = last_loss;
    r.a12 = ev(12); r.a32 = ev(32); r.a64 = ev(64); r.a128 = ev(128);
    for (int l = 0; l < m.n_layers; ++l)
        for (int h = 0; h < m.H; ++h)
            r.fb4[l][h] = m.blocks[l].seq.b_gate4[h];
    model_free(&m);
    return r;
}

static CombRes run_comb_h4(const VariantH4 &v, uint64_t seed) {
    SeqModel m;
    model_init(&m, ARCH_KHL_V2, 48, 48, 64, 96, 4, 16, 2, 160, seed);
    apply_b4_h4(&m, v);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 303ULL);
    std::uniform_int_distribution<int> sw_n(1, 3);
    const int n_steps = 1200, B = 8;
    double last_loss = 0.0;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        double ls = 0.0;
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_combined_swap_memory(sw_n(rng), 4, rng);
            real_t ce = 0.0;
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size(), &ce, nullptr);
            ls += ce;
        }
        last_loss = ls / B;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (real_t)B;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }

    auto ev = [&](int n_sw, int n_d, double &sw_acc, double &up_acc) {
        std::mt19937_64 erng(600000ULL + (uint64_t)n_sw * 41ULL);
        int swo = 0, swt = 0, upo = 0, upt = 0;
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_combined_swap_memory(n_sw, n_d, erng);
            int L = (int)ep.tokens.size();
            std::vector<real_t> lg((size_t)L * 48);
            model_forward(&m, ep.tokens.data(), L, lg.data());
            for (size_t q = 0; q < ep.query_pos.size(); ++q) {
                bool ok = argmax_vec(lg.data() + (size_t)ep.query_pos[q] * 48, 48) == ep.query_target[q];
                if (ep.query_is_sup[q]) { upt++; if (ok) upo++; }
                else                    { swt++; if (ok) swo++; }
            }
        }
        sw_acc = 100.0 * swo / std::max(1, swt);
        up_acc = 100.0 * upo / std::max(1, upt);
    };

    CombRes r;
    r.np = m.n_params;
    r.final_loss = last_loss;
    ev(2, 4,  r.id_sw, r.id_up);
    ev(6, 12, r.ex_sw, r.ex_up);
    for (int l = 0; l < m.n_layers; ++l)
        for (int h = 0; h < m.H; ++h)
            r.fb4[l][h] = m.blocks[l].seq.b_gate4[h];
    model_free(&m);
    return r;
}

template <typename Fn>
static void parallel_for(int n_jobs, int n_threads, Fn fn) {
    std::atomic<int> next_job{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                int j = next_job.fetch_add(1);
                if (j >= n_jobs) break;
                fn(j);
            }
        });
    }
    for (auto &w : workers) w.join();
}

static void mean_sd(const std::vector<double> &xs, double &mean, double &sd) {
    mean = 0.0; sd = 0.0;
    for (double x : xs) mean += x;
    mean /= (double)xs.size();
    if (xs.size() > 1) {
        double v = 0.0;
        for (double x : xs) v += (x - mean) * (x - mean);
        sd = std::sqrt(v / (double)(xs.size() - 1));
    }
}

int main(int argc, char **argv) {
    std::string out_dir = "results";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    fs::create_directories(out_dir);

    const int N_SEEDS = 3;
    const uint64_t SEEDS[N_SEEDS] = {101ULL, 202ULL, 303ULL};
    const int N_THREADS = 4;

    auto t0 = std::chrono::steady_clock::now();
    std::printf("================================================================================================\n");
    std::printf("  PHASE 7C-5: H=4 MULTI-HEAD SPLIT-TAU RESOLUTION (KHL-v2, D=64, H=4, d=16, L=2, D_ff=96)\n");
    std::printf("  Testing default_H4, low_tau_H4, split_2_2_H4 [-3,-3,0,0], split_3_1_H4 [-3,-3,-3,0] x 3 seeds\n");
    std::printf("================================================================================================\n\n");
    std::fflush(stdout);

    std::vector<S5Res> s5(N_VARS * N_SEEDS);
    parallel_for(N_VARS * N_SEEDS, N_THREADS, [&](int idx) {
        int vi = idx / N_SEEDS, si = idx % N_SEEDS;
        s5[idx] = run_s5_h4(VARIANTS[vi], SEEDS[si]);
    });

    std::vector<CombRes> cm(N_VARS * N_SEEDS);
    parallel_for(N_VARS * N_SEEDS, N_THREADS, [&](int idx) {
        int vi = idx / N_SEEDS, si = idx % N_SEEDS;
        cm[idx] = run_comb_h4(VARIANTS[vi], SEEDS[si]);
    });

    FILE *fp = std::fopen((out_dir + "/exp7c5_h4_split_tau.csv").c_str(), "w");
    std::fprintf(fp, "task,variant,seed_idx,seed_val,params,final_loss,m1,m2,m3,m4,l0_b4,l1_b4\n");
    for (int vi = 0; vi < N_VARS; ++vi) {
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = s5[vi * N_SEEDS + si];
            std::fprintf(fp, "S5_H4,%s,%d,%llu,%zu,%.5f,%.3f,%.3f,%.3f,%.3f,\"[%.2f,%.2f,%.2f,%.2f]\",\"[%.2f,%.2f,%.2f,%.2f]\"\n",
                         VARIANTS[vi].name, si + 1, (unsigned long long)SEEDS[si], r.np, r.final_loss,
                         r.a12, r.a32, r.a64, r.a128,
                         r.fb4[0][0], r.fb4[0][1], r.fb4[0][2], r.fb4[0][3],
                         r.fb4[1][0], r.fb4[1][1], r.fb4[1][2], r.fb4[1][3]);
        }
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = cm[vi * N_SEEDS + si];
            std::fprintf(fp, "Combined_H4,%s,%d,%llu,%zu,%.5f,%.3f,%.3f,%.3f,%.3f,\"[%.2f,%.2f,%.2f,%.2f]\",\"[%.2f,%.2f,%.2f,%.2f]\"\n",
                         VARIANTS[vi].name, si + 1, (unsigned long long)SEEDS[si], r.np, r.final_loss,
                         r.id_sw, r.id_up, r.ex_sw, r.ex_up,
                         r.fb4[0][0], r.fb4[0][1], r.fb4[0][2], r.fb4[0][3],
                         r.fb4[1][0], r.fb4[1][1], r.fb4[1][2], r.fb4[1][3]);
        }
    }
    std::fclose(fp);

    std::printf("--- TASK 1: S5 SHELL GAME H=4 (Tail-4 Exact Acc %%, Mean +/- SD, 3 seeds) ---\n");
    std::printf("%-14s | %12s | %12s | %12s | %12s | Solved@L12 | Seeds @L=12 / @L=64\n",
                "Variant", "ID (L=12)", "Ex (L=32)", "Ex (L=64)", "Ex (L=128)");
    for (int vi = 0; vi < N_VARS; ++vi) {
        std::vector<double> v12, v32, v64, v128;
        int solved = 0;
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = s5[vi * N_SEEDS + si];
            v12.push_back(r.a12); v32.push_back(r.a32); v64.push_back(r.a64); v128.push_back(r.a128);
            if (r.a12 >= 95.0) solved++;
        }
        double m12,s12, m32,s32, m64,s64, m128,s128;
        mean_sd(v12, m12, s12); mean_sd(v32, m32, s32); mean_sd(v64, m64, s64); mean_sd(v128, m128, s128);
        std::printf("%-14s | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f |   %d / 3    | [%.1f,%.1f,%.1f] / [%.1f,%.1f,%.1f]\n",
                    VARIANTS[vi].name, m12, s12, m32, s32, m64, s64, m128, s128, solved,
                    v12[0], v12[1], v12[2], v64[0], v64[1], v64[2]);
    }

    std::printf("\n--- TASK 2: COMBINED LIVE SWAPS + CORRELATED MEMORY H=4 (Acc %%, Mean +/- SD, 3 seeds) ---\n");
    std::printf("%-14s | %12s | %12s | %12s | %12s | Seeds @ExPostUpd\n",
                "Variant", "ID Swp (2)", "ID PostUpd", "Ex Swp (6)", "Ex PostUpd");
    for (int vi = 0; vi < N_VARS; ++vi) {
        std::vector<double> a, b, c, d;
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = cm[vi * N_SEEDS + si];
            a.push_back(r.id_sw); b.push_back(r.id_up); c.push_back(r.ex_sw); d.push_back(r.ex_up);
        }
        double ma,sa, mb,sb, mc,sc, md,sd;
        mean_sd(a, ma, sa); mean_sd(b, mb, sb); mean_sd(c, mc, sc); mean_sd(d, md, sd);
        std::printf("%-14s | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | [%.1f, %.1f, %.1f]\n",
                    VARIANTS[vi].name, ma, sa, mb, sb, mc, sc, md, sd, d[0], d[1], d[2]);
    }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nExp 7C-5 (H=4 split_tau) finished in %.2fs.\n", el);
    return 0;
}
