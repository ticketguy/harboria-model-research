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
 *  PHASE 7C-2: NON-ABELIAN S5 SHELL GAME & LIVE SWAP+MEMORY VALIDATION
 *  Replicates exact Phase 2B cleanroom_lab/src/runner_audit_khlv2.cpp tasks:
 *    1) S5 Shell Game (train L=12 -> eval L=12, 32, 64, 128; 200 eps, tail-4)
 *    2) Combined Correlated Memory + Live Swaps (train 1..3 swaps -> eval 2 & 6 swaps)
 *  Tests KHL-v2 (ARCH_KHL_V2, D=32, H=2, d=16, L=2, D_ff=48) across 3 seeds
 *  for:
 *    - default        (b_gate4 = [0.0,  0.0],  tau0 = [1.000, 1.000])
 *    - low_tau_m2     (b_gate4 = [-2.0, -2.0], tau0 = [0.238, 0.238]) [Report 11 text]
 *    - low_tau_m3     (b_gate4 = [-3.0, -3.0], tau0 = [0.095, 0.095]) [Phase 7B code]
 *    - split_tau_m2   (b_gate4 = [-2.0,  0.0], tau0 = [0.238, 1.000])
 *    - split_tau_m3   (b_gate4 = [-3.0,  0.0], tau0 = [0.095, 1.000])
 *  Also logs post-training b_gate4[l][h] and runtime effective tau on swap
 *  vs non-swap tokens to inspect whether SGD recovers tau -> 2.0 when needed.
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

static const real_t *khl_v2_ws_tau_ptr(const SeqModel *m, int layer_idx, int L) {
    int D = m->D, H = m->H;
    return m->seq_ws[layer_idx].buf
         + (size_t)(L + 1) * D
         + (size_t)14 * L * D
         + (size_t)5 * L * H;
}

/* Exact copy of gen_combined_swap_memory from cleanroom_lab/src/runner_audit_khlv2.cpp */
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

struct Variant {
    const char *name;
    double b_h0;
    double b_h1;
};

static const Variant VARIANTS[] = {
    { "default_0.0",    0.0,  0.0 },
    { "low_tau_-2.0",  -2.0, -2.0 },
    { "low_tau_-3.0",  -3.0, -3.0 },
    { "split_tau_-2.0",-2.0,  0.0 },
    { "split_tau_-3.0",-3.0,  0.0 }
};
static constexpr int N_VARS = (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]));

static void apply_variant_b4(SeqModel *m, const Variant &v) {
    for (int l = 0; l < m->n_layers; ++l) {
        for (int h = 0; h < m->H; ++h) {
            m->blocks[l].seq.b_gate4[h] = (h % 2 == 0) ? v.b_h0 : v.b_h1;
        }
    }
}

struct LearnedTauRow {
    std::string task;
    std::string variant;
    int seed_idx;
    uint64_t seed_val;
    int layer;
    int head;
    double init_b4;
    double final_b4;
    double bias_tau;
    double eff_tau_swap;
    double eff_tau_other;
};

struct S5Res {
    size_t np = 0;
    double a12 = 0, a32 = 0, a64 = 0, a128 = 0;
    double final_loss = 0;
    std::vector<LearnedTauRow> tau_rows;
};

static S5Res run_s5_one(const Variant &v, int seed_idx, uint64_t seed) {
    SeqModel m;
    model_init(&m, ARCH_KHL_V2, 12, 5, 32, 48, 2, 16, 2, 160, seed);
    apply_variant_b4(&m, v);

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

    auto ev = [&](int L, bool record_tau, std::vector<LearnedTauRow> *rows) {
        std::mt19937_64 erng(900000ULL + (uint64_t)L * 131ULL);
        int ok = 0, tot = 0;
        std::vector<real_t> lg((size_t)L * 5);
        double sw_sum[2][2] = {{0}}, ot_sum[2][2] = {{0}};
        int sw_cnt = 0, ot_cnt = 0;
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_a_s5(L, erng);
            model_forward(&m, ep.tokens.data(), L, lg.data());
            for (size_t q = 0; q < ep.query_pos.size(); ++q) {
                if (argmax_vec(lg.data() + (size_t)ep.query_pos[q] * 5, 5) == ep.query_target[q]) ok++;
                tot++;
            }
            if (record_tau && e < 40) {
                for (int t = 0; t < L; ++t) {
                    bool is_sw = (ep.tokens[t] >= 1 && ep.tokens[t] <= 10);
                    if (is_sw) sw_cnt++; else ot_cnt++;
                    for (int l = 0; l < m.n_layers; ++l) {
                        const real_t *tau = khl_v2_ws_tau_ptr(&m, l, L);
                        for (int h = 0; h < m.H; ++h) {
                            double tv = tau[(size_t)t * m.H + h];
                            if (is_sw) sw_sum[l][h] += tv;
                            else       ot_sum[l][h] += tv;
                        }
                    }
                }
            }
        }
        if (record_tau && rows) {
            for (int l = 0; l < m.n_layers; ++l) {
                for (int h = 0; h < m.H; ++h) {
                    double fb = m.blocks[l].seq.b_gate4[h];
                    rows->push_back({
                        "S5_shell_game", v.name, seed_idx, seed, l, h,
                        (h == 0 ? v.b_h0 : v.b_h1), fb, 2.0 * sigmoid_f(fb),
                        sw_sum[l][h] / std::max(1, sw_cnt),
                        ot_sum[l][h] / std::max(1, ot_cnt)
                    });
                }
            }
        }
        return 100.0 * ok / tot;
    };

    S5Res r;
    r.np = m.n_params;
    r.final_loss = last_loss;
    r.a12  = ev(12, false, nullptr);
    r.a32  = ev(32, true, &r.tau_rows);
    r.a64  = ev(64, false, nullptr);
    r.a128 = ev(128, false, nullptr);
    model_free(&m);
    return r;
}

struct CombRes {
    size_t np = 0;
    double id_sw = 0, id_up = 0, ex_sw = 0, ex_up = 0;
    double final_loss = 0;
    std::vector<LearnedTauRow> tau_rows;
};

static CombRes run_comb_one(const Variant &v, int seed_idx, uint64_t seed) {
    SeqModel m;
    model_init(&m, ARCH_KHL_V2, 48, 48, 32, 48, 2, 16, 2, 160, seed);
    apply_variant_b4(&m, v);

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

    auto ev = [&](int n_sw, int n_d, double &sw_acc, double &up_acc,
                  bool record_tau, std::vector<LearnedTauRow> *rows) {
        std::mt19937_64 erng(600000ULL + (uint64_t)n_sw * 41ULL);
        int swo = 0, swt = 0, upo = 0, upt = 0;
        double sw_sum[2][2] = {{0}}, ot_sum[2][2] = {{0}};
        int sw_cnt = 0, ot_cnt = 0;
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
            if (record_tau && e < 40) {
                for (int t = 0; t < L; ++t) {
                    bool is_sw = (ep.tokens[t] == 28 || ep.tokens[t] == 29);
                    if (is_sw) sw_cnt++; else ot_cnt++;
                    for (int l = 0; l < m.n_layers; ++l) {
                        const real_t *tau = khl_v2_ws_tau_ptr(&m, l, L);
                        for (int h = 0; h < m.H; ++h) {
                            double tv = tau[(size_t)t * m.H + h];
                            if (is_sw) sw_sum[l][h] += tv;
                            else       ot_sum[l][h] += tv;
                        }
                    }
                }
            }
        }
        sw_acc = 100.0 * swo / std::max(1, swt);
        up_acc = 100.0 * upo / std::max(1, upt);
        if (record_tau && rows) {
            for (int l = 0; l < m.n_layers; ++l) {
                for (int h = 0; h < m.H; ++h) {
                    double fb = m.blocks[l].seq.b_gate4[h];
                    rows->push_back({
                        "Combined_swap_mem", v.name, seed_idx, seed, l, h,
                        (h == 0 ? v.b_h0 : v.b_h1), fb, 2.0 * sigmoid_f(fb),
                        sw_sum[l][h] / std::max(1, sw_cnt),
                        ot_sum[l][h] / std::max(1, ot_cnt)
                    });
                }
            }
        }
    };

    CombRes r;
    r.np = m.n_params;
    r.final_loss = last_loss;
    ev(2, 4,  r.id_sw, r.id_up, false, nullptr);
    ev(6, 12, r.ex_sw, r.ex_up, true, &r.tau_rows);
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
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }
    fs::create_directories(out_dir);

    const int N_SEEDS = 3;
    const uint64_t SEEDS[N_SEEDS] = {101ULL, 202ULL, 303ULL};
    const int N_THREADS = 4;

    auto t0 = std::chrono::steady_clock::now();
    std::printf("================================================================================================\n");
    std::printf("  PHASE 7C-2: NON-ABELIAN S5 SHELL GAME & COMBINED SWAP+MEMORY (KHL-v2, 3 SEEDS)\n");
    std::printf("  Exact Phase 2B protocol | Testing default(0.0), low_tau(-2.0 & -3.0), split_tau(-2.0 & -3.0)\n");
    std::printf("================================================================================================\n\n");
    std::fflush(stdout);

    std::vector<S5Res> s5(N_VARS * N_SEEDS);
    parallel_for(N_VARS * N_SEEDS, N_THREADS, [&](int idx) {
        int vi = idx / N_SEEDS, si = idx % N_SEEDS;
        s5[idx] = run_s5_one(VARIANTS[vi], si + 1, SEEDS[si]);
    });

    std::vector<CombRes> cm(N_VARS * N_SEEDS);
    parallel_for(N_VARS * N_SEEDS, N_THREADS, [&](int idx) {
        int vi = idx / N_SEEDS, si = idx % N_SEEDS;
        cm[idx] = run_comb_one(VARIANTS[vi], si + 1, SEEDS[si]);
    });

    /* Write CSVs */
    FILE *fs5 = std::fopen((out_dir + "/exp7c2_s5_swaps.csv").c_str(), "w");
    std::fprintf(fs5, "variant,b_h0,b_h1,seed_idx,seed_val,params,final_loss,acc_L12,acc_L32,acc_L64,acc_L128\n");
    for (int vi = 0; vi < N_VARS; ++vi) {
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = s5[vi * N_SEEDS + si];
            std::fprintf(fs5, "%s,%.1f,%.1f,%d,%llu,%zu,%.5f,%.3f,%.3f,%.3f,%.3f\n",
                         VARIANTS[vi].name, VARIANTS[vi].b_h0, VARIANTS[vi].b_h1,
                         si + 1, (unsigned long long)SEEDS[si], r.np, r.final_loss,
                         r.a12, r.a32, r.a64, r.a128);
        }
    }
    std::fclose(fs5);

    FILE *fcm = std::fopen((out_dir + "/exp7c2_combined_swap_mem.csv").c_str(), "w");
    std::fprintf(fcm, "variant,b_h0,b_h1,seed_idx,seed_val,params,final_loss,id_swapped_2,id_postupd,ex_swapped_6,ex_postupd\n");
    for (int vi = 0; vi < N_VARS; ++vi) {
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = cm[vi * N_SEEDS + si];
            std::fprintf(fcm, "%s,%.1f,%.1f,%d,%llu,%zu,%.5f,%.3f,%.3f,%.3f,%.3f\n",
                         VARIANTS[vi].name, VARIANTS[vi].b_h0, VARIANTS[vi].b_h1,
                         si + 1, (unsigned long long)SEEDS[si], r.np, r.final_loss,
                         r.id_sw, r.id_up, r.ex_sw, r.ex_up);
        }
    }
    std::fclose(fcm);

    FILE *ftau = std::fopen((out_dir + "/exp7c2_learned_tau.csv").c_str(), "w");
    std::fprintf(ftau, "task,variant,seed_idx,seed_val,layer,head,init_b4,final_b4,bias_tau,eff_tau_swap,eff_tau_other\n");
    auto dump_tau = [&](const std::vector<LearnedTauRow> &rows) {
        for (const auto &t : rows) {
            std::fprintf(ftau, "%s,%s,%d,%llu,%d,%d,%.3f,%.4f,%.4f,%.4f,%.4f\n",
                         t.task.c_str(), t.variant.c_str(), t.seed_idx, (unsigned long long)t.seed_val,
                         t.layer, t.head, t.init_b4, t.final_b4, t.bias_tau,
                         t.eff_tau_swap, t.eff_tau_other);
        }
    };
    for (const auto &r : s5) dump_tau(r.tau_rows);
    for (const auto &r : cm) dump_tau(r.tau_rows);
    std::fclose(ftau);

    /* Print summary tables */
    std::printf("--- TASK 1: S5 SHELL GAME (Tail-4 Exact Acc %%, Mean +/- SD, 3 seeds) ---\n");
    std::printf("%-16s | %12s | %12s | %12s | %12s | %s\n",
                "Variant", "ID (L=12)", "Ex (L=32)", "Ex (L=64)", "Ex (L=128)", "Individual Seeds @L=64");
    std::printf("-----------------+--------------+--------------+--------------+--------------+-------------------------\n");
    for (int vi = 0; vi < N_VARS; ++vi) {
        std::vector<double> v12, v32, v64, v128;
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = s5[vi * N_SEEDS + si];
            v12.push_back(r.a12); v32.push_back(r.a32); v64.push_back(r.a64); v128.push_back(r.a128);
        }
        double m12,s12, m32,s32, m64,s64, m128,s128;
        mean_sd(v12, m12, s12); mean_sd(v32, m32, s32); mean_sd(v64, m64, s64); mean_sd(v128, m128, s128);
        std::printf("%-16s | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | [%.1f, %.1f, %.1f]\n",
                    VARIANTS[vi].name, m12, s12, m32, s32, m64, s64, m128, s128, v64[0], v64[1], v64[2]);
    }

    std::printf("\n--- TASK 2: COMBINED LIVE SWAPS + CORRELATED MEMORY (Acc %%, Mean +/- SD, 3 seeds) ---\n");
    std::printf("%-16s | %12s | %12s | %12s | %12s | %s\n",
                "Variant", "ID Swp (2)", "ID PostUpd", "Ex Swp (6)", "Ex PostUpd", "Individual Seeds @ExSwp");
    std::printf("-----------------+--------------+--------------+--------------+--------------+-------------------------\n");
    for (int vi = 0; vi < N_VARS; ++vi) {
        std::vector<double> a, b, c, d;
        for (int si = 0; si < N_SEEDS; ++si) {
            const auto &r = cm[vi * N_SEEDS + si];
            a.push_back(r.id_sw); b.push_back(r.id_up); c.push_back(r.ex_sw); d.push_back(r.ex_up);
        }
        double ma,sa, mb,sb, mc,sc, md,sd;
        mean_sd(a, ma, sa); mean_sd(b, mb, sb); mean_sd(c, mc, sc); mean_sd(d, md, sd);
        std::printf("%-16s | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | [%.1f, %.1f, %.1f]\n",
                    VARIANTS[vi].name, ma, sa, mb, sb, mc, sc, md, sd, c[0], c[1], c[2]);
    }

    std::printf("\n--- POST-TRAINING LEARNED b_gate4 & EFFECTIVE tau (Mean over 3 seeds) ---\n");
    std::printf("%-17s | %-15s | L0H0 (b4 / sw / ot) | L0H1 (b4 / sw / ot) | L1H0 (b4 / sw / ot) | L1H1 (b4 / sw / ot)\n",
                "Task", "Variant");
    auto print_tau_summary = [&](const char *tname, bool is_s5) {
        for (int vi = 0; vi < N_VARS; ++vi) {
            double b4[2][2] = {{0}}, sw[2][2] = {{0}}, ot[2][2] = {{0}};
            for (int si = 0; si < N_SEEDS; ++si) {
                const auto &rows = is_s5 ? s5[vi * N_SEEDS + si].tau_rows : cm[vi * N_SEEDS + si].tau_rows;
                for (const auto &r : rows) {
                    b4[r.layer][r.head] += r.final_b4 / N_SEEDS;
                    sw[r.layer][r.head] += r.eff_tau_swap / N_SEEDS;
                    ot[r.layer][r.head] += r.eff_tau_other / N_SEEDS;
                }
            }
            std::printf("%-17s | %-15s | %+5.2f / %.2f / %.2f | %+5.2f / %.2f / %.2f | %+5.2f / %.2f / %.2f | %+5.2f / %.2f / %.2f\n",
                        tname, VARIANTS[vi].name,
                        b4[0][0], sw[0][0], ot[0][0],
                        b4[0][1], sw[0][1], ot[0][1],
                        b4[1][0], sw[1][0], ot[1][0],
                        b4[1][1], sw[1][1], ot[1][1]);
        }
    };
    print_tau_summary("S5_shell_game", true);
    print_tau_summary("Combined_swap_mem", false);

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nExp 7C-2 finished in %.2fs.\n", el);
    return 0;
}
