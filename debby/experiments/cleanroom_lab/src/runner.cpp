#include "model.h"
#include "benchmarks.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>

static int argmax_vec(const real_t *v, int n) {
    int best = 0;
    real_t bv = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

static real_t token_nll(const real_t *logits, int target, int V) {
    real_t mx = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > mx) mx = logits[i];
    real_t s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(logits[i] - mx);
    return -(logits[target] - mx - std::log(s));
}

static real_t cosine_lr(int step, int total_steps, real_t lr_max) {
    int warmup = std::max(1, total_steps / 10);
    if (step < warmup) {
        return lr_max * (real_t)(step + 1) / (real_t)warmup;
    }
    real_t prog = (real_t)(step - warmup) / (real_t)std::max(1, total_steps - warmup);
    real_t lr_min = 0.05 * lr_max;
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + std::cos(3.14159265358979323846 * prog));
}

struct MeanStd {
    double mean = 0.0;
    double sd   = 0.0;
};

static MeanStd calc_stats(const std::vector<double> &xs) {
    MeanStd ms;
    if (xs.empty()) return ms;
    for (double x : xs) ms.mean += x;
    ms.mean /= (double)xs.size();
    if (xs.size() > 1) {
        double var = 0.0;
        for (double x : xs) var += (x - ms.mean) * (x - ms.mean);
        ms.sd = std::sqrt(var / (double)(xs.size() - 1));
    }
    return ms;
}

static int heads_for_arch(ArchType arch) {
    return (arch == ARCH_ALIBI_TRANSFORMER) ? 4 : 2;
}

/* =========================================================================
 *  GATE A: S5 Non-Commutative State Tracking (Train L=12 -> Extrap L=32,64,128)
 * ========================================================================= */
struct GateAResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double acc_12 = 0.0, acc_32 = 0.0, acc_64 = 0.0, acc_128 = 0.0;
};

static GateAResult run_gate_a_single(ArchType arch, uint64_t seed) {
    const int V_in = 12, V_out = 5;
    const int D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int L_train = 12;
    const int n_steps = 800;
    const int batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V_in, V_out, D, D_ff, H, M_slots, n_layers, 160, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 1ULL);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_a_s5(L_train, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), L_train, nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        real_t lr = cosine_lr(step, n_steps, 4e-3);
        model_adamw_step(&m, lr, 1e-4, 1.0);
    }

    auto t1 = std::chrono::steady_clock::now();
    GateAResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_len = [&](int L_eval) -> double {
        std::mt19937_64 erng(900000ULL + (uint64_t)L_eval * 131ULL);
        int correct = 0, total = 0;
        std::vector<real_t> logits((size_t)L_eval * V_out);
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_a_s5(L_eval, erng);
            model_forward(&m, ep.tokens.data(), L_eval, logits.data());
            for (size_t qi = 0; qi < ep.query_pos.size(); ++qi) {
                int pos = ep.query_pos[qi];
                int pred = argmax_vec(logits.data() + (size_t)pos * V_out, V_out);
                if (pred == ep.query_target[qi]) correct++;
                total++;
            }
        }
        return 100.0 * (double)correct / (double)total;
    };

    res.acc_12  = eval_len(12);
    res.acc_32  = eval_len(32);
    res.acc_64  = eval_len(64);
    res.acc_128 = eval_len(128);

    model_free(&m);
    return res;
}

/* =========================================================================
 *  GATE B: Correlated-Key Compositional Recall, Aliasing & Supersession
 * ========================================================================= */
struct GateBResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double id_unch = 0.0, id_sup = 0.0, id_corr_conf = 0.0, id_stale = 0.0;
    double ex_unch = 0.0, ex_sup = 0.0, ex_corr_conf = 0.0, ex_stale = 0.0;
};

static GateBResult run_gate_b_single(ArchType arch, uint64_t seed) {
    const int V = 48;
    const int D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int n_steps = 1100;
    const int batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 160, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 2ULL);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_b_compositional(6, 6, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(),
                                   (int)ep.tokens.size(), nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        real_t lr = cosine_lr(step, n_steps, 4e-3);
        model_adamw_step(&m, lr, 1e-4, 1.0);
    }

    auto t1 = std::chrono::steady_clock::now();
    GateBResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_dist = [&](int d_mid, int d_end, double &unch_acc, double &sup_acc,
                         double &corr_conf, double &stale_err) {
        std::mt19937_64 erng(700000ULL + (uint64_t)d_mid * 37ULL);
        int u_ok = 0, u_tot = 0, s_ok = 0, s_tot = 0;
        int err_tot = 0, err_sib = 0, s_err_tot = 0, s_err_old = 0;

        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_b_compositional(d_mid, d_end, erng);
            int L = (int)ep.tokens.size();
            std::vector<real_t> logits((size_t)L * V);
            model_forward(&m, ep.tokens.data(), L, logits.data());
            for (size_t qi = 0; qi < ep.query_pos.size(); ++qi) {
                int pos = ep.query_pos[qi];
                int pred = argmax_vec(logits.data() + (size_t)pos * V, V);
                int tgt  = ep.query_target[qi];
                bool ok  = (pred == tgt);
                if (ep.query_is_sup[qi]) {
                    s_tot++;
                    if (ok) s_ok++;
                    else {
                        s_err_tot++;
                        if (pred == ep.query_old_val[qi]) s_err_old++;
                    }
                } else {
                    u_tot++;
                    if (ok) u_ok++;
                }
                if (!ok) {
                    err_tot++;
                    if (pred == ep.query_sib_val[qi]) err_sib++;
                }
            }
        }
        unch_acc  = 100.0 * (double)u_ok / (double)std::max(1, u_tot);
        sup_acc   = 100.0 * (double)s_ok / (double)std::max(1, s_tot);
        corr_conf = err_tot > 0 ? (100.0 * (double)err_sib / (double)err_tot) : 0.0;
        stale_err = s_err_tot > 0 ? (100.0 * (double)s_err_old / (double)s_err_tot) : 0.0;
    };

    eval_dist(6,  6,  res.id_unch, res.id_sup, res.id_corr_conf, res.id_stale);
    eval_dist(30, 30, res.ex_unch, res.ex_sup, res.ex_corr_conf, res.ex_stale);

    model_free(&m);
    return res;
}

/* =========================================================================
 *  GATE C: Stateful Autoregressive LM + Extrapolation + Bare-Metal Latency
 * ========================================================================= */
struct GateCResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double id_ppl = 0.0, id_ans_nll = 0.0, id_unch = 0.0, id_sup = 0.0;
    double ex_ppl = 0.0, ex_ans_nll = 0.0, ex_unch = 0.0, ex_sup = 0.0;
    double us_per_tok_64  = 0.0;
    double us_per_tok_256 = 0.0;
};

static GateCResult run_gate_c_single(ArchType arch, uint64_t seed) {
    const int V = 48;
    const int D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int n_steps = 1200;
    const int batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 300, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 3ULL);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_c_lm(2, 2, rng); /* L = 60 tokens */
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(),
                                   (int)ep.tokens.size(), nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        real_t lr = cosine_lr(step, n_steps, 4e-3);
        model_adamw_step(&m, lr, 1e-4, 1.0);
    }

    auto t1 = std::chrono::steady_clock::now();
    GateCResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_lm = [&](int c_mid, int c_end, double &ppl, double &ans_nll,
                       double &unch_acc, double &sup_acc) {
        std::mt19937_64 erng(500000ULL + (uint64_t)c_mid * 53ULL);
        double tot_nll = 0.0;
        int tot_toks = 0;
        double a_nll = 0.0;
        int a_tot = 0;
        int u_ok = 0, u_tot = 0, s_ok = 0, s_tot = 0;

        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_c_lm(c_mid, c_end, erng);
            int L = (int)ep.tokens.size();
            std::vector<real_t> logits((size_t)L * V);
            model_forward(&m, ep.tokens.data(), L, logits.data());
            for (int t = 0; t < L; ++t) {
                tot_nll += token_nll(logits.data() + (size_t)t * V, ep.targets[t], V);
                tot_toks++;
            }
            for (size_t qi = 0; qi < ep.query_pos.size(); ++qi) {
                int pos = ep.query_pos[qi];
                int tgt = ep.query_target[qi];
                a_nll += token_nll(logits.data() + (size_t)pos * V, tgt, V);
                a_tot++;
                int pred = argmax_vec(logits.data() + (size_t)pos * V, V);
                if (ep.query_is_sup[qi]) {
                    s_tot++;
                    if (pred == tgt) s_ok++;
                } else {
                    u_tot++;
                    if (pred == tgt) u_ok++;
                }
            }
        }
        ppl      = std::exp(tot_nll / (double)std::max(1, tot_toks));
        ans_nll  = a_nll / (double)std::max(1, a_tot);
        unch_acc = 100.0 * (double)u_ok / (double)std::max(1, u_tot);
        sup_acc  = 100.0 * (double)s_ok / (double)std::max(1, s_tot);
    };

    eval_lm(2,  2,  res.id_ppl, res.id_ans_nll, res.id_unch, res.id_sup); /* L = 60 */
    eval_lm(10, 10, res.ex_ppl, res.ex_ans_nll, res.ex_unch, res.ex_sup); /* L = 124 (2.1x) */

    model_free(&m);
    return res;
}

static void benchmark_cpu_latency(double us64[ARCH_COUNT], double us256[ARCH_COUNT]) {
    const int V = 48, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    std::vector<int> toks256(256);
    for (int i = 0; i < 256; ++i) toks256[i] = (i * 11 + 3) % V;
    std::vector<real_t> logits((size_t)256 * V);

    for (int a = 0; a < ARCH_COUNT; ++a) {
        ArchType arch = static_cast<ArchType>(a);
        SeqModel m;
        model_init(&m, arch, V, V, D, D_ff, heads_for_arch(arch), M_slots, n_layers, 300, 42ULL);

        /* Warmup */
        for (int r = 0; r < 10; ++r) model_forward(&m, toks256.data(), 64, logits.data());

        const int reps64 = 120;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps64; ++r) model_forward(&m, toks256.data(), 64, logits.data());
        auto t1 = std::chrono::steady_clock::now();
        us64[a] = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)(reps64 * 64);

        const int reps256 = 40;
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps256; ++r) model_forward(&m, toks256.data(), 256, logits.data());
        auto t3 = std::chrono::steady_clock::now();
        us256[a] = std::chrono::duration<double, std::micro>(t3 - t2).count() / (double)(reps256 * 256);

        model_free(&m);
    }
}

/* Simple thread-pool over jobs */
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

int main() {
    const int N_SEEDS = 3;
    const uint64_t SEEDS[N_SEEDS] = {101ULL, 202ULL, 303ULL};
    const int N_THREADS = 4;

    std::printf("================================================================================\n");
    std::printf("  CLEAN-ROOM ZERO-ATTENTION vs ALiBi TRANSFORMER HEAD-TO-HEAD FALSIFICATION LAB\n");
    std::printf("  Stack: Pure C11 Math Kernels + C++20 Harness | D=32, D_ff=48, 2 Layers, 3 Seeds\n");
    std::printf("================================================================================\n\n");
    std::fflush(stdout);

    /* ---------- GATE A ---------- */
    std::printf("[Running Gate A: S5 Non-Commutative Group State Tracking (Train L=12 -> 32, 64, 128)]...\n");
    std::fflush(stdout);

    std::vector<GateAResult> resA((size_t)ARCH_COUNT * N_SEEDS);
    parallel_for(ARCH_COUNT * N_SEEDS, N_THREADS, [&](int idx) {
        int a = idx / N_SEEDS;
        int s = idx % N_SEEDS;
        resA[idx] = run_gate_a_single(static_cast<ArchType>(a), SEEDS[s]);
    });

    std::printf("\n--- GATE A RESULTS (Tail-4 Exact Accuracy %%, Mean +/- SD over %d seeds) ---\n", N_SEEDS);
    std::printf("%-20s | %6s | %6s | %13s | %13s | %13s | %13s\n",
                "Architecture", "Params", "Trn(s)", "ID (L=12)", "Extrap(L=32)", "Extrap(L=64)", "Extrap(L=128)");
    std::printf("---------------------+--------+--------+---------------+---------------+---------------+--------------\n");
    for (int a = 0; a < ARCH_COUNT; ++a) {
        std::vector<double> a12, a32, a64, a128, ts;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resA[a * N_SEEDS + s];
            np = r.n_params;
            ts.push_back(r.train_sec);
            a12.push_back(r.acc_12);
            a32.push_back(r.acc_32);
            a64.push_back(r.acc_64);
            a128.push_back(r.acc_128);
        }
        auto s12 = calc_stats(a12), s32 = calc_stats(a32), s64 = calc_stats(a64), s128 = calc_stats(a128), st = calc_stats(ts);
        std::printf("%-20s | %6zu | %5.1fs | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f\n",
                    arch_name(static_cast<ArchType>(a)), np, st.mean,
                    s12.mean, s12.sd, s32.mean, s32.sd, s64.mean, s64.sd, s128.mean, s128.sd);
    }
    std::printf("\n");
    std::fflush(stdout);

    /* ---------- GATE B ---------- */
    std::printf("[Running Gate B: Correlated-Key Compositional Recall, Aliasing & Supersession]...\n");
    std::fflush(stdout);

    std::vector<GateBResult> resB((size_t)ARCH_COUNT * N_SEEDS);
    parallel_for(ARCH_COUNT * N_SEEDS, N_THREADS, [&](int idx) {
        int a = idx / N_SEEDS;
        int s = idx % N_SEEDS;
        resB[idx] = run_gate_b_single(static_cast<ArchType>(a), SEEDS[s]);
    });

    std::printf("\n--- GATE B RESULTS (Exact (Color x Object -> Unique Loc) Acc %%, Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %6s | %11s | %11s | %11s | %11s | %8s | %8s\n",
                "Architecture", "Params", "Trn(s)", "ID Unch", "ID Sup", "Ex Unch", "Ex Sup", "ExSibErr", "ExStale");
    std::printf("---------------------+--------+--------+-------------+-------------+-------------+-------------+----------+---------\n");
    for (int a = 0; a < ARCH_COUNT; ++a) {
        std::vector<double> iu, is, eu, es, ec, est, ts;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resB[a * N_SEEDS + s];
            np = r.n_params; ts.push_back(r.train_sec);
            iu.push_back(r.id_unch); is.push_back(r.id_sup);
            eu.push_back(r.ex_unch); es.push_back(r.ex_sup);
            ec.push_back(r.ex_corr_conf); est.push_back(r.ex_stale);
        }
        auto miu = calc_stats(iu), mis = calc_stats(is), meu = calc_stats(eu), mes = calc_stats(es);
        auto mec = calc_stats(ec), mest = calc_stats(est), mt = calc_stats(ts);
        std::printf("%-20s | %6zu | %5.1fs | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %6.1f%%  | %6.1f%%\n",
                    arch_name(static_cast<ArchType>(a)), np, mt.mean,
                    miu.mean, miu.sd, mis.mean, mis.sd, meu.mean, meu.sd, mes.mean, mes.sd,
                    mec.mean, mest.mean);
    }
    std::printf("\n");
    std::fflush(stdout);

    /* ---------- GATE C ---------- */
    std::printf("[Running Gate C: Full Autoregressive Stateful LM + Extrapolation + CPU Latency]...\n");
    std::fflush(stdout);

    std::vector<GateCResult> resC((size_t)ARCH_COUNT * N_SEEDS);
    parallel_for(ARCH_COUNT * N_SEEDS, N_THREADS, [&](int idx) {
        int a = idx / N_SEEDS;
        int s = idx % N_SEEDS;
        resC[idx] = run_gate_c_single(static_cast<ArchType>(a), SEEDS[s]);
    });

    double us64[ARCH_COUNT], us256[ARCH_COUNT];
    benchmark_cpu_latency(us64, us256);

    std::printf("\n--- GATE C RESULTS (All-Token CE LM, ID L=60 vs Extrap L=124, Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %7s | %7s | %7s | %7s | %11s | %11s | %8s | %8s\n",
                "Architecture", "Params", "ID PPL", "Ex PPL", "ID aNLL", "Ex aNLL",
                "Ex Unch %", "Ex Sup %", "us/t@64", "us/t@256");
    std::printf("---------------------+--------+---------+---------+---------+---------+-------------+-------------+----------+---------\n");
    for (int a = 0; a < ARCH_COUNT; ++a) {
        std::vector<double> ip, ep, ia, ea, eu, es;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resC[a * N_SEEDS + s];
            np = r.n_params;
            ip.push_back(r.id_ppl); ep.push_back(r.ex_ppl);
            ia.push_back(r.id_ans_nll); ea.push_back(r.ex_ans_nll);
            eu.push_back(r.ex_unch); es.push_back(r.ex_sup);
        }
        auto mip = calc_stats(ip), mep = calc_stats(ep), mia = calc_stats(ia), mea = calc_stats(ea);
        auto meu = calc_stats(eu), mes = calc_stats(es);
        std::printf("%-20s | %6zu | %7.3f | %7.3f | %7.3f | %7.3f | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %7.1fus | %7.1fus\n",
                    arch_name(static_cast<ArchType>(a)), np,
                    mip.mean, mep.mean, mia.mean, mea.mean,
                    meu.mean, meu.sd, mes.mean, mes.sd,
                    us64[a], us256[a]);
    }
    std::printf("\nDone.\n");
    return 0;
}
