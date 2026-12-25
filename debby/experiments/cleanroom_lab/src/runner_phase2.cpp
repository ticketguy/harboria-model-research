#include "model.h"
#include "benchmarks.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    if (step < warmup) return lr_max * (real_t)(step + 1) / (real_t)warmup;
    real_t prog = (real_t)(step - warmup) / (real_t)std::max(1, total_steps - warmup);
    real_t lr_min = 0.05 * lr_max;
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + std::cos(3.14159265358979323846 * prog));
}

struct MeanStd { double mean = 0.0, sd = 0.0; };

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
    return (arch == ARCH_ALIBI_TRANSFORMER || arch == ARCH_NOPE_TRANSFORMER) ? 4 : 2;
}

static const ArchType P2_ARCHS[] = {
    ARCH_NOPE_TRANSFORMER,
    ARCH_ALIBI_TRANSFORMER,
    ARCH_HOUSEHOLDER_DELTA,
    ARCH_KALMAN_LAPLACE,
    ARCH_KHL_UNIFIED
};
static constexpr int N_P2 = (int)(sizeof(P2_ARCHS) / sizeof(P2_ARCHS[0]));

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

/* =========================================================================
 *  GATE A: S5 Shell Game (Train L=12 -> Extrap L=32, 64, 128)
 * ========================================================================= */
struct GateAResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double acc_12 = 0.0, acc_32 = 0.0, acc_64 = 0.0, acc_128 = 0.0;
};

static GateAResult run_gate_a(ArchType arch, uint64_t seed) {
    const int V_in = 12, V_out = 5, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int L_train = 12, n_steps = 1000, batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V_in, V_out, D, D_ff, H, M_slots, n_layers, 160, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 11ULL);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_a_s5(L_train, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), L_train, nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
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
 *  GATE B: Correlated-Key Look-Alike Memory & Updates (5x Extrap)
 * ========================================================================= */
struct GateBResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double id_unch = 0.0, id_sup = 0.0, ex_unch = 0.0, ex_sup = 0.0;
};

static GateBResult run_gate_b(ArchType arch, uint64_t seed) {
    const int V = 48, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int n_steps = 1100, batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 160, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 22ULL);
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
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }

    auto t1 = std::chrono::steady_clock::now();
    GateBResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_dist = [&](int d_mid, int d_end, double &unch_acc, double &sup_acc) {
        std::mt19937_64 erng(700000ULL + (uint64_t)d_mid * 37ULL);
        int u_ok = 0, u_tot = 0, s_ok = 0, s_tot = 0;
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_b_compositional(d_mid, d_end, erng);
            int L = (int)ep.tokens.size();
            std::vector<real_t> logits((size_t)L * V);
            model_forward(&m, ep.tokens.data(), L, logits.data());
            for (size_t qi = 0; qi < ep.query_pos.size(); ++qi) {
                int pos = ep.query_pos[qi];
                int pred = argmax_vec(logits.data() + (size_t)pos * V, V);
                bool ok = (pred == ep.query_target[qi]);
                if (ep.query_is_sup[qi]) { s_tot++; if (ok) s_ok++; }
                else                     { u_tot++; if (ok) u_ok++; }
            }
        }
        unch_acc = 100.0 * (double)u_ok / (double)std::max(1, u_tot);
        sup_acc  = 100.0 * (double)s_ok / (double)std::max(1, s_tot);
    };

    eval_dist(6,  6,  res.id_unch, res.id_sup);
    eval_dist(30, 30, res.ex_unch, res.ex_sup);
    model_free(&m);
    return res;
}

/* =========================================================================
 *  GATE C (FIXED): Full Autoregressive Story Reading + Factual Q&A
 *  100% pure unweighted all-token CE; clean [QUERY, col, obj, loc] Q&A;
 *  Train: 1+1 filler clauses (L=48) -> Extrap: 8+8 filler clauses (L=104, 8x filler)
 * ========================================================================= */
static Episode gen_gate_c_clean(int n_mid, int n_end, std::mt19937_64 &rng) {
    int colors[4]  = {1, 2, 3, 4};
    int objects[4] = {5, 6, 7, 8};
    int locs[16];
    std::iota(locs, locs + 16, 9);
    std::shuffle(colors,  colors + 4,  rng);
    std::shuffle(objects, objects + 4, rng);
    std::shuffle(locs,    locs + 16,   rng);

    struct Fact { int col, obj, init_loc, curr_loc; bool sup; };
    std::vector<Fact> facts;
    for (int ci = 0; ci < 2; ++ci)
        for (int oi = 0; oi < 2; ++oi) {
            int idx = ci * 2 + oi;
            facts.push_back({colors[ci], objects[oi], locs[idx], locs[idx], false});
        }
    std::shuffle(facts.begin(), facts.end(), rng);

    std::vector<int> seq;
    seq.push_back(0); /* [BOS] */
    for (const auto &f : facts) {
        seq.push_back(f.col); seq.push_back(f.obj);
        seq.push_back(25);    seq.push_back(f.init_loc);
    }

    std::uniform_int_distribution<int> sub_d(28, 32), vrb_d(33, 37), adj_d(38, 42), nun_d(43, 47);
    auto append_filler = [&](int n) {
        for (int c = 0; c < n; ++c) {
            seq.push_back(sub_d(rng)); seq.push_back(vrb_d(rng));
            seq.push_back(adj_d(rng)); seq.push_back(nun_d(rng));
        }
    };
    append_filler(n_mid);

    std::vector<int> sup_idx = {0, 1, 2, 3};
    std::shuffle(sup_idx.begin(), sup_idx.end(), rng);
    for (int k = 0; k < 2; ++k) {
        Fact &f = facts[sup_idx[k]];
        f.curr_loc = locs[4 + k];
        f.sup = true;
        seq.push_back(f.col); seq.push_back(f.obj);
        seq.push_back(26);    seq.push_back(f.curr_loc);
    }
    append_filler(n_end);

    struct QR { int pos, tgt, is_sup; };
    std::vector<QR> qrs;
    std::vector<int> q_ord = {0, 1, 2, 3};
    std::shuffle(q_ord.begin(), q_ord.end(), rng);
    for (int qi : q_ord) {
        const Fact &f = facts[qi];
        seq.push_back(27); /* [QUERY] */
        seq.push_back(f.col);
        int ans_in_pos = (int)seq.size();
        seq.push_back(f.obj); /* next token is f.curr_loc */
        seq.push_back(f.curr_loc);
        qrs.push_back({ans_in_pos, f.curr_loc, f.sup ? 1 : 0});
    }

    Episode ep;
    int L = (int)seq.size() - 1;
    ep.tokens.resize(L);
    ep.targets.resize(L);
    for (int t = 0; t < L; ++t) {
        ep.tokens[t]  = seq[t];
        ep.targets[t] = seq[t + 1];
    }
    for (const auto &qr : qrs) {
        ep.query_pos.push_back(qr.pos);
        ep.query_target.push_back(qr.tgt);
        ep.query_is_sup.push_back(qr.is_sup);
    }
    return ep;
}

struct GateCResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double id_ppl = 0.0, ex_ppl = 0.0;
    double id_anll = 0.0, ex_anll = 0.0;
    double id_unch = 0.0, id_sup = 0.0, ex_unch = 0.0, ex_sup = 0.0;
};

static GateCResult run_gate_c(ArchType arch, uint64_t seed) {
    const int V = 48, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int n_steps = 2200, batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 160, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 33ULL);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_c_clean(1, 1, rng); /* L = 48 */
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(),
                                   (int)ep.tokens.size(), nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }

    auto t1 = std::chrono::steady_clock::now();
    GateCResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_lm = [&](int c_mid, int c_end, double &ppl, double &anll,
                       double &unch, double &sup) {
        std::mt19937_64 erng(500000ULL + (uint64_t)c_mid * 53ULL);
        double tot_nll = 0.0, a_nll = 0.0;
        int tot_toks = 0, a_tot = 0, u_ok = 0, u_tot = 0, s_ok = 0, s_tot = 0;
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_c_clean(c_mid, c_end, erng);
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
                if (ep.query_is_sup[qi]) { s_tot++; if (pred == tgt) s_ok++; }
                else                     { u_tot++; if (pred == tgt) u_ok++; }
            }
        }
        ppl  = std::exp(tot_nll / (double)std::max(1, tot_toks));
        anll = a_nll / (double)std::max(1, a_tot);
        unch = 100.0 * (double)u_ok / (double)std::max(1, u_tot);
        sup  = 100.0 * (double)s_ok / (double)std::max(1, s_tot);
    };

    eval_lm(1, 1, res.id_ppl, res.id_anll, res.id_unch, res.id_sup); /* L = 48 */
    eval_lm(8, 8, res.ex_ppl, res.ex_anll, res.ex_unch, res.ex_sup); /* L = 104 (8x filler) */
    model_free(&m);
    return res;
}

/* =========================================================================
 *  GATE D: Real Natural English Language Modeling (Character-Level ASCII)
 *  Zero synthetic rules — genuine English prose & docs (unseen held-out topics)
 *  Train L=64 -> Eval Unseen Test BPC at L=64 (ID) and L=192 (3x Extrap)
 * ========================================================================= */
static std::vector<int> load_ascii_tokens(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<int> toks;
    if (!f) return toks;
    char ch;
    while (f.get(ch)) {
        unsigned char uc = (unsigned char)ch;
        if (uc == '\n') toks.push_back(0);
        else if (uc >= 32 && uc <= 126) toks.push_back((int)(uc - 31));
        else toks.push_back(1); /* map other whitespace to space */
    }
    return toks;
}

struct GateDResult {
    size_t n_params = 0;
    double train_sec = 0.0;
    double test_bpc_64  = 0.0;
    double test_ppl_64  = 0.0;
    double test_bpc_192 = 0.0;
    double test_ppl_192 = 0.0;
};

static GateDResult run_gate_d(ArchType arch, uint64_t seed,
                              const std::vector<int> &train_data,
                              const std::vector<int> &test_data) {
    const int V = 96, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    const int H = heads_for_arch(arch);
    const int L_train = 64, n_steps = 1400, batch_sz = 8;

    SeqModel m;
    model_init(&m, arch, V, V, D, D_ff, H, M_slots, n_layers, 220, seed);

    std::mt19937_64 rng(seed * 6364136223846793005ULL + 44ULL);
    std::uniform_int_distribution<size_t> pos_dist(0, train_data.size() - (size_t)L_train - 2);

    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            size_t st = pos_dist(rng);
            model_forward_backward(&m, &train_data[st], &train_data[st + 1],
                                   L_train, nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }
    auto t1 = std::chrono::steady_clock::now();

    GateDResult res;
    res.n_params  = m.n_params;
    res.train_sec = std::chrono::duration<double>(t1 - t0).count();

    auto eval_bpc = [&](int L_eval, double &bpc_out, double &ppl_out) {
        int n_chunks = std::min(120, (int)((test_data.size() - 2) / (size_t)L_eval));
        std::vector<real_t> logits((size_t)L_eval * V);
        double tot_nll = 0.0;
        int tot_toks = 0;
        for (int c = 0; c < n_chunks; ++c) {
            size_t st = (size_t)c * L_eval;
            model_forward(&m, &test_data[st], L_eval, logits.data());
            /* Evaluate tail half on extrapolated length to measure long-context quality */
            int t_start = (L_eval > L_train) ? L_train : 0;
            for (int t = t_start; t < L_eval; ++t) {
                tot_nll += token_nll(logits.data() + (size_t)t * V, test_data[st + t + 1], V);
                tot_toks++;
            }
        }
        double mean_nll = tot_nll / (double)std::max(1, tot_toks);
        bpc_out = mean_nll / std::log(2.0);
        ppl_out = std::exp(mean_nll);
    };

    eval_bpc(64,  res.test_bpc_64,  res.test_ppl_64);
    eval_bpc(192, res.test_bpc_192, res.test_ppl_192);
    model_free(&m);
    return res;
}

static void benchmark_cpu_latency(double us64[N_P2], double us256[N_P2], double us512[N_P2]) {
    const int V = 96, D = 32, D_ff = 48, n_layers = 2, M_slots = 16;
    std::vector<int> toks(512);
    for (int i = 0; i < 512; ++i) toks[i] = (i * 13 + 5) % V;
    std::vector<real_t> logits((size_t)512 * V);

    for (int idx = 0; idx < N_P2; ++idx) {
        ArchType arch = P2_ARCHS[idx];
        SeqModel m;
        model_init(&m, arch, V, V, D, D_ff, heads_for_arch(arch), M_slots, n_layers, 520, 42ULL);

        for (int r = 0; r < 5; ++r) model_forward(&m, toks.data(), 64, logits.data());

        auto time_len = [&](int L, int reps) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) model_forward(&m, toks.data(), L, logits.data());
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)(reps * L);
        };

        us64[idx]  = time_len(64,  100);
        us256[idx] = time_len(256, 30);
        us512[idx] = time_len(512, 12);
        model_free(&m);
    }
}

int main() {
    const int N_SEEDS = 3;
    const uint64_t SEEDS[N_SEEDS] = {101ULL, 202ULL, 303ULL};
    const int N_THREADS = 4;

    auto train_eng = load_ascii_tokens("data/english_train.txt");
    auto test_eng  = load_ascii_tokens("data/english_test.txt");
    if (train_eng.size() < 10000 || test_eng.size() < 2000) {
        std::fprintf(stderr, "ERROR: Missing Gate D corpus in data/english_train.txt & data/english_test.txt\n");
        return 1;
    }

    std::printf("=====================================================================================\n");
    std::printf("  DEBBY PHASE 2 HEAD-TO-HEAD BENCHMARK: KHL-UNIFIED vs NoPE/ALiBi TRANSFORMERS\n");
    std::printf("  Stack: Pure C11 Math Kernels + C++20 Harness | D=32, D_ff=48, 2 Layers, 3 Seeds\n");
    std::printf("  Gate D Real English Corpus: %zu train chars, %zu unseen test chars\n",
                train_eng.size(), test_eng.size());
    std::printf("=====================================================================================\n\n");
    std::fflush(stdout);

    /* ---------- GATE A ---------- */
    std::printf("[Exam 1 / Gate A: Shell Game S5 Swaps (Train L=12 -> Extrap L=32, 64, 128)]...\n");
    std::fflush(stdout);
    std::vector<GateAResult> resA((size_t)N_P2 * N_SEEDS);
    parallel_for(N_P2 * N_SEEDS, N_THREADS, [&](int idx) {
        resA[idx] = run_gate_a(P2_ARCHS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 1 (GATE A): S5 SHELL GAME (Tail-4 Exact Acc %%, Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %6s | %13s | %13s | %13s | %13s\n",
                "Architecture", "Params", "Trn(s)", "ID (L=12)", "Extrap(L=32)", "Extrap(L=64)", "Extrap(L=128)");
    std::printf("---------------------+--------+--------+---------------+---------------+---------------+--------------\n");
    for (int i = 0; i < N_P2; ++i) {
        std::vector<double> a12, a32, a64, a128, ts;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resA[i * N_SEEDS + s];
            np = r.n_params; ts.push_back(r.train_sec);
            a12.push_back(r.acc_12); a32.push_back(r.acc_32);
            a64.push_back(r.acc_64); a128.push_back(r.acc_128);
        }
        auto s12 = calc_stats(a12), s32 = calc_stats(a32), s64 = calc_stats(a64), s128 = calc_stats(a128), st = calc_stats(ts);
        std::printf("%-20s | %6zu | %5.1fs | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f\n",
                    arch_name(P2_ARCHS[i]), np, st.mean,
                    s12.mean, s12.sd, s32.mean, s32.sd, s64.mean, s64.sd, s128.mean, s128.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- GATE B ---------- */
    std::printf("[Exam 2 / Gate B: Look-Alike Memory & Overwrites (5x Distractors)]...\n");
    std::fflush(stdout);
    std::vector<GateBResult> resB((size_t)N_P2 * N_SEEDS);
    parallel_for(N_P2 * N_SEEDS, N_THREADS, [&](int idx) {
        resB[idx] = run_gate_b(P2_ARCHS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 2 (GATE B): LOOK-ALIKE MEMORY & OVERWRITES (Acc %%, Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %6s | %13s | %13s | %13s | %13s\n",
                "Architecture", "Params", "Trn(s)", "ID Unchanged", "ID Updated", "Ex Unchanged", "Ex Updated");
    std::printf("---------------------+--------+--------+---------------+---------------+---------------+--------------\n");
    for (int i = 0; i < N_P2; ++i) {
        std::vector<double> iu, is, eu, es, ts;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resB[i * N_SEEDS + s];
            np = r.n_params; ts.push_back(r.train_sec);
            iu.push_back(r.id_unch); is.push_back(r.id_sup);
            eu.push_back(r.ex_unch); es.push_back(r.ex_sup);
        }
        auto miu = calc_stats(iu), mis = calc_stats(is), meu = calc_stats(eu), mes = calc_stats(es), st = calc_stats(ts);
        std::printf("%-20s | %6zu | %5.1fs | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f | %5.1f +/- %4.1f\n",
                    arch_name(P2_ARCHS[i]), np, st.mean,
                    miu.mean, miu.sd, mis.mean, mis.sd, meu.mean, meu.sd, mes.mean, mes.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- GATE C (FIXED) ---------- */
    std::printf("[Exam 3 / Gate C (Fixed): Full Story Reading + Factual Q&A (8x Filler Extrap)]...\n");
    std::fflush(stdout);
    std::vector<GateCResult> resC((size_t)N_P2 * N_SEEDS);
    parallel_for(N_P2 * N_SEEDS, N_THREADS, [&](int idx) {
        resC[idx] = run_gate_c(P2_ARCHS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 3 (GATE C FIXED): FULL STORY READING + FACTUAL Q&A (Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %6s | %6s | %6s | %11s | %11s | %11s | %11s\n",
                "Architecture", "ID PPL", "Ex PPL", "IDaNLL", "ExaNLL",
                "ID Unch %", "ID Upd %", "Ex Unch %", "Ex Upd %");
    std::printf("---------------------+--------+--------+--------+--------+-------------+-------------+-------------+------------\n");
    for (int i = 0; i < N_P2; ++i) {
        std::vector<double> ip, ep, ia, ea, iu, is, eu, es;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resC[i * N_SEEDS + s];
            ip.push_back(r.id_ppl); ep.push_back(r.ex_ppl);
            ia.push_back(r.id_anll); ea.push_back(r.ex_anll);
            iu.push_back(r.id_unch); is.push_back(r.id_sup);
            eu.push_back(r.ex_unch); es.push_back(r.ex_sup);
        }
        auto mip = calc_stats(ip), mep = calc_stats(ep), mia = calc_stats(ia), mea = calc_stats(ea);
        auto miu = calc_stats(iu), mis = calc_stats(is), meu = calc_stats(eu), mes = calc_stats(es);
        std::printf("%-20s | %6.3f | %6.3f | %6.3f | %6.3f | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %4.1f +/-%4.1f | %4.1f +/-%4.1f\n",
                    arch_name(P2_ARCHS[i]), mip.mean, mep.mean, mia.mean, mea.mean,
                    miu.mean, miu.sd, mis.mean, mis.sd, meu.mean, meu.sd, mes.mean, mes.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- GATE D (REAL ENGLISH) + CPU LATENCY ---------- */
    std::printf("[Exam 4 / Gate D: Real Natural English Language Modeling (Train L=64 -> Extrap L=192)]...\n");
    std::fflush(stdout);
    std::vector<GateDResult> resD((size_t)N_P2 * N_SEEDS);
    parallel_for(N_P2 * N_SEEDS, N_THREADS, [&](int idx) {
        resD[idx] = run_gate_d(P2_ARCHS[idx / N_SEEDS], SEEDS[idx % N_SEEDS], train_eng, test_eng);
    });

    double us64[N_P2], us256[N_P2], us512[N_P2];
    benchmark_cpu_latency(us64, us256, us512);

    std::printf("\n--- EXAM 4 (GATE D): REAL ENGLISH TEXT & BARE-METAL CPU SPEED (Mean +/- SD) ---\n");
    std::printf("%-20s | %6s | %11s | %11s | %8s | %8s | %8s | %7s\n",
                "Architecture", "Params", "Test BPC@64", "Ex BPC@192", "us/t@64", "us/t@256", "us/t@512", "Slowdwn");
    std::printf("---------------------+--------+-------------+-------------+----------+----------+----------+--------\n");
    for (int i = 0; i < N_P2; ++i) {
        std::vector<double> b64, b192;
        size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resD[i * N_SEEDS + s];
            np = r.n_params;
            b64.push_back(r.test_bpc_64);
            b192.push_back(r.test_bpc_192);
        }
        auto m64 = calc_stats(b64), m192 = calc_stats(b192);
        double ratio = us512[i] / std::max(1e-6, us64[i]);
        std::printf("%-20s | %6zu | %5.3f +/-%.2f | %5.3f +/-%.2f | %7.1fus | %7.1fus | %7.1fus | %6.2fx\n",
                    arch_name(P2_ARCHS[i]), np, m64.mean, m64.sd, m192.mean, m192.sd,
                    us64[i], us256[i], us512[i], ratio);
    }
    std::printf("\nPhase 2 Complete.\n");
    return 0;
}
