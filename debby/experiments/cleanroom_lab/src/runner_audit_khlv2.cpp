#include "model.h"
#include "benchmarks.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>

static int argmax_vec(const real_t *v, int n) {
    int best = 0; real_t bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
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
    return (arch == ARCH_ALIBI_TRANSFORMER || arch == ARCH_NOPE_TRANSFORMER ||
            arch == ARCH_ROPE_TRANSFORMER) ? 4 : 2;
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

/* =========================================================================
 *  AUDIT 1: Transformer Sanity Check on Short Swaps (L=3, 4, 6, 12) & Depth
 *  Proves Transformer code is bug-free (scores ~100% on L=3-4) and isolates
 *  depth / RoPE effects on L=12 and L=32.
 * ========================================================================= */
struct Audit1Job {
    ArchType arch;
    int n_layers;
    int L_train;
    const char *label;
};

struct Audit1Res {
    size_t n_params = 0;
    double acc_id = 0.0;
    double acc_2x = 0.0;
};

static Audit1Res run_audit1_single(const Audit1Job &job, uint64_t seed) {
    const int V_in = 12, V_out = 5, D = 32, D_ff = 48, M_slots = 16;
    const int n_steps = 1000, batch_sz = 8;

    SeqModel m;
    model_init(&m, job.arch, V_in, V_out, D, D_ff, heads_for_arch(job.arch),
               M_slots, job.n_layers, 64, seed);
    std::mt19937_64 rng(seed * 6364136223846793005ULL + (uint64_t)job.L_train * 17ULL);

    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < batch_sz; ++b) {
            Episode ep = gen_gate_a_s5(job.L_train, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), job.L_train, nullptr, nullptr);
        }
        real_t inv_b = 1.0 / (real_t)batch_sz;
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] *= inv_b;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }

    auto eval_last = [&](int L_ev) -> double {
        std::mt19937_64 erng(810000ULL + (uint64_t)L_ev * 97ULL);
        int ok = 0, tot = 0;
        std::vector<real_t> logits((size_t)L_ev * V_out);
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_a_s5(L_ev, erng);
            model_forward(&m, ep.tokens.data(), L_ev, logits.data());
            int pos = L_ev - 1;
            int pred = argmax_vec(logits.data() + (size_t)pos * V_out, V_out);
            if (pred == ep.targets[pos]) ok++;
            tot++;
        }
        return 100.0 * (double)ok / (double)tot;
    };

    Audit1Res r;
    r.n_params = m.n_params;
    r.acc_id   = eval_last(job.L_train);
    r.acc_2x   = eval_last(std::min(48, job.L_train * 2));
    model_free(&m);
    return r;
}

/* =========================================================================
 *  EXAM 2.5: Combined Correlated Look-Alike Memory + Live Swaps!
 *  Write 4 overlapping items (2 colors x 2 objects -> 4 unique locations),
 *  apply 1..3 swaps (swap red<->blue OR swap key<->coin), add distractors,
 *  update 1 item, add distractors, query all 4!
 *  Directly tests whether swapping P (H*P*H^T) beats un-swapped P!
 * ========================================================================= */
static Episode gen_combined_swap_memory(int n_swaps, int n_dist, std::mt19937_64 &rng) {
    /* Vocab V = 48:
     * 0=[BOS], 1..4=colors, 5..8=objects, 9..24=locs,
     * 25=[IS_AT], 26=[MOVED_TO], 27=[QUERY], 28=[SWAP_COLORS], 29=[SWAP_OBJECTS],
     * 30..47=distractors */
    int colors[4]  = {1, 2, 3, 4};
    int objects[4] = {5, 6, 7, 8};
    int locs[16];
    std::iota(locs, locs + 16, 9);
    std::shuffle(colors,  colors + 4,  rng);
    std::shuffle(objects, objects + 4, rng);
    std::shuffle(locs,    locs + 16,   rng);

    /* grid[ci][oi] holds current location of (colors[ci], objects[oi]) */
    int grid[2][2];
    grid[0][0] = locs[0]; grid[0][1] = locs[1];
    grid[1][0] = locs[2]; grid[1][1] = locs[3];

    Episode ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };
    push(0, -1);

    /* Write all 4 correlated facts in shuffled order */
    int order[4] = {0, 1, 2, 3};
    std::shuffle(order, order + 4, rng);
    for (int k = 0; k < 4; ++k) {
        int ci = order[k] / 2, oi = order[k] % 2;
        push(colors[ci], -1); push(objects[oi], -1); push(25, -1); push(grid[ci][oi], -1);
    }

    std::uniform_int_distribution<int> dist_tok(30, 47);
    std::uniform_int_distribution<int> swap_d(0, 1);

    /* Apply n_swaps live swaps with distractors between them */
    for (int s = 0; s < n_swaps; ++s) {
        for (int d = 0; d < n_dist / 2; ++d) push(dist_tok(rng), -1);
        int sw = swap_d(rng);
        if (sw == 0) {
            /* SWAP_COLORS: swap row 0 <-> row 1 */
            push(28, -1);
            std::swap(grid[0][0], grid[1][0]);
            std::swap(grid[0][1], grid[1][1]);
        } else {
            /* SWAP_OBJECTS: swap col 0 <-> col 1 */
            push(29, -1);
            std::swap(grid[0][0], grid[0][1]);
            std::swap(grid[1][0], grid[1][1]);
        }
    }

    for (int d = 0; d < n_dist; ++d) push(dist_tok(rng), -1);

    /* Post-swap overwrite of 1 item (tests whether P tracks post-swap correlations!) */
    int ui = order[0] / 2, uo = order[0] % 2;
    grid[ui][uo] = locs[4];
    push(colors[ui], -1); push(objects[uo], -1); push(26, -1); push(grid[ui][uo], -1);

    for (int d = 0; d < n_dist; ++d) push(dist_tok(rng), -1);

    /* Query all 4 items */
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

/* =========================================================================
 *  Shared runners for the 5 Contenders:
 *    RoPE-Transformer (2L), RoPE-Transformer (4L), Householder-Delta (2L),
 *    KHL-v1 (2L), KHL-v2 (HPH^T, 2L)
 * ========================================================================= */
struct Contender {
    ArchType arch;
    int n_layers;
    const char *label;
};

static const Contender CONTENDERS[] = {
    { ARCH_ROPE_TRANSFORMER,  2, "RoPE-Trans (2L)"   },
    { ARCH_ROPE_TRANSFORMER,  4, "RoPE-Trans (4L)"   },
    { ARCH_HOUSEHOLDER_DELTA, 2, "Householder-Delta" },
    { ARCH_KHL_UNIFIED,       2, "KHL-v1 (no HPH^T)" },
    { ARCH_KHL_V2,            2, "KHL-v2 (HPH^T)"    }
};
static constexpr int N_CONT = (int)(sizeof(CONTENDERS) / sizeof(CONTENDERS[0]));

struct GateARes { size_t np = 0; double a12 = 0, a32 = 0, a64 = 0, a128 = 0; };
static GateARes run_ga(const Contender &c, uint64_t seed) {
    SeqModel m;
    model_init(&m, c.arch, 12, 5, 32, 48, heads_for_arch(c.arch), 16, c.n_layers, 160, seed);
    std::mt19937_64 rng(seed * 6364136223846793005ULL + 101ULL);
    const int n_steps = 1000, B = 8;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_gate_a_s5(12, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), 12, nullptr, nullptr);
        }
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
    GateARes r{m.n_params, ev(12), ev(32), ev(64), ev(128)};
    model_free(&m);
    return r;
}

struct GateBRes { size_t np = 0; double iu = 0, is = 0, eu = 0, es = 0; };
static GateBRes run_gb(const Contender &c, uint64_t seed) {
    SeqModel m;
    model_init(&m, c.arch, 48, 48, 32, 48, heads_for_arch(c.arch), 16, c.n_layers, 160, seed);
    std::mt19937_64 rng(seed * 6364136223846793005ULL + 202ULL);
    const int n_steps = 1100, B = 8;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_gate_b_compositional(6, 6, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size(), nullptr, nullptr);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (real_t)B;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }
    auto ev = [&](int dm, int de, double &u, double &s) {
        std::mt19937_64 erng(700000ULL + (uint64_t)dm * 37ULL);
        int uo = 0, ut = 0, so = 0, st = 0;
        for (int e = 0; e < 200; ++e) {
            Episode ep = gen_gate_b_compositional(dm, de, erng);
            int L = (int)ep.tokens.size();
            std::vector<real_t> lg((size_t)L * 48);
            model_forward(&m, ep.tokens.data(), L, lg.data());
            for (size_t q = 0; q < ep.query_pos.size(); ++q) {
                bool ok = argmax_vec(lg.data() + (size_t)ep.query_pos[q] * 48, 48) == ep.query_target[q];
                if (ep.query_is_sup[q]) { st++; if (ok) so++; }
                else                    { ut++; if (ok) uo++; }
            }
        }
        u = 100.0 * uo / std::max(1, ut);
        s = 100.0 * so / std::max(1, st);
    };
    GateBRes r; r.np = m.n_params;
    ev(6, 6, r.iu, r.is); ev(30, 30, r.eu, r.es);
    model_free(&m);
    return r;
}

struct CombRes { size_t np = 0; double id_swapped = 0, id_postupd = 0, ex_swapped = 0, ex_postupd = 0; };
static CombRes run_comb(const Contender &c, uint64_t seed) {
    SeqModel m;
    model_init(&m, c.arch, 48, 48, 32, 48, heads_for_arch(c.arch), 16, c.n_layers, 160, seed);
    std::mt19937_64 rng(seed * 6364136223846793005ULL + 303ULL);
    std::uniform_int_distribution<int> sw_n(1, 3);
    const int n_steps = 1200, B = 8;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            Episode ep = gen_combined_swap_memory(sw_n(rng), 4, rng);
            model_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size(), nullptr, nullptr);
        }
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
    CombRes r; r.np = m.n_params;
    ev(2, 4,  r.id_swapped, r.id_postupd); /* ID: 2 swaps, 4 distractors */
    ev(6, 12, r.ex_swapped, r.ex_postupd); /* Extrap: 6 swaps, 12 distractors! */
    model_free(&m);
    return r;
}

static std::vector<int> load_ascii(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<int> toks; char ch;
    while (f.get(ch)) {
        unsigned char uc = (unsigned char)ch;
        if (uc == '\n') toks.push_back(0);
        else if (uc >= 32 && uc <= 126) toks.push_back((int)(uc - 31));
        else toks.push_back(1);
    }
    return toks;
}

struct GateDRes { size_t np = 0; double b64 = 0, b192 = 0; };
static GateDRes run_gd(const Contender &c, uint64_t seed,
                       const std::vector<int> &tr, const std::vector<int> &te) {
    SeqModel m;
    model_init(&m, c.arch, 96, 96, 32, 48, heads_for_arch(c.arch), 16, c.n_layers, 220, seed);
    std::mt19937_64 rng(seed * 6364136223846793005ULL + 404ULL);
    std::uniform_int_distribution<size_t> pd(0, tr.size() - 66);
    const int n_steps = 1400, B = 8;
    for (int step = 0; step < n_steps; ++step) {
        model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            size_t st = pd(rng);
            model_forward_backward(&m, &tr[st], &tr[st + 1], 64, nullptr, nullptr);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (real_t)B;
        model_adamw_step(&m, cosine_lr(step, n_steps, 4e-3), 1e-4, 1.0);
    }
    auto ev = [&](int L) {
        int nc = std::min(120, (int)((te.size() - 2) / (size_t)L));
        std::vector<real_t> lg((size_t)L * 96);
        double nll = 0; int nt = 0;
        for (int ci = 0; ci < nc; ++ci) {
            size_t st = (size_t)ci * L;
            model_forward(&m, &te[st], L, lg.data());
            int ts = (L > 64) ? 64 : 0;
            for (int t = ts; t < L; ++t) { nll += token_nll(lg.data() + (size_t)t * 96, te[st + t + 1], 96); nt++; }
        }
        return (nll / std::max(1, nt)) / std::log(2.0);
    };
    GateDRes r{m.n_params, ev(64), ev(192)};
    model_free(&m);
    return r;
}

static void bench_lat(double us64[N_CONT], double us256[N_CONT], double us512[N_CONT]) {
    std::vector<int> toks(512);
    for (int i = 0; i < 512; ++i) toks[i] = (i * 13 + 5) % 96;
    std::vector<real_t> lg((size_t)512 * 96);
    for (int idx = 0; idx < N_CONT; ++idx) {
        const auto &c = CONTENDERS[idx];
        SeqModel m;
        model_init(&m, c.arch, 96, 96, 32, 48, heads_for_arch(c.arch), 16, c.n_layers, 520, 42ULL);
        for (int r = 0; r < 5; ++r) model_forward(&m, toks.data(), 64, lg.data());
        auto tl = [&](int L, int reps) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) model_forward(&m, toks.data(), L, lg.data());
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)(reps * L);
        };
        us64[idx]  = tl(64,  80);
        us256[idx] = tl(256, 25);
        us512[idx] = tl(512, 10);
        model_free(&m);
    }
}

int main() {
    const int N_SEEDS = 3;
    const uint64_t SEEDS[N_SEEDS] = {101ULL, 202ULL, 303ULL};
    const int N_THREADS = 4;

    auto tr_eng = load_ascii("data/english_train.txt");
    auto te_eng = load_ascii("data/english_test.txt");

    std::printf("=====================================================================================\n");
    std::printf("  DEBBY PHASE 2B: TRANSFORMER BASELINE AUDIT + KHL-v2 (EXACT H*P*H^T CONGRUENCE)\n");
    std::printf("=====================================================================================\n\n");
    std::fflush(stdout);

    /* ---------- AUDIT 1: TRANSFORMER SANITY CHECK ON SHORT SWAPS ---------- */
    std::vector<Audit1Job> jobs = {
        { ARCH_ROPE_TRANSFORMER,  2,  3, "RoPE-Trans (2L)  L=3"  },
        { ARCH_ROPE_TRANSFORMER,  2,  4, "RoPE-Trans (2L)  L=4"  },
        { ARCH_ROPE_TRANSFORMER,  2,  6, "RoPE-Trans (2L)  L=6"  },
        { ARCH_ROPE_TRANSFORMER,  2, 12, "RoPE-Trans (2L)  L=12" },
        { ARCH_ROPE_TRANSFORMER,  4,  4, "RoPE-Trans (4L)  L=4"  },
        { ARCH_ROPE_TRANSFORMER,  4, 12, "RoPE-Trans (4L)  L=12" },
        { ARCH_ALIBI_TRANSFORMER, 2,  3, "ALiBi-Trans (2L) L=3"  },
        { ARCH_ALIBI_TRANSFORMER, 2,  4, "ALiBi-Trans (2L) L=4"  }
    };
    std::printf("[Audit 1: Transformer Baseline Sanity Check on Short Swaps (L=3, 4, 6, 12)]...\n");
    std::fflush(stdout);
    std::vector<Audit1Res> a1res(jobs.size() * 2);
    parallel_for((int)jobs.size() * 2, N_THREADS, [&](int idx) {
        a1res[idx] = run_audit1_single(jobs[idx / 2], SEEDS[idx % 2]);
    });
    std::printf("\n--- AUDIT 1: TRANSFORMER SANITY CHECK (Last-Step Exact Acc %%, 2 seeds) ---\n");
    std::printf("%-24s | %6s | %11s | %11s\n", "Model & Train Length", "Params", "ID Acc %", "2x Extrap %");
    std::printf("-------------------------+--------+-------------+------------\n");
    for (size_t i = 0; i < jobs.size(); ++i) {
        std::vector<double> idv = {a1res[i*2].acc_id, a1res[i*2+1].acc_id};
        std::vector<double> exv = {a1res[i*2].acc_2x, a1res[i*2+1].acc_2x};
        auto mi = calc_stats(idv), me = calc_stats(exv);
        std::printf("%-24s | %6zu | %5.1f +/-%3.1f | %5.1f +/-%3.1f\n",
                    jobs[i].label, a1res[i*2].n_params, mi.mean, mi.sd, me.mean, me.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- EXAM 1: SHELL GAME S5 ---------- */
    std::printf("[Exam 1: Shell Game S5 (RoPE 2L/4L vs Householder-Delta vs KHL-v1 vs KHL-v2 HPH^T)]...\n");
    std::fflush(stdout);
    std::vector<GateARes> resA(N_CONT * N_SEEDS);
    parallel_for(N_CONT * N_SEEDS, N_THREADS, [&](int idx) {
        resA[idx] = run_ga(CONTENDERS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 1 (GATE A): S5 SHELL GAME (Tail-4 Acc %%, Mean +/- SD, 3 seeds) ---\n");
    std::printf("%-20s | %6s | %12s | %12s | %12s | %12s\n",
                "Architecture", "Params", "ID (L=12)", "Ex (L=32)", "Ex (L=64)", "Ex (L=128)");
    std::printf("---------------------+--------+--------------+--------------+--------------+-------------\n");
    for (int i = 0; i < N_CONT; ++i) {
        std::vector<double> v1, v2, v3, v4; size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resA[i*N_SEEDS + s]; np = r.np;
            v1.push_back(r.a12); v2.push_back(r.a32); v3.push_back(r.a64); v4.push_back(r.a128);
        }
        auto m1 = calc_stats(v1), m2 = calc_stats(v2), m3 = calc_stats(v3), m4 = calc_stats(v4);
        std::printf("%-20s | %6zu | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f\n",
                    CONTENDERS[i].label, np, m1.mean, m1.sd, m2.mean, m2.sd, m3.mean, m3.sd, m4.mean, m4.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- EXAM 2: LOOK-ALIKE MEMORY & OVERWRITES ---------- */
    std::printf("[Exam 2: Look-Alike Memory & Overwrites (5x Distractors)]...\n");
    std::fflush(stdout);
    std::vector<GateBRes> resB(N_CONT * N_SEEDS);
    parallel_for(N_CONT * N_SEEDS, N_THREADS, [&](int idx) {
        resB[idx] = run_gb(CONTENDERS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 2 (GATE B): LOOK-ALIKE MEMORY & OVERWRITES (Acc %%, 3 seeds) ---\n");
    std::printf("%-20s | %6s | %12s | %12s | %12s | %12s\n",
                "Architecture", "Params", "ID Unch %", "ID Upd %", "Ex Unch %", "Ex Upd %");
    std::printf("---------------------+--------+--------------+--------------+--------------+-------------\n");
    for (int i = 0; i < N_CONT; ++i) {
        std::vector<double> v1, v2, v3, v4; size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resB[i*N_SEEDS + s]; np = r.np;
            v1.push_back(r.iu); v2.push_back(r.is); v3.push_back(r.eu); v4.push_back(r.es);
        }
        auto m1 = calc_stats(v1), m2 = calc_stats(v2), m3 = calc_stats(v3), m4 = calc_stats(v4);
        std::printf("%-20s | %6zu | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f\n",
                    CONTENDERS[i].label, np, m1.mean, m1.sd, m2.mean, m2.sd, m3.mean, m3.sd, m4.mean, m4.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- EXAM 2.5: COMBINED SWAPS + LOOK-ALIKE MEMORY ---------- */
    std::printf("[Exam 2.5: COMBINED Live Swaps + Look-Alike Memory & Post-Swap Updates]...\n");
    std::fflush(stdout);
    std::vector<CombRes> resM(N_CONT * N_SEEDS);
    parallel_for(N_CONT * N_SEEDS, N_THREADS, [&](int idx) {
        resM[idx] = run_comb(CONTENDERS[idx / N_SEEDS], SEEDS[idx % N_SEEDS]);
    });
    std::printf("\n--- EXAM 2.5 (COMBINED): LIVE SWAPS + CORRELATED MEMORY (Acc %%, 3 seeds) ---\n");
    std::printf("%-20s | %6s | %12s | %12s | %12s | %12s\n",
                "Architecture", "Params", "ID Swp (2)", "ID PostUpd", "Ex Swp (6)", "Ex PostUpd");
    std::printf("---------------------+--------+--------------+--------------+--------------+-------------\n");
    for (int i = 0; i < N_CONT; ++i) {
        std::vector<double> v1, v2, v3, v4; size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resM[i*N_SEEDS + s]; np = r.np;
            v1.push_back(r.id_swapped); v2.push_back(r.id_postupd);
            v3.push_back(r.ex_swapped); v4.push_back(r.ex_postupd);
        }
        auto m1 = calc_stats(v1), m2 = calc_stats(v2), m3 = calc_stats(v3), m4 = calc_stats(v4);
        std::printf("%-20s | %6zu | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f | %5.1f +/-%4.1f\n",
                    CONTENDERS[i].label, np, m1.mean, m1.sd, m2.mean, m2.sd, m3.mean, m3.sd, m4.mean, m4.sd);
    }
    std::printf("\n"); std::fflush(stdout);

    /* ---------- EXAM 4: REAL NATURAL ENGLISH + CPU SPEED ---------- */
    std::printf("[Exam 4: Real Natural English Text (RoPE 2L/4L vs Householder-Delta vs KHL-v1/v2)]...\n");
    std::fflush(stdout);
    std::vector<GateDRes> resD(N_CONT * N_SEEDS);
    parallel_for(N_CONT * N_SEEDS, N_THREADS, [&](int idx) {
        resD[idx] = run_gd(CONTENDERS[idx / N_SEEDS], SEEDS[idx % N_SEEDS], tr_eng, te_eng);
    });
    double us64[N_CONT], us256[N_CONT], us512[N_CONT];
    bench_lat(us64, us256, us512);

    std::printf("\n--- EXAM 4 (GATE D): REAL ENGLISH TEXT & CPU SPEED (BPC, lower is better) ---\n");
    std::printf("%-20s | %6s | %11s | %11s | %8s | %8s | %8s | %7s\n",
                "Architecture", "Params", "Test BPC@64", "Ex BPC@192", "us/t@64", "us/t@256", "us/t@512", "Slowdwn");
    std::printf("---------------------+--------+-------------+-------------+----------+----------+----------+--------\n");
    for (int i = 0; i < N_CONT; ++i) {
        std::vector<double> b1, b2; size_t np = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            const auto &r = resD[i*N_SEEDS + s]; np = r.np;
            b1.push_back(r.b64); b2.push_back(r.b192);
        }
        auto m1 = calc_stats(b1), m2 = calc_stats(b2);
        std::printf("%-20s | %6zu | %5.3f +/-%.2f | %5.3f +/-%.2f | %7.1fus | %7.1fus | %7.1fus | %6.2fx\n",
                    CONTENDERS[i].label, np, m1.mean, m1.sd, m2.mean, m2.sd,
                    us64[i], us256[i], us512[i], us512[i] / std::max(1e-6, us64[i]));
    }
    std::printf("\nPhase 2B Complete.\n");
    return 0;
}
