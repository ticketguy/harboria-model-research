#include "phase3_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int argmax_f32(const f32 *v, int n) {
    int best = 0; f32 bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

static float cosine_lr(int step, int total, float lr_max) {
    int w = std::max(1, total / 10);
    if (step < w) return lr_max * (float)(step + 1) / (float)w;
    float p = (float)(step - w) / (float)std::max(1, total - w);
    float lr_min = 0.05f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

/* Markers & entity/code tokens inside V=2048 real BPE book stream */
static constexpr int TOK_WRITE  = 2045;
static constexpr int TOK_UPDATE = 2046;
static constexpr int TOK_QUERY  = 2047;
/* 16 unique entity IDs: 2000..2015 | 24 unique passcode IDs: 2016..2039 */

struct NeedleEp {
    std::vector<int> tokens;
    std::vector<int> targets;
    std::vector<int> q_pos, q_tgt, q_sup;
};

static NeedleEp gen_needle_book(const std::vector<uint16_t> &book,
                                int n_needles, int n_updates,
                                int book_chunk_1, int book_chunk_2,
                                std::mt19937_64 &rng) {
    NeedleEp ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };

    int ents[16], codes[24];
    for (int i = 0; i < 16; ++i) ents[i]  = 2000 + i;
    for (int i = 0; i < 24; ++i) codes[i] = 2016 + i;
    std::shuffle(ents,  ents + 16,  rng);
    std::shuffle(codes, codes + 24, rng);

    std::vector<int> curr(n_needles);
    std::vector<bool> is_sup(n_needles, false);
    for (int i = 0; i < n_needles; ++i) {
        curr[i] = codes[i];
        push(TOK_WRITE, -1); push(ents[i], -1); push(curr[i], -1);
    }

    std::uniform_int_distribution<size_t> pos_d(0, book.size() - (size_t)(book_chunk_1 + book_chunk_2 + 10));
    size_t st = pos_d(rng);
    for (int i = 0; i < book_chunk_1; ++i) {
        int tk = (int)book[st + i];
        if (tk >= 2000) tk %= 1999;
        push(tk, -1);
    }

    std::vector<int> idx(n_needles);
    for (int i = 0; i < n_needles; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int k = 0; k < n_updates; ++k) {
        int id = idx[k];
        curr[id] = codes[n_needles + k];
        is_sup[id] = true;
        push(TOK_UPDATE, -1); push(ents[id], -1); push(curr[id], -1);
    }

    for (int i = 0; i < book_chunk_2; ++i) {
        int tk = (int)book[st + book_chunk_1 + i];
        if (tk >= 2000) tk %= 1999;
        push(tk, -1);
    }

    std::shuffle(idx.begin(), idx.end(), rng);
    for (int k = 0; k < n_needles; ++k) {
        int id = idx[k];
        push(TOK_QUERY, -1);
        int qp = (int)ep.tokens.size();
        push(ents[id], curr[id]);
        ep.q_pos.push_back(qp);
        ep.q_tgt.push_back(curr[id]);
        ep.q_sup.push_back(is_sup[id] ? 1 : 0);
    }
    return ep;
}

int main() {
    auto train_toks = load_tokens_bin("data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("data/test_tokens.bin");
    if (train_toks.empty() || test_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing tokenized book files!\n");
        return 1;
    }

    std::printf("==========================================================================================\n");
    std::printf("  LONG TARGETED NEEDLE-IN-A-REAL-BOOK TEST (Verbatim Copying & Updating Inside Real Books)\n");
    std::printf("  V=2,048 BPE | D=64, H=4 (d=16), 2L (~355K params) | 2,400 steps x batch 4 (9,600 chapters)\n");
    std::printf("  Train on 4 needles + 2 updates inside 64 real book tokens -> Test on UNSEEN books up to 1,024!\n");
    std::printf("==========================================================================================\n\n");
    std::printf("%-20s | %6s | %8s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                "Architecture", "Trn(s)", "Un@64", "Un@256", "Un@512", "Un@1024", "Upd@1024", "8-Ndl@256", "12-Ndl@256");
    std::printf("---------------------+--------+----------+----------+----------+----------+----------+-----------+-----------\n");
    std::fflush(stdout);

    for (int a = 0; a < P3_ARCH_COUNT; ++a) {
        P3Config cfg = { static_cast<P3Arch>(a), 2048, 64, 128, 4, 2, 1100 };
        P3Model m;
        p3_model_init(&m, cfg, 2026ULL + a * 31ULL, 1);

        std::mt19937_64 rng(55555ULL);
        const int n_steps = 2400, B = 4;
        auto t0 = std::chrono::steady_clock::now();

        for (int step = 0; step < n_steps; ++step) {
            p3_model_zero_grad(&m);
            for (int b = 0; b < B; ++b) {
                /* Mild curriculum: vary book gap between 16..64 tokens & 4 needles */
                int c_gap = (step < 400) ? 16 : 32;
                NeedleEp ep = gen_needle_book(train_toks, 4, 2, c_gap, c_gap, rng);
                p3_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
            p3_adamw_step(&m, cosine_lr(step, n_steps, 5e-3f), 1e-4f, 1.0f);
        }
        double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        auto eval_case = [&](int n_ndl, int n_upd, int c1, int c2, int n_eps,
                             double &all_acc, double &upd_acc) {
            std::mt19937_64 erng(991000ULL + (uint64_t)c1 * 17ULL + (uint64_t)n_ndl * 7ULL);
            int ok = 0, tot = 0, uo = 0, ut = 0;
            for (int e = 0; e < n_eps; ++e) {
                NeedleEp ep = gen_needle_book(test_toks, n_ndl, n_upd, c1, c2, erng);
                int L = (int)ep.tokens.size();
                std::vector<f32> lg((size_t)L * 2048);
                p3_forward(&m, ep.tokens.data(), nullptr, L, lg.data());
                for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) {
                    int pred = argmax_f32(lg.data() + (size_t)ep.q_pos[qi] * 2048, 2048);
                    bool good = (pred == ep.q_tgt[qi]);
                    tot++; if (good) ok++;
                    if (ep.q_sup[qi]) { ut++; if (good) uo++; }
                }
            }
            all_acc = 100.0 * ok / std::max(1, tot);
            upd_acc = 100.0 * uo / std::max(1, ut);
        };

        double a64 = 0, u64 = 0, a256 = 0, u256 = 0, a512 = 0, u512 = 0, a1024 = 0, u1024 = 0;
        double a8 = 0, u8 = 0, a12 = 0, u12 = 0;
        eval_case(4,  2,  32,  32, 80, a64,   u64);
        eval_case(4,  2, 128, 128, 60, a256,  u256);
        eval_case(4,  2, 256, 256, 40, a512,  u512);
        eval_case(4,  2, 512, 512, 24, a1024, u1024);
        /* Capacity stress test: 8 and 12 simultaneous needles inside unseen books! */
        eval_case(8,  4, 128, 128, 40, a8,    u8);
        eval_case(12, 6, 128, 128, 40, a12,   u12);

        std::printf("%-20s | %5.1fs | %7.1f%% | %7.1f%% | %7.1f%% | %7.1f%% | %7.1f%% | %8.1f%% | %8.1f%%\n",
                    p3_arch_name(cfg.arch), tr_sec, a64, a256, a512, a1024, u1024, a8, a12);
        std::fflush(stdout);
        p3_model_free(&m);
    }
    std::printf("\nLong Needle-in-a-Real-Book Test Complete.\n");
    return 0;
}
