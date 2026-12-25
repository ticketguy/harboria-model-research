#include "phase3_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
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
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

/* =========================================================================
 *  SUITE 1: Needle-in-a-Real-Book (Verbatim Copying & Updating Wall)
 *  Embeds 4 unique (key -> passcode) pairs inside real Project Gutenberg
 *  book prose, updates 2 of them mid-chapter, and tests exact recall on
 *  UNSEEN books at 1x (64 book tokens), 4x (256), and 8x (512) length!
 *  Uses high token IDs (2000..2047) as distinct markers/entities/codes
 *  inside V=2048 BPE real book streams!
 * ========================================================================= */
static constexpr int TOK_WRITE  = 2045;
static constexpr int TOK_UPDATE = 2046;
static constexpr int TOK_QUERY  = 2047;
/* 16 unique entity IDs: 2000..2015 | 24 unique passcode IDs: 2016..2039 */

struct NeedleEp {
    std::vector<int> tokens;
    std::vector<int> targets;
    std::vector<int> q_pos, q_tgt, q_sup;
};

static NeedleEp gen_needle_in_book(const std::vector<uint16_t> &book,
                                   int book_chunk_1, int book_chunk_2,
                                   std::mt19937_64 &rng) {
    NeedleEp ep;
    auto push = [&](int tok, int tgt) { ep.tokens.push_back(tok); ep.targets.push_back(tgt); };

    int ents[16], codes[24];
    for (int i = 0; i < 16; ++i) ents[i]  = 2000 + i;
    for (int i = 0; i < 24; ++i) codes[i] = 2016 + i;
    std::shuffle(ents,  ents + 16,  rng);
    std::shuffle(codes, codes + 24, rng);

    int curr[4] = { codes[0], codes[1], codes[2], codes[3] };
    bool is_sup[4] = { false, false, false, false };

    /* 1. Write 4 unique needles near the start of the chapter */
    for (int i = 0; i < 4; ++i) {
        push(TOK_WRITE, -1); push(ents[i], -1); push(curr[i], -1);
    }

    /* 2. Insert real book prose (chunk 1) */
    std::uniform_int_distribution<size_t> pos_d(0, book.size() - (size_t)(book_chunk_1 + book_chunk_2 + 10));
    size_t st = pos_d(rng);
    for (int i = 0; i < book_chunk_1; ++i) {
        int tk = (int)book[st + i];
        if (tk >= 2000) tk %= 1999;
        push(tk, -1);
    }

    /* 3. Update 2 of the 4 needles mid-chapter with fresh unique codes */
    int idx[4] = {0, 1, 2, 3};
    std::shuffle(idx, idx + 4, rng);
    for (int k = 0; k < 2; ++k) {
        int id = idx[k];
        curr[id] = codes[4 + k];
        is_sup[id] = true;
        push(TOK_UPDATE, -1); push(ents[id], -1); push(curr[id], -1);
    }

    /* 4. Insert real book prose (chunk 2) */
    for (int i = 0; i < book_chunk_2; ++i) {
        int tk = (int)book[st + book_chunk_1 + i];
        if (tk >= 2000) tk %= 1999;
        push(tk, -1);
    }

    /* 5. Query all 4 needles in shuffled order at end of chapter */
    std::shuffle(idx, idx + 4, rng);
    for (int k = 0; k < 4; ++k) {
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

static void run_suite1_needle_in_book(const std::vector<uint16_t> &train_toks,
                                      const std::vector<uint16_t> &test_toks) {
    std::printf("=====================================================================================\n");
    std::printf("  SUITE 1: NEEDLE-IN-A-REAL-BOOK (4 Needles + 2 Updates inside Project Gutenberg)\n");
    std::printf("  Train on 64 book tokens (L~90) -> Test on UNSEEN books at 64, 256 (4x), 512 (8x)\n");
    std::printf("=====================================================================================\n");
    std::printf("%-20s | %7s | %6s | %11s | %11s | %11s | %11s\n",
                "Architecture", "Params", "Trn(s)", "Unseen @64", "Unseen@256", "Unseen@512", "Upd @512");
    std::printf("---------------------+---------+--------+-------------+-------------+-------------+------------\n");
    std::fflush(stdout);

    for (int a = 0; a < P3_ARCH_COUNT; ++a) {
        P3Config cfg = { static_cast<P3Arch>(a), 2048, 64, 128, 4, 2, 560 };
        P3Model m;
        p3_model_init(&m, cfg, 777ULL + a * 17ULL, 1);

        std::mt19937_64 rng(12345ULL);
        const int n_steps = 450, B = 4;
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < n_steps; ++step) {
            p3_model_zero_grad(&m);
            for (int b = 0; b < B; ++b) {
                NeedleEp ep = gen_needle_in_book(train_toks, 32, 32, rng);
                p3_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            }
            for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
            p3_adamw_step(&m, cosine_lr(step, n_steps, 4e-3f), 1e-4f, 1.0f);
        }
        double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        auto eval_len = [&](int c1, int c2, double &all_acc, double &upd_acc) {
            std::mt19937_64 erng(888000ULL + (uint64_t)c1 * 19ULL);
            int ok = 0, tot = 0, uo = 0, ut = 0;
            for (int e = 0; e < 80; ++e) {
                NeedleEp ep = gen_needle_in_book(test_toks, c1, c2, erng);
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

        double a64 = 0, u64 = 0, a256 = 0, u256 = 0, a512 = 0, u512 = 0;
        eval_len(32,  32,  a64,  u64);
        eval_len(128, 128, a256, u256);
        eval_len(256, 256, a512, u512);

        std::printf("%-20s | %7zu | %5.1fs | %10.1f%% | %10.1f%% | %10.1f%% | %9.1f%%\n",
                    p3_arch_name(cfg.arch), m.n_params, tr_sec, a64, a256, a512, u512);
        std::fflush(stdout);
        p3_model_free(&m);
    }
    std::printf("\n");
}

/* =========================================================================
 *  SUITE 2: Real Books Multi-Scale Scaling-Law Ladder (360K -> 1.0M -> 3.1M)
 *  Trained on 13 full Project Gutenberg books (5.63M BPE tokens),
 *  evaluated on 4 completely UNSEEN books (731K BPE tokens) at L=128 & L=512!
 * ========================================================================= */
struct TierSpec {
    const char *name;
    int D, D_ff, H, n_layers;
    int n_steps, batch_sz;
    float lr_max;
};

static std::string sample_text(const P3Model *m, const BPEVocab &vocab,
                               const std::string &prompt, int gen_tokens) {
    auto p_ids = vocab.encode(prompt);
    P3DecodeState st;
    p3_decode_state_init(&st, m, (int)p_ids.size() + gen_tokens + 8);
    std::vector<f32> logits((size_t)m->cfg.V);

    int last_tok = 1;
    for (uint16_t id : p_ids) {
        p3_decode_step(m, &st, (int)id, logits.data());
        last_tok = (int)id;
    }

    std::mt19937_64 grng(2026ULL);
    std::vector<uint16_t> gen;
    for (int g = 0; g < gen_tokens; ++g) {
        /* Top-k (k=12) temperature=0.8 sampling for clean readable inspection */
        struct Cand { f32 val; int id; };
        std::vector<Cand> cands((size_t)m->cfg.V);
        for (int v = 0; v < m->cfg.V; ++v) cands[v] = { logits[v] / 0.8f, v };
        std::partial_sort(cands.begin(), cands.begin() + 12, cands.end(),
                          [](const Cand &a, const Cand &b) { return a.val > b.val; });
        f32 mx = cands[0].val;
        double probs[12], sum = 0.0;
        for (int i = 0; i < 12; ++i) { probs[i] = std::exp((double)(cands[i].val - mx)); sum += probs[i]; }
        std::uniform_real_distribution<double> ud(0.0, sum);
        double r = ud(grng), acc = 0.0;
        int pick = cands[0].id;
        for (int i = 0; i < 12; ++i) { acc += probs[i]; if (acc >= r) { pick = cands[i].id; break; } }
        gen.push_back((uint16_t)pick);
        last_tok = pick;
        p3_decode_step(m, &st, last_tok, logits.data());
    }
    p3_decode_state_free(&st);
    return prompt + vocab.decode(gen);
}

static void run_suite2_scaling_ladder(const std::vector<uint16_t> &train_toks,
                                      const std::vector<uint16_t> &test_toks,
                                      const BPEVocab &vocab,
                                      int only_tier_idx) {
    const TierSpec TIERS[] = {
        { "Tier S (~360K)",  64, 128, 4, 2, 500, 4, 4.0e-3f },
        { "Tier M (~1.0M)", 128, 256, 8, 4, 380, 4, 2.5e-3f },
        { "Tier L (~3.7M)", 256, 512, 8, 4, 220, 4, 1.5e-3f }
    };
    const int L_train = 128;
    const int L_extrap = 512;

    std::printf("=====================================================================================\n");
    std::printf("  SUITE 2: REAL BOOKS SCALING-LAW LADDER (16.8 MB Train -> 4 Unseen Test Books)\n");
    std::printf("  V=2,048 BPE Subwords | Train L=128 -> Eval Unseen Books at L=128 & L=512 (4x)\n");
    std::printf("=====================================================================================\n");

    std::vector<std::string> samples_L;

    for (int ti = 0; ti < 3; ++ti) {
        if (only_tier_idx >= 0 && ti != only_tier_idx) continue;
        const auto &tier = TIERS[ti];
        size_t total_train_toks = (size_t)tier.n_steps * tier.batch_sz * L_train;
        std::printf("\n--- %s (%zu real book tokens = ~%.2fM chars per model) ---\n",
                    tier.name, total_train_toks, (double)total_train_toks * 2.98 / 1e6);
        std::printf("%-20s | %9s | %7s | %8s | %11s | %11s | %9s\n",
                    "Architecture", "Params", "Trn(s)", "Tok/sec", "Unseen@128", "Unseen@512", "4x Ratio");
        std::printf("---------------------+-----------+---------+----------+-------------+-------------+----------\n");
        std::fflush(stdout);

        for (int a = 0; a < P3_ARCH_COUNT; ++a) {
            P3Config cfg = { static_cast<P3Arch>(a), 2048, tier.D, tier.D_ff, tier.H, tier.n_layers, L_extrap + 16 };
            P3Model m;
            p3_model_init(&m, cfg, 4242ULL, 1);

            std::mt19937_64 rng(9999ULL); /* Identical exact book stream for all 3 models! */
            std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_train - 2);
            std::vector<int> in_toks(L_train), tg_toks(L_train);

            auto t0 = std::chrono::steady_clock::now();
            for (int step = 0; step < tier.n_steps; ++step) {
                p3_model_zero_grad(&m);
                for (int b = 0; b < tier.batch_sz; ++b) {
                    size_t st = pd(rng);
                    for (int i = 0; i < L_train; ++i) {
                        in_toks[i] = (int)train_toks[st + i];
                        tg_toks[i] = (int)train_toks[st + i + 1];
                    }
                    p3_forward_backward(&m, in_toks.data(), tg_toks.data(), L_train);
                }
                for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)tier.batch_sz;
                p3_adamw_step(&m, cosine_lr(step, tier.n_steps, tier.lr_max), 1e-3f, 1.0f);
            }
            double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double tps = (double)total_train_toks / std::max(1e-6, tr_sec);

            /* Evaluate on completely unseen held-out test books at L=128 and L=512 (tail 384 tokens) */
            auto eval_books = [&](int L_ev, int n_chunks) -> double {
                double tot_nll = 0.0;
                int cnt = 0;
                std::vector<int> ev_in(L_ev), ev_tg(L_ev);
                size_t stride = (test_toks.size() - (size_t)L_ev - 2) / (size_t)n_chunks;
                for (int c = 0; c < n_chunks; ++c) {
                    size_t st = (size_t)c * stride;
                    for (int i = 0; i < L_ev; ++i) {
                        ev_in[i] = (int)test_toks[st + i];
                        ev_tg[i] = (L_ev > L_train && i < L_train) ? -1 : (int)test_toks[st + i + 1];
                    }
                    tot_nll += p3_forward(&m, ev_in.data(), ev_tg.data(), L_ev, nullptr);
                    cnt++;
                }
                return std::exp(tot_nll / (double)cnt);
            };

            double ppl128 = eval_books(128, 60);
            double ppl512 = eval_books(512, 24);

            std::printf("%-20s | %9zu | %6.1fs | %8.0f | %8.2f PPL | %8.2f PPL | %7.2fx\n",
                        p3_arch_name(cfg.arch), m.n_params, tr_sec, tps,
                        ppl128, ppl512, ppl512 / std::max(1e-6, ppl128));
            std::fflush(stdout);

            if (tier.D == 256) {
                std::string s = sample_text(&m, vocab, "It was a dark and silent night when ", 45);
                samples_L.push_back(std::string("[") + p3_arch_name(cfg.arch) + " ~3.7M] " + s);
            }
            p3_model_free(&m);
        }
    }

    if (!samples_L.empty()) {
        std::printf("\n--- Live Unseen-Prompt Generation Samples (Tier L ~3.7M Params, Pure C11 CPU) ---\n");
        for (const auto &s : samples_L) std::printf("  %s\n\n", s.c_str());
        std::fflush(stdout);
    }
}

/* =========================================================================
 *  SUITE 3: 100,000,000-PARAMETER (100M) REAL-SYSTEM BARE-METAL CPU STRESS TEST
 * ========================================================================= */
static void run_suite3_100m_cpu(const std::vector<uint16_t> &train_toks) {
    std::printf("=====================================================================================\n");
    std::printf("  SUITE 3: 100M-PARAMETER REAL-SYSTEM CPU STRESS TEST (D=768, D_ff=2176, 12 Layers)\n");
    std::printf("  True KV-Cache (RoPE) vs True O(1) State (Householder-Delta & KHL-v3) on 4 CPU Cores\n");
    std::printf("=====================================================================================\n");
    std::printf("%-20s | %10s | %9s | %9s | %9s | %9s | %9s | %10s\n",
                "Architecture", "Params", "State@4K", "ms/t@256", "ms/t@1024", "ms/t@2048", "ms/t@4096", "100M TrnStep");
    std::printf("---------------------+------------+-----------+-----------+-----------+-----------+-----------+-----------\n");
    std::fflush(stdout);

    for (int a = 0; a < P3_ARCH_COUNT; ++a) {
        int n_layers = 12;
        int D = 768, D_ff = 2176, H = 24;
        P3Config cfg = { static_cast<P3Arch>(a), 2048, D, D_ff, H, n_layers, 32 };

        /* Part A: Live 100M full forward+backward+AdamW training step (L=16 tokens) */
        P3Model m_trn;
        p3_model_init(&m_trn, cfg, 700ULL + a, 1);
        size_t n_params = m_trn.n_params;

        int in16[16], tg16[16];
        for (int i = 0; i < 16; ++i) { in16[i] = (int)train_toks[i]; tg16[i] = (int)train_toks[i + 1]; }
        p3_model_zero_grad(&m_trn);
        auto tt0 = std::chrono::steady_clock::now();
        double loss1 = p3_forward_backward(&m_trn, in16, tg16, 16);
        p3_adamw_step(&m_trn, 1e-4f, 1e-3f, 1.0f);
        auto tt1 = std::chrono::steady_clock::now();
        double loss2 = p3_forward(&m_trn, in16, tg16, 16, nullptr);
        double trn_step_sec = std::chrono::duration<double>(tt1 - tt0).count();
        bool trn_ok = std::isfinite(loss1) && std::isfinite(loss2) && (loss2 < loss1);
        p3_model_free(&m_trn);

        /* Part B: Live 100M true incremental decoding up to L=4096 */
        P3Model m_inf;
        p3_model_init(&m_inf, cfg, 700ULL + a, 0);
        P3DecodeState st;
        p3_decode_state_init(&st, &m_inf, 4096);
        std::vector<f32> lg(2048);

        auto time_at_pos = [&](int target_pos) -> double {
            if (cfg.arch == P3_ROPE_TRANSFORMER) {
                if (st.pos < target_pos) {
                    size_t stride_l = (size_t)st.max_L * D;
                    for (int l = 0; l < n_layers; ++l) {
                        for (int p = st.pos; p < target_pos; ++p) {
                            f32 *kp = st.K_cache + (size_t)l * stride_l + (size_t)p * D;
                            f32 *vp = st.V_cache + (size_t)l * stride_l + (size_t)p * D;
                            for (int i = 0; i < D; ++i) { kp[i] = 0.01f * (f32)((p + i) & 7); vp[i] = 0.01f; }
                        }
                    }
                    st.pos = target_pos;
                }
            } else {
                st.pos = target_pos;
            }
            p3_decode_step(&m_inf, &st, 42, lg.data());
            auto t0 = std::chrono::steady_clock::now();
            const int reps = 6;
            for (int r = 0; r < reps; ++r) {
                p3_decode_step(&m_inf, &st, (int)train_toks[100 + r], lg.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)reps;
        };

        double ms256  = time_at_pos(256);
        double ms1024 = time_at_pos(1024);
        double ms2048 = time_at_pos(2048);
        double ms4096 = time_at_pos(4090);
        double state_mb = (double)st.state_bytes / (1024.0 * 1024.0);

        p3_decode_state_free(&st);
        p3_model_free(&m_inf);

        std::printf("%-20s | %9.1fM | %7.2fMB | %7.1fms | %7.1fms | %7.1fms | %7.1fms | %5.2fs(%s)\n",
                    p3_arch_name(cfg.arch), (double)n_params / 1e6, state_mb,
                    ms256, ms1024, ms2048, ms4096, trn_step_sec, trn_ok ? "OK" : "ERR");
        std::fflush(stdout);
    }
    std::printf("\nPhase 3 Suite 3 Complete.\n");
}

int main(int argc, char **argv) {
    BPEVocab vocab;
    if (!vocab.load("data/bpe_vocab.bin")) {
        std::fprintf(stderr, "ERROR: Missing data/bpe_vocab.bin!\n");
        return 1;
    }
    auto train_toks = load_tokens_bin("data/train_tokens.bin");
    auto test_toks  = load_tokens_bin("data/test_tokens.bin");

    std::printf("Loaded Real Books BPE Corpus: %zu train tokens, %zu unseen test tokens (V=%d)\n\n",
                train_toks.size(), test_toks.size(), vocab.vocab_size);
    std::fflush(stdout);

    std::string mode = (argc > 1) ? argv[1] : "--all";
    if (mode == "--tierL-100m") {
        run_suite2_scaling_ladder(train_toks, test_toks, vocab, 2);
        run_suite3_100m_cpu(train_toks);
    } else if (mode == "--100m") {
        run_suite3_100m_cpu(train_toks);
    } else {
        run_suite1_needle_in_book(train_toks, test_toks);
        run_suite2_scaling_ladder(train_toks, test_toks, vocab, -1);
        run_suite3_100m_cpu(train_toks);
    }
    return 0;
}
