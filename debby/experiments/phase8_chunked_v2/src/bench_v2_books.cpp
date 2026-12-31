#include "p8v2.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int BATCH_SZ = 4;

static float cosine_lr_prog(double prog, float lr_max) {
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;
    if (prog < 0.10) return lr_max * (float)(0.1 + 0.9 * (prog / 0.10));
    double p = (prog - 0.10) / 0.90;
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

struct CorpusStats {
    int V = 2048;
    std::vector<int> tok_rank; /* 0 = most frequent */
    std::vector<uint32_t> unigram_cnt;
    std::unordered_map<uint32_t, uint32_t> bigram_cnt;

    void build(const std::vector<uint16_t> &train_toks, int vocab_sz) {
        V = vocab_sz;
        unigram_cnt.assign((size_t)V, 0);
        bigram_cnt.reserve(131072);
        for (size_t i = 0; i < train_toks.size(); ++i) {
            uint16_t a = train_toks[i];
            if (a < (uint16_t)V) unigram_cnt[a]++;
            if (i + 1 < train_toks.size()) {
                uint16_t b = train_toks[i + 1];
                uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
                bigram_cnt[key]++;
            }
        }
        std::vector<int> ord((size_t)V);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int x, int y) {
            return unigram_cnt[(size_t)x] > unigram_cnt[(size_t)y];
        });
        tok_rank.assign((size_t)V, V - 1);
        for (int r = 0; r < V; ++r) tok_rank[(size_t)ord[(size_t)r]] = r;
    }

    double bigram_surprisal(int prev_tok, int tgt_tok) const {
        uint32_t key = ((uint32_t)prev_tok << 16) | (uint32_t)tgt_tok;
        auto it = bigram_cnt.find(key);
        double bc = (it != bigram_cnt.end()) ? (double)it->second : 0.0;
        double uc = (prev_tok >= 0 && prev_tok < V) ? (double)unigram_cnt[(size_t)prev_tok] : 0.0;
        double p = (bc + 0.5) / (uc + 0.5 * (double)V);
        return -std::log(p);
    }
};

struct DiagAccum {
    double sum_b[4] = {0, 0, 0, 0};     int cnt_b[4] = {0, 0, 0, 0};
    double sum_bg[3] = {0, 0, 0};       int cnt_bg[3] = {0, 0, 0};
    double sum_rep = 0.0, sum_nov = 0.0; int cnt_rep = 0, cnt_nov = 0;
    double sum_brep = 0.0, sum_bnov = 0.0; int cnt_brep = 0, cnt_bnov = 0;
    P8v2LayerGeom geom = {};
    int n_windows = 0;
};

struct EvalStats {
    double ppl_1x, ppl_4x, ppl_4x_shuf, bpb;
};

static EvalStats eval_split(P8v2Model *m, const std::vector<uint16_t> &toks, int n_eval_w, double cpt,
                            const CorpusStats *cstats, DiagAccum *diag,
                            std::vector<f32> *collect_x, std::vector<int> *collect_t) {
    const int off_1x = L_LONG - L_TRAIN;
    const int ts1 = L_TRAIN - K_TARGET;
    const int ts4 = L_LONG - K_TARGET;
    const int D = m->cfg.D, V = m->cfg.V;
    const size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)std::max(1, n_eval_w);
    const size_t shift = toks.size() / 2;

    std::vector<int> in_1x(L_TRAIN), tg_1x(L_TRAIN), in_4x(L_LONG), tg_4x(L_LONG), in_sh(L_LONG);
    std::vector<f32> x_tmp((size_t)L_TRAIN * D);
    std::vector<f32> lg_tmp((size_t)L_TRAIN * V);
    double s1 = 0.0, s4 = 0.0, s_sh = 0.0;

    for (int w = 0; w < n_eval_w; ++w) {
        size_t st = (size_t)w * stride;
        size_t alt = (st + shift) % (toks.size() - (size_t)L_LONG - 2);
        for (int i = 0; i < L_LONG; ++i) {
            in_4x[i] = (int)toks[st + (size_t)i];
            tg_4x[i] = (i >= ts4) ? (int)toks[st + (size_t)i + 1] : -1;
            in_sh[i] = (i < ts4) ? (int)toks[alt + (size_t)i] : (int)toks[st + (size_t)i];
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            in_1x[i] = (int)toks[st + (size_t)off_1x + (size_t)i];
            tg_1x[i] = (i >= ts1) ? (int)toks[st + (size_t)off_1x + (size_t)i + 1] : -1;
        }
        for (int k = 0; k < K_TARGET; ++k) assert(tg_1x[ts1 + k] == tg_4x[ts4 + k]);

        bool want_x = (collect_x && collect_t && w < 10); /* 10 * 64 = 640 real targets */
        if (diag || want_x) {
            s1 += p8v2_forward_diag(m, in_1x.data(), tg_1x.data(), L_TRAIN,
                                    diag ? lg_tmp.data() : nullptr,
                                    want_x ? x_tmp.data() : nullptr,
                                    diag ? &diag->geom : nullptr);
            if (want_x) {
                for (int k = 0; k < K_TARGET; ++k) {
                    int pos = ts1 + k;
                    collect_x->insert(collect_x->end(),
                                      x_tmp.begin() + (size_t)pos * D,
                                      x_tmp.begin() + (size_t)(pos + 1) * D);
                    collect_t->push_back(tg_1x[pos]);
                }
            }
            if (diag && cstats) {
                diag->n_windows++;
                for (int k = 0; k < K_TARGET; ++k) {
                    int pos = ts1 + k;
                    int prev = in_1x[pos];
                    int tgt  = tg_1x[pos];
                    const f32 *row = lg_tmp.data() + (size_t)pos * V;
                    f32 mx = row[0];
                    for (int v = 1; v < V; ++v) if (row[v] > mx) mx = row[v];
                    double sum = 0.0;
                    for (int v = 0; v < V; ++v) sum += std::exp((double)(row[v] - mx));
                    double nll = (double)(mx - row[tgt]) + std::log(sum);

                    int rk = cstats->tok_rank[(size_t)tgt];
                    int fb = (rk < 10) ? 0 : ((rk < 100) ? 1 : ((rk < 500) ? 2 : 3));
                    diag->sum_b[fb] += nll; diag->cnt_b[fb]++;

                    double bgs = cstats->bigram_surprisal(prev, tgt);
                    int bgb = (bgs < 4.0) ? 0 : ((bgs < 6.5) ? 1 : 2);
                    diag->sum_bg[bgb] += nll; diag->cnt_bg[bgb]++;

                    bool seen_tok = false, seen_bg = false;
                    for (int j = 0; j < pos; ++j) {
                        if (in_1x[j] == tgt) seen_tok = true;
                        if (in_1x[j] == prev && in_1x[j + 1] == tgt) seen_bg = true;
                    }
                    if (seen_tok) { diag->sum_rep += nll; diag->cnt_rep++; }
                    else          { diag->sum_nov += nll; diag->cnt_nov++; }
                    if (seen_bg)  { diag->sum_brep += nll; diag->cnt_brep++; }
                    else          { diag->sum_bnov += nll; diag->cnt_bnov++; }
                }
            }
        } else {
            s1 += p8v2_forward(m, in_1x.data(), tg_1x.data(), L_TRAIN, nullptr);
        }
        s4   += p8v2_forward(m, in_4x.data(), tg_4x.data(), L_LONG, nullptr);
        s_sh += p8v2_forward(m, in_sh.data(), tg_4x.data(), L_LONG, nullptr);
    }
    double nll1 = s1 / n_eval_w;
    double nll4 = s4 / n_eval_w;
    double nllsh = s_sh / n_eval_w;
    double bpb = (nll1 / cpt) / std::log(2.0);
    return { std::exp(nll1), std::exp(nll4), std::exp(nllsh), bpb };
}

static void write_diag_row(FILE *df, const char *vname, int seed, const char *split, const DiagAccum &d) {
    auto avg = [](double s, int c) { return (c > 0) ? (s / (double)c) : 0.0; };
    double nw = (double)std::max(1, d.n_windows);
    std::fprintf(df,
                 "%s,%d,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,"
                 "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                 vname, seed, split,
                 avg(d.sum_b[0], d.cnt_b[0]), avg(d.sum_b[1], d.cnt_b[1]),
                 avg(d.sum_b[2], d.cnt_b[2]), avg(d.sum_b[3], d.cnt_b[3]),
                 avg(d.sum_bg[0], d.cnt_bg[0]), avg(d.sum_bg[1], d.cnt_bg[1]), avg(d.sum_bg[2], d.cnt_bg[2]),
                 avg(d.sum_rep, d.cnt_rep), avg(d.sum_nov, d.cnt_nov),
                 avg(d.sum_brep, d.cnt_brep), avg(d.sum_bnov, d.cnt_bnov),
                 d.geom.ffn_gain[0] / nw, d.geom.ffn_gain[1] / nw, d.geom.ffn_gain[2] / nw,
                 d.geom.ffn_cos[0]  / nw, d.geom.ffn_cos[1]  / nw, d.geom.ffn_cos[2]  / nw);
}

int main(int argc, char **argv) {
    std::string var_name = "combo_a_swiglu";
    std::string mode = "samedata";
    std::string sieve_out = "";
    std::string diag_out = "";
    int seed = 7, n_steps = 400, n_eval_w = 80;
    double budget_sec = 45.0;
    bool no_header = false;
    std::string train_path = "../phase3_scale/data/train_tokens.bin";
    std::string test_path  = "../phase3_scale/data/test_tokens.bin";
    std::string val_path   = "../phase8_10m/data/val_tokens.bin";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) var_name = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (a == "--budget-sec" && i + 1 < argc) budget_sec = std::atof(argv[++i]);
        else if (a == "--eval-windows" && i + 1 < argc) n_eval_w = std::atoi(argv[++i]);
        else if (a == "--sieve-out" && i + 1 < argc) sieve_out = argv[++i];
        else if (a == "--diag-out" && i + 1 < argc) diag_out = argv[++i];
        else if (a == "--no-header") no_header = true;
    }

    P8v2Variant v;
    if (!p8v2_variant_from_name(var_name.c_str(), &v)) {
        std::fprintf(stderr, "ERROR: unknown variant '%s'\n", var_name.c_str());
        return 1;
    }

    auto train_toks = load_tokens_bin(train_path.c_str());
    auto test_toks  = load_tokens_bin(test_path.c_str());
    auto val_toks   = load_tokens_bin(val_path.c_str());
    if (train_toks.empty() || test_toks.empty() || val_toks.empty()) {
        std::fprintf(stderr, "ERROR: missing token bins\n");
        return 1;
    }
    const double cpt = 3.0602;

    P8v2Config cfg = p8v2_cfg_books(v);
    P8v2Model m;
    p8v2_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);

    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
    std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);

    bool is_st = (mode == "sametime");
    auto t0 = std::chrono::steady_clock::now();
    int steps_done = 0;
    double elapsed = 0.0;
    for (;;) {
        if (!is_st && steps_done >= n_steps) break;
        if (is_st && elapsed >= budget_sec) break;
        double prog = is_st ? (elapsed / budget_sec) : ((double)steps_done / (double)std::max(1, n_steps - 1));
        p8v2_model_zero_grad(&m);
        for (int b = 0; b < BATCH_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) {
                in_t[i] = (int)train_toks[st + (size_t)i];
                tg_t[i] = (int)train_toks[st + (size_t)i + 1];
            }
            p8v2_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
        p8v2_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
        steps_done++;
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    size_t tokens = (size_t)steps_done * (size_t)BATCH_SZ * (size_t)L_TRAIN;
    double tok_s = (double)tokens / std::max(1e-6, elapsed);

    bool do_sieve = !sieve_out.empty();
    bool do_diag  = !diag_out.empty();
    CorpusStats cstats;
    if (do_diag) cstats.build(train_toks, cfg.V);

    DiagAccum diag_p3, diag_v13;
    std::vector<f32> x_eval;
    std::vector<int> t_eval;

    EvalStats ep3  = eval_split(&m, test_toks, n_eval_w, cpt,
                                do_diag ? &cstats : nullptr, do_diag ? &diag_p3 : nullptr,
                                do_sieve ? &x_eval : nullptr, do_sieve ? &t_eval : nullptr);
    EvalStats ev13 = eval_split(&m, val_toks, n_eval_w, cpt,
                                do_diag ? &cstats : nullptr, do_diag ? &diag_v13 : nullptr,
                                nullptr, nullptr);

    if (do_diag) {
        FILE *df = std::fopen(diag_out.c_str(), "w");
        if (df) {
            write_diag_row(df, p8v2_variant_name(v), seed, "p3_test", diag_p3);
            write_diag_row(df, p8v2_variant_name(v), seed, "val13",   diag_v13);
            std::fclose(df);
        }
    }

    if (do_sieve && !t_eval.empty()) {
        FILE *sf = std::fopen(sieve_out.c_str(), "w");
        if (sf) {
            const int cfg_bits[3] = { 2,   2,   1 };
            const int cfg_ks[3]   = { 128, 256, 128 };
            for (int ci = 0; ci < 3; ++ci) {
                P8v2SieveMetrics sm;
                p8v2_eval_lm_head_sieve(&m, x_eval.data(), t_eval.data(), (int)t_eval.size(),
                                        cfg_bits[ci], cfg_ks[ci], &sm);
                double spx = (sm.sieve_us_tok > 1e-9) ? (sm.exact_us_tok / sm.sieve_us_tok) : 1.0;
                std::fprintf(sf, "%s,%d,%d,%d,%.4f,%.4f,%+.4f,%.4f,%.4f,%.5f,%.2f,%.2f,%.2f,%.4f,%.4f\n",
                             p8v2_variant_name(v), seed, sm.bits, sm.top_k,
                             sm.exact_ppl, sm.sieve_ppl, sm.sieve_ppl - sm.exact_ppl,
                             sm.top1_match * 100.0, sm.target_recall * 100.0, sm.mean_kl,
                             sm.exact_us_tok, sm.sieve_us_tok, spx,
                             sm.bw_ratio_fp32, sm.bw_ratio_q4);
            }
            std::fclose(sf);
        }
    }

    size_t ffn_stored = p8v2_ffn_param_count(cfg.ffn);
    size_t ffn_active = p8v2_ffn_active_param_count(cfg.ffn);

    if (!no_header) {
        std::printf("variant,mode,seed,params,ffn_stored_p,ffn_active_p,steps,tokens,secs,tok_s,"
                    "p3_1x,p3_4x,p3_delta_4_1,p3_4x_shuf,p3_shuf_gain,"
                    "val13_1x,val13_4x,val13_delta_4_1,val13_4x_shuf,val13_shuf_gain,p3_bpb,val13_bpb\n");
    }
    std::printf("%s,%s,%d,%zu,%zu,%zu,%d,%zu,%.3f,%.1f,"
                "%.4f,%.4f,%+.4f,%.4f,%+.4f,"
                "%.4f,%.4f,%+.4f,%.4f,%+.4f,%.4f,%.4f\n",
                p8v2_variant_name(v), mode.c_str(), seed, m.n_params, ffn_stored, ffn_active,
                steps_done, tokens, elapsed, tok_s,
                ep3.ppl_1x, ep3.ppl_4x, ep3.ppl_4x - ep3.ppl_1x, ep3.ppl_4x_shuf, ep3.ppl_4x_shuf - ep3.ppl_4x,
                ev13.ppl_1x, ev13.ppl_4x, ev13.ppl_4x - ev13.ppl_1x, ev13.ppl_4x_shuf, ev13.ppl_4x_shuf - ev13.ppl_4x,
                ep3.bpb, ev13.bpb);
    p8v2_model_free(&m);
    return 0;
}
