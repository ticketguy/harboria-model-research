#include "p7d_ffn.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  PHASE 8 FFN RESPONSIBILITY DIAGNOSTICS (6 AXES, EXACT STAGE 1B KHL-v3)
 *  Links read-only against ../phase7d_ffn_research/src/{p7d_ffn_kernels,p7d_block_engine}.c
 *
 *  Variants:
 *    - swiglu_100 : Full SwiGLU Reference (100%, D_ff=256)
 *    - swiglu_50  : Half-Width SwiGLU Control (50%, D_ff=128)
 *    - noffn_0    : Zero-FFN KHL Control (0%, D_ff=0)
 *    - sgb_100    : Full-Width State-Gated Bilinear (legacy f2@100, B=8, r=32)
 *    - sgb_50     : Half-Width State-Gated Bilinear (legacy f2@50, B=8, r=16)
 *    - scad_50    : Half-Width Sparse Competitive Associative Dictionary (legacy f1@50, M=191, K=16)
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 128;
static constexpr int H_HEADS  = 8;
static constexpr int N_LAYERS = 3;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int K_TARGET = 64;
static constexpr int BATCH_SZ = 4;

struct VariantSpec {
    const char *name;
    P7dFfnType ffn_type;
    int scale_pct;
};

static bool parse_variant(const std::string &name, VariantSpec &out) {
    static const VariantSpec kSpecs[] = {
        { "swiglu_100", P7D_FFN_SWIGLU,                  100 },
        { "swiglu_50",  P7D_FFN_SWIGLU,                   50 },
        { "noffn_0",    P7D_FFN_SWIGLU,                    0 },
        { "sgb_100",    P7D_FFN_F2_STATE_GATED_BILINEAR, 100 },
        { "sgb_50",     P7D_FFN_F2_STATE_GATED_BILINEAR,  50 },
        { "scad_50",    P7D_FFN_F1_SPARSE_HOPFIELD,       50 },
        { "scad_100",   P7D_FFN_F1_SPARSE_HOPFIELD,      100 },
    };
    for (const auto &s : kSpecs) {
        if (name == s.name) {
            out = s;
            return true;
        }
    }
    return false;
}

static float cosine_lr_prog(double prog, float lr_max) {
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;
    if (prog < 0.10) return lr_max * (float)(0.1 + 0.9 * (prog / 0.10));
    double p = (prog - 0.10) / 0.90;
    float lr_min = 0.1f * lr_max;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + (float)std::cos(3.141592653589793 * p));
}

/* ---------- Corpus Frequency Ranks & Model-Independent Bigram Entropy ---------- */

struct CorpusStats {
    std::array<uint16_t, V_VOCAB> freq_rank{}; /* 1..2048 (1 = most frequent) */
    std::array<double, V_VOCAB>   bg_entropy{}; /* Smoothed H(Y | X=x) in nats */
    double bg_q33 = 3.5;
    double bg_q67 = 5.0;
};

static CorpusStats compute_corpus_stats(const std::vector<uint16_t> &train_toks) {
    CorpusStats cs;
    std::array<uint64_t, V_VOCAB> uni{};
    std::vector<uint32_t> bi((size_t)V_VOCAB * V_VOCAB, 0);

    for (size_t i = 0; i < train_toks.size(); ++i) {
        uint16_t x = train_toks[i];
        if (x < V_VOCAB) uni[x]++;
        if (i + 1 < train_toks.size()) {
            uint16_t y = train_toks[i + 1];
            if (x < V_VOCAB && y < V_VOCAB) bi[(size_t)x * V_VOCAB + y]++;
        }
    }

    std::array<int, V_VOCAB> order{};
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (uni[a] != uni[b]) return uni[a] > uni[b];
        return a < b;
    });
    for (int r = 0; r < V_VOCAB; ++r) {
        cs.freq_rank[order[r]] = (uint16_t)(r + 1);
    }

    /* Smoothed bigram conditional entropy H(Y | X=x) with alpha = 0.05 */
    const double alpha = 0.05;
    for (int x = 0; x < V_VOCAB; ++x) {
        const uint32_t *row = bi.data() + (size_t)x * V_VOCAB;
        double denom = (double)uni[x] + alpha * (double)V_VOCAB;
        if (denom <= 0.0) {
            cs.bg_entropy[x] = std::log((double)V_VOCAB);
            continue;
        }
        double inv_d = 1.0 / denom;
        double h = 0.0;
        for (int y = 0; y < V_VOCAB; ++y) {
            double p = ((double)row[y] + alpha) * inv_d;
            h -= p * std::log(p);
        }
        cs.bg_entropy[x] = h;
    }
    return cs;
}

static int freq_bucket_idx(uint16_t rank) {
    if (rank <= 50)   return 0; /* B0_top50 */
    if (rank <= 250)  return 1; /* B1_51_250 */
    if (rank <= 1000) return 2; /* B2_251_1000 */
    return 3;                   /* B3_1001_2048 */
}

static const char *FREQ_BUCKET_NAMES[4] = {
    "B0_top50", "B1_51_250", "B2_251_1000", "B3_1001_2048"
};

static int bg_entropy_bucket_idx(double h) {
    if (h < 3.5) return 0; /* BG_low */
    if (h < 5.0) return 1; /* BG_mid */
    return 2;              /* BG_high */
}

static const char *BG_BUCKET_NAMES[3] = {
    "BG_low_lt3.5", "BG_mid_3.5_5.0", "BG_high_ge5.0"
};

/* ---------- Cyclic Jacobi Symmetric Eigensolver & Effective Rank ---------- */

struct SpectralSummary {
    double erank;
    double top1_var;
    double top10_var;
};

static SpectralSummary compute_erank_from_gram(const std::vector<double> &gram_in, int D) {
    std::vector<double> A = gram_in;
    double max_diag = 0.0;
    for (int i = 0; i < D; ++i) {
        if (A[(size_t)i * D + i] > max_diag) max_diag = A[(size_t)i * D + i];
    }
    if (max_diag <= 1e-18) {
        return { 0.0, 0.0, 0.0 };
    }

    const int max_sweeps = 25;
    const double tol = 1e-12 * max_diag;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < D - 1; ++p) {
            for (int q = p + 1; q < D; ++q) {
                double apq = A[(size_t)p * D + q];
                double abs_apq = std::fabs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= tol) continue;

                double app = A[(size_t)p * D + p];
                double aqq = A[(size_t)q * D + q];
                double diff = aqq - app;
                double t;
                if (abs_apq < 1e-15 * std::fabs(diff)) {
                    t = apq / diff;
                } else {
                    double phi = diff / (2.0 * apq);
                    t = 1.0 / (std::fabs(phi) + std::sqrt(phi * phi + 1.0));
                    if (phi < 0.0) t = -t;
                }
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                double tau = s / (1.0 + c);

                A[(size_t)p * D + p] = app - t * apq;
                A[(size_t)q * D + q] = aqq + t * apq;
                A[(size_t)p * D + q] = 0.0;
                A[(size_t)q * D + p] = 0.0;

                for (int r = 0; r < D; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * D + p];
                    double arq = A[(size_t)r * D + q];
                    double nrp = arp - s * (arq + tau * arp);
                    double nrq = arq + s * (arp - tau * arq);
                    A[(size_t)r * D + p] = nrp;
                    A[(size_t)p * D + r] = nrp;
                    A[(size_t)r * D + q] = nrq;
                    A[(size_t)q * D + r] = nrq;
                }
            }
        }
        if (max_off <= tol) break;
    }

    std::vector<double> eig(D);
    double sum_lam = 0.0;
    for (int i = 0; i < D; ++i) {
        double v = A[(size_t)i * D + i];
        eig[i] = (v > 0.0) ? v : 0.0;
        sum_lam += eig[i];
    }
    if (sum_lam <= 1e-18) return { 0.0, 0.0, 0.0 };

    std::sort(eig.begin(), eig.end(), std::greater<double>());
    double top1 = eig[0] / sum_lam;
    double top10_s = 0.0;
    for (int i = 0; i < std::min(10, D); ++i) top10_s += eig[i];
    double top10 = top10_s / sum_lam;

    /* Singular values sigma_i = sqrt(lambda_i); Roy & Vetterli effective rank */
    double sum_sig = 0.0;
    std::vector<double> sig(D);
    for (int i = 0; i < D; ++i) {
        sig[i] = std::sqrt(eig[i]);
        sum_sig += sig[i];
    }
    if (sum_sig <= 1e-18) return { 0.0, top1, top10 };
    double H = 0.0;
    for (int i = 0; i < D; ++i) {
        double p = sig[i] / sum_sig;
        if (p > 1e-18) H -= p * std::log(p);
    }
    return { std::exp(H), top1, top10 };
}

/* ---------- Accumulators ---------- */

struct BucketAcc {
    uint64_t count = 0;
    double sum_nll = 0.0;
    double sum_h   = 0.0;
    uint64_t top1  = 0;
    uint64_t top5  = 0;

    void add(double nll, double h, int hit1, int hit5) {
        count++;
        sum_nll += nll;
        sum_h   += h;
        top1    += (uint64_t)hit1;
        top5    += (uint64_t)hit5;
    }
};

struct LayerReprAcc {
    uint64_t n = 0;
    double sum_norm_xin  = 0.0;
    double sum_norm_dseq = 0.0;
    double sum_norm_xmid = 0.0;
    double sum_norm_dffn = 0.0;
    double sum_norm_xout = 0.0;
    double sum_rel_seq   = 0.0;
    double sum_rel_ffn   = 0.0;
    double sum_cos_sf    = 0.0;
    double sum_cos_mf    = 0.0;
    double sum_cos_is    = 0.0;

    std::vector<double> mu_mid,  gram_mid;
    std::vector<double> mu_out,  gram_out;
    std::vector<double> mu_dseq, gram_dseq;
    std::vector<double> mu_dffn, gram_dffn;

    LayerReprAcc() {
        mu_mid.assign(D_MODEL, 0.0);  gram_mid.assign((size_t)D_MODEL * D_MODEL, 0.0);
        mu_out.assign(D_MODEL, 0.0);  gram_out.assign((size_t)D_MODEL * D_MODEL, 0.0);
        mu_dseq.assign(D_MODEL, 0.0); gram_dseq.assign((size_t)D_MODEL * D_MODEL, 0.0);
        mu_dffn.assign(D_MODEL, 0.0); gram_dffn.assign((size_t)D_MODEL * D_MODEL, 0.0);
    }

    static void accum_vec(const double *v, std::vector<double> &mu, std::vector<double> &gram) {
        for (int i = 0; i < D_MODEL; ++i) {
            double vi = v[i];
            mu[i] += vi;
            double *row = gram.data() + (size_t)i * D_MODEL;
            for (int j = i; j < D_MODEL; ++j) row[j] += vi * v[j];
        }
    }

    void add_token(const f32 *x_in, const f32 *d_seq, const f32 *x_mid, const f32 *x_out) {
        double v_mid[D_MODEL], v_out[D_MODEL], v_dseq[D_MODEL], v_dffn[D_MODEL];
        double n_in2 = 0.0, n_ds2 = 0.0, n_mid2 = 0.0, n_df2 = 0.0, n_out2 = 0.0;
        double dot_sf = 0.0, dot_mf = 0.0, dot_is = 0.0;

        for (int i = 0; i < D_MODEL; ++i) {
            double xi = (double)x_in[i];
            double ds = (double)d_seq[i];
            double xm = (double)x_mid[i];
            double xo = (double)x_out[i];
            double df = xo - xm;

            v_mid[i]  = xm;
            v_out[i]  = xo;
            v_dseq[i] = ds;
            v_dffn[i] = df;

            n_in2  += xi * xi;
            n_ds2  += ds * ds;
            n_mid2 += xm * xm;
            n_df2  += df * df;
            n_out2 += xo * xo;

            dot_sf += ds * df;
            dot_mf += xm * df;
            dot_is += xi * ds;
        }
        double n_in  = std::sqrt(n_in2);
        double n_ds  = std::sqrt(n_ds2);
        double n_mid = std::sqrt(n_mid2);
        double n_df  = std::sqrt(n_df2);
        double n_out = std::sqrt(n_out2);

        sum_norm_xin  += n_in;
        sum_norm_dseq += n_ds;
        sum_norm_xmid += n_mid;
        sum_norm_dffn += n_df;
        sum_norm_xout += n_out;

        sum_rel_seq += n_ds / (n_in + 1e-8);
        sum_rel_ffn += n_df / (n_mid + 1e-8);

        if (n_df > 1e-10 && n_ds > 1e-10)  sum_cos_sf += dot_sf / (n_ds * n_df);
        if (n_df > 1e-10 && n_mid > 1e-10) sum_cos_mf += dot_mf / (n_mid * n_df);
        if (n_ds > 1e-10 && n_in > 1e-10)  sum_cos_is += dot_is / (n_in * n_ds);

        accum_vec(v_mid,  mu_mid,  gram_mid);
        accum_vec(v_out,  mu_out,  gram_out);
        accum_vec(v_dseq, mu_dseq, gram_dseq);
        accum_vec(v_dffn, mu_dffn, gram_dffn);
        n++;
    }

    static std::vector<double> finalize_cov(const std::vector<double> &mu,
                                            const std::vector<double> &gram,
                                            uint64_t n, bool centered) {
        std::vector<double> M((size_t)D_MODEL * D_MODEL, 0.0);
        if (n == 0) return M;
        double inv_n = 1.0 / (double)n;
        for (int i = 0; i < D_MODEL; ++i) {
            double mui = mu[i] * inv_n;
            for (int j = i; j < D_MODEL; ++j) {
                double muj = mu[j] * inv_n;
                double val = gram[(size_t)i * D_MODEL + j] * inv_n;
                if (centered) val -= mui * muj;
                M[(size_t)i * D_MODEL + j] = val;
                M[(size_t)j * D_MODEL + i] = val;
            }
        }
        return M;
    }
};

struct TargetDiag {
    float    nll;
    float    h_own;
    uint16_t target_tok;
    uint16_t freq_rank;
    uint8_t  flags;      /* bit0=seen_in_ctx, bit1=bigram_repeat */
    uint8_t  top1_hit;
    uint8_t  top5_hit;
    uint8_t  bg_bucket;
};
static_assert(sizeof(TargetDiag) == 16, "TargetDiag must be 16 bytes");

struct SplitEvalResult {
    double nll_1x = 0.0, ppl_1x = 0.0;
    double nll_4x = 0.0, ppl_4x = 0.0;
    double nll_4x_shuf = 0.0, ppl_4x_shuf = 0.0;
    double nll_4x_shuf_dist = 0.0, ppl_4x_shuf_dist = 0.0;
    double mean_h_own = 0.0;
    double top1_acc = 0.0;
    double top5_acc = 0.0;

    std::array<BucketAcc, 4> freq_b{};
    /* Axis 2 buckets:
     * 0: seen_in_ctx, 1: novel_in_ctx,
     * 2: bigram_repeat, 3: bigram_novel,
     * 4: content_seen (rank>250), 5: content_novel (rank>250),
     * 6: rare_seen (rank>1000), 7: rare_novel (rank>1000) */
    std::array<BucketAcc, 8> ctx_b{};
    std::array<BucketAcc, 3> bg_b{};
    std::array<LayerReprAcc, N_LAYERS> repr{};
    std::vector<TargetDiag> per_target;
};

static const char *CTX_BUCKET_NAMES[8] = {
    "seen_in_ctx", "novel_in_ctx",
    "bigram_repeat", "bigram_novel",
    "content_seen_gt250", "content_novel_gt250",
    "rare_seen_gt1000", "rare_novel_gt1000"
};

static SplitEvalResult evaluate_full_diagnostics(P7dModel *m,
                                                 const std::vector<uint16_t> &toks,
                                                 const CorpusStats &cs,
                                                 int n_eval_w) {
    SplitEvalResult res;
    res.per_target.reserve((size_t)n_eval_w * K_TARGET);

    std::vector<int> in_1x(L_TRAIN), tg_1x(L_TRAIN);
    std::vector<int> in_4x(L_LONG),  tg_4x(L_LONG);
    std::vector<int> in_sh(L_LONG),  in_sh_dist(L_LONG);
    std::vector<f32> logits_4x((size_t)L_LONG * V_VOCAB);

    const size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)std::max(1, n_eval_w);
    const size_t shift  = toks.size() / 2;
    const int off_1x = L_LONG - L_TRAIN; /* 384 */
    const int ts1    = L_TRAIN - K_TARGET; /* 64 */
    const int ts4    = L_LONG - K_TARGET;  /* 448 */

    double s1 = 0.0, s4 = 0.0, s_sh = 0.0, s_shd = 0.0;
    double tot_nll_chk = 0.0, tot_h = 0.0;
    uint64_t tot_cnt = 0, tot_top1 = 0, tot_top5 = 0;

    const size_t per_l_act = 5 * (size_t)L_LONG * D_MODEL + 2 * (size_t)L_LONG;

    for (int w = 0; w < n_eval_w; ++w) {
        size_t st  = (size_t)w * stride;
        size_t alt = (st + shift) % (toks.size() - (size_t)L_LONG - 2);

        for (int i = 0; i < L_LONG; ++i) {
            in_4x[i]      = (int)toks[st + (size_t)i];
            tg_4x[i]      = (i >= ts4) ? (int)toks[st + (size_t)i + 1] : -1;
            in_sh[i]      = (i < ts4) ? (int)toks[alt + (size_t)i] : (int)toks[st + (size_t)i];
            in_sh_dist[i] = (i < off_1x) ? (int)toks[alt + (size_t)i] : (int)toks[st + (size_t)i];
        }
        for (int i = 0; i < L_TRAIN; ++i) {
            in_1x[i] = (int)toks[st + (size_t)off_1x + (size_t)i];
            tg_1x[i] = (i >= ts1) ? (int)toks[st + (size_t)off_1x + (size_t)i + 1] : -1;
        }
        for (int k = 0; k < K_TARGET; ++k) assert(tg_1x[ts1 + k] == tg_4x[ts4 + k]);

        /* 1x, 4x_shuf, 4x_shuf_dist first, then 4x last so m->act_buf holds exact 4x activations! */
        s1    += p7d_forward(m, in_1x.data(),      tg_1x.data(), L_TRAIN, nullptr);
        s_sh  += p7d_forward(m, in_sh.data(),      tg_4x.data(), L_LONG,  nullptr);
        s_shd += p7d_forward(m, in_sh_dist.data(), tg_4x.data(), L_LONG,  nullptr);
        s4    += p7d_forward(m, in_4x.data(),      tg_4x.data(), L_LONG,  logits_4x.data());

        /* Verify act_buf offsets on first window */
        if (w == 0) {
            const f32 *x_in0    = m->act_buf;
            const f32 *seq_out0 = x_in0 + 2 * (size_t)L_LONG * D_MODEL + (size_t)L_LONG;
            const f32 *x_mid0   = seq_out0 + (size_t)L_LONG * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) {
                double diff = std::fabs((double)x_mid0[(size_t)ts4 * D_MODEL + d] -
                                        ((double)x_in0[(size_t)ts4 * D_MODEL + d] +
                                         (double)seq_out0[(size_t)ts4 * D_MODEL + d]));
                assert(diff < 1e-4);
            }
        }

        /* Axis 4: Inspect exact layer activations across target positions [ts4 .. L_LONG-1] */
        for (int l = 0; l < N_LAYERS; ++l) {
            const f32 *x_in    = m->act_buf + (size_t)l * per_l_act;
            const f32 *seq_out = x_in + 2 * (size_t)L_LONG * D_MODEL + (size_t)L_LONG;
            const f32 *x_mid   = seq_out + (size_t)L_LONG * D_MODEL;
            const f32 *x_out   = (l + 1 < N_LAYERS)
                                 ? (m->act_buf + (size_t)(l + 1) * per_l_act)
                                 : (m->act_buf + (size_t)N_LAYERS * per_l_act);
            for (int t = ts4; t < L_LONG; ++t) {
                size_t off = (size_t)t * D_MODEL;
                res.repr[l].add_token(x_in + off, seq_out + off, x_mid + off, x_out + off);
            }
        }

        /* Axes 1, 2, 3: Token-level analysis on exact L=512 targets */
        std::array<uint8_t, V_VOCAB> seen_tok{};
        for (int i = 0; i < ts4; ++i) seen_tok[in_4x[i]] = 1;

        for (int t = ts4; t < L_LONG; ++t) {
            int xt = in_4x[t];
            int yt = tg_4x[t];
            seen_tok[xt] = 1;

            bool seen_ctx = (seen_tok[yt] != 0);
            bool bg_rep = false;
            for (int j = 0; j < t; ++j) {
                if (in_4x[j] == xt && in_4x[j + 1] == yt) {
                    bg_rep = true;
                    break;
                }
            }

            const f32 *lt = logits_4x.data() + (size_t)t * V_VOCAB;
            f32 mx = lt[0];
            for (int i = 1; i < V_VOCAB; ++i) if (lt[i] > mx) mx = lt[i];
            double sum_exp = 0.0;
            int rank_gt = 0;
            f32 lt_tgt = lt[yt];
            for (int i = 0; i < V_VOCAB; ++i) {
                sum_exp += std::exp((double)(lt[i] - mx));
                if (lt[i] > lt_tgt) rank_gt++;
            }
            double log_z = std::log(sum_exp);
            double nll = (double)(mx - lt_tgt) + log_z;
            double inv_z = 1.0 / sum_exp;
            double h_own = 0.0;
            for (int i = 0; i < V_VOCAB; ++i) {
                double p = std::exp((double)(lt[i] - mx)) * inv_z;
                if (p > 1e-18) h_own -= p * std::log(p);
            }

            int hit1 = (rank_gt == 0) ? 1 : 0;
            int hit5 = (rank_gt < 5)  ? 1 : 0;

            uint16_t rk = cs.freq_rank[yt];
            int fb = freq_bucket_idx(rk);
            int bgb = bg_entropy_bucket_idx(cs.bg_entropy[xt]);

            res.freq_b[fb].add(nll, h_own, hit1, hit5);
            res.bg_b[bgb].add(nll, h_own, hit1, hit5);

            res.ctx_b[seen_ctx ? 0 : 1].add(nll, h_own, hit1, hit5);
            res.ctx_b[bg_rep   ? 2 : 3].add(nll, h_own, hit1, hit5);
            if (rk > 250)  res.ctx_b[seen_ctx ? 4 : 5].add(nll, h_own, hit1, hit5);
            if (rk > 1000) res.ctx_b[seen_ctx ? 6 : 7].add(nll, h_own, hit1, hit5);

            TargetDiag td;
            td.nll        = (float)nll;
            td.h_own      = (float)h_own;
            td.target_tok = (uint16_t)yt;
            td.freq_rank  = rk;
            td.flags      = (uint8_t)((seen_ctx ? 1 : 0) | (bg_rep ? 2 : 0));
            td.top1_hit   = (uint8_t)hit1;
            td.top5_hit   = (uint8_t)hit5;
            td.bg_bucket  = (uint8_t)bgb;
            res.per_target.push_back(td);

            tot_nll_chk += nll;
            tot_h       += h_own;
            tot_cnt     += 1;
            tot_top1    += (uint64_t)hit1;
            tot_top5    += (uint64_t)hit5;
        }
    }

    res.nll_1x           = s1 / n_eval_w;
    res.ppl_1x           = std::exp(res.nll_1x);
    res.nll_4x           = s4 / n_eval_w;
    res.ppl_4x           = std::exp(res.nll_4x);
    res.nll_4x_shuf      = s_sh / n_eval_w;
    res.ppl_4x_shuf      = std::exp(res.nll_4x_shuf);
    res.nll_4x_shuf_dist = s_shd / n_eval_w;
    res.ppl_4x_shuf_dist = std::exp(res.nll_4x_shuf_dist);
    res.mean_h_own       = tot_h / (double)tot_cnt;
    res.top1_acc         = 100.0 * (double)tot_top1 / (double)tot_cnt;
    res.top5_acc         = 100.0 * (double)tot_top5 / (double)tot_cnt;

    /* Sanity check: per-token NLL average must match p7d_forward return value */
    assert(std::fabs((tot_nll_chk / (double)tot_cnt) - res.nll_4x) < 1e-4);
    return res;
}

static void write_bucket_csv(FILE *f, const char *variant, int seed, const char *split,
                             const char *const *names, const BucketAcc *acc, int n_b) {
    for (int i = 0; i < n_b; ++i) {
        double nll = (acc[i].count > 0) ? (acc[i].sum_nll / (double)acc[i].count) : 0.0;
        double ppl = (acc[i].count > 0) ? std::exp(nll) : 0.0;
        double h   = (acc[i].count > 0) ? (acc[i].sum_h / (double)acc[i].count) : 0.0;
        double t1  = (acc[i].count > 0) ? (100.0 * (double)acc[i].top1 / (double)acc[i].count) : 0.0;
        double t5  = (acc[i].count > 0) ? (100.0 * (double)acc[i].top5 / (double)acc[i].count) : 0.0;
        std::fprintf(f, "%s,%d,%s,%s,%llu,%.6f,%.4f,%.4f,%.4f,%.4f\n",
                     variant, seed, split, names[i],
                     (unsigned long long)acc[i].count, nll, ppl, h, t1, t5);
    }
}

static void write_repr_csv(FILE *f, const char *variant, int seed, const char *split,
                           const std::array<LayerReprAcc, N_LAYERS> &repr) {
    for (int l = 0; l < N_LAYERS; ++l) {
        const auto &r = repr[l];
        double inv = (r.n > 0) ? (1.0 / (double)r.n) : 0.0;

        auto cov_mid_c  = LayerReprAcc::finalize_cov(r.mu_mid,  r.gram_mid,  r.n, true);
        auto cov_out_c  = LayerReprAcc::finalize_cov(r.mu_out,  r.gram_out,  r.n, true);
        auto cov_dseq_c = LayerReprAcc::finalize_cov(r.mu_dseq, r.gram_dseq, r.n, true);
        auto cov_dffn_c = LayerReprAcc::finalize_cov(r.mu_dffn, r.gram_dffn, r.n, true);
        auto cov_mid_r  = LayerReprAcc::finalize_cov(r.mu_mid,  r.gram_mid,  r.n, false);
        auto cov_out_r  = LayerReprAcc::finalize_cov(r.mu_out,  r.gram_out,  r.n, false);

        SpectralSummary sm_c  = compute_erank_from_gram(cov_mid_c,  D_MODEL);
        SpectralSummary so_c  = compute_erank_from_gram(cov_out_c,  D_MODEL);
        SpectralSummary sds_c = compute_erank_from_gram(cov_dseq_c, D_MODEL);
        SpectralSummary sdf_c = compute_erank_from_gram(cov_dffn_c, D_MODEL);
        SpectralSummary sm_r  = compute_erank_from_gram(cov_mid_r,  D_MODEL);
        SpectralSummary so_r  = compute_erank_from_gram(cov_out_r,  D_MODEL);

        std::fprintf(f,
            "%s,%d,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.4f,%.4f,%+.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f\n",
            variant, seed, split, l,
            r.sum_norm_xin * inv, r.sum_norm_dseq * inv, r.sum_norm_xmid * inv,
            r.sum_norm_dffn * inv, r.sum_norm_xout * inv,
            r.sum_rel_seq * inv, r.sum_rel_ffn * inv,
            r.sum_cos_sf * inv, r.sum_cos_mf * inv, r.sum_cos_is * inv,
            sm_c.erank, so_c.erank, so_c.erank - sm_c.erank,
            sds_c.erank, sdf_c.erank,
            sm_r.erank, so_r.erank,
            sm_c.top1_var, so_c.top1_var, sm_c.top10_var, so_c.top10_var);
    }
}

int main(int argc, char **argv) {
    std::string train_path = "../phase3_scale/data/train_tokens.bin";
    std::string test_path  = "../phase3_scale/data/test_tokens.bin";
    std::string val_path   = "../phase8_10m/data/val_tokens.bin";
    std::string out_dir    = "results/raw";
    std::string variant    = "swiglu_100";
    int seed     = 4;
    int n_steps  = 400;
    int n_eval_w = 80;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (arg == "--steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (arg == "--eval-windows" && i + 1 < argc) n_eval_w = std::atoi(argv[++i]);
        else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--train-tokens" && i + 1 < argc) train_path = argv[++i];
        else if (arg == "--test-tokens" && i + 1 < argc) test_path = argv[++i];
        else if (arg == "--val-tokens" && i + 1 < argc) val_path = argv[++i];
        else if (arg == "--smoke") { n_steps = 2; n_eval_w = 2; }
    }

    VariantSpec spec{};
    if (!parse_variant(variant, spec)) {
        std::fprintf(stderr, "ERROR: Unknown --variant '%s'\n", variant.c_str());
        return 1;
    }

    auto train_toks = load_tokens_bin(train_path.c_str());
    auto test_toks  = load_tokens_bin(test_path.c_str());
    auto val_toks   = load_tokens_bin(val_path.c_str());
    if (train_toks.empty() || test_toks.empty() || val_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing token files (%s / %s / %s)\n",
                     train_path.c_str(), test_path.c_str(), val_path.c_str());
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    CorpusStats cs = compute_corpus_stats(train_toks);

    /* Exact Stage 1B KHL-v3 model configuration */
    P7dFfnConfig fcfg = p7d_ffn_config_1m(spec.ffn_type, D_MODEL, H_HEADS);
    if (spec.scale_pct != 100) fcfg = p7d_ffn_scale_config(fcfg, spec.scale_pct);
    P7dModelConfig cfg = { P7D_SEQ_KHL_V3, fcfg, V_VOCAB, D_MODEL, H_HEADS, N_LAYERS, L_LONG + 16 };

    P7dModel m;
    p7d_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);
    p7d_model_reset_timers(&m);

    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, train_toks.size() - (size_t)L_TRAIN - 2);
    std::vector<int> in_t(L_TRAIN), tg_t(L_TRAIN);

    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < n_steps; ++step) {
        double prog = (double)step / (double)std::max(1, n_steps - 1);
        p7d_model_zero_grad(&m);
        for (int b = 0; b < BATCH_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) {
                in_t[i] = (int)train_toks[st + (size_t)i];
                tg_t[i] = (int)train_toks[st + (size_t)i + 1];
            }
            p7d_forward_backward(&m, in_t.data(), tg_t.data(), L_TRAIN);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
        p7d_adamw_step(&m, cosine_lr_prog(prog, 3.5e-3f), 1e-3f, 1.0f);
    }
    double train_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ffn_sec = m.ffn_fwd_sec + m.ffn_bwd_sec;
    double ffn_pct = (train_secs > 1e-9) ? (100.0 * ffn_sec / train_secs) : 0.0;
    size_t toks_seen = (size_t)n_steps * (size_t)BATCH_SZ * (size_t)L_TRAIN;
    double tok_s = (double)toks_seen / std::max(1e-6, train_secs);

    auto ev_t0 = std::chrono::steady_clock::now();
    SplitEvalResult ev_p3    = evaluate_full_diagnostics(&m, test_toks, cs, n_eval_w);
    SplitEvalResult ev_val13 = evaluate_full_diagnostics(&m, val_toks,  cs, n_eval_w);
    double eval_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ev_t0).count();

    std::string tag = variant + "_s" + std::to_string(seed);

    /* Write summary CSV (includes Axis 5 long-context metrics) */
    {
        std::string path = out_dir + "/summary_" + tag + ".csv";
        FILE *f = std::fopen(path.c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f,
            "variant,seed,params,ffn_params_layer,steps,tokens,train_secs,eval_secs,tok_s,ffn_pct_time,"
            "split,nll_1x,ppl_1x,nll_4x,ppl_4x,delta_4_1,nll_4x_shuf,ppl_4x_shuf,shuf_gain,"
            "nll_4x_shuf_dist,ppl_4x_shuf_dist,dist_shuf_gain,mean_h_own,top1_acc,top5_acc\n");
        auto emit_row = [&](const char *sp, const SplitEvalResult &r) {
            std::fprintf(f,
                "%s,%d,%zu,%zu,%d,%zu,%.3f,%.3f,%.1f,%.2f,"
                "%s,%.6f,%.4f,%.6f,%.4f,%+.4f,%.6f,%.4f,%+.4f,"
                "%.6f,%.4f,%+.4f,%.4f,%.4f,%.4f\n",
                variant.c_str(), seed, m.n_params, m.ffn_params_per_layer, n_steps, toks_seen,
                train_secs, eval_secs, tok_s, ffn_pct,
                sp, r.nll_1x, r.ppl_1x, r.nll_4x, r.ppl_4x, r.ppl_4x - r.ppl_1x,
                r.nll_4x_shuf, r.ppl_4x_shuf, r.ppl_4x_shuf - r.ppl_4x,
                r.nll_4x_shuf_dist, r.ppl_4x_shuf_dist, r.ppl_4x_shuf_dist - r.ppl_4x,
                r.mean_h_own, r.top1_acc, r.top5_acc);
        };
        emit_row("p3_test", ev_p3);
        emit_row("val13",   ev_val13);
        std::fclose(f);
    }

    /* Axis 1: Token Frequency Buckets */
    {
        std::string path = out_dir + "/axis1_freq_" + tag + ".csv";
        FILE *f = std::fopen(path.c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f, "variant,seed,split,bucket,count,nll,ppl,mean_h_own,top1_acc,top5_acc\n");
        write_bucket_csv(f, variant.c_str(), seed, "p3_test", FREQ_BUCKET_NAMES, ev_p3.freq_b.data(), 4);
        write_bucket_csv(f, variant.c_str(), seed, "val13",   FREQ_BUCKET_NAMES, ev_val13.freq_b.data(), 4);
        std::fclose(f);
    }

    /* Axis 2: In-Context Repeated vs Novel */
    {
        std::string path = out_dir + "/axis2_ctx_" + tag + ".csv";
        FILE *f = std::fopen(path.c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f, "variant,seed,split,bucket,count,nll,ppl,mean_h_own,top1_acc,top5_acc\n");
        write_bucket_csv(f, variant.c_str(), seed, "p3_test", CTX_BUCKET_NAMES, ev_p3.ctx_b.data(), 8);
        write_bucket_csv(f, variant.c_str(), seed, "val13",   CTX_BUCKET_NAMES, ev_val13.ctx_b.data(), 8);
        std::fclose(f);
    }

    /* Axis 3 (Model-Independent Bigram Entropy Reference) */
    {
        std::string path = out_dir + "/axis3_bg_" + tag + ".csv";
        FILE *f = std::fopen(path.c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f, "variant,seed,split,bucket,count,nll,ppl,mean_h_own,top1_acc,top5_acc\n");
        write_bucket_csv(f, variant.c_str(), seed, "p3_test", BG_BUCKET_NAMES, ev_p3.bg_b.data(), 3);
        write_bucket_csv(f, variant.c_str(), seed, "val13",   BG_BUCKET_NAMES, ev_val13.bg_b.data(), 3);
        std::fclose(f);
    }

    /* Axis 4: Representation Effective Rank & Residual Energy */
    {
        std::string path = out_dir + "/axis4_repr_" + tag + ".csv";
        FILE *f = std::fopen(path.c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f,
            "variant,seed,split,layer,norm_xin,norm_dseq,norm_xmid,norm_dffn,norm_xout,"
            "rel_dseq_xin,rel_dffn_xmid,cos_seq_ffn,cos_mid_ffn,cos_in_seq,"
            "erank_mid_c,erank_out_c,erank_delta_c,erank_dseq_c,erank_dffn_c,"
            "erank_mid_raw,erank_out_raw,top1_var_mid,top1_var_out,top10_var_mid,top10_var_out\n");
        write_repr_csv(f, variant.c_str(), seed, "p3_test", ev_p3.repr);
        write_repr_csv(f, variant.c_str(), seed, "val13",   ev_val13.repr);
        std::fclose(f);
    }

    /* Per-target compact binary dumps (for exact swiglu_100-ref Axis 3 & cross-tabs) */
    auto dump_bin = [&](const char *sp, const std::vector<TargetDiag> &v) {
        std::string path = out_dir + "/targets_" + tag + "_" + sp + ".bin";
        std::ofstream os(path, std::ios::binary);
        assert(os.good());
        os.write(reinterpret_cast<const char *>(v.data()), (std::streamsize)(v.size() * sizeof(TargetDiag)));
    };
    dump_bin("p3_test", ev_p3.per_target);
    dump_bin("val13",   ev_val13.per_target);

    std::printf("[DONE] %-10s s=%d | params=%zu | train=%.1fs eval=%.1fs (%.0f tok/s, ffn=%.1f%%) | "
                "p3 1x=%.2f 4x=%.2f shuf=%+.2f | val13 1x=%.2f 4x=%.2f shuf=%+.2f\n",
                variant.c_str(), seed, m.n_params, train_secs, eval_secs, tok_s, ffn_pct,
                ev_p3.ppl_1x, ev_p3.ppl_4x, ev_p3.ppl_4x_shuf - ev_p3.ppl_4x,
                ev_val13.ppl_1x, ev_val13.ppl_4x, ev_val13.ppl_4x_shuf - ev_val13.ppl_4x);
    std::fflush(stdout);

    p7d_model_free(&m);
    return 0;
}
