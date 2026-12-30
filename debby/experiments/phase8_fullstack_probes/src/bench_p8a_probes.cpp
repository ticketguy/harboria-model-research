#include "p8a_probes.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr int V_BPE = 2048, D_MOD = 128, H_MOD = 8, L_LONG = 512, K_TGT = 64, B_SZ = 4;

static float cos_lr(double p, float lrm) {
    if (p < 0) p = 0;
    if (p > 1) p = 1;
    if (p < 0.1) return lrm * (float)(0.1 + 0.9 * (p / 0.1));
    return (0.1f * lrm) + 0.5f * (0.9f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * (p - 0.1) / 0.9));
}

static std::vector<uint8_t> load_bytes(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s; s << f.rdbuf();
    std::string st = s.str();
    return std::vector<uint8_t>(st.begin(), st.end());
}

static void eval_bpe(P8aModel *m, const std::vector<uint16_t> &toks, int L_tr, int n_w,
                     double &p1, double &p4, double &p4_shuf, double &nll_per_tok) {
    double s1 = 0, s4 = 0, ss = 0;
    std::vector<int> i1(L_tr), t1(L_tr), i4(L_LONG), t4(L_LONG), ish(L_LONG);
    size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)n_w;
    size_t shift = toks.size() / 2;
    int off = L_LONG - L_tr, ts1 = L_tr - K_TGT, ts4 = L_LONG - K_TGT;
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        size_t alt = (st + shift) % (toks.size() - (size_t)L_LONG - 2);
        for (int i = 0; i < L_LONG; ++i) {
            i4[i] = toks[st + i]; t4[i] = (i >= ts4) ? toks[st + i + 1] : -1;
            ish[i] = (i < ts4) ? toks[alt + i] : toks[st + i];
        }
        for (int i = 0; i < L_tr; ++i) {
            i1[i] = toks[st + off + i]; t1[i] = (i >= ts1) ? toks[st + off + i + 1] : -1;
        }
        s1 += p8a_forward(m, i1.data(), t1.data(), L_tr, nullptr);
        s4 += p8a_forward(m, i4.data(), t4.data(), L_LONG, nullptr);
        ss += p8a_forward(m, ish.data(), t4.data(), L_LONG, nullptr);
    }
    nll_per_tok = s1 / n_w;
    p1 = std::exp(nll_per_tok);
    p4 = std::exp(s4 / n_w);
    p4_shuf = std::exp(ss / n_w);
}

static void run_bpe_probe(const char *tag, P8aConfig cfg, int L_tr, int steps, int seed,
                          int geo_mode, float glr,
                          const std::vector<uint16_t> &tr, const std::vector<uint16_t> &te,
                          const std::vector<uint16_t> &val13, double chars_per_tok, FILE *fp) {
    P8aModel m; p8a_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);
    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, tr.size() - (size_t)L_tr - 2);
    std::vector<int> inp(L_tr), tgt(L_tr);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        p8a_model_zero_grad(&m);
        for (int b = 0; b < B_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_tr; ++i) { inp[i] = tr[st + i]; tgt[i] = tr[st + i + 1]; }
            p8a_forward_backward(&m, inp.data(), tgt.data(), L_tr);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B_SZ;
        p8a_adamw_step(&m, cos_lr((double)s / std::max(1, steps - 1), 3.5e-3f), 1e-3f, 1.0f, geo_mode, glr);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double p1, p4, ps, nll, v1, v4, vs, vnll;
    eval_bpe(&m, te, L_tr, 64, p1, p4, ps, nll);
    eval_bpe(&m, val13, L_tr, 64, v1, v4, vs, vnll);
    double bpb = (nll / chars_per_tok) / std::log(2.0);
    size_t toks = (size_t)steps * B_SZ * L_tr;
    std::fprintf(fp, "%s,%d,%zu,%d,%zu,%.2f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f\n",
                 tag, seed, m.n_params, steps, toks, secs, (double)toks / secs,
                 p1, p4, ps, v1, v4, bpb);
    std::fflush(fp);
    std::printf("%s | s%d | params=%zu | %.1fs | p3=%.2f/%.2f(shuf=%.2f) val13=%.2f | BPB=%.4f\n",
                tag, seed, m.n_params, secs, p1, p4, ps, v1, bpb);
    std::fflush(stdout);
    p8a_model_free(&m);
}

static void run_byte_probe(const char *tag, P8aConfig cfg, int bytes_budget, int seed,
                           const std::vector<uint8_t> &tr, const std::vector<uint8_t> &te, FILE *fp) {
    int is_p2 = (cfg.mode == P8A_BYTE_PATCH2);
    int b_per_seq = is_p2 ? (2 * 128) : 256;
    int steps = bytes_budget / (B_SZ * b_per_seq);
    P8aModel m; p8a_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);
    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, tr.size() - (size_t)b_per_seq - 4);
    std::vector<int> inp(b_per_seq), tgt(b_per_seq);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        p8a_model_zero_grad(&m);
        for (int b = 0; b < B_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < b_per_seq; ++i) {
                inp[i] = (int)tr[st + i];
                tgt[i] = (int)tr[st + i + (is_p2 ? 2 : 1)];
            }
            if (is_p2) p8a_patch2_forward_backward(&m, inp.data(), tgt.data(), 128);
            else p8a_forward_backward(&m, inp.data(), tgt.data(), 256);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B_SZ;
        p8a_adamw_step(&m, cos_lr((double)s / std::max(1, steps - 1), 3.5e-3f), 1e-3f, 1.0f, 0, 1.0f);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double nll = 0.0; int n_w = 64;
    size_t stride = (te.size() - (size_t)b_per_seq - 4) / (size_t)n_w;
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        for (int i = 0; i < b_per_seq; ++i) {
            inp[i] = (int)te[st + i];
            tgt[i] = (i >= b_per_seq - 128) ? (int)te[st + i + (is_p2 ? 2 : 1)] : -1;
        }
        if (is_p2) nll += p8a_patch2_forward(&m, inp.data(), tgt.data(), 128);
        else nll += p8a_forward(&m, inp.data(), tgt.data(), 256, nullptr);
    }
    double bpb = (nll / n_w) / std::log(2.0);
    size_t bytes_seen = (size_t)steps * B_SZ * b_per_seq;
    std::fprintf(fp, "%s,%d,%zu,%d,%zu,%.2f,%.1f,0,0,0,0,0,%.4f\n",
                 tag, seed, m.n_params, steps, bytes_seen, secs, (double)bytes_seen / secs, bpb);
    std::fflush(fp);
    std::printf("%s | s%d | params=%zu | %.1fs | bytes=%zu | BPB=%.4f\n",
                tag, seed, m.n_params, secs, bytes_seen, bpb);
    std::fflush(stdout);
    p8a_model_free(&m);
}

int main() {
    auto tr = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto te = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    auto val13 = load_tokens_bin("../phase8_10m/data/val_tokens.bin");
    auto tr_b = load_bytes("../phase3_scale/data/train_books.txt");
    auto te_b = load_bytes("../phase3_scale/data/test_books.txt");
    double cpt = (double)te_b.size() / (double)te.size(); /* exact raw bytes per BPE token on test_books! */

    std::filesystem::create_directories("results");
    FILE *fp = std::fopen("results/p8a_probes_summary.csv", "w");
    std::fprintf(fp, "probe,seed,params,steps,units_seen,secs,units_s,p3_1x,p3_4x,p3_4x_shuf,val13_1x,val13_4x,bpb\n");

    P8aConfig c_base = { P8A_BASE,         V_BPE, D_MOD, 256, H_MOD, 3, L_LONG+16,  0, 0, 0 };
    P8aConfig c_dyt  = { P8A_DYT,          V_BPE, D_MOD, 256, H_MOD, 3, L_LONG+16,  0, 0, 0 };
    P8aConfig c_tied = { P8A_TIED_HEAD,    V_BPE, D_MOD, 224, H_MOD, 4, L_LONG+16,  0, 0, 0 };
    P8aConfig c_lrk  = { P8A_LOWRANK_HEAD, V_BPE, D_MOD, 360, H_MOD, 3, L_LONG+16, 64, 0, 0 };
    P8aConfig c_mhc  = { P8A_MHC_2STREAM,  V_BPE, D_MOD, 256, H_MOD, 3, L_LONG+16,  0, 0, 0 };
    P8aConfig c_l512 = { P8A_BASE,         V_BPE, D_MOD, 256, H_MOD, 3, L_LONG+16,  0, 1, 1 };
    P8aConfig c_by1  = { P8A_BYTE_STRIDE1, 256,   D_MOD, 384, H_MOD, 4, 272,        0, 0, 0 };
    P8aConfig c_by2  = { P8A_BYTE_PATCH2,  256,   D_MOD, 360, H_MOD, 4, 144,        0, 0, 0 };

    for (int s = 1; s <= 3; ++s) {
        run_bpe_probe("P0_base_rmsnorm_untied", c_base, 128, 300, s, 0, 1.0f, tr, te, val13, cpt, fp);
        run_bpe_probe("P1_dyt_normfree",        c_dyt,  128, 300, s, 0, 1.0f, tr, te, val13, cpt, fp);
        run_bpe_probe("P2a_tied_head_L4",       c_tied, 128, 300, s, 0, 1.0f, tr, te, val13, cpt, fp);
        run_bpe_probe("P2b_lowrank_r64",        c_lrk,  128, 300, s, 0, 1.0f, tr, te, val13, cpt, fp);
        run_bpe_probe("P3_mhc_2stream",         c_mhc,  128, 300, s, 0, 1.0f, tr, te, val13, cpt, fp);
        run_bpe_probe("P4_geo_adamw_3x_wd0",    c_base, 128, 300, s, 1, 3.0f, tr, te, val13, cpt, fp);
        /* P6: matched token budget (153,600 toks = 300*4*128 = 75*4*512!) */
        run_bpe_probe("P6_L512_stag_split",     c_l512, 512,  75, s, 1, 2.0f, tr, te, val13, cpt, fp);
    }
    /* P5: Matched raw bytes (~470 KB = 153,600 BPE toks * 3.06 B/tok!) */
    int byte_budget = (int)(300.0 * B_SZ * 128.0 * cpt);
    for (int s = 1; s <= 3; ++s) {
        run_byte_probe("P5a_byte_stride1", c_by1, byte_budget, s, tr_b, te_b, fp);
        run_byte_probe("P5b_byte_patch2",  c_by2, byte_budget, s, tr_b, te_b, fp);
    }
    std::fclose(fp);
    std::printf("P8A_PROBES_DONE (cpt=%.4f B/tok, byte_budget=%d)\n", cpt, byte_budget);
    return 0;
}
