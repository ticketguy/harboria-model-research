#include "p8n_norm.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr int V_BPE   = 2048;
static constexpr int D_MOD   = 128;
static constexpr int H_MOD   = 8;
static constexpr int L_LAY   = 3;
static constexpr int D_FF    = 256;
static constexpr int L_TRAIN = 128;
static constexpr int L_LONG  = 512;
static constexpr int K_TGT   = 64;
static constexpr int B_SZ    = 4;

static float cos_lr(double p, float lrm) {
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    if (p < 0.1) return lrm * (float)(0.1 + 0.9 * (p / 0.1));
    return (0.1f * lrm) + 0.5f * (0.9f * lrm) * (1.0f + (float)std::cos(3.141592653589793 * (p - 0.1) / 0.9));
}

static size_t file_size_bytes(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return 0;
    return (size_t)f.tellg();
}

static void eval_bpe(P8nModel *m, const std::vector<uint16_t> &toks, int L_tr, int n_w,
                     double &p1, double &p4, double &p4_shuf, double &nll_per_tok) {
    double s1 = 0.0, s4 = 0.0, ss = 0.0;
    std::vector<int> i1(L_tr), t1(L_tr), i4(L_LONG), t4(L_LONG), ish(L_LONG);
    size_t stride = (toks.size() - (size_t)L_LONG - 2) / (size_t)n_w;
    size_t shift = toks.size() / 2;
    int off = L_LONG - L_tr, ts1 = L_tr - K_TGT, ts4 = L_LONG - K_TGT;
    for (int w = 0; w < n_w; ++w) {
        size_t st = (size_t)w * stride;
        size_t alt = (st + shift) % (toks.size() - (size_t)L_LONG - 2);
        for (int i = 0; i < L_LONG; ++i) {
            i4[i] = toks[st + i];
            t4[i] = (i >= ts4) ? toks[st + i + 1] : -1;
            ish[i] = (i < ts4) ? toks[alt + i] : toks[st + i];
        }
        for (int i = 0; i < L_tr; ++i) {
            i1[i] = toks[st + off + i];
            t1[i] = (i >= ts1) ? toks[st + off + i + 1] : -1;
        }
        s1 += p8n_forward(m, i1.data(), t1.data(), L_tr, nullptr);
        s4 += p8n_forward(m, i4.data(), t4.data(), L_LONG, nullptr);
        ss += p8n_forward(m, ish.data(), t4.data(), L_LONG, nullptr);
    }
    nll_per_tok = s1 / n_w;
    p1 = std::exp(nll_per_tok);
    p4 = std::exp(s4 / n_w);
    p4_shuf = std::exp(ss / n_w);
}

static size_t total_norm_params(P8nMode mode, int D, int n_layers) {
    size_t per = p8n_norm_param_count(mode, D);
    if (p8n_is_sphere(mode)) return (size_t)(2 * n_layers) * per + (mode == P8N_SPHERE_TIED ? 1 : 0);
    return (size_t)(2 * n_layers + 1) * per;
}

static int run_microbench() {
    constexpr int D = D_MOD;
    constexpr int L = L_TRAIN;
    constexpr int WARMUP = 200;
    constexpr int ITERS  = 4000; /* ~0.2-0.5s total across all norms on 1 core */

    std::vector<f32> X((size_t)L * D), F((size_t)L * D), Y((size_t)L * D), U((size_t)L * D);
    std::vector<f32> cache((size_t)(3 * L + 1));
    std::mt19937_64 rng(12345ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < (size_t)L * D; ++i) { X[i] = nd(rng); F[i] = nd(rng); }

    std::vector<f32> p_rms(D, 1.0f);
    f32 p_l1[1]   = { 1.0f };
    f32 p_rat[2]  = { 1.0f, -2.0f };
    f32 p_sph[1]  = { -1.0986123f };
    f32 p_ema[2]  = { 1.0f, 2.1972246f };

    std::printf("kernel,params_per_norm,model_norm_params,flops_per_tok_D128,special_op,ns_per_tok_1t,sink_chk\n");

    auto bench_norm = [&](const char *label, P8nMode mode, const f32 *p, size_t ppn,
                          size_t model_np, int flops, const char *spec) {
        volatile double sink = 0.0;
        for (int it = 0; it < WARMUP; ++it) {
            p8n_norm_fwd_kernel(mode, X.data(), p, Y.data(), cache.data(), L, D);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            p8n_norm_fwd_kernel(mode, X.data(), p, Y.data(), cache.data(), L, D);
            sink += (double)Y[(size_t)(it & 127) * D];
        }
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s,%zu,%zu,%d,%s,%.2f,%.4f\n",
                    label, ppn, model_np, flops, spec, ns / (double)((size_t)ITERS * L), (double)sink * 1e-6);
    };

    /* Exact forward FLOP counts for D=128:
     *   N0_rmsnorm:       D(mul) + (D-1)(add) + 4(*invD,+eps,rsqrt) + 2D(mul)        = 4D + 3 = 515 (1 sqrt)
     *   N1_l1_scalar:     D(abs) + (D-1)(add) + 4(*invD,+eps,div,g*inv) + D(mul)     = 3D + 3 = 387 (0 sqrt, 1 div)
     *   N2_rational_soft: D(abs) + (D-1)(add) + 4(*invD,+d,div,g*inv) + D(mul)       = 3D + 3 = 387 (0 sqrt, 1 div, softplus amortized)
     *   N3_sphere_norm:   D(mul) + (D-1)(add) + 2(+eps,R/sqrt) + D(mul)              = 3D + 1 = 385 (1 sqrt)
     *   N3_sphere_step:   norm(F) [3D+1] + lerp+ssz [4D-1] + norm(Z) [D+2]           = 8D + 2 = 1026 (2 sqrt)
     *   N4_ema_online:    D(mul) + (D-1)(add) + 7(*invD,ema3,+eps,rsqrt,g*inv) + D   = 3D + 7 = 391 (1 sqrt)
     */
    bench_norm("N0_rmsnorm",         P8N_RMSNORM,         p_rms.data(), D, total_norm_params(P8N_RMSNORM, D, L_LAY),         4 * D + 3, "1_sqrt_per_tok");
    bench_norm("N1_l1_scalar",       P8N_L1_SCALAR,       p_l1,         1, total_norm_params(P8N_L1_SCALAR, D, L_LAY),       3 * D + 3, "0_sqrt_1_div");
    bench_norm("N2_rational_soft",   P8N_RATIONAL_SOFT,   p_rat,        2, total_norm_params(P8N_RATIONAL_SOFT, D, L_LAY),   3 * D + 3, "0_sqrt_1_div_0_tanh");
    bench_norm("N3_sphere_norm",     P8N_SPHERE_KHL,      p_sph,        0, total_norm_params(P8N_SPHERE_KHL, D, L_LAY),      3 * D + 1, "1_sqrt_no_gamma");
    {
        volatile double sink = 0.0;
        for (int it = 0; it < WARMUP; ++it) {
            p8n_sphere_step_fwd(X.data(), F.data(), p_sph, U.data(), Y.data(), cache.data(), L, D);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            p8n_sphere_step_fwd(X.data(), F.data(), p_sph, U.data(), Y.data(), cache.data(), L, D);
            sink += (double)Y[(size_t)(it & 127) * D];
        }
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        std::printf("N3_sphere_step,1,%zu,%d,2_sqrt_geodesic_lerp,%.2f,%.4f\n",
                    total_norm_params(P8N_SPHERE_KHL, D, L_LAY), 8 * D + 2,
                    ns / (double)((size_t)ITERS * L), (double)sink * 1e-6);
    }
    bench_norm("N4_ema_online_norm", P8N_EMA_ONLINE_NORM, p_ema,        2, total_norm_params(P8N_EMA_ONLINE_NORM, D, L_LAY), 3 * D + 7, "1_sqrt_causal_ema");
    return 0;
}

int main(int argc, char **argv) {
    std::string mode_str = "N0_rmsnorm";
    int seed = 1, steps = 300;
    bool no_header = false, microbench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode_str = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--no-header") no_header = true;
        else if (a == "--microbench") microbench = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (microbench) return run_microbench();

    P8nMode mode = P8N_RMSNORM;
    if (!p8n_mode_from_name(mode_str.c_str(), &mode)) {
        std::fprintf(stderr, "ERROR: Unknown mode '%s'\n", mode_str.c_str());
        return 2;
    }

    auto tr = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    auto te = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    auto val13 = load_tokens_bin("../phase8_10m/data/val_tokens.bin");
    size_t te_bytes = file_size_bytes("../phase3_scale/data/test_books.txt");
    if (tr.empty() || te.empty() || val13.empty() || te_bytes == 0) {
        std::fprintf(stderr, "ERROR: Missing data files relative to phase8_norm_research/\n");
        return 1;
    }
    double cpt = (double)te_bytes / (double)te.size();

    if (!no_header) {
        std::printf("mode,seed,params,norm_params,steps,tokens,secs,tok_s,p3_1x,p3_4x,p3_4x_shuf,val13_1x,val13_4x,bpb\n");
    }

    P8nConfig cfg = { mode, V_BPE, D_MOD, D_FF, H_MOD, L_LAY, L_LONG + 16 };
    P8nModel m;
    p8n_model_init(&m, cfg, 10000ULL + (uint64_t)seed * 97ULL, 1);

    std::mt19937_64 rng(70000ULL + (uint64_t)seed * 1009ULL);
    std::uniform_int_distribution<size_t> pd(0, tr.size() - (size_t)L_TRAIN - 2);
    std::vector<int> inp(L_TRAIN), tgt(L_TRAIN);

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        p8n_model_zero_grad(&m);
        for (int b = 0; b < B_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) { inp[i] = tr[st + i]; tgt[i] = tr[st + i + 1]; }
            p8n_forward_backward(&m, inp.data(), tgt.data(), L_TRAIN);
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B_SZ;
        /* P4 Geo-AdamW: 3x LR, 0 WD on gate_mask and norm/sphere/temp scalars */
        p8n_adamw_step(&m, cos_lr((double)s / std::max(1, steps - 1), 3.5e-3f), 1e-3f, 1.0f, 1, 3.0f);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double p1 = 0, p4 = 0, ps = 0, nll = 0, v1 = 0, v4 = 0, vs = 0, vnll = 0;
    eval_bpe(&m, te, L_TRAIN, 64, p1, p4, ps, nll);
    eval_bpe(&m, val13, L_TRAIN, 64, v1, v4, vs, vnll);
    double bpb = (nll / cpt) / std::log(2.0);
    size_t toks = (size_t)steps * B_SZ * L_TRAIN;
    size_t m_np = total_norm_params(mode, D_MOD, L_LAY);

    std::printf("%s,%d,%zu,%zu,%d,%zu,%.2f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f\n",
                p8n_mode_name(mode), seed, m.n_params, m_np, steps, toks, secs,
                (double)toks / std::max(1e-6, secs), p1, p4, ps, v1, v4, bpb);
    std::fflush(stdout);
    p8n_model_free(&m);
    return 0;
}
