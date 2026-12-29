#include "p5_engine.h"
#include "bpe_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

/* =========================================================================
 *  PHASE 8-0: 10M-PARAMETER CPU TIMING PROBE (no claims about quality)
 *  Purpose: measure real training throughput (tok/s), step time, eval cost
 *  and memory at ~10M params for RoPE / KHL-v3 (d=16, StagDec) / Gated
 *  DeltaNet (d=16), so we can budget the 10M run honestly before starting it.
 *  Same protocol as the 1M books bench (L=128, batch 4, AdamW).
 * ========================================================================= */

static constexpr int V_VOCAB  = 2048;
static constexpr int D_MODEL  = 320;
static constexpr int H_HEADS  = 20;   /* d_head = 16 (frozen recipe) */
static constexpr int N_LAYERS = 8;
static constexpr int L_TRAIN  = 128;
static constexpr int L_LONG   = 512;
static constexpr int BATCH_SZ = 4;
static constexpr size_t TARGET_PARAMS = 10000000;

static P5Config make_10m_cfg(P5Arch arch) {
    P5Config c = { arch, V_VOCAB, D_MODEL, 512, H_HEADS, N_LAYERS, L_LONG + 16 };
    size_t n0 = p5_count_params(c);
    c.D_ff = 513;
    size_t n1 = p5_count_params(c);
    double per = (double)n1 - (double)n0;                       /* params per +1 D_ff */
    int dff = 512 + (int)std::lround(((double)TARGET_PARAMS - (double)n0) / per);
    c.D_ff = std::max(64, dff);
    return c;
}

static long rss_kb() {
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "VmHWM:", 6) == 0) { kb = std::atol(line + 6); break; }
    std::fclose(f);
    return kb;
}

int main(int argc, char **argv) {
    int arch = 1; double seconds = 540.0; bool stagger = true;
    std::string train_path = "../phase3_scale/data/train_tokens.bin";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--arch" && i + 1 < argc) arch = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (a == "--no-stagger") stagger = false;
    }
    auto toks = load_tokens_bin(train_path.c_str());
    if (toks.size() < 100000) { std::fprintf(stderr, "ERROR: no tokens at %s\n", train_path.c_str()); return 1; }

    P5Config cfg = make_10m_cfg((P5Arch)arch);
    P5Model m;
    p5_model_init(&m, cfg, 424242ULL, 1);
    if (stagger && cfg.arch == P5_KHL_V3)
        for (int l = 0; l < cfg.n_layers; ++l)
            for (int h = 0; h < cfg.H; ++h)
                m.layers[l].b_g3[h] = (f32)(1.5 + 4.5 * (double)h / (double)(cfg.H - 1));

    std::printf("PHASE 8-0 TIMING | %s | params=%zu | D=%d H=%d (d=%d) layers=%d D_ff=%d | L=%d B=%d | %.0fs | train toks=%zu\n",
                p5_arch_name(cfg.arch), m.n_params, cfg.D, cfg.H, cfg.D / cfg.H, cfg.n_layers, cfg.D_ff,
                L_TRAIN, BATCH_SZ, seconds, toks.size());
    std::fflush(stdout);

    std::mt19937_64 rng(777);
    std::uniform_int_distribution<size_t> pd(0, toks.size() - (size_t)L_TRAIN - 2);
    std::vector<int> in(L_TRAIN), tg(L_TRAIN);
    auto t0 = std::chrono::steady_clock::now();
    double next_report = 60.0, loss_acc = 0.0; int steps = 0, loss_n = 0;
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= seconds) break;
        p5_model_zero_grad(&m);
        for (int b = 0; b < BATCH_SZ; ++b) {
            size_t st = pd(rng);
            for (int i = 0; i < L_TRAIN; ++i) { in[i] = (int)toks[st + i]; tg[i] = (int)toks[st + i + 1]; }
            loss_acc += p5_forward_backward(&m, in.data(), tg.data(), L_TRAIN); loss_n++;
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)BATCH_SZ;
        float lr = 1.0e-3f * (float)std::min(1.0, (steps + 1) / 200.0);
        p5_adamw_step(&m, lr, 1e-3f, 1.0f);
        steps++;
        if (el >= next_report) {
            std::printf("  t=%5.0fs steps=%6d tok/s=%7.0f step=%6.1fms train_loss=%.3f\n", el, steps,
                        steps * (double)BATCH_SZ * L_TRAIN / el, 1000.0 * el / steps, loss_acc / std::max(1, loss_n));
            std::fflush(stdout); loss_acc = 0.0; loss_n = 0; next_report += 60.0;
        }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tps = steps * (double)BATCH_SZ * L_TRAIN / secs;

    /* Eval cost: 80 windows x (128 + 512) forward-only, same as the 1M matched-target eval */
    std::vector<int> e_in(L_LONG), e_tg(L_LONG);
    auto e0 = std::chrono::steady_clock::now();
    for (int w = 0; w < 80; ++w) {
        size_t st = pd(rng);
        for (int i = 0; i < L_LONG; ++i) { e_in[i] = (int)toks[st % (toks.size() - L_LONG - 2) + i]; e_tg[i] = (int)toks[st % (toks.size() - L_LONG - 2) + i + 1]; }
        p5_forward(&m, e_in.data(), e_tg.data(), L_TRAIN, nullptr);
        p5_forward(&m, e_in.data(), e_tg.data(), L_LONG, nullptr);
    }
    double esecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();

    std::printf(">> %s | params=%zu | steps=%d | %.1fs | TRAIN tok/s=%.0f | step=%.1fms | eval(80x[128+512])=%.1fs | peakRSS=%.0f MB | ckpt(params+Adam)=%.0f MB\n",
                p5_arch_name(cfg.arch), m.n_params, steps, secs, tps, 1000.0 * secs / steps, esecs,
                rss_kb() / 1024.0, 3.0 * m.n_params * sizeof(f32) / 1048576.0);
    p5_model_free(&m);
    return 0;
}
