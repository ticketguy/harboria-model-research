#include "cap_common.hpp"

#include <chrono>
#include <filesystem>
#include <set>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cap;
namespace fs = std::filesystem;

static float shared_lr(int step, int lr_total) {
    int w = 240;
    float lr_max = 1.0e-3f, lr_min = 0.15f * lr_max;
    if (step < w) return lr_max * (float)(step + 1) / (float)w;
    float p = (float)(step - w) / (float)std::max(1, lr_total - w);
    if (p > 1.0f) p = 1.0f;
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * p));
}

static std::set<int> parse_csv_ints(const std::string &s) {
    std::set<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.insert(std::atoi(tok.c_str()));
    }
    return out;
}

static std::string ckpt_path_for(const std::string &dir, const std::string &tag, int seed, int step) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/%s_s%d_step%d.ckpt", dir.c_str(), tag.c_str(), seed, step);
    return std::string(buf);
}

static void write_run_meta(const std::string &meta_dir, const std::string &tag, int seed,
                           const std::string &regime, const std::string &init_mode,
                           const P5Model *m, int start_step, int end_step,
                           uint64_t total_toks, double elapsed_sec, int max_steps) {
    fs::create_directories(meta_dir);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/%s_s%d.json", meta_dir.c_str(), tag.c_str(), seed);
    FILE *f = std::fopen(buf, "w");
    if (!f) return;
    size_t st_2k = persistent_state_bytes(m->cfg, 2048);
    std::fprintf(f,
        "{\n"
        "  \"tag\": \"%s\",\n"
        "  \"arch\": %d,\n"
        "  \"arch_name\": \"%s\",\n"
        "  \"regime\": \"%s\",\n"
        "  \"init\": \"%s\",\n"
        "  \"seed\": %d,\n"
        "  \"V\": %d, \"D\": %d, \"H\": %d, \"d_head\": %d, \"n_layers\": %d, \"D_ff\": %d, \"max_L\": %d,\n"
        "  \"n_params\": %zu,\n"
        "  \"state_bytes_2k\": %zu,\n"
        "  \"start_step\": %d, \"end_step\": %d, \"max_steps\": %d,\n"
        "  \"total_toks\": %llu,\n"
        "  \"last_chunk_sec\": %.2f\n"
        "}\n",
        tag.c_str(), (int)m->cfg.arch, p5_arch_name(m->cfg.arch), regime.c_str(), init_mode.c_str(),
        seed, m->cfg.V, m->cfg.D, m->cfg.H, m->cfg.D / m->cfg.H, m->cfg.n_layers, m->cfg.D_ff,
        m->cfg.max_L, m->n_params, st_2k, start_step, end_step, max_steps,
        (unsigned long long)total_toks, elapsed_sec);
    std::fclose(f);
}

int main(int argc, char **argv) {
    int arch = 1, seed = 1, D = 64, H = 4, n_layers = 2, fixed_dff = 0;
    size_t target_params = 0;
    int max_steps = 6000, stop_after = -1, lr_total = 6000;
    std::string regime = "p7a_match", init_mode = "uniform", ckpt_dir = "checkpoints";
    std::string ckpt_csv = "", resume_path = "", tag = "", meta_dir = "results/meta";
    bool no_opt_save = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--arch" && i + 1 < argc) arch = std::atoi(argv[++i]);
        else if (a == "--regime" && i + 1 < argc) regime = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--D" && i + 1 < argc) D = std::atoi(argv[++i]);
        else if (a == "--H" && i + 1 < argc) H = std::atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) n_layers = std::atoi(argv[++i]);
        else if (a == "--fixed-dff" && i + 1 < argc) fixed_dff = std::atoi(argv[++i]);
        else if (a == "--target-params" && i + 1 < argc) target_params = (size_t)std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--init" && i + 1 < argc) init_mode = argv[++i];
        else if (a == "--max-steps" && i + 1 < argc) max_steps = std::atoi(argv[++i]);
        else if (a == "--stop-after" && i + 1 < argc) stop_after = std::atoi(argv[++i]);
        else if (a == "--lr-total" && i + 1 < argc) lr_total = std::atoi(argv[++i]);
        else if (a == "--ckpt-dir" && i + 1 < argc) ckpt_dir = argv[++i];
        else if (a == "--ckpt-steps" && i + 1 < argc) ckpt_csv = argv[++i];
        else if (a == "--resume" && i + 1 < argc) resume_path = argv[++i];
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--meta-dir" && i + 1 < argc) meta_dir = argv[++i];
        else if (a == "--no-opt-ckpt") no_opt_save = true;
    }

    if (D > 1024 || D / H > 32 || D % H != 0) {
        std::fprintf(stderr, "ERROR: p5_engine stack limit violated (D=%d, H=%d, d=%d)\n", D, H, D / H);
        return 1;
    }
    if (regime != "low_cap" && regime != "high_cap") {
        std::fprintf(stderr, "ERROR: unknown regime '%s' (use low_cap or high_cap)\n", regime.c_str());
        return 1;
    }
    if (stop_after < 0 || stop_after > max_steps) stop_after = max_steps;
    if (ckpt_csv.empty()) {
        ckpt_csv = (regime == "low_cap") ? "0,3000,4000,5200"
                                         : "0,3000,4000,5200,6400,7600";
    }
    std::set<int> ckpt_steps = parse_csv_ints(ckpt_csv);
    if (tag.empty()) {
        tag = std::string(arch == 0 ? "rope" : "khl3") + "_" + regime +
              (init_mode != "uniform" ? ("_" + init_mode) : "");
    }

    auto train_toks = load_tokens_bin("../phase3_scale/data/train_tokens.bin");
    if (train_toks.empty()) {
        std::fprintf(stderr, "ERROR: Missing ../phase3_scale/data/train_tokens.bin\n");
        return 1;
    }

    fs::create_directories(ckpt_dir);
    int max_L = (regime == "low_cap") ? 700 : 1040;

    P5Model m;
    int start_step = 0;
    uint64_t total_toks = 0, dummy_rng = 0;

    if (!resume_path.empty()) {
        if (!load_ckpt(resume_path, &m, 1, &start_step, &total_toks, &dummy_rng, max_L)) return 1;
        std::printf("[RESUME] %s | step=%d toks=%llu adam_step=%d params=%zu\n",
                    resume_path.c_str(), start_step, (unsigned long long)total_toks, m.adam_step, m.n_params);
    } else {
        P5Config cfg = make_cap_cfg(static_cast<P5Arch>(arch), D, H, n_layers, max_L, fixed_dff, target_params);
        p5_model_init(&m, cfg, 40000ULL + (uint64_t)seed * 137ULL + (uint64_t)arch * 19ULL, 1);
        apply_khl_init(&m, init_mode);
        if (ckpt_steps.count(0)) {
            std::string cp = ckpt_path_for(ckpt_dir, tag, seed, 0);
            if (!save_ckpt(cp, &m, 0, 0, 0, !no_opt_save)) return 1;
        }
    }

    std::printf("TRAIN_CAP | tag=%s arch=%s seed=%d regime=%s init=%s | D=%d H=%d d=%d L=%d D_ff=%d params=%zu | steps %d->%d/%d (lr_total=%d)\n",
                tag.c_str(), p5_arch_name(m.cfg.arch), seed, regime.c_str(), init_mode.c_str(),
                m.cfg.D, m.cfg.H, m.cfg.D / m.cfg.H, m.cfg.n_layers, m.cfg.D_ff, m.n_params,
                start_step, stop_after, max_steps, lr_total);
    std::fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();
    size_t chunk_toks = 0;
    double loss_sum = 0.0;
    int loss_cnt = 0;

    for (int step = start_step; step < stop_after; ++step) {
        #ifdef _OPENMP
        omp_set_num_threads((step < 3000) ? 1 : 4);
        #endif
        /* Per-step deterministic RNG makes checkpoint/resume 100% reproducible */
        std::mt19937_64 rng(66600ULL + (uint64_t)seed * 811ULL + (uint64_t)step * 1000003ULL);
        int B = (step < 3000) ? 8 : ((step < 3600) ? 6 : 4);

        p5_model_zero_grad(&m);
        for (int b = 0; b < B; ++b) {
            int n_p = 2, n_u = 0, tot_gap = 0, act_k = N_KEYS, act_v = N_VALS;
            if (step < 1200) {
                /* Stage 0a: 16x16 2p@0 induction-head bootstrap */
                act_k = 16; act_v = 16; n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5);
            } else if (step < 2200) {
                /* Stage 0b: unlock ALL 128 keys & 64 values at short gap */
                n_p = 2; n_u = 0; tot_gap = (int)(rng() % 5);
            } else if (step < 3000) {
                /* Stage 0c: introduce OP_UPDATE and short distractors across full vocab */
                n_p = 4; n_u = 1; tot_gap = (int)(rng() % 17);
            } else if (step < 3600) {
                /* Smooth distance & density ramp */
                if (regime == "low_cap") n_p = 2 + (int)(rng() % 11); /* 2..12 */
                else                     n_p = 2 + (int)(rng() % 15); /* 2..16 */
                n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                tot_gap = 8 + (int)(rng() % 121); /* 8..128 */
            } else if (regime == "low_cap") {
                n_p = 2 + (int)(rng() % 11); /* 2..12 */
                n_u = n_p / 2;
                tot_gap = (rng() & 1ULL) ? (16 + (int)(rng() % 241)) : (256 + (int)(rng() % 257));
            } else if (step < 5200) {
                n_p = 2 + (int)(rng() % 47); /* 2..48 */
                n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                tot_gap = 16 + (int)(rng() % 497);
                int fixed = 5 * n_p + 3 * n_u;
                if (fixed + tot_gap > 800) tot_gap = std::max(0, 800 - fixed);
            } else {
                n_p = 2 + (int)(rng() % 63); /* 2..64 */
                n_u = ((rng() % 10) < 3) ? 0 : (n_p / 4);
                tot_gap = 16 + (int)(rng() % 497);
                int fixed = 5 * n_p + 3 * n_u;
                if (fixed + tot_gap > 1024) tot_gap = std::max(0, 1024 - fixed);
            }
            int g1 = (n_u > 0) ? (tot_gap / 2) : tot_gap;
            int g2 = tot_gap - g1;
            CapEpisode ep = gen_ep_gap(train_toks, n_p, n_u, g1, g2, rng, false, act_k, act_v);
            if ((int)ep.tokens.size() > m.cfg.max_L) {
                std::fprintf(stderr, "ERROR: ep len %zu > max_L %d\n", ep.tokens.size(), m.cfg.max_L);
                return 1;
            }
            total_toks += ep.tokens.size();
            chunk_toks += ep.tokens.size();
            loss_sum += p5_forward_backward(&m, ep.tokens.data(), ep.targets.data(), (int)ep.tokens.size());
            loss_cnt++;
        }
        for (size_t i = 0; i < m.n_params; ++i) m.grads[i] /= (f32)B;
        float lr = shared_lr(step, lr_total);
        p5_adamw_step(&m, lr, 1e-4f, 1.0f);

        int done = step + 1;
        bool log_now = (done <= 3000 && (done % 400 == 0 || done == 1200 || done == 2200 || done == 3000)) ||
                       (done > 3000 && done % 600 == 0) || done == stop_after;
        if (log_now) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double tps = (double)chunk_toks / std::max(1e-6, el);
            std::printf("  step %4d/%d | toks=%7llu | lr=%.2e | tr_loss=%.4f | %.1fs (%.0f tok/s)\n",
                        done, max_steps, (unsigned long long)total_toks, (double)lr,
                        loss_sum / std::max(1, loss_cnt), el, tps);
            std::fflush(stdout);
            loss_sum = 0.0; loss_cnt = 0;
        }
        if (ckpt_steps.count(done) || done == stop_after) {
            bool keep_opt = !no_opt_save && (done == stop_after || done == 5200);
            std::string cp = ckpt_path_for(ckpt_dir, tag, seed, done);
            if (!save_ckpt(cp, &m, done, total_toks, 0, keep_opt)) return 1;
        }
    }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_run_meta(meta_dir, tag, seed, regime, init_mode, &m, start_step, stop_after, total_toks, el, max_steps);
    p5_model_free(&m);
    return 0;
}
