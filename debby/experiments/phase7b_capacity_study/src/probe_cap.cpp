#include "cap_common.hpp"

#include <filesystem>

using namespace cap;
namespace fs = std::filesystem;

static bool file_needs_header(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "r");
    if (!f) return true;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fclose(f);
    return sz <= 0;
}

static FILE *open_csv(const std::string &path, const char *header) {
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    bool hdr = file_needs_header(path);
    FILE *f = std::fopen(path.c_str(), "a");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); std::exit(1); }
    if (hdr) { std::fprintf(f, "%s\n", header); std::fflush(f); }
    return f;
}

static double vec_dot(const f32 *a, const f32 *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

static double vec_norm(const f32 *a, int n) {
    return std::sqrt(std::max(0.0, vec_dot(a, a, n)));
}

static double vec_cos_ptr(const f32 *a, const f32 *b, int n) {
    double na = vec_norm(a, n), nb = vec_norm(b, n);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return vec_dot(a, b, n) / (na * nb);
}

static void mat_vec_f32(const f32 *S, const f32 *q, double *out, int d) {
    for (int i = 0; i < d; ++i) {
        double s = 0.0;
        const f32 *sr = S + (size_t)i * d;
        for (int j = 0; j < d; ++j) s += (double)sr[j] * (double)q[j];
        out[i] = s;
    }
}

static const char *PROBE_HDR =
    "tag,seed,regime,step,n_pass,eval_L,D,H,d_head,n_layers,n_eps,"
    "final_acc_pct,imm_write_acc_pct,"
    "key_mean_abscos_l0,key_max_abscos_l0,key_erank_l0,key_mean_abscos_l1,key_max_abscos_l1,key_erank_l1,"
    "lam_w,w_gate_w,gam_w,tau_w,eta_w,trP_norm_w1,trP_norm_wN,"
    "write_interf_rel,gap_decay_rel,"
    "S_erank_last,S_top1_last,S_top4_last,S_frob_last,"
    "readout_cos_ok,readout_cos_fail,margin_ok,margin_fail,n_ok,n_fail";

int main(int argc, char **argv) {
    std::string ckpt, out, tag, regime = "unknown";
    int seed = 1, step_ov = -1, n_eps = 20;
    bool quick_arch = false, skip_selftest = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--regime" && i + 1 < argc) regime = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--step" && i + 1 < argc) step_ov = std::atoi(argv[++i]);
        else if (a == "--n-eps" && i + 1 < argc) n_eps = std::atoi(argv[++i]);
        else if (a == "--quick-arch") quick_arch = true;
        else if (a == "--skip-selftest") skip_selftest = true;
    }

    if (!skip_selftest && !verify_streaming_equivalence(P5_KHL_V3)) return 2;
    if (ckpt.empty() || out.empty()) {
        std::fprintf(stderr, "Usage: probe_cap --ckpt <path> --out <csv> --tag <t> --regime <r> --seed <s>\n");
        return 1;
    }
    auto test_toks = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (test_toks.empty()) { std::fprintf(stderr, "ERROR: Missing test_tokens.bin\n"); return 1; }

    P5Model m;
    int step = 0; uint64_t toks = 0, rs = 0;
    if (!load_ckpt(ckpt, &m, 0, &step, &toks, &rs)) return 1;
    if (m.cfg.arch != P5_KHL_V3) {
        std::fprintf(stderr, "ERROR: probe_cap only supports KHL-v3\n");
        p5_model_free(&m); return 1;
    }
    if (step_ov >= 0) step = step_ov;
    if (tag.empty()) tag = fs::path(ckpt).stem().string();

    int nl = m.cfg.n_layers, D = m.cfg.D, H = m.cfg.H, d = D / H, dd = d * d;
    int last_l = nl - 1;
    int probe_l1 = (nl >= 2) ? 1 : 0;

    KhlStreamState st, tmp_st;
    st.init(&m); tmp_st.init(&m);
    KhlStepTrace tr; tr.resize(m.cfg);
    std::vector<f32> logits(NV_VOCAB);

    FILE *fp = open_csv(out, PROBE_HDR);
    const int Ns[] = {4, 8, 16, 24, 32, 48, 64};
    const int Ls_full[] = {512, 2048};
    const int Ls_q[]    = {512};
    const int *Ls = quick_arch ? Ls_q : Ls_full;
    int nL = quick_arch ? 1 : 2;

    std::printf("PROBE_CAP | tag=%s seed=%d step=%d D=%d H=%d d=%d L=%d | n_eps=%d\n",
                tag.c_str(), seed, step, D, H, d, nl, n_eps);
    std::fflush(stdout);

    for (int li = 0; li < nL; ++li) {
        int eval_L = Ls[li];
        for (int ni = 0; ni < 7; ++ni) {
            int N = Ns[ni];
            std::mt19937_64 rng(510000ULL + (uint64_t)li * 1009ULL + (uint64_t)ni * 97ULL);

            int ok_cnt = 0, fail_cnt = 0, imm_ok = 0, imm_n = 0;
            double km_abs[2] = {0, 0}, km_max[2] = {0, 0}, k_er[2] = {0, 0};
            double lam_s = 0, w_s = 0, gam_s = 0, tau_s = 0, eta_s = 0, gate_n = 0;
            double trp1 = 0, trpN = 0;
            double w_interf = 0, g_decay = 0, ig_n = 0;
            double s_er = 0, s_t1 = 0, s_t4 = 0, s_fr = 0, s_n = 0;
            double rcos_ok = 0, rcos_fl = 0, mg_ok = 0, mg_fl = 0;

            std::vector<f32> S_after_i((size_t)N * (size_t)nl * H * dd);
            std::vector<f32> S_after_all((size_t)nl * H * dd);
            std::vector<f32> S_after_gap((size_t)nl * H * dd);
            std::vector<f32> K_writes((size_t)nl * N * D);

            for (int e = 0; e < n_eps; ++e) {
                CapEpisode ep = gen_ep_fixed_len(test_toks, N, 0, eval_L, rng, true);
                int L = (int)ep.tokens.size();
                std::vector<int> pos_to_wi((size_t)L, -1), pos_to_qi((size_t)L, -1);
                for (int i = 0; i < N; ++i) pos_to_wi[(size_t)ep.write_pos[(size_t)i]] = i;
                for (int i = 0; i < N; ++i) pos_to_qi[(size_t)ep.q_pos[(size_t)i]] = i;

                int last_wpos = ep.write_pos[(size_t)(N - 1)];
                int first_qpos = ep.q_pos[0];
                for (int i = 1; i < N; ++i) first_qpos = std::min(first_qpos, ep.q_pos[(size_t)i]);
                int gap_end_pos = first_qpos - 2; /* OP_QUERY is first_qpos-1 */

                st.reset(&m);
                for (int t = 0; t < L; ++t) {
                    int wi = pos_to_wi[(size_t)t];
                    int qi = pos_to_qi[(size_t)t];
                    if (wi >= 0) {
                        st.step_token(&m, ep.tokens[(size_t)t], nullptr, &tr);
                        for (int l = 0; l < nl; ++l) {
                            std::memcpy(K_writes.data() + ((size_t)l * N + wi) * D,
                                        tr.k.data() + (size_t)l * D, (size_t)D * sizeof(f32));
                        }
                        std::memcpy(S_after_i.data() + (size_t)wi * nl * H * dd,
                                    st.S_st.data(), st.S_st.size() * sizeof(f32));

                        for (int l = 0; l < nl; ++l) {
                            for (int h = 0; h < H; ++h) {
                                size_t lh = (size_t)l * H + h;
                                lam_s += tr.lam[lh]; w_s += tr.w_gate[lh]; gam_s += tr.gam[lh];
                                tau_s += tr.tau[lh]; eta_s += tr.eta[lh]; gate_n += 1.0;
                                if (wi == 0)     trp1 += tr.tr_P[lh] / (double)d;
                                if (wi == N - 1) trpN += tr.tr_P[lh] / (double)d;
                            }
                        }
                        /* Immediate post-write recall probe */
                        tmp_st.clone_from(st);
                        tmp_st.step_token(&m, OP_QUERY, nullptr, nullptr);
                        tmp_st.step_token(&m, KEY_BASE + ep.write_keys[(size_t)wi], logits.data(), nullptr);
                        imm_n++;
                        if (argmax_range(logits.data(), 0, NV_VOCAB) == VAL_BASE + ep.write_vals[(size_t)wi])
                            imm_ok++;

                        if (t == last_wpos) {
                            std::memcpy(S_after_all.data(), st.S_st.data(), st.S_st.size() * sizeof(f32));
                            for (int h = 0; h < H; ++h) {
                                const f32 *Sh = S_after_all.data() + ((size_t)last_l * H + h) * dd;
                                std::vector<double> G((size_t)dd, 0.0);
                                double fn2 = 0.0;
                                for (int i = 0; i < d; ++i)
                                    for (int j = 0; j < d; ++j) {
                                        double v = (double)Sh[(size_t)i * d + j];
                                        fn2 += v * v;
                                        for (int r = 0; r < d; ++r)
                                            G[(size_t)i * d + j] += (double)Sh[(size_t)r * d + i] * (double)Sh[(size_t)r * d + j];
                                    }
                                auto ev = jacobi_sym_eigenvalues(G, d);
                                double er, t1, t4;
                                spectrum_stats(ev, &er, &t1, &t4);
                                s_er += er; s_t1 += t1; s_t4 += t4; s_fr += std::sqrt(fn2); s_n += 1.0;
                            }
                        }
                    } else if (qi >= 0) {
                        st.step_token(&m, ep.tokens[(size_t)t], logits.data(), &tr);
                        int tgt = ep.q_tgt_tok[(size_t)qi];
                        int pred = argmax_range(logits.data(), 0, NV_VOCAB);
                        f32 bo = -1e30f;
                        for (int i = 0; i < NV_VOCAB; ++i) if (i != tgt && logits[i] > bo) bo = logits[i];
                        double mg = (double)(logits[tgt] - bo);
                        bool ok = (pred == tgt);

                        /* Measure write-on-write interference & gap decay using actual query q_i on last_l */
                        int wi_orig = ep.q_write_idx[(size_t)qi];
                        double wi_rel_h = 0.0, gd_rel_h = 0.0, rcos_h = 0.0;
                        std::vector<double> r0(d), ra(d), rg(d);
                        for (int h = 0; h < H; ++h) {
                            size_t off = ((size_t)last_l * H + h) * dd;
                            const f32 *qh = tr.q.data() + (size_t)last_l * D + h * d;
                            mat_vec_f32(S_after_i.data() + (size_t)wi_orig * nl * H * dd + off, qh, r0.data(), d);
                            mat_vec_f32(S_after_all.data() + off, qh, ra.data(), d);
                            mat_vec_f32(S_after_gap.data() + off, qh, rg.data(), d);
                            double n0 = 0, na = 0, ng = 0, da2 = 0, dg2 = 0, dot0g = 0;
                            for (int i = 0; i < d; ++i) {
                                n0 += r0[i] * r0[i]; na += ra[i] * ra[i]; ng += rg[i] * rg[i];
                                da2 += (ra[i] - r0[i]) * (ra[i] - r0[i]);
                                dg2 += (rg[i] - ra[i]) * (rg[i] - ra[i]);
                                dot0g += r0[i] * rg[i];
                            }
                            wi_rel_h += std::sqrt(da2) / (std::sqrt(n0) + 1e-8);
                            gd_rel_h += std::sqrt(dg2) / (std::sqrt(na) + 1e-8);
                            rcos_h   += dot0g / ((std::sqrt(n0) * std::sqrt(ng)) + 1e-8);
                        }
                        wi_rel_h /= H; gd_rel_h /= H; rcos_h /= H;
                        w_interf += wi_rel_h; g_decay += gd_rel_h; ig_n += 1.0;

                        if (ok) { ok_cnt++; rcos_ok += rcos_h; mg_ok += mg; }
                        else    { fail_cnt++; rcos_fl += rcos_h; mg_fl += mg; }
                    } else {
                        st.step_token(&m, ep.tokens[(size_t)t], nullptr, nullptr);
                    }
                    if (t == gap_end_pos) {
                        std::memcpy(S_after_gap.data(), st.S_st.data(), st.S_st.size() * sizeof(f32));
                    }
                }

                /* Key representation stats for layer 0 and layer 1 (or 0 if 1-layer) */
                int chk_ls[2] = {0, probe_l1};
                for (int ci = 0; ci < 2; ++ci) {
                    int l = chk_ls[ci];
                    double sum_c = 0.0, max_c = 0.0, pairs = 0.0, er_h = 0.0;
                    for (int h = 0; h < H; ++h) {
                        for (int i = 0; i < N; ++i) {
                            const f32 *ki = K_writes.data() + ((size_t)l * N + i) * D + h * d;
                            for (int j = i + 1; j < N; ++j) {
                                const f32 *kj = K_writes.data() + ((size_t)l * N + j) * D + h * d;
                                double ac = std::fabs(vec_cos_ptr(ki, kj, d));
                                sum_c += ac;
                                if (ac > max_c) max_c = ac;
                                pairs += 1.0;
                            }
                        }
                        std::vector<double> G((size_t)dd, 0.0);
                        for (int wi = 0; wi < N; ++wi) {
                            const f32 *kw = K_writes.data() + ((size_t)l * N + wi) * D + h * d;
                            for (int i = 0; i < d; ++i)
                                for (int j = 0; j < d; ++j) G[(size_t)i * d + j] += (double)kw[i] * (double)kw[j];
                        }
                        auto ev = jacobi_sym_eigenvalues(G, d);
                        double er, t1, t4;
                        spectrum_stats(ev, &er, &t1, &t4);
                        er_h += er;
                    }
                    km_abs[ci] += sum_c / std::max(1.0, pairs);
                    km_max[ci] += max_c;
                    k_er[ci]   += er_h / H;
                }
            }

            std::fprintf(fp,
                "%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,"
                "%.3f,%.3f,"
                "%.5f,%.5f,%.3f,%.5f,%.5f,%.3f,"
                "%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,"
                "%.5f,%.5f,"
                "%.3f,%.5f,%.5f,%.4f,"
                "%.5f,%.5f,%.4f,%.4f,%d,%d\n",
                tag.c_str(), seed, regime.c_str(), step, N, eval_L, D, H, d, nl, n_eps,
                100.0 * ok_cnt / std::max(1, ok_cnt + fail_cnt),
                100.0 * imm_ok / std::max(1, imm_n),
                km_abs[0] / n_eps, km_max[0] / n_eps, k_er[0] / n_eps,
                km_abs[1] / n_eps, km_max[1] / n_eps, k_er[1] / n_eps,
                lam_s / gate_n, w_s / gate_n, gam_s / gate_n, tau_s / gate_n, eta_s / gate_n,
                trp1 / (n_eps * nl * H), trpN / (n_eps * nl * H),
                w_interf / ig_n, g_decay / ig_n,
                s_er / s_n, s_t1 / s_n, s_t4 / s_n, s_fr / s_n,
                (ok_cnt > 0) ? (rcos_ok / ok_cnt) : -99.0,
                (fail_cnt > 0) ? (rcos_fl / fail_cnt) : -99.0,
                (ok_cnt > 0) ? (mg_ok / ok_cnt) : -99.0,
                (fail_cnt > 0) ? (mg_fl / fail_cnt) : -99.0,
                ok_cnt, fail_cnt);
            std::fflush(fp);
        }
    }
    std::fclose(fp);
    p5_model_free(&m);
    return 0;
}
