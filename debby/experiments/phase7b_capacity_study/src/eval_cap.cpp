#include "cap_common.hpp"

#include <chrono>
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

struct AggStats {
    int n_eps = 0, n_queries = 0, n_ok = 0, n_fail = 0;
    double acc_pct = 0.0, cross_fact_pct = 0.0, stale_pct = 0.0, unstored_pct = 0.0, nonval_pct = 0.0;
    double first4_pct = -1.0, first8_pct = -1.0, first16_pct = -1.0;
    double q_acc[4] = {0, 0, 0, 0};
    double mean_margin = 0.0;
    size_t state_bytes = 0;
    double ep_ms = 0.0, query_us = 0.0;
    int eval_L = 0;
};

static AggStats run_eval_mode(const P5Model *m, StreamRunner &sr, const std::vector<uint16_t> &test_toks,
                              const std::string &mode, int n_pass, int n_upd, int param_len,
                              int n_eps, uint64_t eval_seed, bool heldout_only) {
    AggStats st;
    st.n_eps = n_eps;
    std::mt19937_64 rng(eval_seed);
    std::vector<CapEpisode> eps((size_t)n_eps);
    int max_ep_L = 0;
    for (int e = 0; e < n_eps; ++e) {
        if (mode == "p7a_upd_gap512") {
            eps[(size_t)e] = gen_ep_gap(test_toks, n_pass, n_upd, param_len / 2, param_len - param_len / 2, rng, heldout_only);
        } else {
            eps[(size_t)e] = gen_ep_fixed_len(test_toks, n_pass, n_upd, param_len, rng, heldout_only);
        }
        int L = (int)eps[(size_t)e].tokens.size();
        if (L > max_ep_L) max_ep_L = L;
    }

    struct EpRes {
        int nq = 0, ok = 0, fail = 0, cf = 0, stl = 0, unst = 0, nv = 0;
        int f4_ok = 0, f4_n = 0, f8_ok = 0, f8_n = 0, f16_ok = 0, f16_n = 0;
        int q_ok[4] = {0, 0, 0, 0}, q_n[4] = {0, 0, 0, 0};
        double margin_sum = 0.0, ep_ms = 0.0, q_us_sum = 0.0;
    };
    std::vector<EpRes> res((size_t)n_eps);

    auto eval_one = [&](int e, StreamRunner &runner, std::vector<f32> &logits, bool timed) {
        const CapEpisode &ep = eps[(size_t)e];
        EpRes r;
        int L = (int)ep.tokens.size();
        std::vector<uint8_t> in_stored(N_VALS, 0);
        for (int v : ep.q_tgt_val) in_stored[(size_t)v] = 1;
        std::vector<int> pos_to_qi((size_t)L, -1);
        for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) pos_to_qi[(size_t)ep.q_pos[qi]] = (int)qi;

        runner.reset(m);
        auto te0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int t = 0; t < L; ++t) {
            int qi = pos_to_qi[(size_t)t];
            if (qi >= 0) {
                auto tq0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                runner.step(m, ep.tokens[(size_t)t], logits.data());
                if (timed) r.q_us_sum += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tq0).count();

                int tgt = ep.q_tgt_tok[(size_t)qi];
                int tgt_v = ep.q_tgt_val[(size_t)qi];
                int stale_v = ep.q_stale_val[(size_t)qi];
                int pred = argmax_range(logits.data(), 0, NV_VOCAB);

                f32 best_other = -1e30f;
                for (int i = 0; i < NV_VOCAB; ++i)
                    if (i != tgt && logits[i] > best_other) best_other = logits[i];
                r.margin_sum += (double)(logits[tgt] - best_other);

                bool ok = (pred == tgt);
                r.nq++;
                if (ok) r.ok++;
                else {
                    r.fail++;
                    if (pred < VAL_BASE || pred >= VAL_BASE + N_VALS) r.nv++;
                    else {
                        int pv = pred - VAL_BASE;
                        if (stale_v >= 0 && pv == stale_v) r.stl++;
                        else if (in_stored[(size_t)pv] && pv != tgt_v) r.cf++;
                        else r.unst++;
                    }
                }
                int wi = ep.q_write_idx[(size_t)qi];
                if (wi < 4)  { r.f4_n++;  if (ok) r.f4_ok++; }
                if (wi < 8)  { r.f8_n++;  if (ok) r.f8_ok++; }
                if (wi < 16) { r.f16_n++; if (ok) r.f16_ok++; }
                int qb = std::min(3, (qi * 4) / std::max(1, (int)ep.q_pos.size()));
                r.q_n[qb]++; if (ok) r.q_ok[qb]++;
            } else {
                runner.step(m, ep.tokens[(size_t)t], nullptr);
            }
        }
        if (timed) r.ep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        res[(size_t)e] = r;
    };

    /* Serial uncontended latency measurement on first n_lat episodes */
    int n_lat = (param_len >= 4096) ? std::min(2, n_eps) : std::min(4, n_eps);
    {
        std::vector<f32> logits(NV_VOCAB);
        for (int e = 0; e < n_lat; ++e) eval_one(e, sr, logits, true);
    }

    /* Parallel evaluation for remaining episodes (exact deterministic reduction) */
    #pragma omp parallel if(n_eps - n_lat >= 2)
    {
        StreamRunner tsr;
        tsr.init(m, max_ep_L + 16);
        std::vector<f32> logits(NV_VOCAB);
        #pragma omp for schedule(dynamic)
        for (int e = n_lat; e < n_eps; ++e) {
            eval_one(e, tsr, logits, false);
        }
    }

    int f4_ok = 0, f4_n = 0, f8_ok = 0, f8_n = 0, f16_ok = 0, f16_n = 0;
    int q_ok[4] = {0, 0, 0, 0}, q_n[4] = {0, 0, 0, 0};
    int cf = 0, stl = 0, unst = 0, nv = 0, lat_q = 0;
    double margin_sum = 0.0, ep_ms_sum = 0.0, q_us_sum = 0.0;
    for (int e = 0; e < n_eps; ++e) {
        const EpRes &r = res[(size_t)e];
        st.n_queries += r.nq; st.n_ok += r.ok; st.n_fail += r.fail;
        cf += r.cf; stl += r.stl; unst += r.unst; nv += r.nv;
        f4_ok += r.f4_ok; f4_n += r.f4_n; f8_ok += r.f8_ok; f8_n += r.f8_n; f16_ok += r.f16_ok; f16_n += r.f16_n;
        for (int i = 0; i < 4; ++i) { q_ok[i] += r.q_ok[i]; q_n[i] += r.q_n[i]; }
        margin_sum += r.margin_sum;
        if (e < n_lat) { ep_ms_sum += r.ep_ms; q_us_sum += r.q_us_sum; lat_q += r.nq; }
    }

    double denom = (double)std::max(1, st.n_queries);
    st.acc_pct = 100.0 * st.n_ok / denom;
    st.cross_fact_pct = 100.0 * cf / denom;
    st.stale_pct = 100.0 * stl / denom;
    st.unstored_pct = 100.0 * unst / denom;
    st.nonval_pct = 100.0 * nv / denom;
    if (f4_n > 0)  st.first4_pct  = 100.0 * f4_ok / f4_n;
    if (f8_n > 0)  st.first8_pct  = 100.0 * f8_ok / f8_n;
    if (f16_n > 0) st.first16_pct = 100.0 * f16_ok / f16_n;
    for (int i = 0; i < 4; ++i) st.q_acc[i] = 100.0 * q_ok[i] / std::max(1, q_n[i]);
    st.mean_margin = margin_sum / denom;
    st.eval_L = max_ep_L;
    st.state_bytes = sr.state_bytes(max_ep_L);
    st.ep_ms = ep_ms_sum / std::max(1, n_lat);
    st.query_us = q_us_sum / std::max(1, lat_q);
    return st;
}

/* Compute Layer-0 normalized key directions Wk * rmsnorm(emb[KEY_BASE+k]) for C1/C2 */
static std::vector<std::vector<f32>> compute_key_dirs(const P5Model *m) {
    int D = m->cfg.D;
    std::vector<std::vector<f32>> dirs(N_KEYS, std::vector<f32>(D));
    std::vector<f32> xn(D);
    for (int k = 0; k < N_KEYS; ++k) {
        s_rmsnorm(m->emb + (size_t)(KEY_BASE + k) * D, m->layers[0].gamma1, xn.data(), D);
        s_matvec(m->layers[0].Wk, xn.data(), nullptr, dirs[(size_t)k].data(), D, D);
        f32 ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += dirs[(size_t)k][i] * dirs[(size_t)k][i];
        f32 inv = 1.0f / std::sqrt(ss + 1e-12f);
        for (int i = 0; i < D; ++i) dirs[(size_t)k][i] *= inv;
    }
    return dirs;
}

static double vec_cos(const std::vector<f32> &a, const std::vector<f32> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double)a[i] * (double)b[i];
    return s;
}

static double mean_pairwise_cos(const std::vector<std::vector<f32>> &dirs, const std::vector<int> &keys) {
    double s = 0.0; int cnt = 0;
    for (size_t i = 0; i < keys.size(); ++i)
        for (size_t j = i + 1; j < keys.size(); ++j) {
            s += vec_cos(dirs[(size_t)keys[i]], dirs[(size_t)keys[j]]);
            cnt++;
        }
    return (cnt > 0) ? (s / cnt) : 0.0;
}

/* Greedy min-max-|cos| (unrelated=true) or max-mean-cos (unrelated=false) */
static std::vector<int> select_keys_by_cos(const std::vector<std::vector<f32>> &dirs, int n_sel,
                                           bool unrelated, std::mt19937_64 &rng) {
    std::vector<uint8_t> used(N_KEYS, 0);
    std::vector<int> sel;
    sel.reserve((size_t)n_sel);
    int first = (int)(rng() % N_KEYS);
    sel.push_back(first); used[(size_t)first] = 1;
    while ((int)sel.size() < n_sel) {
        int best_k = -1;
        double best_sc = unrelated ? 1e30 : -1e30;
        for (int k = 0; k < N_KEYS; ++k) {
            if (used[(size_t)k]) continue;
            double sc = unrelated ? -1.0 : 0.0;
            for (int sk : sel) {
                double c = vec_cos(dirs[(size_t)k], dirs[(size_t)sk]);
                if (unrelated) sc = std::max(sc, std::fabs(c));
                else sc += c;
            }
            if (!unrelated) sc /= (double)sel.size();
            if ((unrelated && sc < best_sc) || (!unrelated && sc > best_sc)) {
                best_sc = sc; best_k = k;
            }
        }
        if (best_k < 0) break;
        sel.push_back(best_k); used[(size_t)best_k] = 1;
    }
    return sel;
}

static void run_exp_c(FILE *fp, const P5Model *m, StreamRunner &sr, const std::vector<uint16_t> &test_toks,
                      const std::string &tag, const std::string &regime, int seed, int step,
                      int n_eps, uint64_t seed_base) {
    const char *aname = p5_arch_name(m->cfg.arch);
    auto kdirs = compute_key_dirs(m);
    const int stages_64[] = {8, 12, 16, 24, 32, 40, 48, 64};
    const int n_st64 = 8;
    const int stages_48[] = {8, 12, 16, 24, 32, 40, 48};
    const int n_st48 = 7;

    std::vector<f32> logits(NV_VOCAB);
    StreamRunner probe_sr;
    probe_sr.init(m, 1024);

    auto probe_facts = [&](const StreamRunner &base_sr, const std::vector<int> &keys,
                           const std::vector<int> &curr_vals, const std::vector<int> &stale_vals,
                           int total_T, int base_n, int extra_lo, size_t book_st, std::mt19937_64 &rng,
                           int &b_ok, int &b_n, int &a_ok, int &a_n, int &all_ok, int &all_n,
                           int &cf_cnt, int &st_cnt, int &ex_ok, int &ex_n) {
        probe_sr.clone_from(base_sr);
        for (int i = 0; i < 64; ++i)
            probe_sr.step(m, (int)(test_toks[(book_st + (size_t)i) % test_toks.size()] % N_BOOK), nullptr);
        std::vector<uint8_t> in_stored(N_VALS, 0);
        for (int i = 0; i < total_T; ++i) in_stored[(size_t)curr_vals[(size_t)i]] = 1;
        std::vector<int> ord(total_T);
        std::iota(ord.begin(), ord.end(), 0);
        std::shuffle(ord.begin(), ord.end(), rng);
        for (int id : ord) {
            probe_sr.step(m, OP_QUERY, nullptr);
            probe_sr.step(m, KEY_BASE + keys[(size_t)id], logits.data());
            int pred = argmax_range(logits.data(), 0, NV_VOCAB);
            int tgt = VAL_BASE + curr_vals[(size_t)id];
            bool ok = (pred == tgt);
            all_n++; if (ok) all_ok++;
            if (id < base_n) { b_n++; if (ok) b_ok++; }
            else if (extra_lo >= 0 && id >= extra_lo) { ex_n++; if (ok) ex_ok++; }
            else { a_n++; if (ok) a_ok++; }
            if (!ok && pred >= VAL_BASE && pred < VAL_BASE + N_VALS) {
                int pv = pred - VAL_BASE;
                if (stale_vals[(size_t)id] >= 0 && pv == stale_vals[(size_t)id]) st_cnt++;
                else if (in_stored[(size_t)pv] && pv != curr_vals[(size_t)id]) cf_cnt++;
            }
        }
    };

    /* Conditions C1_unrelated, C2_similar, C3a_ctx_overlap, C3b_val_overlap */
    const char *seq_conds[4] = { "C1_unrelated", "C2_similar", "C3a_ctx_overlap", "C3b_val_overlap" };
    for (int ci = 0; ci < 4; ++ci) {
        std::vector<int> b_ok(n_st64,0), b_n(n_st64,0), a_ok(n_st64,0), a_n(n_st64,0);
        std::vector<int> all_ok(n_st64,0), all_n(n_st64,0), cf(n_st64,0), st(n_st64,0);
        std::vector<double> cos_sum(n_st64, 0.0);
        std::mt19937_64 rng(seed_base + (uint64_t)(ci + 1) * 10007ULL);

        for (int e = 0; e < n_eps; ++e) {
            std::vector<int> keys, vals;
            if (ci == 0 || ci == 2) {
                keys = select_keys_by_cos(kdirs, 64, true, rng);
                vals = assign_values_for_keys(keys, true, rng);
            } else if (ci == 1) {
                keys = select_keys_by_cos(kdirs, 64, false, rng);
                vals = assign_values_for_keys(keys, true, rng);
            } else {
                /* C3b: 16 groups of 4 unique keys sharing identical held-out value (no residue structure) */
                std::vector<int> v_ord(N_VALS);
                std::iota(v_ord.begin(), v_ord.end(), 0);
                std::shuffle(v_ord.begin(), v_ord.end(), rng);
                std::vector<uint8_t> kused(N_KEYS, 0);
                int groups = 0;
                for (int sv : v_ord) {
                    if (groups >= 16) break;
                    std::vector<int> cands;
                    for (int k = 0; k < N_KEYS; ++k)
                        if (!kused[(size_t)k] && is_heldout_pair(k, sv)) cands.push_back(k);
                    if ((int)cands.size() < 4) continue;
                    std::shuffle(cands.begin(), cands.end(), rng);
                    for (int j = 0; j < 4; ++j) {
                        int kk = cands[(size_t)j];
                        kused[(size_t)kk] = 1;
                        keys.push_back(kk);
                        vals.push_back(sv);
                    }
                    groups++;
                }
                assert((int)keys.size() == 64);
            }
            std::vector<int> stale(64, -1);
            size_t bst = rng() % (test_toks.size() - 512);
            int shared_pfx[8];
            for (int p = 0; p < 8; ++p) shared_pfx[p] = (int)(test_toks[bst + (size_t)p] % N_BOOK);

            sr.reset(m);
            int written = 0;
            for (int si = 0; si < n_st64; ++si) {
                int tgt_T = stages_64[si];
                while (written < tgt_T) {
                    if (ci == 2) {
                        for (int p = 0; p < 8; ++p) sr.step(m, shared_pfx[p], nullptr);
                    }
                    sr.step(m, OP_WRITE, nullptr);
                    sr.step(m, KEY_BASE + keys[(size_t)written], nullptr);
                    sr.step(m, VAL_BASE + vals[(size_t)written], nullptr);
                    written++;
                }
                std::vector<int> subk(keys.begin(), keys.begin() + tgt_T);
                cos_sum[(size_t)si] += mean_pairwise_cos(kdirs, subk);
                int d_ok = 0, d_n = 0;
                probe_facts(sr, keys, vals, stale, tgt_T, 8, -1, bst + 16 + (size_t)si * 17, rng,
                            b_ok[si], b_n[si], a_ok[si], a_n[si], all_ok[si], all_n[si],
                            cf[si], st[si], d_ok, d_n);
            }
        }
        for (int si = 0; si < n_st64; ++si) {
            std::fprintf(fp, "%s,%s,%d,%d,%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.3f\n",
                tag.c_str(), aname, (int)m->cfg.arch, seed, regime.c_str(), seq_conds[ci],
                stages_64[si], stages_64[si], n_eps,
                100.0 * b_ok[si] / std::max(1, b_n[si]),
                (a_n[si] > 0) ? (100.0 * a_ok[si] / a_n[si]) : -1.0,
                100.0 * all_ok[si] / std::max(1, all_n[si]),
                100.0 * cf[si] / std::max(1, all_n[si]),
                100.0 * st[si] / std::max(1, all_n[si]),
                cos_sum[si] / n_eps, -1.0);
        }
    }

    /* Conditions C4a_conflict_upd (OP_UPDATE) & C4b_conflict_raw (raw OP_WRITE overwrite) */
    for (int raw = 0; raw < 2; ++raw) {
        const char *cname = raw ? "C4b_conflict_raw" : "C4a_conflict_upd";
        std::vector<int> unt_ok(n_st48,0), unt_n(n_st48,0), upd_ok(n_st48,0), upd_n(n_st48,0);
        std::vector<int> all_ok(n_st48,0), all_n(n_st48,0), cf(n_st48,0), st(n_st48,0);
        std::vector<int> ex_ok(n_st48,0), ex_n(n_st48,0);
        std::mt19937_64 rng(seed_base + (uint64_t)(5 + raw) * 10007ULL);
        for (int e = 0; e < n_eps; ++e) {
            auto keys = select_keys_by_cos(kdirs, 48, true, rng);
            auto vals = assign_values_for_keys(keys, true, rng);
            std::vector<int> stale(48, -1);
            size_t bst = rng() % (test_toks.size() - 512);
            sr.reset(m);
            for (int i = 0; i < 8; ++i) {
                sr.step(m, OP_WRITE, nullptr);
                sr.step(m, KEY_BASE + keys[(size_t)i], nullptr);
                sr.step(m, VAL_BASE + vals[(size_t)i], nullptr);
            }
            /* Overwrite facts 0..3 with new held-out values */
            for (int i = 0; i < 4; ++i) {
                stale[(size_t)i] = vals[(size_t)i];
                vals[(size_t)i] = pick_alt_value(keys[(size_t)i], vals[(size_t)i], true, rng);
                sr.step(m, raw ? OP_WRITE : OP_UPDATE, nullptr);
                sr.step(m, KEY_BASE + keys[(size_t)i], nullptr);
                sr.step(m, VAL_BASE + vals[(size_t)i], nullptr);
            }
            int written = 8;
            for (int si = 0; si < n_st48; ++si) {
                int tgt_T = stages_48[si];
                while (written < tgt_T) {
                    sr.step(m, OP_WRITE, nullptr);
                    sr.step(m, KEY_BASE + keys[(size_t)written], nullptr);
                    sr.step(m, VAL_BASE + vals[(size_t)written], nullptr);
                    written++;
                }
                /* Probe: base_n=4 (updated 0..3), extra_lo=8 (added 8..T-1), untouched=4..7 (in a_ok) */
                probe_facts(sr, keys, vals, stale, tgt_T, 4, 8, bst + 16 + (size_t)si * 17, rng,
                            upd_ok[si], upd_n[si], unt_ok[si], unt_n[si], all_ok[si], all_n[si],
                            cf[si], st[si], ex_ok[si], ex_n[si]);
            }
        }
        /* For C4: base_acc_pct = untouched(4..7), added_acc_pct = updated_new(0..3), extra_acc_pct = added(8..T-1) */
        for (int si = 0; si < n_st48; ++si) {
            std::fprintf(fp, "%s,%s,%d,%d,%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.3f\n",
                tag.c_str(), aname, (int)m->cfg.arch, seed, regime.c_str(), cname,
                stages_48[si], stages_48[si], n_eps,
                100.0 * unt_ok[si] / std::max(1, unt_n[si]),
                100.0 * upd_ok[si] / std::max(1, upd_n[si]),
                100.0 * all_ok[si] / std::max(1, all_n[si]),
                100.0 * cf[si] / std::max(1, all_n[si]),
                100.0 * st[si] / std::max(1, upd_n[si]), /* stale intrusion rate on updated keys */
                0.0, (ex_n[si] > 0) ? (100.0 * ex_ok[si] / ex_n[si]) : -1.0);
        }
    }

    /* Condition C5_repeated: repeat facts 0..3 R={1,2,4} times before adding +16 unrelated facts */
    const int reps[3] = {1, 2, 4};
    for (int ri = 0; ri < 3; ++ri) {
        int R = reps[ri];
        int rep_ok = 0, rep_n = 0, non_ok = 0, non_n = 0, ex_ok = 0, ex_n = 0, all_ok = 0, all_n = 0, cf = 0, st = 0;
        std::mt19937_64 rng(seed_base + (uint64_t)(8 + ri) * 10007ULL);
        for (int e = 0; e < n_eps; ++e) {
            auto keys = select_keys_by_cos(kdirs, 24, true, rng);
            auto vals = assign_values_for_keys(keys, true, rng);
            std::vector<int> stale(24, -1);
            size_t bst = rng() % (test_toks.size() - 512);
            sr.reset(m);
            for (int i = 0; i < 8; ++i) {
                sr.step(m, OP_WRITE, nullptr);
                sr.step(m, KEY_BASE + keys[(size_t)i], nullptr);
                sr.step(m, VAL_BASE + vals[(size_t)i], nullptr);
            }
            for (int rp = 1; rp < R; ++rp) {
                for (int d = 0; d < 4; ++d)
                    sr.step(m, (int)(test_toks[(bst + rp * 7 + d) % test_toks.size()] % N_BOOK), nullptr);
                for (int i = 0; i < 4; ++i) {
                    sr.step(m, OP_WRITE, nullptr);
                    sr.step(m, KEY_BASE + keys[(size_t)i], nullptr);
                    sr.step(m, VAL_BASE + vals[(size_t)i], nullptr);
                }
            }
            for (int i = 8; i < 24; ++i) {
                sr.step(m, OP_WRITE, nullptr);
                sr.step(m, KEY_BASE + keys[(size_t)i], nullptr);
                sr.step(m, VAL_BASE + vals[(size_t)i], nullptr);
            }
            probe_facts(sr, keys, vals, stale, 24, 4, 8, bst + 100, rng,
                        rep_ok, rep_n, non_ok, non_n, all_ok, all_n, cf, st, ex_ok, ex_n);
        }
        /* For C5: base_acc_pct = non-repeated base(4..7), added_acc_pct = repeated(0..3), extra_acc_pct = +16 unrelated(8..23) */
        std::fprintf(fp, "%s,%s,%d,%d,%s,C5_repeated,%d,24,%d,%.3f,%.3f,%.3f,%.3f,%.3f,0.00000,%.3f\n",
            tag.c_str(), aname, (int)m->cfg.arch, seed, regime.c_str(), R, n_eps,
            100.0 * non_ok / std::max(1, non_n),
            100.0 * rep_ok / std::max(1, rep_n),
            100.0 * all_ok / std::max(1, all_n),
            100.0 * cf / std::max(1, all_n),
            100.0 * st / std::max(1, all_n),
            100.0 * ex_ok / std::max(1, ex_n));
    }

    /* Condition C6_random_order_age: N=32 and N=48 at L=1024, 8 write-age bins (0=oldest, 7=newest) */
    const int age_Ns[2] = {32, 48};
    for (int ai = 0; ai < 2; ++ai) {
        int N = age_Ns[ai];
        const char *cname = (N == 32) ? "C6_age_N32" : "C6_age_N48";
        int bin_ok[8] = {0}, bin_n[8] = {0}, bin_cf[8] = {0};
        std::mt19937_64 rng(seed_base + (uint64_t)(20 + ai) * 10007ULL);
        int ne = 40;
        for (int e = 0; e < ne; ++e) {
            CapEpisode ep = gen_ep_fixed_len(test_toks, N, 0, 1024, rng, true);
            std::vector<uint8_t> in_stored(N_VALS, 0);
            for (int v : ep.q_tgt_val) in_stored[(size_t)v] = 1;
            std::vector<int> pos_to_qi(ep.tokens.size(), -1);
            for (size_t qi = 0; qi < ep.q_pos.size(); ++qi) pos_to_qi[(size_t)ep.q_pos[qi]] = (int)qi;
            sr.reset(m);
            for (size_t t = 0; t < ep.tokens.size(); ++t) {
                int qi = pos_to_qi[t];
                if (qi >= 0) {
                    sr.step(m, ep.tokens[t], logits.data());
                    int pred = argmax_range(logits.data(), 0, NV_VOCAB);
                    int wi = ep.q_write_idx[(size_t)qi];
                    int bin = std::min(7, (wi * 8) / N);
                    bin_n[bin]++;
                    if (pred == ep.q_tgt_tok[(size_t)qi]) bin_ok[bin]++;
                    else if (pred >= VAL_BASE && pred < VAL_BASE + N_VALS && in_stored[(size_t)(pred - VAL_BASE)]) bin_cf[bin]++;
                } else {
                    sr.step(m, ep.tokens[t], nullptr);
                }
            }
        }
        for (int b = 0; b < 8; ++b) {
            std::fprintf(fp, "%s,%s,%d,%d,%s,%s,%d,%d,%d,-1.000,-1.000,%.3f,%.3f,0.000,0.00000,-1.000\n",
                tag.c_str(), aname, (int)m->cfg.arch, seed, regime.c_str(), cname,
                b, N, ne,
                100.0 * bin_ok[b] / std::max(1, bin_n[b]),
                100.0 * bin_cf[b] / std::max(1, bin_n[b]));
        }
    }
    std::fflush(fp);
    (void)step;
}

static void print_agg_row(FILE *fp, const std::string &tag, const P5Model *m, int seed,
                          const std::string &regime, int step, const std::string &mode,
                          int n_pass, int n_upd, int eval_L, const AggStats &s) {
    std::fprintf(fp,
        "%s,%s,%d,%d,%s,%d,%s,%d,%d,%d,%zu,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%zu,%.3f,%.3f\n",
        tag.c_str(), p5_arch_name(m->cfg.arch), (int)m->cfg.arch, seed, regime.c_str(), step,
        mode.c_str(), n_pass, n_upd, eval_L, m->n_params,
        s.n_eps, s.n_queries, s.n_ok, s.n_fail,
        s.acc_pct, s.cross_fact_pct, s.stale_pct, s.unstored_pct, s.nonval_pct,
        s.first4_pct, s.first8_pct, s.first16_pct,
        s.q_acc[0], s.q_acc[1], s.q_acc[2], s.q_acc[3],
        s.mean_margin, s.state_bytes, s.ep_ms, s.query_us);
}

static const char *AGG_HDR =
    "tag,arch_name,arch,seed,regime,step,mode,n_pass,n_upd,eval_L,params,"
    "n_eps,n_queries,n_ok,n_fail,acc_pct,false_cross_fact_pct,false_stale_pct,false_unstored_pct,false_nonval_pct,"
    "first4_ret_pct,first8_ret_pct,first16_ret_pct,q1_pos_acc,q2_pos_acc,q3_pos_acc,q4_pos_acc,"
    "mean_logit_margin,state_bytes,eval_ms_per_ep,query_us";

static const char *EXPC_HDR =
    "tag,arch_name,arch,seed,regime,cond,stage_val,n_total,n_eps,"
    "base_acc_pct,added_acc_pct,all_acc_pct,cross_fact_err_pct,stale_err_pct,mean_key_cos,extra_acc_pct";

int main(int argc, char **argv) {
    std::string ckpt, exp, out, tag, regime = "unknown";
    int seed = 1, step_ov = -1;
    bool eval_seen = false, skip_selftest = false;
    int max_eval_L = 8256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--exp" && i + 1 < argc) exp = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--regime" && i + 1 < argc) regime = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--step" && i + 1 < argc) step_ov = std::atoi(argv[++i]);
        else if (a == "--eval-seen") eval_seen = true;
        else if (a == "--skip-selftest") skip_selftest = true;
        else if (a == "--selftest-only") {
            bool ok = verify_streaming_equivalence(P5_KHL_V3) && verify_streaming_equivalence(P5_ROPE_TRANSFORMER);
            return ok ? 0 : 1;
        }
    }

    if (!skip_selftest) {
        if (!verify_streaming_equivalence(P5_KHL_V3) || !verify_streaming_equivalence(P5_ROPE_TRANSFORMER)) {
            std::fprintf(stderr, "ABORT: streaming equivalence self-test failed!\n");
            return 2;
        }
    }
    if (ckpt.empty() || exp.empty() || out.empty()) {
        std::fprintf(stderr, "Usage: eval_cap --ckpt <path> --exp <A|B|C|D|G> --out <csv> --tag <t> --regime <r> --seed <s>\n");
        return 1;
    }

    auto test_toks = load_tokens_bin("../phase3_scale/data/test_tokens.bin");
    if (test_toks.empty()) { std::fprintf(stderr, "ERROR: Missing test_tokens.bin\n"); return 1; }

    P5Model m;
    int step = 0; uint64_t toks = 0, rng_s = 0;
    if (!load_ckpt(ckpt, &m, 0 /* no train bufs needed! */, &step, &toks, &rng_s)) return 1;
    if (step_ov >= 0) step = step_ov;
    if (tag.empty()) tag = fs::path(ckpt).stem().string();
    bool heldout = !eval_seen;

    StreamRunner sr;
    sr.init(&m, max_eval_L);
    std::printf("EVAL_CAP | exp=%s tag=%s arch=%s seed=%d step=%d heldout=%d | params=%zu\n",
                exp.c_str(), tag.c_str(), p5_arch_name(m.cfg.arch), seed, step, (int)heldout, m.n_params);
    std::fflush(stdout);

    if (exp == "A") {
        FILE *fp = open_csv(out, AGG_HDR);
        const int Ns512[] = {4, 8, 16, 24, 32, 48, 64};
        for (int i = 0; i < 7; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L512", Ns512[i], 0, 512, 40, 110000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L512", Ns512[i], 0, 512, s);
        }
        const int Ns1024[] = {4, 8, 16, 24, 32, 48, 64, 96, 128};
        for (int i = 0; i < 9; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L1024", Ns1024[i], 0, 1024, 40, 120000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L1024", Ns1024[i], 0, 1024, s);
        }
        for (int i = 0; i < 7; ++i) {
            int np = Ns512[i], nu = np / 2;
            auto s = run_eval_mode(&m, sr, test_toks, "p7a_upd_gap512", np, nu, 512, 40, 130000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "p7a_upd_gap512", np, nu, s.eval_L, s);
        }
        std::fclose(fp);
    } else if (exp == "B") {
        FILE *fp = open_csv(out, AGG_HDR);
        const int Ns512[] = {4, 8, 16, 24, 32, 48, 64};
        for (int i = 0; i < 7; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L512", Ns512[i], 0, 512, 30, 210000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L512", Ns512[i], 0, 512, s);
        }
        const int Ns1024[] = {16, 32, 48, 64, 96};
        for (int i = 0; i < 5; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L1024", Ns1024[i], 0, 1024, 25, 220000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L1024", Ns1024[i], 0, 1024, s);
        }
        std::fclose(fp);
    } else if (exp == "C") {
        FILE *fp = open_csv(out, EXPC_HDR);
        run_exp_c(fp, &m, sr, test_toks, tag, regime, seed, step, 30, 310000ULL + (uint64_t)seed * 131ULL);
        std::fclose(fp);
    } else if (exp == "D") {
        FILE *fp = open_csv(out, AGG_HDR);
        const int Ls[] = {512, 1024, 2048, 4096, 8192};
        const int Ns[] = {4, 8, 16, 24, 32, 48, 64};
        for (int li = 0; li < 5; ++li) {
            int L = Ls[li];
            int ne = (L <= 2048) ? 30 : ((L == 4096) ? 15 : 8);
            for (int ni = 0; ni < 7; ++ni) {
                auto s = run_eval_mode(&m, sr, test_toks, "dist_grid", Ns[ni], 0, L, ne,
                                       410000ULL + li * 1009ULL + ni * 97ULL, heldout);
                print_agg_row(fp, tag, &m, seed, regime, step, "dist_grid", Ns[ni], 0, L, s);
            }
            auto su = run_eval_mode(&m, sr, test_toks, "dist_4p2u", 4, 2, L, ne,
                                    450000ULL + li * 1009ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "dist_4p2u", 4, 2, L, su);
        }
        std::fclose(fp);
    } else if (exp == "G") {
        FILE *fp = open_csv(out, AGG_HDR);
        const int Ns512[] = {4, 8, 16, 24, 32, 48, 64};
        for (int i = 0; i < 7; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L512", Ns512[i], 0, 512, 30, 110000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L512", Ns512[i], 0, 512, s);
        }
        const int Ns1024[] = {16, 32, 48, 64, 96, 128};
        for (int i = 0; i < 6; ++i) {
            auto s = run_eval_mode(&m, sr, test_toks, "fixed_L1024", Ns1024[i], 0, 1024, 30, 120000ULL + i * 97ULL, heldout);
            print_agg_row(fp, tag, &m, seed, regime, step, "fixed_L1024", Ns1024[i], 0, 1024, s);
        }
        const int DLs[] = {512, 2048, 4096};
        const int DNs[] = {4, 16, 32, 48, 64};
        for (int li = 0; li < 3; ++li) {
            int L = DLs[li]; int ne = (L <= 2048) ? 20 : 12;
            for (int ni = 0; ni < 5; ++ni) {
                auto s = run_eval_mode(&m, sr, test_toks, "dist_grid", DNs[ni], 0, L, ne,
                                       410000ULL + li * 1009ULL + ni * 97ULL, heldout);
                print_agg_row(fp, tag, &m, seed, regime, step, "dist_grid", DNs[ni], 0, L, s);
            }
        }
        std::fclose(fp);
    } else {
        std::fprintf(stderr, "ERROR: unknown --exp '%s'\n", exp.c_str());
        p5_model_free(&m);
        return 1;
    }

    p5_model_free(&m);
    return 0;
}
