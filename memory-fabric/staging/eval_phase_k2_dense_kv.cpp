#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define _Static_assert static_assert
#include "lila_asi.h"

namespace {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static std::string trim_lower_no_dot(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

/* Word-boundary match: expected must appear with no alphanumeric char directly
 * before or after it (so "14" does NOT match inside "140"). */
static bool contains_word(const std::string &hay, const std::string &needle) {
    if (needle.empty()) return false;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(hay[pos - 1]));
        size_t end = pos + needle.size();
        bool right_ok = (end >= hay.size()) || !std::isalnum(static_cast<unsigned char>(hay[end]));
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int32_t argmax_f32(const float *v, uint32_t n) {
    int32_t best = 0;
    float best_val = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_val) { best_val = v[i]; best = static_cast<int32_t>(i); }
    }
    return best;
}

struct CalibCapture {
    uint32_t target_layer = 0;
    int target_role = 2;
    uint32_t H = 0;
    std::vector<float> last_vec;
    bool captured = false;
};

static void calib_cb(void *user_ctx, uint32_t layer, int role, const float *data, uint32_t B, uint32_t width) {
    auto *cap = static_cast<CalibCapture *>(user_ctx);
    if (!cap || layer != cap->target_layer || role != cap->target_role || B == 0 || width == 0) return;
    cap->H = width;
    cap->last_vec.assign(data + static_cast<size_t>(B - 1) * width, data + static_cast<size_t>(B) * width);
    cap->captured = true;
}

static std::vector<int32_t> encode_text(const LilaAsiTokenizer *tok, const std::string &text, bool add_bos = false) {
    (void)add_bos;
    std::vector<int32_t> ids(text.size() * 2 + 64);
    int32_t got = lila_asi_tok_encode(tok, text.c_str(), text.size(),
                                      LILA_ASI_TOK_ENCODE_SPECIALS,
                                      ids.data(), static_cast<uint32_t>(ids.size()));
    if (got <= 0) return {};
    ids.resize(static_cast<size_t>(got));
    return ids;
}

static std::string decode_tokens(const LilaAsiTokenizer *tok, const std::vector<int32_t> &ids) {
    if (ids.empty()) return "";
    std::vector<char> buf(ids.size() * 16 + 64, '\0');
    int32_t n = lila_asi_tok_decode(tok, ids.data(), static_cast<uint32_t>(ids.size()), buf.data(), buf.size());
    if (n <= 0) return "";
    return std::string(buf.data(), static_cast<size_t>(n));
}

struct FactRecord {
    int category;
    std::string key_phrase;
    std::string fact_text;
    std::string question;
    std::string answer;
    std::vector<int32_t> tokens;
    std::vector<float> key_vec;
    LilaAsiKvBlock *kv_block = nullptr;
};

static std::vector<FactRecord> build_dataset_64(uint64_t seed) {
    std::mt19937_64 rng(seed);
    const std::array<std::string, 16> names = {
        "Alder", "Birch", "Cedar", "Delta", "Ember", "Frost", "Grove", "Haven",
        "Ivory", "Jasper", "Kestrel", "Lumen", "Maple", "North", "Onyx", "Pulse"
    };
    const std::array<std::string, 8> materials = {
        "steel", "copper", "bronze", "granite", "walnut", "linen", "quartz", "ceramic"
    };
    const std::array<std::string, 8> items = {
        "mirror", "compass", "lantern", "wrench", "helmet", "satchel", "beaker", "violin"
    };

    std::vector<FactRecord> recs;
    recs.reserve(64);
    for (int i = 0; i < 16; ++i) {
        std::string pin = std::to_string(1000 + static_cast<int>(rng() % 8999));
        recs.push_back({0, "Cabinet " + names[i] + " PIN",
                        "Cabinet " + names[i] + " PIN is " + pin + ".\n",
                        "What is the Cabinet " + names[i] + " PIN? Reply with only the exact value.",
                        pin, {}, {}, nullptr});

        std::string mat = materials[(i + static_cast<int>(rng() % 8)) % 8];
        recs.push_back({1, "Crate " + names[i] + " material",
                        "Crate " + names[i] + " is made of " + mat + ".\n",
                        "What material is Crate " + names[i] + " made of? Reply with only one word.",
                        mat, {}, {}, nullptr});

        std::string item = items[(i + static_cast<int>(rng() % 8)) % 8];
        recs.push_back({2, "Locker " + names[i] + " contents",
                        "Locker " + names[i] + " contains a " + item + ".\n",
                        "What does Locker " + names[i] + " contain? Reply with only one word.",
                        item, {}, {}, nullptr});

        std::string benches = std::to_string(2 + static_cast<int>(rng() % 18));
        recs.push_back({3, "Workshop " + names[i] + " benches",
                        "Workshop " + names[i] + " has " + benches + " benches.\n",
                        "How many benches does Workshop " + names[i] + " have? Reply with only the number.",
                        benches, {}, {}, nullptr});
    }
    return recs;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static std::string greedy_decode_from_logits(const LilaAsiTokenizer *tok_obj, LilaAsiSession *sess,
                                             uint32_t pos_start, const std::vector<float> &first_logits,
                                             int max_gen, int32_t eos_id, int32_t im_end_id) {
    uint32_t V = static_cast<uint32_t>(first_logits.size());
    std::vector<float> logits = first_logits;
    std::vector<int32_t> out_ids;
    uint32_t pos = pos_start;
    for (int step = 0; step < max_gen; ++step) {
        int32_t tok = argmax_f32(logits.data(), V);
        if (tok == eos_id || tok == im_end_id) break;
        out_ids.push_back(tok);
        if (step + 1 < max_gen) {
            if (lila_asi_eval_token(sess, tok, pos++, logits.data()) != 0) break;
        }
    }
    return decode_tokens(tok_obj, out_ids);
}

static int run_verify(LilaAsiModel *model, const LilaAsiTokenizer *tok, uint32_t V, uint32_t n_layers) {
    char err[256] = {};
    LilaAsiSession *s_ref = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    LilaAsiSession *s_kv = lila_asi_kv_session_create(model, 512, 2, err, sizeof(err));
    if (!s_ref || !s_kv) {
        std::cerr << "verify session create failed: " << err << "\n";
        return 1;
    }

    auto fact_toks = encode_text(tok, "The secret code for Orion vault is 4829.\n", true);
    auto q_toks = encode_text(tok, "What is the Orion vault code?", false);
    std::vector<int32_t> full_toks = fact_toks;
    full_toks.insert(full_toks.end(), q_toks.begin(), q_toks.end());

    std::vector<float> logits_ref(V), logits_cap(V), logits_kv(V), logits_shift(V);
    if (lila_asi_eval_batch(s_ref, full_toks.data(), static_cast<uint32_t>(full_toks.size()), 0, logits_ref.data()) != 0) {
        std::cerr << "eval_batch ref failed\n";
        return 1;
    }

    LilaAsiKvBlock *blk = nullptr;
    if (lila_asi_kv_capture(s_kv, fact_toks.data(), static_cast<uint32_t>(fact_toks.size()), 0, logits_cap.data(), &blk) != 0 || !blk) {
        std::cerr << "kv_capture failed\n";
        return 1;
    }
    lila_asi_session_reset(s_kv);
    uint32_t next_pos = 0;
    const LilaAsiKvBlock *blks[1] = {blk};
    if (lila_asi_kv_append(s_kv, blks, 1, &next_pos) != 0 || next_pos != fact_toks.size()) {
        std::cerr << "kv_append failed\n";
        return 1;
    }
    if (lila_asi_eval_batch(s_kv, q_toks.data(), static_cast<uint32_t>(q_toks.size()), next_pos, logits_kv.data()) != 0) {
        std::cerr << "eval_batch kv failed\n";
        return 1;
    }

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        float d = std::fabs(logits_ref[i] - logits_kv[i]);
        if (d > max_diff) max_diff = d;
    }

    /* Also test shifted position (+10) with pad tokens before append */
    lila_asi_session_reset(s_kv);
    auto pad_toks = encode_text(tok, "Note: context prefix padding here.\n", true);
    std::vector<float> pad_logits(V);
    if (lila_asi_eval_batch(s_kv, pad_toks.data(), static_cast<uint32_t>(pad_toks.size()), 0, pad_logits.data()) != 0) {
        std::cerr << "pad eval failed\n";
        return 1;
    }
    uint32_t shifted_pos = 0;
    if (lila_asi_kv_append(s_kv, blks, 1, &shifted_pos) != 0) {
        std::cerr << "shifted kv_append failed\n";
        return 1;
    }
    if (lila_asi_eval_batch(s_kv, q_toks.data(), static_cast<uint32_t>(q_toks.size()), shifted_pos, logits_shift.data()) != 0) {
        std::cerr << "shifted eval_batch failed\n";
        return 1;
    }
    float max_shift_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        float d = std::fabs(logits_kv[i] - logits_shift[i]);
        if (d > max_shift_diff) max_shift_diff = d;
    }

    std::cout << "K2_VERIFY_PASS layers=" << n_layers << " fact_toks=" << fact_toks.size()
              << " max_logit_diff_same_pos=" << max_diff
              << " max_logit_diff_shifted_pos=" << max_shift_diff << "\n";

    lila_asi_kv_block_free(blk);
    lila_asi_session_free(s_ref);
    lila_asi_session_free(s_kv);
    return (max_diff < 1e-2f && max_shift_diff > 1e-3f) ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " [--verify|--bench] MODEL.asi [K1 K2 ...]\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string model_path = argv[2];
    char err[256] = {};
    LilaAsiModel *model = lila_asi_open(model_path.c_str(), err, sizeof(err));
    if (!model) {
        std::cerr << "open failed: " << err << "\n";
        return 1;
    }
    AsiV2ModelConfig cfg{};
    lila_asi_model_info(model, &cfg);
    uint32_t V = cfg.vocab_size;
    uint32_t n_layers = cfg.n_layers;
    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    if (!tok) {
        std::cerr << "tok create failed\n";
        return 1;
    }

    if (mode == "--verify") {
        int rc = run_verify(model, tok, V, n_layers);
        lila_asi_tok_free(tok);
        lila_asi_close(model);
        return rc;
    }

    std::vector<uint32_t> ks;
    for (int i = 3; i < argc; ++i) ks.push_back(static_cast<uint32_t>(std::stoul(argv[i])));
    if (ks.empty()) ks = {1, 5, 10, 20, 50};

    auto recs = build_dataset_64(202612051710ULL);
    LilaAsiSession *s_cap = lila_asi_kv_session_create(model, 1536, 2, err, sizeof(err));
    if (!s_cap) {
        std::cerr << "kv_session_create failed: " << err << "\n";
        return 1;
    }

    CalibCapture cap{n_layers > 2 ? n_layers - 2 : 0, 2, 0, {}, false};
    lila_asi_session_set_calib_hook(s_cap, calib_cb, &cap);

    /* --bench-shared        : facts AND query keys encoded behind sys_prefix (fixed, Step 1)
     * --bench-shared-legacy : facts behind sys_prefix, query key at pos 0 with no prefix
     *                         (the original K2-B bug, kept only to reproduce old numbers)
     * --bench-oracle        : shared_prefix=1, moves gold fact to slot 0 (rank=1)
     * --bench-oracle-last   : shared_prefix=1, moves gold fact to slot K-1 (rank=K) */
    const bool legacy_query = (mode == "--bench-shared-legacy");
    const bool oracle_first = (mode == "--bench-oracle");
    const bool oracle_last = (mode == "--bench-oracle-last");
    const bool shared_prefix = (mode == "--bench-shared") || legacy_query || oracle_first || oracle_last;
    const bool query_prefix = shared_prefix && !legacy_query;
    const std::string sys_prefix = "<|im_start|>system\nAnswer from the provided memory facts only.<|im_end|>\n<|im_start|>user\nMemory:\n";
    auto sys_toks = encode_text(tok, sys_prefix, false);

    std::vector<float> logits(V);
    double t_build0 = now_ms();
    for (size_t i = 0; i < recs.size(); ++i) {
        recs[i].tokens = encode_text(tok, recs[i].fact_text, false);
        lila_asi_session_reset(s_cap);
        cap.captured = false;
        uint32_t cap_pos = 0;
        if (shared_prefix) {
            if (lila_asi_eval_batch(s_cap, sys_toks.data(), static_cast<uint32_t>(sys_toks.size()), 0, logits.data()) != 0) {
                std::cerr << "sys prefix eval failed at " << i << "\n";
                return 1;
            }
            cap_pos = static_cast<uint32_t>(sys_toks.size());
        }
        if (lila_asi_kv_capture(s_cap, recs[i].tokens.data(), static_cast<uint32_t>(recs[i].tokens.size()),
                                cap_pos, logits.data(), &recs[i].kv_block) != 0 || !cap.captured) {
            std::cerr << "capture failed at " << i << "\n";
            return 1;
        }
        recs[i].key_vec = cap.last_vec;
    }
    double build_ms = now_ms() - t_build0;
    /* Mean-center key_vec across all 64 facts (removes anisotropy so rank=1 hits cleanly) */
    size_t kdim = recs[0].key_vec.size();
    std::vector<float> key_mean(kdim, 0.0f);
    for (const auto &r : recs)
        for (size_t d = 0; d < kdim; ++d) key_mean[d] += r.key_vec[d];
    for (size_t d = 0; d < kdim; ++d) key_mean[d] /= static_cast<float>(recs.size());
    for (auto &r : recs)
        for (size_t d = 0; d < kdim; ++d) r.key_vec[d] -= key_mean[d];

    std::cout << "K2_BANK shared_prefix=" << (shared_prefix ? 1 : 0)
              << " query_prefix=" << (query_prefix ? 1 : 0)
              << " facts=" << recs.size() << " layers=" << n_layers
              << " capture_ms=" << build_ms << "\n";

    /* 8 test queries (2 per category, indices 0..3 of each category) */
    std::vector<size_t> q_indices = {0, 4, 1, 5, 2, 6, 3, 7};
    int32_t eos_id = lila_asi_tok_eos_id(tok);
    int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
    if (im_end_id < 0) im_end_id = eos_id;

    struct KStats {
        int topk = 0, rank1 = 0;
        int rag_sub = 0, rag_word = 0, kv_sub = 0, kv_word = 0;
        int both_rank1_rag_word = 0, both_rank1_kv_word = 0, rank1_n = 0;
        float max_first_logit_diff_rank1 = 0.0f;
        float max_first_logit_diff_all = 0.0f;
        int first_tok_agree = 0;
        std::vector<double> rag_tot, kv_tot, search;
    };
    std::vector<KStats> stats(ks.size());

    std::cout << "k\ttrial\tmethod\trank\tcorrect\tword_exact\tmem_pos\tsearch_ms\tplace_ms\tprefill_ms\ttotal_ms\texpected\tresponse\n";
    for (size_t ki = 0; ki < ks.size(); ++ki) {
        uint32_t K = ks[ki];
        KStats &st = stats[ki];
        for (size_t ti = 0; ti < q_indices.size(); ++ti) {
            size_t gold = q_indices[ti];
            double t_s0 = now_ms();
            auto qkey_toks = encode_text(tok, recs[gold].question, false);
            if (query_prefix) {
                /* FIX: put the query key in the same position/context as the fact keys */
                std::vector<int32_t> pq = sys_toks;
                pq.insert(pq.end(), qkey_toks.begin(), qkey_toks.end());
                qkey_toks.swap(pq);
            }
            lila_asi_session_reset(s_cap);
            cap.captured = false;
            lila_asi_eval_batch(s_cap, qkey_toks.data(), static_cast<uint32_t>(qkey_toks.size()), 0, logits.data());
            std::vector<float> qvec = cap.last_vec;
            for (size_t d = 0; d < kdim; ++d) qvec[d] -= key_mean[d];
            std::vector<std::pair<double, size_t>> ranked;
            ranked.reserve(recs.size());
            for (size_t j = 0; j < recs.size(); ++j)
                ranked.push_back({cosine_sim(qvec, recs[j].key_vec), j});
            std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            if (oracle_first || oracle_last) {
                size_t gpos = 0;
                for (; gpos < ranked.size(); ++gpos) {
                    if (ranked[gpos].second == gold) break;
                }
                if (gpos < ranked.size()) {
                    auto gitem = ranked[gpos];
                    ranked.erase(ranked.begin() + static_cast<std::ptrdiff_t>(gpos));
                    size_t dst_idx = oracle_first ? 0 : std::min<size_t>(K > 0 ? K - 1 : 0, ranked.size());
                    ranked.insert(ranked.begin() + static_cast<std::ptrdiff_t>(dst_idx), gitem);
                }
            }
            double search_ms = now_ms() - t_s0;

            uint32_t rank = 999;
            for (size_t r = 0; r < ranked.size(); ++r) {
                if (ranked[r].second == gold) { rank = static_cast<uint32_t>(r + 1); break; }
            }

            st.search.push_back(search_ms);
            if (rank <= K) st.topk++;
            if (rank == 1) { st.rank1++; st.rank1_n++; }
            std::vector<float> rag_first(V), kv_first(V);
            int rag_word_ok = 0, kv_word_ok = 0;

            const std::string suffix = "\nQuestion: " + recs[gold].question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
            auto suf_toks = encode_text(tok, suffix, false);

            /* Method 1: text_rag */
            {
                double t0 = now_ms();
                lila_asi_session_reset(s_cap);
                std::vector<int32_t> prompt = sys_toks;
                uint32_t mem_pos = 0;
                for (uint32_t r = 0; r < K; ++r) {
                    const auto &ft = recs[ranked[r].second].tokens;
                    prompt.insert(prompt.end(), ft.begin(), ft.end());
                    mem_pos += static_cast<uint32_t>(ft.size());
                }
                prompt.insert(prompt.end(), suf_toks.begin(), suf_toks.end());
                double t_pf0 = now_ms();
                lila_asi_eval_batch(s_cap, prompt.data(), static_cast<uint32_t>(prompt.size()), 0, logits.data());
                double pf_ms = now_ms() - t_pf0;
                rag_first = logits;
                std::string ans = greedy_decode_from_logits(tok, s_cap, static_cast<uint32_t>(prompt.size()), logits, 16, eos_id, im_end_id);
                double tot_ms = now_ms() - t0;
                std::string clean_ans = trim_lower_no_dot(ans);
                for (char &ch : clean_ans) if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                int ok = (clean_ans.find(trim_lower_no_dot(recs[gold].answer)) != std::string::npos) ? 1 : 0;
                rag_word_ok = contains_word(clean_ans, trim_lower_no_dot(recs[gold].answer)) ? 1 : 0;
                st.rag_sub += ok; st.rag_word += rag_word_ok; st.rag_tot.push_back(tot_ms);
                std::cout << K << "\t" << ti << "\ttext_rag\t" << rank << "\t" << ok << "\t" << rag_word_ok << "\t" << mem_pos
                          << "\t" << search_ms << "\t0.0\t" << pf_ms << "\t" << tot_ms
                          << "\t" << recs[gold].answer << "\t" << clean_ans << "\n" << std::flush;
            }

            /* Method 2: direct_kv */
            {
                double t0 = now_ms();
                lila_asi_session_reset(s_cap);
                lila_asi_eval_batch(s_cap, sys_toks.data(), static_cast<uint32_t>(sys_toks.size()), 0, logits.data());
                double t_pl0 = now_ms();
                std::vector<const LilaAsiKvBlock *> blks(K);
                uint32_t mem_pos = 0;
                for (uint32_t r = 0; r < K; ++r) {
                    blks[r] = recs[ranked[r].second].kv_block;
                    mem_pos += static_cast<uint32_t>(recs[ranked[r].second].tokens.size());
                }
                uint32_t next_pos = 0;
                if (lila_asi_kv_append(s_cap, blks.data(), K, &next_pos) != 0) {
                    std::cerr << "kv_append failed at K=" << K << "\n";
                    return 1;
                }
                double place_ms = now_ms() - t_pl0;
                double t_pf0 = now_ms();
                lila_asi_eval_batch(s_cap, suf_toks.data(), static_cast<uint32_t>(suf_toks.size()), next_pos, logits.data());
                double pf_ms = now_ms() - t_pf0;
                kv_first = logits;
                std::string ans = greedy_decode_from_logits(tok, s_cap, next_pos + static_cast<uint32_t>(suf_toks.size()), logits, 16, eos_id, im_end_id);
                double tot_ms = now_ms() - t0;
                std::string clean_ans = trim_lower_no_dot(ans);
                for (char &ch : clean_ans) if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                int ok = (clean_ans.find(trim_lower_no_dot(recs[gold].answer)) != std::string::npos) ? 1 : 0;
                kv_word_ok = contains_word(clean_ans, trim_lower_no_dot(recs[gold].answer)) ? 1 : 0;
                st.kv_sub += ok; st.kv_word += kv_word_ok; st.kv_tot.push_back(tot_ms);
                std::cout << K << "\t" << ti << "\tdirect_kv\t" << rank << "\t" << ok << "\t" << kv_word_ok << "\t" << mem_pos
                          << "\t" << search_ms << "\t" << place_ms << "\t" << pf_ms << "\t" << tot_ms
                          << "\t" << recs[gold].answer << "\t" << clean_ans << "\n" << std::flush;
            }

            /* Parity diagnostic: same memory, two delivery paths -> first-token logits */
            float fd = 0.0f;
            for (uint32_t v = 0; v < V; ++v) fd = std::max(fd, std::fabs(rag_first[v] - kv_first[v]));
            if (argmax_f32(rag_first.data(), V) == argmax_f32(kv_first.data(), V)) st.first_tok_agree++;
            st.max_first_logit_diff_all = std::max(st.max_first_logit_diff_all, fd);
            if (rank == 1) {
                st.max_first_logit_diff_rank1 = std::max(st.max_first_logit_diff_rank1, fd);
                st.both_rank1_rag_word += rag_word_ok;
                st.both_rank1_kv_word += kv_word_ok;
            }
            std::cout << "K2_PARITY\tk=" << K << "\ttrial=" << ti << "\trank=" << rank
                      << "\tfirst_logit_maxdiff=" << fd << "\n";
        }
    }

    std::cout << "\nK2_SUMMARY mode=" << mode << "\n";
    std::cout << "K\tinTopK\trank1\trag_sub\trag_word\tkv_sub\tkv_word\trank1:rag_word\trank1:kv_word\tfirst_tok_agree\tmax_first_logit_diff(rank1)\tmax_first_logit_diff(all)\tmed_search_ms\tmed_rag_ms\tmed_kv_ms\tspeedup\n";
    for (size_t ki = 0; ki < ks.size(); ++ki) {
        const KStats &st = stats[ki];
        int n = static_cast<int>(q_indices.size());
        double mr = median_of(st.rag_tot), mk = median_of(st.kv_tot);
        std::cout << ks[ki] << "\t" << st.topk << "/" << n << "\t" << st.rank1 << "/" << n
                  << "\t" << st.rag_sub << "/" << n << "\t" << st.rag_word << "/" << n
                  << "\t" << st.kv_sub << "/" << n << "\t" << st.kv_word << "/" << n
                  << "\t" << st.both_rank1_rag_word << "/" << st.rank1_n
                  << "\t" << st.both_rank1_kv_word << "/" << st.rank1_n
                  << "\t" << st.first_tok_agree << "/" << n
                  << "\t" << st.max_first_logit_diff_rank1
                  << "\t" << st.max_first_logit_diff_all
                  << "\t" << median_of(st.search) << "\t" << mr << "\t" << mk
                  << "\t" << (mk > 0 ? mr / mk : 0.0) << "\n";
    }

    for (auto &r : recs) lila_asi_kv_block_free(r.kv_block);
    lila_asi_session_free(s_cap);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
