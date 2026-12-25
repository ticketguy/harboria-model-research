#define _Static_assert static_assert
#include "lila_asi.h"
#include "asi_v2.h"
#include "memory_fabric_core.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static std::string lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool contains_ci(const std::string &hay, const std::string &needle) {
    return lower_str(hay).find(lower_str(needle)) != std::string::npos;
}

struct LoadedModel {
    std::string name;
    LilaAsiModel *model = nullptr;
    LilaAsiTokenizer *tok = nullptr;
    LilaAsiSession *sess = nullptr;
    AsiV2ModelConfig cfg{};
    uint32_t H = 0;
    uint32_t V = 0;
    std::vector<float> E_vocab; /* [V, H] */
    int32_t eos_id = -1;
    int32_t stop_id = -1;

    ~LoadedModel() {
        if (sess) lila_asi_session_free(sess);
        if (tok) lila_asi_tok_free(tok);
        if (model) lila_asi_close(model);
    }
};

static bool load_model_and_embd(const std::string &name, const std::string &path, LoadedModel &out) {
    out.name = name;
    char err[256] = {};
    out.model = lila_asi_open(path.c_str(), err, sizeof(err));
    if (!out.model) { std::cerr << "open " << name << " failed: " << err << "\n"; return false; }
    lila_asi_model_info(out.model, &out.cfg);
    out.H = out.cfg.hidden_size;
    out.V = out.cfg.vocab_size;

    const void *wptr = nullptr;
    size_t wsize = 0;
    if (lila_asi_get_section(out.model, ASI_SEC_WEIGHTS, &wptr, &wsize) != 0 || !wptr) {
        std::cerr << "get_section weights failed for " << name << "\n";
        return false;
    }
    const auto *base = static_cast<const uint8_t *>(wptr);
    AsiV2WeightsHeader wh{};
    std::memcpy(&wh, base, sizeof(wh));
    const auto *tensors = reinterpret_cast<const AsiV2TensorEntry *>(base + sizeof(wh));
    const uint8_t *wdata = base + wh.data_offset;
    const AsiV2TensorEntry *embd_t = nullptr;
    for (uint32_t i = 0; i < wh.n_tensors; ++i) {
        if (std::strcmp(tensors[i].name, "token_embd.weight") == 0) { embd_t = &tensors[i]; break; }
    }
    if (!embd_t) { std::cerr << "missing token_embd.weight in " << name << "\n"; return false; }
    out.E_vocab.resize(static_cast<size_t>(out.V) * out.H);
    if (lila_asi_dequant_f32(wdata + embd_t->data_offset, embd_t->quant_type, embd_t->layout_flags,
                             static_cast<int>(out.H), static_cast<int>(out.V), out.E_vocab.data()) != 0) {
        std::cerr << "dequant token_embd failed for " << name << "\n";
        return false;
    }
    out.tok = lila_asi_tok_create(out.model);
    out.sess = lila_asi_session_create(out.model, 1024, 2, err, sizeof(err));
    if (!out.tok || !out.sess) { std::cerr << "tok/sess failed for " << name << "\n"; return false; }
    out.eos_id = lila_asi_tok_eos_id(out.tok);
    out.stop_id = lila_asi_tok_find_id(out.tok, "<|im_end|>", 10);
    if (out.stop_id < 0) out.stop_id = out.eos_id;
    return true;
}

static std::vector<int32_t> encode_str(const LoadedModel &m, const std::string &s) {
    std::vector<int32_t> ids(s.size() * 2 + 64);
    int32_t n = lila_asi_tok_encode(m.tok, s.c_str(), s.size(), LILA_ASI_TOK_ENCODE_SPECIALS,
                                    ids.data(), static_cast<uint32_t>(ids.size()));
    if (n <= 0) return {};
    ids.resize(static_cast<size_t>(n));
    return ids;
}

static std::string decode_ids(const LoadedModel &m, const std::vector<int32_t> &ids) {
    if (ids.empty()) return "";
    std::vector<char> buf(ids.size() * 16 + 64, '\0');
    int32_t n = lila_asi_tok_decode(m.tok, ids.data(), static_cast<uint32_t>(ids.size()), buf.data(), buf.size());
    if (n <= 0) return "";
    return std::string(buf.data(), static_cast<size_t>(n));
}

static bool is_clean_shared_piece(const std::string &s) {
    if (s.empty() || s.size() > 16) return false;
    for (unsigned char c : s) {
        if (c < 0x20 || c > 0x7e) return false;
    }
    return true;
}

/* Solve Ridge regression: W = (X^T X + lambda I)^{-1} X^T Y
 * X: [N, D_in], Y: [N, D_out] -> W: [D_in, D_out] */
static bool fit_ridge(const std::vector<double> &X, const std::vector<double> &Y,
                      size_t N, size_t D_in, size_t D_out, double lambda,
                      std::vector<float> &W_out) {
    std::vector<double> A(D_in * D_in, 0.0);
    std::vector<double> B(D_in * D_out, 0.0);
    for (size_t n = 0; n < N; ++n) {
        const double *xn = &X[n * D_in];
        const double *yn = &Y[n * D_out];
        for (size_t i = 0; i < D_in; ++i) {
            const double xi = xn[i];
            double *ai = &A[i * D_in];
            for (size_t j = i; j < D_in; ++j) ai[j] += xi * xn[j];
            double *bi = &B[i * D_out];
            for (size_t k = 0; k < D_out; ++k) bi[k] += xi * yn[k];
        }
    }
    for (size_t i = 0; i < D_in; ++i) {
        A[i * D_in + i] += lambda;
        for (size_t j = 0; j < i; ++j) A[i * D_in + j] = A[j * D_in + i];
    }
    /* Cholesky A = L L^T */
    std::vector<double> L(D_in * D_in, 0.0);
    for (size_t i = 0; i < D_in; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * D_in + j];
            for (size_t k = 0; k < j; ++k) s -= L[i * D_in + k] * L[j * D_in + k];
            if (i == j) {
                if (s <= 0.0) return false;
                L[i * D_in + j] = std::sqrt(s);
            } else {
                L[i * D_in + j] = s / L[j * D_in + j];
            }
        }
    }
    /* Solve L Z = B, then L^T W = Z */
    std::vector<double> Z(D_in * D_out, 0.0);
    for (size_t k = 0; k < D_out; ++k) {
        for (size_t i = 0; i < D_in; ++i) {
            double s = B[i * D_out + k];
            for (size_t j = 0; j < i; ++j) s -= L[i * D_in + j] * Z[j * D_out + k];
            Z[i * D_out + k] = s / L[i * D_in + i];
        }
        for (size_t ii = D_in; ii > 0; --ii) {
            size_t i = ii - 1;
            double s = Z[i * D_out + k];
            for (size_t j = i + 1; j < D_in; ++j) s -= L[j * D_in + i] * Z[j * D_out + k];
            Z[i * D_out + k] = s / L[i * D_in + i];
        }
    }
    W_out.resize(D_in * D_out);
    for (size_t i = 0; i < D_in * D_out; ++i) W_out[i] = static_cast<float>(Z[i]);
    return true;
}

static std::vector<float> matmul_vec(const float *x, size_t D_in, const float *W, size_t D_out) {
    std::vector<float> y(D_out, 0.0f);
    for (size_t i = 0; i < D_in; ++i) {
        const float xi = x[i];
        const float *wi = W + i * D_out;
        for (size_t k = 0; k < D_out; ++k) y[k] += xi * wi[k];
    }
    return y;
}

static double cosine_f32(const float *a, const float *b, size_t n) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? d / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

static std::string answer_with_neural_embds(LoadedModel &reader,
                                            const std::string &prefix_prompt,
                                            const std::vector<float> &mem_embds,
                                            uint32_t n_mem_tokens,
                                            const std::string &suffix_prompt,
                                            int max_gen) {
    lila_asi_session_reset(reader.sess);
    std::vector<float> logits(reader.V);
    uint32_t pos = 0;

    auto pre_ids = encode_str(reader, prefix_prompt);
    if (!pre_ids.empty()) {
        if (lila_asi_eval_batch(reader.sess, pre_ids.data(), static_cast<uint32_t>(pre_ids.size()), pos, logits.data()) != 0)
            return "[ERR_PRE]";
        pos += static_cast<uint32_t>(pre_ids.size());
    }
    if (n_mem_tokens > 0 && !mem_embds.empty()) {
        if (lila_asi_eval_embd(reader.sess, mem_embds.data(), n_mem_tokens, pos,
                               nullptr, nullptr, 0, 0, nullptr, logits.data()) != 0)
            return "[ERR_MEM]";
        pos += n_mem_tokens;
    }
    auto suf_ids = encode_str(reader, suffix_prompt);
    if (!suf_ids.empty()) {
        if (lila_asi_eval_batch(reader.sess, suf_ids.data(), static_cast<uint32_t>(suf_ids.size()), pos, logits.data()) != 0)
            return "[ERR_SUF]";
        pos += static_cast<uint32_t>(suf_ids.size());
    }

    std::vector<int32_t> out_ids;
    for (int step = 0; step < max_gen; ++step) {
        int32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < reader.V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = static_cast<int32_t>(i); }
        }
        if (best == reader.eos_id || best == reader.stop_id) break;
        out_ids.push_back(best);
        if (step + 1 < max_gen) {
            if (lila_asi_eval_token(reader.sess, best, pos++, logits.data()) != 0) break;
        }
    }
    return decode_ids(reader, out_ids);
}

struct FactItem {
    std::string fact_text;
    std::string cue;
    std::string question;
    std::string answer;
};

static std::string format_prompt_prefix(const LoadedModel &m) {
    if (m.cfg.arch_id == ASI_ARCH_DENSE_LLAMA)
        return "<|system|>\nAnswer from the neural memory.<|end|>\n<|user|>\n";
    return "<|im_start|>system\nAnswer from the neural memory.<|im_end|>\n<|im_start|>user\n";
}

static std::string format_prompt_suffix(const LoadedModel &m, const std::string &q) {
    if (m.cfg.arch_id == ASI_ARCH_DENSE_LLAMA)
        return "\nQuestion: " + q + "<|end|>\n<|assistant|>\n";
    if (m.cfg.arch_id == ASI_ARCH_DENSE_QWEN3)
        return "\nQuestion: " + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    return "\nQuestion: " + q + "<|im_end|>\n<|im_start|>assistant\n";
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " NAME_A PATH_A.asi NAME_B PATH_B.asi\n";
        return 1;
    }
    LoadedModel A, B;
    if (!load_model_and_embd(argv[1], argv[2], A)) return 1;
    if (!load_model_and_embd(argv[3], argv[4], B)) return 1;
    std::cout << "D2_MODELS A=" << A.name << "(H=" << A.H << ",V=" << A.V << ") B="
              << B.name << "(H=" << B.H << ",V=" << B.V << ")\n";

    std::vector<FactItem> facts = {
        {"Project Kestrel emergency override code is ZIRCON-7429.\n", "Project Kestrel emergency override code", "What is the Project Kestrel emergency override code?", "ZIRCON-7429"},
        {"The Helios primary deployment region is Osaka.\n", "Helios primary deployment region", "Where is the Helios primary deployment region?", "Osaka"},
        {"The Cobalt vault backup pin is AMBER-9183.\n", "Cobalt vault backup pin", "What is the Cobalt vault backup pin?", "AMBER-9183"},
        {"The Orion nightly backup window lasts 14 minutes.\n", "Orion nightly backup window", "How many minutes does the Orion nightly backup window last?", "14"},
        {"The Nebula staging cluster port is 6432.\n", "Nebula staging cluster port", "What is the Nebula staging cluster port?", "6432"},
        {"Project Falcon primary database engine is PostgreSQL.\n", "Project Falcon primary database", "What is the Project Falcon primary database engine?", "PostgreSQL"},
        {"The Atlas failover region is Frankfurt.\n", "Atlas failover region", "What is the Atlas failover region?", "Frankfurt"},
        {"The Mercury service owner is Elena Vance.\n", "Mercury service owner", "Who is the Mercury service owner?", "Elena"},
    };

    /* Exclude all words/tokens appearing in test answers/entities from calibration! */
    std::unordered_set<std::string> forbidden;
    for (const auto &f : facts) {
        std::string low = lower_str(f.fact_text + " " + f.question + " " + f.answer);
        std::string cur;
        for (char c : low) {
            if (std::isalnum(static_cast<unsigned char>(c))) cur.push_back(c);
            else if (!cur.empty()) { forbidden.insert(cur); cur.clear(); }
        }
        if (!cur.empty()) forbidden.insert(cur);
    }

    /* Find shared single-token vocabulary pieces for pure neural bridge calibration */
    std::unordered_map<std::string, uint32_t> b_pieces;
    for (uint32_t id = 0; id < B.V; ++id) {
        const char *ptr = nullptr;
        uint32_t len = 0;
        if (lila_asi_tok_piece_bytes(B.tok, static_cast<int32_t>(id), &ptr, &len) == 0 && ptr && len > 0) {
            std::string piece(ptr, len);
            if (is_clean_shared_piece(piece)) b_pieces.emplace(piece, id);
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> shared_pairs;
    for (uint32_t id = 0; id < A.V && shared_pairs.size() < 4000; ++id) {
        const char *ptr = nullptr;
        uint32_t len = 0;
        if (lila_asi_tok_piece_bytes(A.tok, static_cast<int32_t>(id), &ptr, &len) == 0 && ptr && len > 0) {
            std::string piece(ptr, len);
            if (!is_clean_shared_piece(piece)) continue;
            std::string clean_low = lower_str(piece);
            bool bad = false;
            for (const auto &fw : forbidden) {
                if (fw.size() >= 3 && clean_low.find(fw) != std::string::npos) { bad = true; break; }
            }
            if (bad) continue;
            auto it = b_pieces.find(piece);
            if (it != b_pieces.end()) shared_pairs.push_back({id, it->second});
        }
    }

    size_t N_all = shared_pairs.size();
    size_t N_train = (N_all * 85) / 100;
    size_t N_val = N_all - N_train;
    std::cout << "D2_CALIB shared_tokens=" << N_all << " train=" << N_train << " val=" << N_val << "\n";

    std::vector<double> X_A(N_train * A.H), X_B(N_train * B.H);
    for (size_t i = 0; i < N_train; ++i) {
        const float *ea = A.E_vocab.data() + static_cast<size_t>(shared_pairs[i].first) * A.H;
        const float *eb = B.E_vocab.data() + static_cast<size_t>(shared_pairs[i].second) * B.H;
        for (uint32_t j = 0; j < A.H; ++j) X_A[i * A.H + j] = ea[j];
        for (uint32_t j = 0; j < B.H; ++j) X_B[i * B.H + j] = eb[j];
    }

    std::vector<float> W_A2B, W_B2A;
    double t_fit0 = now_ms();
    if (!fit_ridge(X_A, X_B, N_train, A.H, B.H, 1.0, W_A2B)) { std::cerr << "fit A->B failed\n"; return 1; }
    if (!fit_ridge(X_B, X_A, N_train, B.H, A.H, 1.0, W_B2A)) { std::cerr << "fit B->A failed\n"; return 1; }
    double fit_ms = now_ms() - t_fit0;

    double cos_a2b = 0.0, cos_b2a = 0.0;
    for (size_t i = N_train; i < N_all; ++i) {
        const float *ea = A.E_vocab.data() + static_cast<size_t>(shared_pairs[i].first) * A.H;
        const float *eb = B.E_vocab.data() + static_cast<size_t>(shared_pairs[i].second) * B.H;
        auto pred_b = matmul_vec(ea, A.H, W_A2B.data(), B.H);
        auto pred_a = matmul_vec(eb, B.H, W_B2A.data(), A.H);
        cos_a2b += cosine_f32(pred_b.data(), eb, B.H);
        cos_b2a += cosine_f32(pred_a.data(), ea, A.H);
    }
    std::cout << "D2_BRIDGE fit_ms=" << fit_ms
              << " val_cos_A2B=" << (cos_a2b / static_cast<double>(N_val))
              << " val_cos_B2A=" << (cos_b2a / static_cast<double>(N_val)) << "\n";

    /* Pure neural memory bank (ZERO plain text stored in bank!):
     * Each slot stores ONLY the writer's neural embedding sequence [n_tok, H_writer] + shared cue key. */
    auto encode_neural_embds = [](const LoadedModel &m, const std::string &txt) {
        auto ids = encode_str(m, txt);
        std::vector<float> out(ids.size() * m.H);
        for (size_t i = 0; i < ids.size(); ++i) {
            std::memcpy(out.data() + i * m.H, m.E_vocab.data() + static_cast<size_t>(ids[i]) * m.H, m.H * sizeof(float));
        }
        return std::pair<std::vector<float>, uint32_t>(std::move(out), static_cast<uint32_t>(ids.size()));
    };

    auto eval_direction = [&](LoadedModel &writer, LoadedModel &reader,
                              const std::vector<float> &W_w2r, const char *dir_label) {
        int no_mem_ok = 0, same_ok = 0, cross_ok = 0, wrong_ok = 0;
        std::vector<std::pair<std::vector<float>, uint32_t>> writer_traces(facts.size());
        std::vector<std::pair<std::vector<float>, uint32_t>> same_traces(facts.size());
        for (size_t i = 0; i < facts.size(); ++i) {
            writer_traces[i] = encode_neural_embds(writer, facts[i].fact_text);
            same_traces[i] = encode_neural_embds(reader, facts[i].fact_text);
        }

        for (size_t i = 0; i < facts.size(); ++i) {
            const std::string pre = format_prompt_prefix(reader);
            const std::string suf = format_prompt_suffix(reader, facts[i].question);

            /* 1. No-memory */
            std::string ans_no = answer_with_neural_embds(reader, pre, {}, 0, suf, 12);
            if (contains_ci(ans_no, facts[i].answer)) ++no_mem_ok;

            /* 2. Same-model pure neural */
            std::string ans_same = answer_with_neural_embds(reader, pre, same_traces[i].first, same_traces[i].second, suf, 12);
            if (contains_ci(ans_same, facts[i].answer)) ++same_ok;

            /* 3. Cross-family pure neural: translate writer's neural vectors -> reader's Layer-0 space via W_w2r */
            const uint32_t nw = writer_traces[i].second;
            std::vector<float> translated(static_cast<size_t>(nw) * reader.H);
            for (uint32_t t = 0; t < nw; ++t) {
                auto v = matmul_vec(writer_traces[i].first.data() + static_cast<size_t>(t) * writer.H,
                                    writer.H, W_w2r.data(), reader.H);
                std::memcpy(translated.data() + static_cast<size_t>(t) * reader.H, v.data(), reader.H * sizeof(float));
            }
            std::string ans_cross = answer_with_neural_embds(reader, pre, translated, nw, suf, 12);
            if (contains_ci(ans_cross, facts[i].answer)) ++cross_ok;

            /* 4. Wrong-slot causal ablation */
            size_t wi = (i + 1) % facts.size();
            const uint32_t nww = writer_traces[wi].second;
            std::vector<float> wrong_tr(static_cast<size_t>(nww) * reader.H);
            for (uint32_t t = 0; t < nww; ++t) {
                auto v = matmul_vec(writer_traces[wi].first.data() + static_cast<size_t>(t) * writer.H,
                                    writer.H, W_w2r.data(), reader.H);
                std::memcpy(wrong_tr.data() + static_cast<size_t>(t) * reader.H, v.data(), reader.H * sizeof(float));
            }
            std::string ans_wrong = answer_with_neural_embds(reader, pre, wrong_tr, nww, suf, 12);
            if (contains_ci(ans_wrong, facts[i].answer)) ++wrong_ok;

            std::cout << "D2_CASE dir=" << dir_label << " idx=" << i << " exp=" << facts[i].answer
                      << " no=" << ans_no << " | same=" << ans_same
                      << " | cross=" << ans_cross << " | wrong=" << ans_wrong << "\n" << std::flush;
        }
        std::cout << "D2_TOTAL dir=" << dir_label << " n=" << facts.size()
                  << " no_mem=" << no_mem_ok << " same_neural=" << same_ok
                  << " cross_neural=" << cross_ok << " wrong_neural=" << wrong_ok << "\n" << std::flush;
    };

    eval_direction(A, B, W_A2B, "A_to_B");
    eval_direction(B, A, W_B2A, "B_to_A");
    return 0;
}
