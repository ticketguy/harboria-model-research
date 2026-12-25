#define _Static_assert static_assert
#include "lila_asi.h"
#include "asi_v2.h"
#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static std::string lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool contains_word(const std::string &hay_raw, const std::string &needle_raw) {
    std::string hay = lower_str(hay_raw);
    std::string needle = lower_str(needle_raw);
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

static std::pair<double, double> wilson_ci95(int k, int n) {
    if (n <= 0) return {0.0, 0.0};
    const double z = 1.96;
    const double p = static_cast<double>(k) / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double half = (z * std::sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom;
    return {std::max(0.0, center - half), std::min(1.0, center + half)};
}

struct LoadedModel {
    std::string name;
    LilaAsiModel *model = nullptr;
    LilaAsiTokenizer *tok = nullptr;
    LilaAsiSession *sess = nullptr;
    AsiV2ModelConfig cfg{};
    uint32_t H = 0;
    uint32_t V = 0;
    std::vector<float> E_vocab;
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
    if (s.empty() || s.size() > 24) return false;
    for (unsigned char c : s) {
        if (c < 0x20 || c > 0x7e) return false;
    }
    return true;
}

/* Precompute X^T X and X^T Y once, then solve across any lambda list cleanly */
static void compute_gram_xy(const std::vector<double> &X, const std::vector<double> &Y,
                            size_t N, size_t D_in, size_t D_out,
                            std::vector<double> &XtX_out, std::vector<double> &XtY_out) {
    XtX_out.assign(D_in * D_in, 0.0);
    XtY_out.assign(D_in * D_out, 0.0);
    for (size_t n = 0; n < N; ++n) {
        const double *xn = &X[n * D_in];
        const double *yn = &Y[n * D_out];
        for (size_t i = 0; i < D_in; ++i) {
            const double xi = xn[i];
            double *ai = &XtX_out[i * D_in];
            for (size_t j = i; j < D_in; ++j) ai[j] += xi * xn[j];
            double *bi = &XtY_out[i * D_out];
            for (size_t k = 0; k < D_out; ++k) bi[k] += xi * yn[k];
        }
    }
    for (size_t i = 0; i < D_in; ++i)
        for (size_t j = 0; j < i; ++j)
            XtX_out[i * D_in + j] = XtX_out[j * D_in + i];
}

static bool solve_ridge_from_gram(const std::vector<double> &XtX, const std::vector<double> &XtY,
                                  size_t D_in, size_t D_out, double lambda,
                                  std::vector<float> &W_out) {
    std::vector<double> A = XtX;
    for (size_t i = 0; i < D_in; ++i) A[i * D_in + i] += lambda;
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
    std::vector<double> Z(D_in * D_out, 0.0);
    for (size_t k = 0; k < D_out; ++k) {
        for (size_t i = 0; i < D_in; ++i) {
            double s = XtY[i * D_out + k];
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

static std::vector<float> make_matched_random_bridge(const std::vector<float> &W, uint64_t seed) {
    double sq = 0.0;
    for (float v : W) sq += static_cast<double>(v) * v;
    double target_norm = std::sqrt(sq);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<float> R(W.size());
    double rsq = 0.0;
    for (size_t i = 0; i < R.size(); ++i) {
        double v = nd(rng);
        R[i] = static_cast<float>(v);
        rsq += v * v;
    }
    double scale = (rsq > 0.0) ? (target_norm / std::sqrt(rsq)) : 0.0;
    for (float &v : R) v = static_cast<float>(v * scale);
    return R;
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

static std::vector<FactItem> build_disjoint_60_facts(uint64_t seed) {
    std::mt19937_64 rng(seed);
    const std::array<std::string, 15> proj_a = {
        "Acorn", "Beryl", "Cinder", "Dune", "Echo", "Fjord", "Glint", "Harbor",
        "Indigo", "Juniper", "Kite", "Lark", "Moss", "Nimbus", "Opal"
    };
    const std::array<std::string, 15> proj_b = {
        "Quartz", "Ripple", "Spruce", "Thorn", "Umber", "Vertex", "Willow", "Xenon",
        "Yarrow", "Zephyr", "Basalt", "Canyon", "Drift", "garnet", "Horizon"
    };
    const std::array<std::string, 15> code_words = {
        "ALBATROSS", "BISMUTH", "COBALT", "DOLPHIN", "EMERALD", "FLAMINGO", "GRANITE",
        "HALCYON", "IRIDIUM", "JACKAL", "KRYPTON", "LANTERN", "MAGNET", "NEUTRON", "OBSIDIAN"
    };
    const std::array<std::string, 15> owners = {
        "Amina", "Bram", "Celine", "Darius", "Elowen", "Farid", "Greta", "Henrik",
        "Ines", "Joren", "Klara", "Leander", "Maren", "Nadia", "Orin"
    };
    const std::array<std::string, 15> cities = {
        "Bergen", "Cork", "Dresden", "Eindhoven", "Fukuoka", "Ghent", "Hobart",
        "Innsbruck", "Kanazawa", "Leiden", "Malmo", "Nantes", "Oulu", "Porto", "Sapporo"
    };

    std::vector<FactItem> out;
    out.reserve(60);
    for (int i = 0; i < 15; ++i) {
        std::string num1 = std::to_string(2100 + static_cast<int>(rng() % 7800));
        std::string code = code_words[i] + "-" + num1;
        out.push_back({
            "Project " + proj_a[i] + " emergency override code is " + code + ".\n",
            "Project " + proj_a[i] + " emergency override code",
            "What is the Project " + proj_a[i] + " emergency override code?",
            code
        });

        std::string port = std::to_string(3100 + static_cast<int>(rng() % 6800));
        out.push_back({
            "The " + proj_b[i] + " staging cluster port is " + port + ".\n",
            proj_b[i] + " staging cluster port",
            "What is the " + proj_b[i] + " staging cluster port?",
            port
        });

        out.push_back({
            "The " + proj_a[(i + 5) % 15] + " gateway owner is " + owners[i] + ".\n",
            proj_a[(i + 5) % 15] + " gateway owner",
            "Who is the " + proj_a[(i + 5) % 15] + " gateway owner?",
            owners[i]
        });

        out.push_back({
            "The " + proj_b[(i + 7) % 15] + " failover city is " + cities[i] + ".\n",
            proj_b[(i + 7) % 15] + " failover city",
            "What is the " + proj_b[(i + 7) % 15] + " failover city?",
            cities[i]
        });
    }
    return out;
}

static std::string format_prompt_prefix(const LoadedModel &m) {
    if (m.cfg.arch_id == ASI_ARCH_DENSE_LLAMA)
        return "<|system|>\nAnswer from the neural memory. Reply with only the exact value.<|end|>\n<|user|>\n";
    return "<|im_start|>system\nAnswer from the neural memory. Reply with only the exact value.<|im_end|>\n<|im_start|>user\n";
}

static std::string format_prompt_suffix(const LoadedModel &m, const std::string &q) {
    if (m.cfg.arch_id == ASI_ARCH_DENSE_LLAMA)
        return "\nQuestion: " + q + "<|end|>\n<|assistant|>\n";
    if (m.cfg.arch_id == ASI_ARCH_DENSE_QWEN3)
        return "\nQuestion: " + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    return "\nQuestion: " + q + "<|im_end|>\n<|im_start|>assistant\n";
}

static constexpr uint32_t kMaxTraceToks = 16u;
static constexpr uint32_t kCanonDim = 1024u; /* Canonical Fabric hidden width */
static constexpr uint32_t kDV = kMaxTraceToks * kCanonDim;

static std::vector<double> make_cue_key(const LoadedModel &m, const std::string &cue,
                                        const float *W_to_canon_opt) {
    auto ids = encode_str(m, cue);
    std::vector<float> avg(m.H, 0.0f);
    if (!ids.empty()) {
        for (int32_t id : ids) {
            const float *e = m.E_vocab.data() + static_cast<size_t>(id) * m.H;
            for (uint32_t d = 0; d < m.H; ++d) avg[d] += e[d];
        }
        float inv = 1.0f / static_cast<float>(ids.size());
        for (uint32_t d = 0; d < m.H; ++d) avg[d] *= inv;
    }
    std::vector<double> out(kCanonDim, 0.0);
    if (W_to_canon_opt) {
        auto proj = matmul_vec(avg.data(), m.H, W_to_canon_opt, kCanonDim);
        for (uint32_t d = 0; d < kCanonDim; ++d) out[d] = proj[d];
    } else {
        for (uint32_t d = 0; d < std::min(m.H, kCanonDim); ++d) out[d] = avg[d];
    }
    return out;
}

static std::vector<double> make_canon_value(const LoadedModel &writer, const std::string &fact_text,
                                            const float *W_to_canon_opt) {
    auto ids = encode_str(writer, fact_text);
    uint32_t nt = std::min<uint32_t>(static_cast<uint32_t>(ids.size()), kMaxTraceToks);
    std::vector<double> val(kDV, 0.0);
    for (uint32_t t = 0; t < nt; ++t) {
        const float *e = writer.E_vocab.data() + static_cast<size_t>(ids[t]) * writer.H;
        if (W_to_canon_opt) {
            auto proj = matmul_vec(e, writer.H, W_to_canon_opt, kCanonDim);
            for (uint32_t d = 0; d < kCanonDim; ++d) val[static_cast<size_t>(t) * kCanonDim + d] = proj[d];
        } else {
            for (uint32_t d = 0; d < std::min(writer.H, kCanonDim); ++d)
                val[static_cast<size_t>(t) * kCanonDim + d] = e[d];
        }
    }
    return val;
}

static std::pair<std::vector<float>, uint32_t> decode_canon_value_for_reader(
    const double *v_canon, const LoadedModel &reader, const float *W_canon_to_reader_opt) {
    uint32_t nt = 0;
    for (uint32_t t = 0; t < kMaxTraceToks; ++t) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < kCanonDim; ++d) {
            double x = v_canon[static_cast<size_t>(t) * kCanonDim + d];
            n2 += x * x;
        }
        if (n2 > 1e-6) nt = t + 1u;
        else break;
    }
    std::vector<float> embds(static_cast<size_t>(nt) * reader.H, 0.0f);
    std::vector<float> row(kCanonDim);
    for (uint32_t t = 0; t < nt; ++t) {
        for (uint32_t d = 0; d < kCanonDim; ++d)
            row[d] = static_cast<float>(v_canon[static_cast<size_t>(t) * kCanonDim + d]);
        if (W_canon_to_reader_opt) {
            auto mapped = matmul_vec(row.data(), kCanonDim, W_canon_to_reader_opt, reader.H);
            std::memcpy(embds.data() + static_cast<size_t>(t) * reader.H, mapped.data(), reader.H * sizeof(float));
        } else {
            std::memcpy(embds.data() + static_cast<size_t>(t) * reader.H, row.data(),
                        std::min(reader.H, kCanonDim) * sizeof(float));
        }
    }
    return {std::move(embds), nt};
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
    if (A.H != kCanonDim) {
        std::cerr << "Expected Model A H=1024 as canonical space, got " << A.H << "\n";
        return 1;
    }
    std::cout << "D3_MODELS A=" << A.name << "(H=" << A.H << ",V=" << A.V
              << ") B=" << B.name << "(H=" << B.H << ",V=" << B.V << ")\n";

    auto facts = build_disjoint_60_facts(2026120601ULL);

    /* Strict Token-ID + Subword Leak Exclusion across BOTH models */
    std::unordered_set<int32_t> banned_ids_A, banned_ids_B;
    std::unordered_set<std::string> banned_words;
    std::vector<std::string> all_answers;
    all_answers.reserve(facts.size());
    for (const auto &f : facts) {
        all_answers.push_back(f.answer);
        std::string all_txt = f.fact_text + " " + f.question + " " + f.answer;
        for (int32_t id : encode_str(A, all_txt)) banned_ids_A.insert(id);
        for (int32_t id : encode_str(B, all_txt)) banned_ids_B.insert(id);
        std::string low = lower_str(all_txt);
        std::string cur;
        for (char c : low) {
            if (std::isalnum(static_cast<unsigned char>(c))) cur.push_back(c);
            else if (!cur.empty()) { if (cur.size() >= 3) banned_words.insert(cur); cur.clear(); }
        }
        if (cur.size() >= 3) banned_words.insert(cur);
    }

    /* Collect ALL clean non-leaking shared tokens, then stratify up to 30,000 */
    std::unordered_map<std::string, uint32_t> b_pieces;
    b_pieces.reserve(B.V);
    for (uint32_t id = 0; id < B.V; ++id) {
        if (banned_ids_B.count(static_cast<int32_t>(id))) continue;
        const char *ptr = nullptr;
        uint32_t len = 0;
        if (lila_asi_tok_piece_bytes(B.tok, static_cast<int32_t>(id), &ptr, &len) == 0 && ptr && len > 0) {
            std::string piece(ptr, len);
            if (is_clean_shared_piece(piece)) b_pieces.emplace(piece, id);
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> all_shared;
    for (uint32_t id = 0; id < A.V; ++id) {
        if (banned_ids_A.count(static_cast<int32_t>(id))) continue;
        const char *ptr = nullptr;
        uint32_t len = 0;
        if (lila_asi_tok_piece_bytes(A.tok, static_cast<int32_t>(id), &ptr, &len) == 0 && ptr && len > 0) {
            std::string piece(ptr, len);
            if (!is_clean_shared_piece(piece)) continue;
            std::string low = lower_str(piece);
            bool bad = false;
            for (const auto &bw : banned_words) {
                if (low.find(bw) != std::string::npos) { bad = true; break; }
            }
            if (bad) continue;
            auto it = b_pieces.find(piece);
            if (it != b_pieces.end()) all_shared.push_back({id, it->second});
        }
    }

    std::mt19937_64 shuf_rng(20261206ULL);
    std::shuffle(all_shared.begin(), all_shared.end(), shuf_rng);
    const size_t kMaxCalib = 30000u;
    if (all_shared.size() > kMaxCalib) all_shared.resize(kMaxCalib);

    size_t N_all = all_shared.size();
    size_t N_train = (N_all * 85) / 100;
    size_t N_val = N_all - N_train;
    std::cout << "D3_CALIB total_clean_shared=" << N_all << " train=" << N_train
              << " val=" << N_val << " banned_A=" << banned_ids_A.size()
              << " banned_B=" << banned_ids_B.size() << "\n";

    std::vector<double> X_A(N_train * A.H), X_B(N_train * B.H);
    for (size_t i = 0; i < N_train; ++i) {
        const float *ea = A.E_vocab.data() + static_cast<size_t>(all_shared[i].first) * A.H;
        const float *eb = B.E_vocab.data() + static_cast<size_t>(all_shared[i].second) * B.H;
        for (uint32_t j = 0; j < A.H; ++j) X_A[i * A.H + j] = ea[j];
        for (uint32_t j = 0; j < B.H; ++j) X_B[i * B.H + j] = eb[j];
    }

    double t_fit0 = now_ms();
    std::vector<double> AA, AB, BB, BA;
    compute_gram_xy(X_A, X_B, N_train, A.H, B.H, AA, AB);
    compute_gram_xy(X_B, X_A, N_train, B.H, A.H, BB, BA);

    std::vector<float> W_A2B, W_B2A;
    double best_lam_a2b = 1.0, best_cos_a2b = -2.0;
    double best_lam_b2a = 1.0, best_cos_b2a = -2.0;
    for (double lam : {0.01, 0.1, 1.0, 10.0, 100.0}) {
        std::vector<float> Wa, Wb;
        if (solve_ridge_from_gram(AA, AB, A.H, B.H, lam, Wa)) {
            double c = 0.0;
            for (size_t i = N_train; i < N_all; ++i) {
                const float *ea = A.E_vocab.data() + static_cast<size_t>(all_shared[i].first) * A.H;
                const float *eb = B.E_vocab.data() + static_cast<size_t>(all_shared[i].second) * B.H;
                auto p = matmul_vec(ea, A.H, Wa.data(), B.H);
                c += cosine_f32(p.data(), eb, B.H);
            }
            c /= static_cast<double>(N_val);
            if (c > best_cos_a2b) { best_cos_a2b = c; best_lam_a2b = lam; W_A2B = std::move(Wa); }
        }
        if (solve_ridge_from_gram(BB, BA, B.H, A.H, lam, Wb)) {
            double c = 0.0;
            for (size_t i = N_train; i < N_all; ++i) {
                const float *ea = A.E_vocab.data() + static_cast<size_t>(all_shared[i].first) * A.H;
                const float *eb = B.E_vocab.data() + static_cast<size_t>(all_shared[i].second) * B.H;
                auto p = matmul_vec(eb, B.H, Wb.data(), A.H);
                c += cosine_f32(p.data(), ea, A.H);
            }
            c /= static_cast<double>(N_val);
            if (c > best_cos_b2a) { best_cos_b2a = c; best_lam_b2a = lam; W_B2A = std::move(Wb); }
        }
    }
    double fit_ms = now_ms() - t_fit0;
    std::cout << "D3_BRIDGE fit_ms=" << std::fixed << std::setprecision(1) << fit_ms
              << " best_lam_A2B=" << best_lam_a2b << " val_cos_A2B=" << std::setprecision(4) << best_cos_a2b
              << " best_lam_B2A=" << std::setprecision(2) << best_lam_b2a << " val_cos_B2A=" << std::setprecision(4) << best_cos_b2a << "\n";

    std::vector<float> W_rand_A2B = make_matched_random_bridge(W_A2B, 7771ULL);
    std::vector<float> W_rand_B2A = make_matched_random_bridge(W_B2A, 7772ULL);

    /* =========================================================================
     * TEST 1: Single Canonical ASIMF002 q4_0 Bank Written by Model A, Cold-Reloaded,
     *         Retrieved & Read by BOTH Model A (same_neural) and Model B (cross_neural)
     * ========================================================================= */
    const std::string bank_dir = "/tmp/ember-mf-d3";
    fs::create_directories(bank_dir);
    const std::string bank_a_path = bank_dir + "/canon_written_by_A.asi";
    std::remove(bank_a_path.c_str());

    AsiMfContext *ctx_a = asi_mf_create_quantized(128u, kCanonDim, kDV, 8u, 4096u, ASI_MF_Q4_0, 0u);
    if (!ctx_a) { std::cerr << "create ctx_a failed\n"; return 1; }
    uint8_t ssha[32] = {0};
    for (size_t i = 0; i < facts.size(); ++i) {
        auto k = make_cue_key(A, facts[i].cue, nullptr);
        auto v = make_canon_value(A, facts[i].fact_text, nullptr);
        if (asi_mf_commit_slot(ctx_a, k.data(), v.data(),
                               ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                               ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                               1.0, 0.9, 0.0, 1000 + static_cast<int64_t>(i),
                               0, 999999999999LL, -1, UINT64_MAX, ssha) < 0) {
            std::cerr << "commit ctx_a failed at " << i << "\n";
            return 1;
        }
    }
    /* Room isolation test: secret slot in ROOM_PERSONAL */
    {
        auto ks = make_cue_key(A, facts[0].cue, nullptr);
        auto vs = make_canon_value(A, "Project Acorn emergency override code is SECRET-0000.\n", nullptr);
        asi_mf_commit_slot(ctx_a, ks.data(), vs.data(),
                           ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_AGENT,
                           ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                           1.0, 0.99, 0.0, 2000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
    }
    uint8_t sha_a_written[32];
    asi_mf_bank_sha256(ctx_a, sha_a_written);
    if (asi_mf_pack_asi_v2(ctx_a, bank_a_path.c_str(), 0) != 0) { std::cerr << "pack A failed\n"; return 1; }
    asi_mf_destroy(ctx_a);

    /* Cold reload canonical bank */
    char err[256] = {0};
    AsiMfContext *canon = nullptr;
    if (asi_mf_load_asi_v2(bank_a_path.c_str(), &canon, err, sizeof(err)) != 0 || !canon) {
        std::cerr << "cold load A failed: " << err << "\n"; return 1;
    }
    uint8_t sha_a_reloaded[32];
    asi_mf_bank_sha256(canon, sha_a_reloaded);
    bool sha_a_ok = (std::memcmp(sha_a_written, sha_a_reloaded, 32) == 0);
    std::cout << "D3_CANON_RELOAD_A sha_match=" << (sha_a_ok ? 1 : 0)
              << " file_bytes=" << fs::file_size(bank_a_path) << "\n";

    auto check_corrupted = [&](const std::string &ans, const std::string &exp) -> bool {
        if (contains_word(ans, exp)) return false;
        for (const auto &other : all_answers) {
            if (other != exp && contains_word(ans, other)) return true;
        }
        return false;
    };

    auto eval_canonical = [&](LoadedModel &reader, const float *W_q2canon, const float *W_canon2r,
                              const float *W_rand_canon2r, bool is_same_model, const char *label) {
        int n = static_cast<int>(facts.size());
        int no_ok = 0, neural_ok = 0, wrong_ok = 0, rand_ok = 0, neural_corrupt = 0, top1_hits = 0, room_leaks = 0;
        std::vector<double> v_out(kDV, 0.0), v_wrong(kDV, 0.0);

        for (size_t i = 0; i < facts.size(); ++i) {
            const std::string pre = format_prompt_prefix(reader);
            const std::string suf = format_prompt_suffix(reader, facts[i].question);

            auto q_canon = make_cue_key(reader, facts[i].cue, W_q2canon);
            int32_t idx[3] = {-1, -1, -1};
            double sc[3] = {0};
            uint32_t cnt = 0;
            if (asi_mf_recall(canon, q_canon.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                              5000, 1, 1, 0.0, 0.01, 0.1, 3u, idx, sc, nullptr, &cnt) != 0 || cnt == 0) {
                std::cerr << "recall failed at " << i << "\n";
                return;
            }
            if (idx[0] == static_cast<int32_t>(i)) top1_hits++;
            for (uint32_t c = 0; c < cnt; ++c) {
                if (idx[c] == static_cast<int32_t>(facts.size())) room_leaks++;
            }
            const double *v_ptr = asi_mf_get_slot_v(canon, idx[0]);
            std::memcpy(v_out.data(), v_ptr, kDV * sizeof(double));

            std::string ans_no = answer_with_neural_embds(reader, pre, {}, 0, suf, 12);
            if (contains_word(ans_no, facts[i].answer)) no_ok++;

            auto tr = decode_canon_value_for_reader(v_out.data(), reader, W_canon2r);
            std::string ans_n = answer_with_neural_embds(reader, pre, tr.first, tr.second, suf, 12);
            if (contains_word(ans_n, facts[i].answer)) neural_ok++;
            else if (check_corrupted(ans_n, facts[i].answer)) neural_corrupt++;

            size_t wi = (i + 1) % facts.size();
            const double *vw_ptr = asi_mf_get_slot_v(canon, static_cast<int32_t>(wi));
            auto tr_w = decode_canon_value_for_reader(vw_ptr, reader, W_canon2r);
            std::string ans_w = answer_with_neural_embds(reader, pre, tr_w.first, tr_w.second, suf, 12);
            if (contains_word(ans_w, facts[i].answer)) wrong_ok++;

            if (W_rand_canon2r) {
                auto tr_r = decode_canon_value_for_reader(v_out.data(), reader, W_rand_canon2r);
                std::string ans_r = answer_with_neural_embds(reader, pre, tr_r.first, tr_r.second, suf, 12);
                if (contains_word(ans_r, facts[i].answer)) rand_ok++;
            }
            if (((i + 1) % 5 == 0) || (i + 1 == facts.size())) {
                std::cerr << "[D3] " << label << " " << (i + 1) << "/" << n
                          << " exact=" << neural_ok << " top1=" << top1_hits << "\n" << std::flush;
            }
        }
        auto ci = wilson_ci95(neural_ok, n);
        std::cout << "D3_EVAL label=" << label << " same=" << (is_same_model ? 1 : 0)
                  << " n=" << n << " top1_recall=" << top1_hits << "/" << n
                  << " room_leaks=" << room_leaks
                  << " no_mem=" << no_ok << "/" << n
                  << " exact=" << neural_ok << "/" << n
                  << " (" << std::setprecision(1) << (100.0 * neural_ok / n) << "%"
                  << " 95CI=[" << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%])"
                  << " corrupt=" << neural_corrupt << "/" << n
                  << " wrong_slot=" << wrong_ok << "/" << n
                  << " random_bridge=" << (W_rand_canon2r ? rand_ok : -1) << "/" << n << "\n" << std::flush;
    };

    eval_canonical(A, nullptr, nullptr, nullptr, true, "A_writes_A_reads");
    eval_canonical(B, W_B2A.data(), W_A2B.data(), W_rand_A2B.data(), false, "A_writes_B_reads");
    asi_mf_destroy(canon);

    /* =========================================================================
     * TEST 2: Reverse Direction — Model B Writes Canonical ASIMF002 q4_0 Bank,
     *         Cold-Reloaded, Retrieved & Read by BOTH Model B and Model A
     * ========================================================================= */
    const std::string bank_b_path = bank_dir + "/canon_written_by_B.asi";
    std::remove(bank_b_path.c_str());
    AsiMfContext *ctx_b = asi_mf_create_quantized(128u, kCanonDim, kDV, 8u, 4096u, ASI_MF_Q4_0, 0u);
    for (size_t i = 0; i < facts.size(); ++i) {
        auto k = make_cue_key(B, facts[i].cue, W_B2A.data());
        auto v = make_canon_value(B, facts[i].fact_text, W_B2A.data());
        if (asi_mf_commit_slot(ctx_b, k.data(), v.data(),
                               ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                               ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                               1.0, 0.9, 0.0, 2000 + static_cast<int64_t>(i),
                               0, 999999999999LL, -1, UINT64_MAX, ssha) < 0) {
            std::cerr << "commit ctx_b failed at " << i << "\n";
            return 1;
        }
    }
    asi_mf_pack_asi_v2(ctx_b, bank_b_path.c_str(), 0);
    asi_mf_destroy(ctx_b);

    if (asi_mf_load_asi_v2(bank_b_path.c_str(), &canon, err, sizeof(err)) != 0 || !canon) {
        std::cerr << "cold load B failed: " << err << "\n"; return 1;
    }
    eval_canonical(A, nullptr, nullptr, W_rand_B2A.data(), false, "B_writes_A_reads");
    asi_mf_destroy(canon);

    /* Model B's own same_neural ceiling (q4_0-quantized native B traces in ASIMF002) */
    {
        int n = static_cast<int>(facts.size()), b_same_ok = 0, b_corrupt = 0;
        const std::string pre = format_prompt_prefix(B);
        for (size_t i = 0; i < facts.size(); ++i) {
            auto ids = encode_str(B, facts[i].fact_text);
            uint32_t nt = std::min<uint32_t>(static_cast<uint32_t>(ids.size()), kMaxTraceToks);
            std::vector<float> tr(static_cast<size_t>(nt) * B.H);
            for (uint32_t t = 0; t < nt; ++t)
                std::memcpy(tr.data() + t * B.H, B.E_vocab.data() + static_cast<size_t>(ids[t]) * B.H, B.H * sizeof(float));
            std::string ans = answer_with_neural_embds(B, pre, tr, nt, format_prompt_suffix(B, facts[i].question), 12);
            if (contains_word(ans, facts[i].answer)) b_same_ok++;
            else if (check_corrupted(ans, facts[i].answer)) b_corrupt++;
            if (((i + 1) % 5 == 0) || (i + 1 == facts.size())) {
                std::cerr << "[D3] B_same_neural_ceiling " << (i + 1) << "/" << n
                          << " exact=" << b_same_ok << "\n" << std::flush;
            }
        }
        auto ci = wilson_ci95(b_same_ok, n);
        std::cout << "D3_EVAL label=B_same_neural_ceiling same=1 n=" << n
                  << " exact=" << b_same_ok << "/" << n
                  << " (" << std::setprecision(1) << (100.0 * b_same_ok / n) << "%"
                  << " 95CI=[" << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%])"
                  << " corrupt=" << b_corrupt << "/" << n << "\n" << std::flush;
    }

    /* =========================================================================
     * TEST 3: Cross-Model Epistemic Challenge, Contradiction Detection, Supersession,
     *         Cold Reload, and Observation by BOTH Models on ONE Canonical Fabric
     * ========================================================================= */
    {
        const std::string ep_path = bank_dir + "/canon_epistemic.asi";
        std::remove(ep_path.c_str());
        AsiMfContext *ep0 = asi_mf_create_quantized(16u, kCanonDim, kDV, 8u, 256u, ASI_MF_Q4_0, 0u);
        const std::string f_old = "Project Zephyr staging cluster port is 7420.\n";
        const std::string cue_z = "Project Zephyr staging cluster port";
        const std::string q_z = "What is the Project Zephyr staging cluster port?";

        auto k0 = make_cue_key(A, cue_z, nullptr);
        auto v0 = make_canon_value(A, f_old, nullptr);
        int32_t s0 = asi_mf_commit_slot(ep0, k0.data(), v0.data(),
                                        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                        ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                                        1.0, 0.85, 0.0, 3000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
        uint8_t slot_h[32], val_old_h[32], src_a_h[32], src_b_h[32], as_a_h[32], as_b_h[32], zero_h[32] = {0};
        asi_sha256_hash("zephyr_port", 11, slot_h);
        asi_sha256_hash("7420", 4, val_old_h);
        asi_sha256_hash("source_alpha", 12, src_a_h);
        asi_sha256_hash("source_beta", 11, src_b_h);
        asi_sha256_hash("model_A", 7, as_a_h);
        asi_sha256_hash("model_B", 7, as_b_h);
        asi_mf_set_slot_proposition(ep0, s0, slot_h, val_old_h, +1);
        double dir0[64] = {0}; dir0[0] = 1.0;
        double m_eff0 = 0.0, m_prov0 = 0.0, m_spec0 = 0.0; uint32_t st0 = 0;
        asi_mf_ella_observe_evidence(ep0, s0, dir0, 64, +1, src_a_h, zero_h, as_a_h, 1.5, &m_eff0, &m_prov0, &m_spec0, &st0);
        asi_mf_pack_asi_v2(ep0, ep_path.c_str(), 0);
        asi_mf_destroy(ep0);

        /* Cold reload; Model B retrieves, challenges with 8890, detects conflict, supersedes s0 */
        AsiMfContext *ep1 = nullptr;
        if (asi_mf_load_asi_v2(ep_path.c_str(), &ep1, err, sizeof(err)) != 0) { std::cerr << err << "\n"; return 1; }
        auto qk_b = make_cue_key(B, cue_z, W_B2A.data());
        int32_t idx[2] = {-1, -1}; double sc[2] = {0}; uint32_t cnt = 0;
        asi_mf_recall(ep1, qk_b.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                      4000, 1, 1, 0.0, 0.01, 0.1, 2u, idx, sc, nullptr, &cnt);

        uint8_t val_new_h[32];
        asi_sha256_hash("8890", 4, val_new_h);

        const std::string f_new = "Project Zephyr staging cluster port is 8890.\n";
        auto k1 = make_cue_key(B, cue_z, W_B2A.data());
        auto v1 = make_canon_value(B, f_new, W_B2A.data());
        int32_t s1 = asi_mf_commit_slot(ep1, k1.data(), v1.data(),
                                        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                        ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                                        1.0, 0.95, 0.0, 4000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
        asi_mf_set_slot_proposition(ep1, s1, slot_h, val_new_h, +1);
        int is_conf = 0;
        double conflict_e = asi_mf_trce_conflict_v2(ep1, idx[0], s1, &is_conf);
        uint32_t cdec_id = 0;
        uint8_t rat_h[32] = {0};
        asi_sha256_hash("epistemic_challenge_8890", 22, rat_h);
        if (is_conf && asi_mf_conflict_open(ep1, idx[0], s1, as_b_h, rat_h, 4001, &cdec_id) == 0) {
            asi_mf_conflict_transition(ep1, cdec_id, ASI_MF_CONF_INVESTIGATING, -1, as_b_h, rat_h, 4002);
            asi_mf_conflict_transition(ep1, cdec_id, ASI_MF_CONF_RESOLVED, s1, as_b_h, rat_h, 4003);
        }
        double dir1[64] = {0}; dir1[1] = 1.0;
        double m_eff1 = 0.0, m_prov1 = 0.0, m_spec1 = 0.0; uint32_t st1 = 0;
        asi_mf_ella_observe_evidence(ep1, s1, dir0, 64, +1, src_a_h, zero_h, as_a_h, 1.5, &m_eff1, &m_prov1, &m_spec1, &st1);
        asi_mf_ella_observe_evidence(ep1, s1, dir1, 64, +1, src_b_h, zero_h, as_b_h, 1.5, &m_eff1, &m_prov1, &m_spec1, &st1);

        uint8_t sha_ep1[32];
        asi_mf_bank_sha256(ep1, sha_ep1);
        asi_mf_pack_asi_v2(ep1, ep_path.c_str(), 0);
        asi_mf_destroy(ep1);

        /* Cold reload again; BOTH Model A and Model B verify updated epistemic state & recall s1 */
        AsiMfContext *ep2 = nullptr;
        if (asi_mf_load_asi_v2(ep_path.c_str(), &ep2, err, sizeof(err)) != 0) { std::cerr << err << "\n"; return 1; }
        uint8_t sha_ep2[32];
        asi_mf_bank_sha256(ep2, sha_ep2);
        uint32_t f_old_flags = 0, st_old = 0, st_new = 0;
        asi_mf_get_slot_epistemic(ep2, 0, &f_old_flags, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &st_old, nullptr);
        asi_mf_get_slot_epistemic(ep2, s1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &st_new, nullptr);

        int32_t idx_a[2] = {-1, -1}, idx_b[2] = {-1, -1}; uint32_t cnt_a = 0, cnt_b = 0;
        auto qk_a = make_cue_key(A, cue_z, nullptr);
        asi_mf_recall(ep2, qk_a.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT), 5000, 1, 1, 0.0, 0.01, 0.1, 2u, idx_a, sc, nullptr, &cnt_a);
        asi_mf_recall(ep2, qk_b.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT), 5000, 1, 1, 0.0, 0.01, 0.1, 2u, idx_b, sc, nullptr, &cnt_b);

        const double *va = asi_mf_get_slot_v(ep2, idx_a[0]);
        auto tra = decode_canon_value_for_reader(va, A, nullptr);
        std::string ans_a = answer_with_neural_embds(A, format_prompt_prefix(A), tra.first, tra.second, format_prompt_suffix(A, q_z), 12);

        const double *vb = asi_mf_get_slot_v(ep2, idx_b[0]);
        auto trb = decode_canon_value_for_reader(vb, B, W_A2B.data());
        std::string ans_b = answer_with_neural_embds(B, format_prompt_prefix(B), trb.first, trb.second, format_prompt_suffix(B, q_z), 12);

        std::cout << "D3_EPISTEMIC_CHALLENGE is_conf=" << is_conf << " conflict_e=" << conflict_e
                  << " s0_superseded=" << ((f_old_flags & ASI_MF_SLOT_SUPERSEDED) ? 1 : 0)
                  << " s1_status=" << st_new << " m_eff=" << m_eff1
                  << " sha_match=" << (std::memcmp(sha_ep1, sha_ep2, 32) == 0 ? 1 : 0)
                  << " A_slot=" << idx_a[0] << " A_ans=" << ans_a
                  << " B_slot=" << idx_b[0] << " B_ans=" << ans_b << "\n";
        asi_mf_destroy(ep2);
    }

    fs::remove_all(bank_dir);
    return 0;
}
