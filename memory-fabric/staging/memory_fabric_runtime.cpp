/* Native C++20 Control-Plane & Indexing Runtime for Memory Fabric.
 * Replaces Python loops for deterministic SHA-256 text embedding, BM25 lexical
 * indexing + rare-token rescue, recursive symlink-free byte quotas + POSIX fsync
 * WAL commit/recovery, ACL gates, and ephemeral non-WAL Lobby queues.
 */

#include "memory_fabric_runtime.h"
#include "sha256_hash.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

static std::string make_uuid_v4() {
    thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }());
    uint64_t a = rng();
    uint64_t b = rng();
    a = (a & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    b = (b & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    char buf[40];
    std::snprintf(
        buf, sizeof(buf),
        "%08x-%04x-%04x-%04x-%012llx",
        static_cast<uint32_t>(a >> 32),
        static_cast<uint32_t>((a >> 16) & 0xFFFFU),
        static_cast<uint32_t>(a & 0xFFFFU),
        static_cast<uint32_t>((b >> 48) & 0xFFFFU),
        static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFULL)
    );
    return std::string(buf);
}

static std::string json_escape(const char *s) {
    if (!s) return "\"\"";
    std::string out = "\"";
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        unsigned char c = *p;
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "\\u%04x", c);
            out += hex;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

static bool extract_json_string_field(const std::string &line, const char *key, std::string &out_val) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != ':') return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != '"') return false;
    ++pos;
    std::string res;
    while (pos < line.size()) {
        char c = line[pos++];
        if (c == '"') {
            out_val = std::move(res);
            return true;
        }
        if (c == '\\' && pos < line.size()) {
            char esc = line[pos++];
            if (esc == 'n') res.push_back('\n');
            else if (esc == 'r') res.push_back('\r');
            else if (esc == 't') res.push_back('\t');
            else res.push_back(esc);
        } else {
            res.push_back(c);
        }
    }
    return false;
}

static bool extract_json_object_field(const std::string &line, const char *key, std::string &out_obj) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != ':') return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != '{') return false;
    size_t start = pos;
    int depth = 0;
    bool in_str = false;
    while (pos < line.size()) {
        char c = line[pos++];
        if (in_str) {
            if (c == '\\' && pos < line.size()) { ++pos; }
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) {
                    out_obj = line.substr(start, pos - start);
                    return true;
                }
            }
        }
    }
    return false;
}

static bool extract_int64_field(const std::string &line, const char *key, int64_t &out_val) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && line[pos] != ':') ++pos;
    if (pos >= line.size()) return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size()) return false;
    char *endptr = nullptr;
    long long v = std::strtoll(line.c_str() + pos, &endptr, 10);
    if (endptr == line.c_str() + pos) return false;
    out_val = static_cast<int64_t>(v);
    return true;
}

static bool is_valid_wal_json_line(const std::string &line) {
    if (line.size() < 2 || line.front() != '{' || line.back() != '}') return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_str) {
            if (c == '\\') {
                if (i + 1 >= line.size()) return false;
                ++i;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth < 0) return false;
            }
        }
    }
    return !in_str && depth == 0;
}

static int write_all_fsync(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) return -1;
    return 0;
}

static std::vector<std::string> tokenize_alnum(const char *text, bool allow_underscore, size_t min_len) {
    std::vector<std::string> out;
    if (!text) return out;
    std::string cur;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(text); *p; ++p) {
        unsigned char c = *p;
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || (allow_underscore && c == '_');
        if (ok) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            if (cur.size() >= min_len) out.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (cur.size() >= min_len) out.push_back(std::move(cur));
    return out;
}

static bool is_rare_identifier(const std::string &tok, size_t df) {
    if (tok.size() < 4 || df > 3) return false;
    bool has_a = false, has_d = false;
    for (unsigned char c : tok) {
        if (c >= 'a' && c <= 'z') has_a = true;
        else if (c >= '0' && c <= '9') has_d = true;
    }
    return has_a && has_d;
}

} // namespace

struct MfBm25Handle {
    double k1;
    double b;
    std::unordered_map<std::string, std::unordered_map<int32_t, int32_t>> postings;
    std::unordered_map<int32_t, int32_t> doc_lengths;
    int64_t total_length = 0;
    std::mutex mu;
};

struct MfWalHandle {
    bool has_root = false;
    fs::path root;
    fs::path wal_path;
    int64_t max_record_bytes = 0;
    int64_t max_total_bytes = 0;
    std::mutex mu;
};

struct MfAclHandle {
    std::unordered_map<std::string, std::unordered_map<std::string, uint32_t>> rules;
    std::mutex mu;
};

struct LobbyEntry {
    int32_t seq;
    std::string room;
    std::string agent_id;
    std::string message;
};

struct MfLobbyHandle {
    std::unordered_map<std::string, std::vector<LobbyEntry>> queues;
    std::mutex mu;
};

extern "C" {

int mf_cpp_deterministic_embed(const char *text, uint32_t dim, double *out_vec) {
    if (!out_vec || dim == 0) return -1;
    std::fill(out_vec, out_vec + dim, 0.0);
    auto tokens = tokenize_alnum(text, true, 1);
    if (tokens.empty()) {
        out_vec[0] = 1.0;
        return 0;
    }
    uint8_t dig[32];
    for (const auto &tok : tokens) {
        asi_sha256_hash(tok.data(), tok.size(), dig);
        uint32_t raw_idx = static_cast<uint32_t>(dig[0]) |
                           (static_cast<uint32_t>(dig[1]) << 8) |
                           (static_cast<uint32_t>(dig[2]) << 16) |
                           (static_cast<uint32_t>(dig[3]) << 24);
        uint32_t idx = raw_idx % dim;
        double sgn = ((dig[4] & 1U) == 0U) ? 1.0 : -1.0;
        out_vec[idx] += sgn;
    }
    double sq = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sq += out_vec[i] * out_vec[i];
    double norm = std::sqrt(sq);
    if (norm > 1e-12) {
        double inv = 1.0 / norm;
        for (uint32_t i = 0; i < dim; ++i) out_vec[i] *= inv;
    }
    return 0;
}

MfBm25Handle *mf_cpp_bm25_create(double k1, double b) {
    auto *h = new MfBm25Handle();
    h->k1 = k1;
    h->b = b;
    return h;
}

void mf_cpp_bm25_destroy(MfBm25Handle *h) {
    delete h;
}

void mf_cpp_bm25_add_doc(MfBm25Handle *h, int32_t slot_id, const char *text, const char *tags_joined) {
    if (!h) return;
    std::string combined = text ? text : "";
    if (tags_joined && *tags_joined) {
        combined.push_back(' ');
        combined += tags_joined;
    }
    auto tokens = tokenize_alnum(combined.c_str(), false, 2);
    std::lock_guard<std::mutex> lk(h->mu);
    h->doc_lengths[slot_id] = static_cast<int32_t>(tokens.size());
    h->total_length += static_cast<int64_t>(tokens.size());
    for (const auto &tok : tokens) {
        h->postings[tok][slot_id] += 1;
    }
}

int mf_cpp_bm25_search(
    MfBm25Handle *h,
    const char *query,
    const int32_t *active_slots,
    uint32_t n_active,
    uint32_t limit,
    int32_t *out_slots,
    double *out_scores
) {
    if (!h || !query || limit == 0 || !out_slots || !out_scores) return 0;
    auto q_tokens = tokenize_alnum(query, false, 2);
    if (q_tokens.empty()) return 0;

    bool filter_active = (active_slots != nullptr && n_active > 0);
    std::unordered_set<int32_t> active_set;
    if (filter_active) {
        active_set.reserve(n_active);
        for (uint32_t i = 0; i < n_active; ++i) active_set.insert(active_slots[i]);
    }

    std::lock_guard<std::mutex> lk(h->mu);
    double n = static_cast<double>(std::max<size_t>(h->doc_lengths.size(), 1));
    double avgdl = (h->total_length > 0) ? (static_cast<double>(h->total_length) / n) : 1.0;

    std::unordered_map<int32_t, double> scores;
    std::unordered_map<int32_t, double> rare_hits;

    for (const auto &tok : q_tokens) {
        auto it = h->postings.find(tok);
        if (it == h->postings.end() || it->second.empty()) continue;
        size_t df = it->second.size();
        double idf = std::log((n - static_cast<double>(df) + 0.5) / (static_cast<double>(df) + 0.5) + 1.0);
        bool rare = is_rare_identifier(tok, df);
        for (const auto &kv : it->second) {
            int32_t sid = kv.first;
            if (filter_active && active_set.find(sid) == active_set.end()) continue;
            int32_t tf = kv.second;
            auto dlit = h->doc_lengths.find(sid);
            double dl = (dlit != h->doc_lengths.end()) ? static_cast<double>(dlit->second) : 1.0;
            double denom = static_cast<double>(tf) + h->k1 * (1.0 - h->b + h->b * (dl / avgdl));
            double tf_f = static_cast<double>(tf);
            scores[sid] += idf * (tf_f * (h->k1 + 1.0) / std::max(denom, 1e-12));
            if (rare) {
                rare_hits[sid] += 1.0 + idf;
            }
        }
    }

    std::vector<std::pair<int32_t, double>> merged;
    merged.reserve(scores.size());
    for (const auto &kv : scores) {
        double r_bonus = 0.0;
        auto rit = rare_hits.find(kv.first);
        if (rit != rare_hits.end()) r_bonus = rit->second;
        merged.emplace_back(kv.first, kv.second + r_bonus);
    }
    std::sort(merged.begin(), merged.end(), [](const auto &a, const auto &b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    int count = static_cast<int>(std::min<size_t>(merged.size(), limit));
    for (int i = 0; i < count; ++i) {
        out_slots[i] = merged[i].first;
        out_scores[i] = merged[i].second;
    }
    return count;
}

MfWalHandle *mf_cpp_wal_create(
    const char *store_dir,
    int64_t max_record_bytes,
    int64_t max_total_bytes,
    int *out_err
) {
    if (out_err) *out_err = 0;
    auto *h = new MfWalHandle();
    h->max_record_bytes = max_record_bytes;
    h->max_total_bytes = max_total_bytes;

    if (store_dir && *store_dir) {
        h->has_root = true;
        h->root = fs::path(store_dir);
        std::error_code ec;
        fs::create_directories(h->root / "records", ec);
        fs::create_directories(h->root / "meta", ec);
        h->wal_path = h->root / "wal.jsonl";
        fs::path pol_path = h->root / "meta" / "storage-limits.json";
        if (fs::exists(pol_path, ec)) {
            std::ifstream pf(pol_path);
            std::string ptxt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            int64_t persisted = 0;
            extract_int64_field(ptxt, "max_total_bytes", persisted);
            if (h->max_total_bytes > 0 && persisted > 0 && h->max_total_bytes != persisted) {
                if (out_err) *out_err = -7;
                delete h;
                return nullptr;
            }
            if (h->max_total_bytes == 0 && persisted > 0) {
                h->max_total_bytes = persisted;
            }
        } else if (h->max_total_bytes > 0) {
            std::ofstream pf(pol_path);
            pf << "{\"max_total_bytes\":" << h->max_total_bytes << "}";
        }
    }
    return h;
}

void mf_cpp_wal_destroy(MfWalHandle *h) {
    delete h;
}

static int64_t usage_bytes_locked(const MfWalHandle *h) {
    if (!h->has_root) return 0;
    std::error_code ec;
    if (!fs::exists(h->root, ec)) return 0;
    int64_t total = 0;
    for (fs::recursive_directory_iterator it(h->root, fs::directory_options::none, ec), end; it != end; it.increment(ec)) {
        if (ec) return -4;
        fs::file_status st = it->symlink_status(ec);
        if (ec) return -4;
        if (fs::is_symlink(st)) return -4;
        if (fs::is_regular_file(st)) {
            total += static_cast<int64_t>(it->file_size(ec));
        }
    }
    return total;
}

int64_t mf_cpp_wal_usage_bytes(MfWalHandle *h) {
    if (!h) return 0;
    std::lock_guard<std::mutex> lk(h->mu);
    return usage_bytes_locked(h);
}

static int append_line_fsync_locked(const MfWalHandle *h, const char *raw_line, size_t len) {
    if (!h->has_root) return 0;
    int fd = ::open(h->wal_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return -1;
    int rc = write_all_fsync(fd, raw_line, len);
    ::close(fd);
    return rc;
}

int mf_cpp_wal_append_line_fsync(MfWalHandle *h, const char *raw_line, size_t len) {
    if (!h || !raw_line) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    return append_line_fsync_locked(h, raw_line, len);
}

int mf_cpp_wal_admit_and_write(
    MfWalHandle *h,
    const char *record_id,
    const char *canonical_json,
    size_t json_len,
    const char *timestamp_iso,
    int64_t *out_attempted_bytes
) {
    if (!h || !record_id || !canonical_json) return -1;
    if (out_attempted_bytes) *out_attempted_bytes = static_cast<int64_t>(json_len);
    if (h->max_record_bytes > 0 && static_cast<int64_t>(json_len) > h->max_record_bytes) {
        return -5;
    }
    if (!h->has_root) return 0;

    std::lock_guard<std::mutex> lk(h->mu);
    std::string wal_id = make_uuid_v4();
    std::string rid_esc = json_escape(record_id);
    std::string ts_esc = json_escape(timestamp_iso ? timestamp_iso : "");
    std::string wid_esc = json_escape(wal_id.c_str());

    std::string pending_line = "{\"data\":";
    pending_line.append(canonical_json, json_len);
    pending_line += ",\"operation\":\"write\",\"record_id\":" + rid_esc +
                    ",\"status\":\"PENDING\",\"timestamp\":" + ts_esc +
                    ",\"wal_id\":" + wid_esc + "}\n";

    std::string commit_line = "{\"status\":\"COMMITTED\",\"timestamp\":" + ts_esc +
                              ",\"wal_id\":" + wid_esc + "}\n";

    int64_t pending_sz = static_cast<int64_t>(pending_line.size());
    int64_t commit_reserve = static_cast<int64_t>(wid_esc.size()) + 256;
    int64_t growth = static_cast<int64_t>(json_len) + pending_sz + commit_reserve;

    if (h->max_total_bytes > 0) {
        int64_t cur = usage_bytes_locked(h);
        if (cur < 0) return static_cast<int>(cur);
        if (cur + growth > h->max_total_bytes) {
            if (out_attempted_bytes) *out_attempted_bytes = cur + growth;
            return -6;
        }
    }

    fs::path rec_path = h->root / "records" / (std::string(record_id) + ".ember");
    std::error_code ec;
    if (fs::exists(rec_path, ec)) return -8;

    if (append_line_fsync_locked(h, pending_line.data(), pending_line.size()) != 0) return -1;

    fs::path tmp_path = h->root / "records" / ("." + std::string(record_id) + "." + std::to_string(::getpid()) + ".tmp");
    int rfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (rfd < 0) return -1;
    int wrc = write_all_fsync(rfd, canonical_json, json_len);
    ::close(rfd);
    if (wrc != 0) {
        ::unlink(tmp_path.c_str());
        return -1;
    }
    if (::link(tmp_path.c_str(), rec_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return -8;
    }
    ::unlink(tmp_path.c_str());

    if (append_line_fsync_locked(h, commit_line.data(), commit_line.size()) != 0) return -1;
    return 0;
}

int mf_cpp_wal_recover_pending_json(MfWalHandle *h, char *out_buf, size_t buf_cap, size_t *out_len) {
    if (!h || !out_buf || buf_cap < 4) return -1;
    if (out_len) *out_len = 0;
    if (!h->has_root) {
        std::memcpy(out_buf, "[]", 3);
        if (out_len) *out_len = 2;
        return 0;
    }
    std::lock_guard<std::mutex> lk(h->mu);
    std::error_code ec;
    if (!fs::exists(h->wal_path, ec)) {
        std::memcpy(out_buf, "[]", 3);
        if (out_len) *out_len = 2;
        return 0;
    }

    struct PendingRec {
        std::string wal_id;
        std::string operation;
        std::string record_id;
        std::string data_json;
    };
    std::vector<std::string> pending_order;
    std::unordered_map<std::string, PendingRec> pending_map;
    std::unordered_set<std::string> committed;

    std::ifstream wf(h->wal_path, std::ios::binary);
    std::string raw_line;
    while (std::getline(wf, raw_line)) {
        while (!raw_line.empty() && (raw_line.back() == '\r' || raw_line.back() == ' ' || raw_line.back() == '\t')) {
            raw_line.pop_back();
        }
        size_t first = raw_line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        if (first > 0) raw_line = raw_line.substr(first);
        if (!is_valid_wal_json_line(raw_line)) continue;

        std::string wid, status;
        if (!extract_json_string_field(raw_line, "wal_id", wid) || wid.empty()) continue;
        extract_json_string_field(raw_line, "status", status);
        if (status == "COMMITTED") {
            committed.insert(wid);
        } else if (status == "PENDING") {
            PendingRec pr;
            pr.wal_id = wid;
            extract_json_string_field(raw_line, "operation", pr.operation);
            extract_json_string_field(raw_line, "record_id", pr.record_id);
            extract_json_object_field(raw_line, "data", pr.data_json);
            if (pending_map.find(wid) == pending_map.end()) pending_order.push_back(wid);
            pending_map[wid] = std::move(pr);
        }
    }

    std::string out_arr = "[";
    bool first_item = true;
    for (const auto &wid : pending_order) {
        if (committed.find(wid) != committed.end()) continue;
        const auto &pr = pending_map[wid];
        if (pr.operation == "write" && !pr.record_id.empty() && !pr.data_json.empty()) {
            fs::path rec_path = h->root / "records" / (pr.record_id + ".ember");
            if (!fs::exists(rec_path, ec)) {
                fs::path tmp_path = h->root / "records" / (".recover." + pr.record_id + "." + std::to_string(::getpid()) + ".tmp");
                int rfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (rfd >= 0) {
                    int wrc = write_all_fsync(rfd, pr.data_json.data(), pr.data_json.size());
                    ::close(rfd);
                    if (wrc == 0 && ::link(tmp_path.c_str(), rec_path.c_str()) != 0) { /* already recovered */ }
                    ::unlink(tmp_path.c_str());
                }
            }
            std::string cline = "{\"wal_id\":" + json_escape(wid.c_str()) + ",\"status\":\"COMMITTED\"}\n";
            append_line_fsync_locked(h, cline.data(), cline.size());
            if (!first_item) out_arr.push_back(',');
            first_item = false;
            out_arr += pr.data_json;
        }
    }
    out_arr.push_back(']');
    if (out_arr.size() + 1 > buf_cap) return -2;
    std::memcpy(out_buf, out_arr.data(), out_arr.size() + 1);
    if (out_len) *out_len = out_arr.size();
    return 0;
}

MfAclHandle *mf_cpp_acl_create(void) {
    return new MfAclHandle();
}

void mf_cpp_acl_destroy(MfAclHandle *h) {
    delete h;
}

void mf_cpp_acl_grant(MfAclHandle *h, const char *ns, const char *agent_id, uint32_t ops_mask) {
    if (!h || !ns || !agent_id) return;
    std::lock_guard<std::mutex> lk(h->mu);
    h->rules[ns][agent_id] = ops_mask;
}

int mf_cpp_acl_check(MfAclHandle *h, const char *ns, const char *agent_id, uint32_t op_bit) {
    if (!h || !ns || !agent_id) return 1;
    std::lock_guard<std::mutex> lk(h->mu);
    auto nit = h->rules.find(ns);
    if (nit == h->rules.end() || nit->second.empty()) return 1;
    auto ait = nit->second.find(agent_id);
    if (ait == nit->second.end()) return 0;
    return ((ait->second & op_bit) == op_bit) ? 1 : 0;
}

MfLobbyHandle *mf_cpp_lobby_create(void) {
    return new MfLobbyHandle();
}

void mf_cpp_lobby_destroy(MfLobbyHandle *h) {
    delete h;
}

int32_t mf_cpp_lobby_post(MfLobbyHandle *h, const char *room, const char *agent_id, const char *message) {
    if (!h || !room || !agent_id || !message) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    auto &q = h->queues[room];
    int32_t seq = static_cast<int32_t>(q.size()) + 1;
    q.push_back(LobbyEntry{seq, room, agent_id, message});
    return seq;
}

int32_t mf_cpp_lobby_count(MfLobbyHandle *h, const char *room) {
    if (!h || !room) return 0;
    std::lock_guard<std::mutex> lk(h->mu);
    auto it = h->queues.find(room);
    return (it == h->queues.end()) ? 0 : static_cast<int32_t>(it->second.size());
}

int mf_cpp_lobby_read_json(MfLobbyHandle *h, char *out_buf, size_t buf_cap, size_t *out_len) {
    if (!h || !out_buf || buf_cap < 4) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    std::string out = "{";
    bool first_rm = true;
    for (const auto &kv : h->queues) {
        if (!first_rm) out.push_back(',');
        first_rm = false;
        out += json_escape(kv.first.c_str()) + ":[";
        for (size_t i = 0; i < kv.second.size(); ++i) {
            if (i > 0) out.push_back(',');
            const auto &e = kv.second[i];
            out += "{\"seq\":" + std::to_string(e.seq) +
                   ",\"room\":" + json_escape(e.room.c_str()) +
                   ",\"agent_id\":" + json_escape(e.agent_id.c_str()) +
                   ",\"message\":" + json_escape(e.message.c_str()) + "}";
        }
        out.push_back(']');
    }
    out.push_back('}');
    if (out.size() + 1 > buf_cap) return -2;
    std::memcpy(out_buf, out.data(), out.size() + 1);
    if (out_len) *out_len = out.size();
    return 0;
}

} // extern "C"
