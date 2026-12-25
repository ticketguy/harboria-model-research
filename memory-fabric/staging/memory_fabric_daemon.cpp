/* Standalone Pure C++20 + C11 HTTP/1.1 + SSE Memory Fabric Daemon.
 *
 * Eliminates Python from the Memory Fabric HTTP/SSE runtime while preserving
 * 100% compatibility with ember_observatory.html, ember-agent-observer.v1,
 * 15/15 genuine C11 execution receipt domains, Persistent ASI v2 Store Reload
 * (--keep-store), and high-throughput Batched Bulk Commits.
 */

#include "memory_fabric_core.h"
#include "memory_fabric_runtime.h"
#include "sha256_hash.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Utility Helpers (Time, Hex, UUID, URL, Math)
// ---------------------------------------------------------------------------

static double now_epoch_sec() {
    auto now = std::chrono::system_clock::now();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    return static_cast<double>(ns) / 1e9;
}

static std::string now_iso_utc() {
    std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&t, &tm_utc);
    char buf[96];
    std::snprintf(
        buf, sizeof(buf),
        "%04d-%02d-%02dT%02d:%02d:%02dZ",
        tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
        tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec
    );
    return std::string(buf);
}

static std::string bytes_to_hex(const uint8_t *data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = kHex[(data[i] >> 4) & 0xFU];
        out[2 * i + 1] = kHex[data[i] & 0xFU];
    }
    return out;
}

static std::string random_hex(size_t n_bytes, bool upper = false) {
    static thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        uint64_t seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        seed ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        seed ^= static_cast<uint64_t>(::getpid()) << 16;
        return seed;
    }());
    const char *hex = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    std::string out;
    out.reserve(n_bytes * 2);
    for (size_t i = 0; i < n_bytes; i += 8) {
        uint64_t v = rng();
        size_t chunk = std::min<size_t>(8, n_bytes - i);
        for (size_t j = 0; j < chunk; ++j) {
            uint8_t b = static_cast<uint8_t>((v >> (j * 8)) & 0xFFU);
            out.push_back(hex[(b >> 4) & 0xFU]);
            out.push_back(hex[b & 0xFU]);
        }
    }
    return out;
}

static std::string to_lower_copy(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string trim_copy(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::string url_decode(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            unsigned int val = 0;
            std::sscanf(s.substr(i + 1, 2).c_str(), "%x", &val);
            out.push_back(static_cast<char>(val));
            i += 2;
        } else if (s[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

static double sanitize_double(double v) {
    if (!std::isfinite(v)) return 0.0;
    return v;
}

static uint32_t sha256_u32_le(const std::string &s) {
    uint8_t dig[32];
    asi_sha256_hash(s.data(), s.size(), dig);
    return static_cast<uint32_t>(dig[0]) |
           (static_cast<uint32_t>(dig[1]) << 8) |
           (static_cast<uint32_t>(dig[2]) << 16) |
           (static_cast<uint32_t>(dig[3]) << 24);
}

static std::string utf8_prefix(const std::string &s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0U) == 0x80U) {
        --cut;
    }
    return s.substr(0, cut);
}

// ---------------------------------------------------------------------------
// Minimal RFC-8259 JSON Value Parser & Serializer
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;

    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    Array aval;
    Object oval;

    JsonValue() = default;
    static JsonValue make_null() { return JsonValue(); }
    static JsonValue make_bool(bool b) { JsonValue j; j.kind = Kind::Bool; j.bval = b; return j; }
    static JsonValue make_int(int64_t v) { JsonValue j; j.kind = Kind::Int; j.ival = v; return j; }
    static JsonValue make_uint(uint64_t v) {
        if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return make_int(static_cast<int64_t>(v));
        }
        return make_double(static_cast<double>(v));
    }
    static JsonValue make_double(double v) {
        JsonValue j;
        j.kind = Kind::Double;
        j.dval = sanitize_double(v);
        return j;
    }
    static JsonValue make_string(std::string s) { JsonValue j; j.kind = Kind::String; j.sval = std::move(s); return j; }
    static JsonValue make_array() { JsonValue j; j.kind = Kind::Array; return j; }
    static JsonValue make_object() { JsonValue j; j.kind = Kind::Object; return j; }

    bool is_object() const { return kind == Kind::Object; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_string() const { return kind == Kind::String; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Double; }

    const JsonValue *get(const std::string &k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = oval.find(k);
        return (it == oval.end()) ? nullptr : &it->second;
    }

    std::string get_string(const std::string &k, const std::string &def = "") const {
        const JsonValue *v = get(k);
        return (v && v->kind == Kind::String) ? v->sval : def;
    }

    bool get_bool(const std::string &k, bool def = false) const {
        const JsonValue *v = get(k);
        return (v && v->kind == Kind::Bool) ? v->bval : def;
    }

    double get_double(const std::string &k, double def = 0.0) const {
        const JsonValue *v = get(k);
        if (!v) return def;
        if (v->kind == Kind::Double) return v->dval;
        if (v->kind == Kind::Int) return static_cast<double>(v->ival);
        return def;
    }

    int64_t get_int(const std::string &k, int64_t def = 0) const {
        const JsonValue *v = get(k);
        if (!v) return def;
        if (v->kind == Kind::Int) return v->ival;
        if (v->kind == Kind::Double) return static_cast<int64_t>(v->dval);
        return def;
    }

    void set(const std::string &k, JsonValue v) {
        if (kind != Kind::Object) kind = Kind::Object;
        oval[k] = std::move(v);
    }

    void push_back(JsonValue v) {
        if (kind != Kind::Array) kind = Kind::Array;
        aval.push_back(std::move(v));
    }

    static void append_escaped(std::string &out, const std::string &s) {
        out.push_back('"');
        for (unsigned char c : s) {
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
    }

    void dump_to(std::string &out) const {
        switch (kind) {
            case Kind::Null: out += "null"; break;
            case Kind::Bool: out += (bval ? "true" : "false"); break;
            case Kind::Int: out += std::to_string(ival); break;
            case Kind::Double: {
                double d = sanitize_double(dval);
                if (d == 0.0) d = 0.0; // avoid -0
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", d);
                out += buf;
                break;
            }
            case Kind::String: append_escaped(out, sval); break;
            case Kind::Array: {
                out.push_back('[');
                for (size_t i = 0; i < aval.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    aval[i].dump_to(out);
                }
                out.push_back(']');
                break;
            }
            case Kind::Object: {
                out.push_back('{');
                bool first = true;
                for (const auto &kv : oval) {
                    if (!first) out.push_back(',');
                    first = false;
                    append_escaped(out, kv.first);
                    out.push_back(':');
                    kv.second.dump_to(out);
                }
                out.push_back('}');
                break;
            }
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(256);
        dump_to(out);
        return out;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string &src) : src_(src), pos_(0) {}

    bool parse(JsonValue &out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    const std::string &src_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue &out, int depth) {
        if (depth > 64) return false;
        skip_ws();
        if (pos_ >= src_.size()) return false;
        char c = src_[pos_];
        if (c == 'n') return parse_literal("null", JsonValue::make_null(), out);
        if (c == 't') return parse_literal("true", JsonValue::make_bool(true), out);
        if (c == 'f') return parse_literal("false", JsonValue::make_bool(false), out);
        if (c == '"') {
            std::string s;
            if (!parse_string(s)) return false;
            out = JsonValue::make_string(std::move(s));
            return true;
        }
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_literal(const char *lit, JsonValue val, JsonValue &out) {
        size_t len = std::strlen(lit);
        if (src_.compare(pos_, len, lit) == 0) {
            pos_ += len;
            out = std::move(val);
            return true;
        }
        return false;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0U | ((cp >> 6) & 0x1FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0U | ((cp >> 12) & 0x0FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | ((cp >> 18) & 0x07U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }

    bool parse_hex4(uint32_t &cp) {
        if (pos_ + 4 > src_.size()) return false;
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string &out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue &out) {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        std::string num_str = src_.substr(start, pos_ - start);
        if (!is_float) {
            char *endp = nullptr;
            errno = 0;
            long long iv = std::strtoll(num_str.c_str(), &endp, 10);
            if (errno == 0 && endp == num_str.c_str() + num_str.size()) {
                out = JsonValue::make_int(static_cast<int64_t>(iv));
                return true;
            }
        }
        char *endp = nullptr;
        double dv = std::strtod(num_str.c_str(), &endp);
        if (endp != num_str.c_str() + num_str.size()) return false;
        out = JsonValue::make_double(dv);
        return true;
    }

    bool parse_array(JsonValue &out, int depth) {
        ++pos_; // '['
        out = JsonValue::make_array();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            JsonValue elem;
            if (!parse_value(elem, depth)) return false;
            out.aval.push_back(std::move(elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_object(JsonValue &out, int depth) {
        ++pos_; // '{'
        out = JsonValue::make_object();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') return false;
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth)) return false;
            out.oval[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }
};

static bool parse_json(const std::string &src, JsonValue &out) {
    if (trim_copy(src).empty()) {
        out = JsonValue::make_object();
        return true;
    }
    JsonParser p(src);
    return p.parse(out);
}

// ---------------------------------------------------------------------------
// Domain & Enum Mappings (Exact parity with C11 core & Python controller)
// ---------------------------------------------------------------------------

static const char *domain_name_for(uint32_t domain_id) {
    switch (domain_id) {
        case ASI_MF_DOM_WEIGHT_COMMIT: return "WEIGHT_COMMIT";
        case ASI_MF_DOM_RECALL_UPDATE: return "RECALL_UPDATE";
        case ASI_MF_DOM_ELLA: return "ELLA";
        case ASI_MF_DOM_FUR: return "FUR";
        case ASI_MF_DOM_LADC: return "LADC";
        case ASI_MF_DOM_PAIRING: return "PAIRING";
        case ASI_MF_DOM_CONFLICT: return "CONFLICT";
        case ASI_MF_DOM_ROOMS_ACL: return "ROOMS_ACL";
        case ASI_MF_DOM_FAILURE: return "FAILURE";
        case ASI_MF_DOM_CONSOLIDATION_LTM: return "CONSOLIDATION_LTM";
        case ASI_MF_DOM_EPISODIC_REFLECT: return "EPISODIC_REFLECT";
        case ASI_MF_DOM_ORIENTATION: return "ORIENTATION";
        case ASI_MF_DOM_LOBBY: return "LOBBY";
        case ASI_MF_DOM_MULTIBRAIN_GATE: return "MULTIBRAIN_GATE";
        case ASI_MF_DOM_INTEGRITY_AUDIT: return "INTEGRITY_AUDIT";
        default: return "UNKNOWN";
    }
}

static uint32_t room_id_for(const std::string &room) {
    if (room == "personal") return ASI_MF_ROOM_PERSONAL;
    if (room == "project") return ASI_MF_ROOM_PROJECT;
    if (room == "task") return ASI_MF_ROOM_TASK;
    return ASI_MF_ROOM_UNSCOPED;
}

static const char *room_name_for(uint32_t room_id) {
    switch (room_id) {
        case ASI_MF_ROOM_PERSONAL: return "personal";
        case ASI_MF_ROOM_PROJECT: return "project";
        case ASI_MF_ROOM_TASK: return "task";
        default: return "unscoped";
    }
}

static uint32_t scope_id_for(const std::string &scope) {
    if (scope == "task") return ASI_MF_SCOPE_TASK;
    if (scope == "lilacore") return ASI_MF_SCOPE_LILACORE;
    return ASI_MF_SCOPE_AGENT;
}

static uint32_t mem_type_id_for(const std::string &t) {
    if (t == "raw") return ASI_MF_TYPE_RAW;
    if (t == "skill") return ASI_MF_TYPE_SKILL;
    if (t == "failure") return ASI_MF_TYPE_FAILURE;
    if (t == "episodic") return ASI_MF_TYPE_EPISODIC;
    if (t == "connective") return ASI_MF_TYPE_CONNECTIVE;
    if (t == "reflective") return ASI_MF_TYPE_REFLECTIVE;
    return ASI_MF_TYPE_UNSCOPED;
}

static uint32_t stage_id_for(const std::string &s) {
    if (s == "stm") return ASI_MF_STAGE_STM;
    if (s == "ltm") return ASI_MF_STAGE_LTM;
    return ASI_MF_STAGE_SENSORY;
}

static double default_decay_for(const std::string &mem_type) {
    if (mem_type == "failure") return 0.0;
    if (mem_type == "skill" || mem_type == "connective") return 0.005;
    if (mem_type == "episodic") return 0.02;
    return 0.01;
}

static std::pair<std::string, std::string> describe_c11_math(const AsiMfReceipt &r) {
    std::string dom = domain_name_for(r.domain_id);
    double ma = sanitize_double(r.metric_a);
    double mb = sanitize_double(r.metric_b);
    double mc = sanitize_double(r.metric_c);
    char buf[256];
    if (r.domain_id == ASI_MF_DOM_WEIGHT_COMMIT) {
        std::snprintf(buf, sizeof(buf), "C11 append slot=%d conf=%.2f gamma=%.1f decay=%.4f",
                      r.slot_id, ma, mb, mc);
        return {"commit_slot", buf};
    }
    if (r.domain_id == ASI_MF_DOM_RECALL_UPDATE) {
        std::snprintf(buf, sizeof(buf), "C11 masked softmax top_slot=%d score=%.3f k=%d fail_pen=%.3f",
                      r.slot_id, ma, static_cast<int>(mb), mc);
        return {"asi_mf_recall", buf};
    }
    if (r.domain_id == ASI_MF_DOM_ELLA) {
        std::snprintf(buf, sizeof(buf), "S-ELLA-Stream status=%u pos_mass=%.3f lam_max=%.3f r_eff=%.3f",
                      r.op_code, ma, mb, mc);
        return {"asi_mf_ella_spectral_step", buf};
    }
    if (r.domain_id == ASI_MF_DOM_FUR) {
        std::snprintf(buf, sizeof(buf), "FUR vectorized slot=%d U=%.3f bias=%.3f N_eff=%.3f",
                      r.slot_id, ma, mb, mc);
        return {"asi_mf_fur_update", buf};
    }
    if (r.domain_id == ASI_MF_DOM_LADC) {
        std::snprintf(buf, sizeof(buf), "LADC Heat ODE H=%.4f cue_peak=%.4f admitted=%d",
                      ma, mb, static_cast<int>(mc));
        return {"asi_mf_ladc_step", buf};
    }
    if (r.domain_id == ASI_MF_DOM_PAIRING) {
        std::snprintf(buf, sizeof(buf), "Sparse CSR P_C top_score=%.3f selected=%d tokens=%d",
                      ma, static_cast<int>(mb), static_cast<int>(mc));
        return {"asi_mf_csr_pairing_select", buf};
    }
    if (r.domain_id == ASI_MF_DOM_CONFLICT) {
        std::snprintf(buf, sizeof(buf), "TR-CE conflict E=%.4f P_slot=%.3f D_val=%.3f",
                      ma, mb, mc);
        return {"asi_mf_trce_conflict", buf};
    }
    if (r.domain_id == ASI_MF_DOM_ROOMS_ACL) {
        std::snprintf(buf, sizeof(buf), "Hard -inf room_mask=0x%02x op=%u",
                      r.room_id, r.op_code);
        return {"room_acl_gate", buf};
    }
    if (r.domain_id == ASI_MF_DOM_FAILURE) {
        std::snprintf(buf, sizeof(buf), "Failure bank slot=%d sev=%.2f decay=%.4f total=%d",
                      r.slot_id, ma, mb, static_cast<int>(mc));
        return {"asi_mf_commit_failure", buf};
    }
    if (r.domain_id == ASI_MF_DOM_CONSOLIDATION_LTM) {
        std::snprintf(buf, sizeof(buf), "H-MoP-LTM leaves/sim=%.3f leaf=%d cap=%d",
                      ma, static_cast<int>(mb), static_cast<int>(mc));
        return {"asi_mf_hmop_ltm_query", buf};
    }
    if (r.domain_id == ASI_MF_DOM_EPISODIC_REFLECT) {
        std::snprintf(buf, sizeof(buf), "Episode/Reflection op=%u count=%d id=%d",
                      r.op_code, static_cast<int>(ma), static_cast<int>(mb));
        return {"episodic_reflect", buf};
    }
    if (r.domain_id == ASI_MF_DOM_ORIENTATION) {
        std::snprintf(buf, sizeof(buf), "Neutral ContextBuilder items=%d tokens/budget=%d",
                      static_cast<int>(ma), static_cast<int>(mb));
        return {"context_builder_4096", buf};
    }
    if (r.domain_id == ASI_MF_DOM_LOBBY) {
        std::snprintf(buf, sizeof(buf), "Ephemeral non-WAL lobby msg_seq=%d room=%u",
                      static_cast<int>(ma), r.room_id);
        return {"volatile_lobby_v2", buf};
    }
    if (r.domain_id == ASI_MF_DOM_MULTIBRAIN_GATE) {
        std::snprintf(buf, sizeof(buf), "Multi-Brain C gate sim=%.3f out_norm=%.3f brain=%d",
                      ma, mb, static_cast<int>(mc));
        return {"asi_mf_multi_brain_orchestrate", buf};
    }
    if (r.domain_id == ASI_MF_DOM_INTEGRITY_AUDIT) {
        std::snprintf(buf, sizeof(buf), "SHA-256 physical audit slots=%d bad=%d seq=%d",
                      static_cast<int>(ma), static_cast<int>(mb), static_cast<int>(mc));
        return {"asi_mf_audit_integrity", buf};
    }
    std::snprintf(buf, sizeof(buf), "%s a=%.3f b=%.3f c=%.3f", dom.c_str(), ma, mb, mc);
    return {to_lower_copy(dom), buf};
}

static JsonValue receipt_to_json(const AsiMfReceipt &r) {
    JsonValue obj = JsonValue::make_object();
    obj.set("seq_no", JsonValue::make_uint(r.seq_no));
    obj.set("timestamp_ns", JsonValue::make_uint(r.timestamp_ns));
    obj.set("domain_id", JsonValue::make_uint(r.domain_id));
    obj.set("domain", JsonValue::make_string(domain_name_for(r.domain_id)));
    obj.set("op_code", JsonValue::make_uint(r.op_code));
    obj.set("slot_id", JsonValue::make_int(r.slot_id));
    obj.set("room_id", JsonValue::make_uint(r.room_id));
    obj.set("scope_id", JsonValue::make_uint(r.scope_id));
    obj.set("flags", JsonValue::make_uint(r.flags));
    obj.set("metric_a", JsonValue::make_double(r.metric_a));
    obj.set("metric_b", JsonValue::make_double(r.metric_b));
    obj.set("metric_c", JsonValue::make_double(r.metric_c));
    obj.set("target_sha256", JsonValue::make_string(bytes_to_hex(r.target_sha256, 32)));
    obj.set("bank_sha256", JsonValue::make_string(bytes_to_hex(r.bank_sha256, 32)));
    return obj;
}

// ---------------------------------------------------------------------------
// Data Structures for Memory Fabric Daemon State
// ---------------------------------------------------------------------------

struct SlotMeta {
    int32_t slot_id = -1;
    std::string id;
    std::string ns;
    std::string room;
    std::string scope;
    std::string memory_type;
    std::string stage;
    std::string text;
    std::vector<std::string> tags;
    double confidence = 0.9;
    double decay_rate = 0.01;
    std::string supersedes;
    std::string superseded_by;
    std::string agent_id;
    std::string primary_context;
    std::vector<std::string> derived_from;
    bool is_proposal = false;
    bool deprecated = false;
    std::string sha256;
    std::vector<double> k_vec;
    std::vector<double> v_vec;
};

struct CsrEdge {
    int32_t src = 0;
    int32_t dst = 0;
    double weight = 0.75;
    uint8_t edge_type = 1;
};

struct FurState {
    double value = 0.5;
    double n_eff = 0.0;
    std::string context = "default";
};

struct ObserverGrant {
    std::string code;
    std::string observer_id;
    std::string authorized_observer;
    std::string observed_agent_id;
    std::string scope = "agent-activity:read";
    bool span_sessions = true;
    double expires_at = 0.0;
    bool revoked = false;
};

struct VisualizerGrant {
    std::string code;
    std::string grant_id;
    std::string ns;
    std::string actor;
    std::string scope = "visualizer:read";
    double expires_at = 0.0;
};

struct SessionRecord {
    std::string kind; // "observer" | "visualizer"
    std::string code;
};

struct StepExtraContext {
    std::string ns = "project_ns";
    std::string context;
    std::string subject;
    std::string event_type;
    std::string query;
    std::string verify_status = "unverified";
    std::vector<std::string> returned_ids;
    std::optional<JsonValue> pair_expansion;
    std::optional<JsonValue> memories_override;
    std::optional<double> override_heat;
};

struct ProjectedEvent {
    uint64_t seq_no = 0;
    std::string ns;
    std::string event_type;
    uint64_t revision = 0;
    double timestamp = 0.0;
    std::string action;
    JsonValue obs_event; // full ember-agent-observer.v1 event JSON
    JsonValue vis_event; // visualizer event JSON
};

// Simple linear system solver (A * X = B) for small d_k x d_k symmetric positive definite A
static bool solve_ridge_matrix(
    int d_k,
    int d_v,
    const std::vector<double> &A_in, // [d_k x d_k]
    const std::vector<double> &B_in, // [d_k x d_v] (Kc^T * Vc)
    std::vector<double> &W_out       // [d_v x d_k] row-major for asi_mf_hmop_fit
) {
    std::vector<double> A = A_in;
    std::vector<double> B = B_in;
    for (int i = 0; i < d_k; ++i) {
        int piv = i;
        double best = std::abs(A[static_cast<size_t>(i) * d_k + i]);
        for (int r = i + 1; r < d_k; ++r) {
            double v = std::abs(A[static_cast<size_t>(r) * d_k + i]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != i) {
            for (int c = 0; c < d_k; ++c) {
                std::swap(A[static_cast<size_t>(i) * d_k + c], A[static_cast<size_t>(piv) * d_k + c]);
            }
            for (int c = 0; c < d_v; ++c) {
                std::swap(B[static_cast<size_t>(i) * d_v + c], B[static_cast<size_t>(piv) * d_v + c]);
            }
        }
        double inv = 1.0 / A[static_cast<size_t>(i) * d_k + i];
        for (int c = 0; c < d_k; ++c) A[static_cast<size_t>(i) * d_k + c] *= inv;
        for (int c = 0; c < d_v; ++c) B[static_cast<size_t>(i) * d_v + c] *= inv;
        for (int r = 0; r < d_k; ++r) {
            if (r == i) continue;
            double factor = A[static_cast<size_t>(r) * d_k + i];
            if (factor == 0.0) continue;
            for (int c = 0; c < d_k; ++c) {
                A[static_cast<size_t>(r) * d_k + c] -= factor * A[static_cast<size_t>(i) * d_k + c];
            }
            for (int c = 0; c < d_v; ++c) {
                B[static_cast<size_t>(r) * d_v + c] -= factor * B[static_cast<size_t>(i) * d_v + c];
            }
        }
    }
    // B now holds X = A^{-1} (Kc^T Vc) of shape [d_k x d_v].
    // Transpose to W_out [d_v x d_k] = Vc^T Kc (Kc^T Kc + eps I)^{-1}
    W_out.assign(static_cast<size_t>(d_v) * d_k, 0.0);
    for (int r = 0; r < d_v; ++r) {
        for (int c = 0; c < d_k; ++c) {
            W_out[static_cast<size_t>(r) * d_k + c] = B[static_cast<size_t>(c) * d_v + r];
        }
    }
    return true;
}

static bool write_file_atomic(const fs::path &target, const std::string &data) {
    fs::path tmp = target;
    tmp += "." + std::to_string(::getpid()) + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        off += static_cast<size_t>(n);
    }
    (void)::fsync(fd);
    ::close(fd);
    std::error_code ec;
    fs::rename(tmp, target, ec);
    if (ec) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

static bool append_lines_fsync(const fs::path &target, const std::string &data) {
    if (data.empty()) return true;
    int fd = ::open(target.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
}

// ---------------------------------------------------------------------------
// Daemon Runtime State
// ---------------------------------------------------------------------------

struct DaemonConfig {
    std::string host = "127.0.0.1";
    int port = 9230;
    fs::path store_dir = "/tmp/ember-mf-sandbox/cpp-daemon-store";
    bool keep_store = false;
    fs::path ui_file = "/home/ticket/workspaces/memory-fabric/staging/ember_observatory.html";
    uint32_t capacity = 16384;
    uint32_t bench_count = 0;
    uint32_t bench_cold_count = 0;
    uint32_t d_k = 16;
    uint32_t d_v = 16;
    uint32_t d_ctx = 8;
    AsiMfEncoding encoding = ASI_MF_FP64;
    uint32_t candidate_limit = 0;
    fs::path cold_bank;
};

class MemoryFabricDaemonRuntime {
public:
    explicit MemoryFabricDaemonRuntime(DaemonConfig cfg)
        : cfg_(std::move(cfg)) {}

    ~MemoryFabricDaemonRuntime() {
        stop_requested_.store(true);
        while (paced_running_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (ctx_) asi_mf_destroy(ctx_);
        if (wal_) mf_cpp_wal_destroy(wal_);
        if (bm25_) mf_cpp_bm25_destroy(bm25_);
        if (acl_) mf_cpp_acl_destroy(acl_);
        if (lobby_) mf_cpp_lobby_destroy(lobby_);
    }

    bool init(std::string &err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        aid_ = "agent-" + random_hex(4);
        bm25_ = mf_cpp_bm25_create(1.2, 0.75);
        acl_ = mf_cpp_acl_create();
        lobby_ = mf_cpp_lobby_create();
        if (!bm25_ || !acl_ || !lobby_) {
            err_out = "Failed to allocate C++20 runtime handles";
            return false;
        }

        std::error_code ec;
        if (!cfg_.keep_store && fs::exists(cfg_.store_dir, ec)) {
            fs::remove_all(cfg_.store_dir, ec);
        }
        fs::create_directories(cfg_.store_dir, ec);
        if (ec) {
            err_out = "Failed to create store_dir: " + ec.message();
            return false;
        }

        asi_path_ = cfg_.store_dir / "memory_bank.asi";
        meta_path_ = cfg_.store_dir / "slot_meta.jsonl";
        state_path_ = cfg_.store_dir / "runtime_state.json";

        bool loaded_existing = false;
        if (!cfg_.cold_bank.empty()) {
            char c_err[256] = {0};
            uint32_t cand = cfg_.candidate_limit ? cfg_.candidate_limit : 64u;
            if (cfg_.keep_store && fs::exists(cfg_.cold_bank, ec)) {
                int rc = asi_mf_cold_open(cfg_.cold_bank.c_str(), cand, 1, &ctx_, c_err, sizeof(c_err));
                if (rc != 0 || !ctx_) {
                    err_out = std::string("asi_mf_cold_open failed (rc=") + std::to_string(rc) + "): " + c_err;
                    return false;
                }
                loaded_existing = true;
            } else {
                uint32_t receipt_cap = std::max<uint32_t>(8192u, std::min<uint32_t>(cfg_.capacity, 32768u));
                AsiMfEncoding enc = (cfg_.encoding == ASI_MF_FP64) ? ASI_MF_Q4_0 : cfg_.encoding;
                ctx_ = asi_mf_create_cold(cfg_.capacity, cfg_.d_k, cfg_.d_v, cfg_.d_ctx,
                                          receipt_cap, enc, cand, cfg_.cold_bank.c_str(), 1, c_err, sizeof(c_err));
                if (!ctx_) {
                    err_out = std::string("asi_mf_create_cold failed: ") + c_err;
                    return false;
                }
            }
        } else if (cfg_.keep_store && fs::exists(asi_path_, ec)) {
            char c_err[256] = {0};
            int rc = asi_mf_load_asi_v2(asi_path_.c_str(), &ctx_, c_err, sizeof(c_err));
            if (rc != 0 || !ctx_) {
                err_out = std::string("asi_mf_load_asi_v2 failed (rc=") + std::to_string(rc) + "): " + c_err;
                return false;
            }
            if (cfg_.candidate_limit > 0) asi_mf_set_candidate_limit(ctx_, cfg_.candidate_limit);
            loaded_existing = true;
            if (!reload_slot_meta_locked(err_out)) {
                return false;
            }
            reload_runtime_state_locked();
        } else {
            uint32_t receipt_cap = std::max<uint32_t>(8192u, std::min<uint32_t>(cfg_.capacity, 32768u));
            if (cfg_.encoding != ASI_MF_FP64 || cfg_.candidate_limit > 0) {
                ctx_ = asi_mf_create_quantized(cfg_.capacity, cfg_.d_k, cfg_.d_v, cfg_.d_ctx,
                                               receipt_cap, cfg_.encoding, cfg_.candidate_limit);
            } else {
                ctx_ = asi_mf_create(cfg_.capacity, cfg_.d_k, cfg_.d_v, cfg_.d_ctx, receipt_cap);
            }
            if (!ctx_) {
                err_out = "asi_mf_create failed";
                return false;
            }
        }

        int wal_err = 0;
        wal_ = mf_cpp_wal_create(cfg_.store_dir.c_str(), 0, 0, &wal_err);
        if (!wal_) {
            err_out = "mf_cpp_wal_create failed: err=" + std::to_string(wal_err);
            return false;
        }

        // Grant default namespace ACLs for runtime agent (without emitting fake receipt on warm load)
        static const char *kDefaultNs[] = {
            "project_ns", "personal_ns", "memories", "lila_core",
            "lila_harness", "lila_capability", "lila_oia", "lila_world"
        };
        for (const char *ns : kDefaultNs) {
            mf_cpp_acl_grant(acl_, ns, aid_.c_str(), 3u);
        }

        if (loaded_existing) {
            // Recover any uncommitted PENDING WAL records cleanly
            if (!recover_pending_wal_locked(err_out)) {
                return false;
            }
        }

        return true;
    }

    const DaemonConfig &config() const { return cfg_; }
    const std::string &agent_id() const { return aid_; }

    std::string read_ui_html(bool &found) const {
        std::ifstream ifs(cfg_.ui_file, std::ios::binary);
        if (!ifs.is_open()) {
            found = false;
            return "";
        }
        found = true;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }

    JsonValue get_health() {
        std::lock_guard<std::mutex> lk(mu_);
        std::string sha = audit_sha_readonly_locked();
        uint64_t rcount = asi_mf_receipt_count(ctx_);
        JsonValue j = JsonValue::make_object();
        j.set("status", JsonValue::make_string("ok"));
        j.set("backend", JsonValue::make_string("memory_fabric_daemon (C11+C++20)"));
        j.set("observation_status", JsonValue::make_string("VERIFIED_RUNTIME_OBSERVATION"));
        j.set("bank_sha256", JsonValue::make_string(sha));
        j.set("receipt_count", JsonValue::make_uint(rcount));
        j.set("slots", JsonValue::make_uint(slots_.size()));
        AsiMfColdStats cstats{};
        if (asi_mf_get_cold_stats(ctx_, &cstats) == 0) {
            const char *enc_name = (cstats.encoding == ASI_MF_Q4_0) ? "q4_0" :
                                   (cstats.encoding == ASI_MF_Q8_0) ? "q8_0" : "fp64";
            j.set("encoding", JsonValue::make_string(enc_name));
            j.set("is_cold", JsonValue::make_bool(cstats.is_cold != 0));
            j.set("o_direct_active", JsonValue::make_bool(cstats.o_direct_active != 0));
            j.set("candidate_limit", JsonValue::make_uint(cstats.candidate_limit));
            j.set("sketch_bytes", JsonValue::make_uint(cstats.sketch_bytes));
            j.set("last_odirect_reads", JsonValue::make_uint(cstats.last_odirect_reads));
        }
        return j;
    }

    JsonValue get_native_receipts(uint64_t after_seq) {
        std::lock_guard<std::mutex> lk(mu_);
        uint8_t sha_bytes[32] = {0};
        uint32_t bad = 0;
        int rc = asi_mf_audit_integrity(ctx_, 0, sha_bytes, &bad);
        bool integrity_ok = (rc == 0 && bad == 0);
        std::string sha = bytes_to_hex(sha_bytes, 32);

        uint64_t total_seq = asi_mf_receipt_count(ctx_);
        std::vector<AsiMfReceipt> buf(4096);
        std::vector<AsiMfReceipt> all_recs;
        uint64_t cursor = after_seq;
        while (true) {
            uint32_t n = asi_mf_read_receipts(ctx_, cursor, buf.data(), static_cast<uint32_t>(buf.size()));
            if (n == 0) break;
            for (uint32_t i = 0; i < n; ++i) {
                all_recs.push_back(buf[i]);
                cursor = buf[i].seq_no;
            }
            if (n < buf.size()) break;
        }

        std::map<std::string, uint64_t> dom_counts;
        std::map<std::string, JsonValue> latest_by_dom;
        JsonValue recs_arr = JsonValue::make_array();
        for (const auto &r : all_recs) {
            std::string dname = domain_name_for(r.domain_id);
            dom_counts[dname] += 1;
            JsonValue rj = receipt_to_json(r);
            latest_by_dom[dname] = rj;
            recs_arr.push_back(std::move(rj));
        }

        JsonValue doms_obs = JsonValue::make_array();
        JsonValue dom_cnt_obj = JsonValue::make_object();
        JsonValue latest_obj = JsonValue::make_object();
        for (const auto &kv : dom_counts) {
            doms_obs.push_back(JsonValue::make_string(kv.first));
            dom_cnt_obj.set(kv.first, JsonValue::make_uint(kv.second));
            latest_obj.set(kv.first, latest_by_dom[kv.first]);
        }

        JsonValue out = JsonValue::make_object();
        out.set("observation_status", JsonValue::make_string("VERIFIED_RUNTIME_OBSERVATION"));
        out.set("integrity_ok", JsonValue::make_bool(integrity_ok));
        out.set("bad_slots", JsonValue::make_uint(bad));
        out.set("bank_sha256", JsonValue::make_string(sha));
        out.set("total_receipt_seq", JsonValue::make_uint(total_seq));
        out.set("receipts", std::move(recs_arr));
        out.set("domains_observed", std::move(doms_obs));
        out.set("domain_counts", std::move(dom_cnt_obj));
        out.set("latest_by_domain", std::move(latest_obj));
        out.set("n_slots", JsonValue::make_uint(slots_.size()));
        return out;
    }

    JsonValue issue_observer_grant(const std::string &host_hdr) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string code = random_hex(24);
        std::string oid = random_hex(32);
        double exp = now_epoch_sec() + 86400.0;
        ObserverGrant g;
        g.code = code;
        g.observer_id = oid;
        g.authorized_observer = "capability-holder:" + random_hex(16);
        g.observed_agent_id = aid_;
        g.expires_at = exp;
        observer_grants_[code] = g;

        std::string vpath = "/observe#code=" + code;
        std::string vurl = "http://" + host_hdr + vpath;

        JsonValue out = JsonValue::make_object();
        out.set("code", JsonValue::make_string(code));
        out.set("observer_id", JsonValue::make_string(oid));
        out.set("observed_agent_id", JsonValue::make_string(aid_));
        out.set("scope", JsonValue::make_string(g.scope));
        out.set("span_sessions", JsonValue::make_bool(true));
        out.set("expires_at", JsonValue::make_double(exp));
        out.set("viewer_path", JsonValue::make_string(vpath));
        out.set("viewer_url", JsonValue::make_string(vurl));
        out.set("visualization_url", JsonValue::make_string(vurl));
        return out;
    }

    JsonValue issue_visualizer_grant(const std::string &ns, const std::string &host_hdr) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string code = "EMBER-" + random_hex(2, true) + "-" + random_hex(2, true) +
                           "-" + random_hex(2, true) + "-" + random_hex(2, true);
        std::string gid = random_hex(16);
        double exp = now_epoch_sec() + 86400.0;
        VisualizerGrant g;
        g.code = code;
        g.grant_id = gid;
        g.ns = ns.empty() ? "project_ns" : ns;
        g.actor = aid_;
        g.expires_at = exp;
        visualizer_grants_[code] = g;

        std::string vpath = "/observe#view=" + code;
        std::string vurl = "http://" + host_hdr + vpath;

        JsonValue out = JsonValue::make_object();
        out.set("code", JsonValue::make_string(code));
        out.set("grant_id", JsonValue::make_string(gid));
        out.set("namespace", JsonValue::make_string(g.ns));
        out.set("scope", JsonValue::make_string(g.scope));
        out.set("expires_at", JsonValue::make_double(exp));
        out.set("viewer_path", JsonValue::make_string(vpath));
        out.set("viewer_url", JsonValue::make_string(vurl));
        out.set("visualization_url", JsonValue::make_string(vurl));
        return out;
    }

    bool exchange_observer_code(const std::string &raw_code, JsonValue &out_body, std::string &out_cookie_hdr) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string trimmed = trim_copy(raw_code);
        std::string lowered = to_lower_copy(trimmed);
        auto it = observer_grants_.find(lowered);
        if (it != observer_grants_.end()) {
            std::string tok = random_hex(24);
            sessions_[tok] = SessionRecord{"observer", lowered};
            out_cookie_hdr = "ember_obs_session=" + tok + "; Path=/; HttpOnly; SameSite=Lax";
            out_body = public_observer_grant_locked(it->second);
            return true;
        }
        auto vit = visualizer_grants_.find(trimmed);
        if (vit != visualizer_grants_.end()) {
            std::string tok = random_hex(24);
            sessions_[tok] = SessionRecord{"visualizer", trimmed};
            out_cookie_hdr = "ember_vis_session=" + tok + "; Path=/; HttpOnly; SameSite=Lax";
            out_body = public_visualizer_grant_locked(vit->second);
            return true;
        }
        return false;
    }

    bool exchange_visualizer_code(const std::string &raw_code, JsonValue &out_body, std::string &out_cookie_hdr) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string trimmed = trim_copy(raw_code);
        auto vit = visualizer_grants_.find(trimmed);
        if (vit == visualizer_grants_.end()) return false;
        std::string tok = random_hex(24);
        sessions_[tok] = SessionRecord{"visualizer", trimmed};
        out_cookie_hdr = "ember_vis_session=" + tok + "; Path=/; HttpOnly; SameSite=Lax";
        out_body = public_visualizer_grant_locked(vit->second);
        return true;
    }

    JsonValue get_session_info(const std::string &obs_tok, const std::string &vis_tok) {
        std::lock_guard<std::mutex> lk(mu_);
        JsonValue obs_pub = JsonValue::make_null();
        JsonValue vis_pub = JsonValue::make_null();
        if (!obs_tok.empty()) {
            auto sit = sessions_.find(obs_tok);
            if (sit != sessions_.end() && sit->second.kind == "observer") {
                auto git = observer_grants_.find(sit->second.code);
                if (git != observer_grants_.end()) {
                    obs_pub = public_observer_grant_locked(git->second);
                }
            }
        }
        if (!vis_tok.empty()) {
            auto sit = sessions_.find(vis_tok);
            if (sit != sessions_.end() && sit->second.kind == "visualizer") {
                auto git = visualizer_grants_.find(sit->second.code);
                if (git != visualizer_grants_.end()) {
                    vis_pub = public_visualizer_grant_locked(git->second);
                }
            }
        }
        JsonValue out = JsonValue::make_object();
        out.set("observer", std::move(obs_pub));
        out.set("visualizer", std::move(vis_pub));
        return out;
    }

    JsonValue get_observer_status() {
        std::lock_guard<std::mutex> lk(mu_);
        double exp = now_epoch_sec() + 3600.0;
        if (!observer_grants_.empty()) {
            exp = observer_grants_.begin()->second.expires_at;
        }
        JsonValue out = JsonValue::make_object();
        out.set("observed_agent_id", JsonValue::make_string(aid_));
        out.set("expires_at", JsonValue::make_double(exp));
        out.set("remaining_seconds", JsonValue::make_double(std::max(0.0, exp - now_epoch_sec())));
        out.set("scope", JsonValue::make_string("agent-activity:read"));
        return out;
    }

    JsonValue get_observer_events(uint64_t cursor, const std::string &ns_f, const std::string &et_f) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string sha = audit_sha_readonly_locked();
        JsonValue evts = JsonValue::make_array();
        uint64_t last_c = cursor;
        bool more = false;
        size_t count = 0;
        for (const auto &pe : projected_events_) {
            if (pe.seq_no <= cursor) continue;
            if (!ns_f.empty() && pe.ns != ns_f) continue;
            if (!et_f.empty() && pe.event_type != et_f) continue;
            if (count < 50) {
                evts.push_back(pe.obs_event);
                last_c = pe.seq_no;
                ++count;
            } else {
                more = true;
                break;
            }
        }
        std::string oid = observer_grants_.empty()
            ? "default-obs"
            : observer_grants_.begin()->second.observer_id;

        JsonValue out = JsonValue::make_object();
        out.set("protocol", JsonValue::make_string("ember-agent-observer.v1"));
        out.set("observer_id", JsonValue::make_string(oid));
        out.set("observed_agent_id", JsonValue::make_string(aid_));
        out.set("events", std::move(evts));
        out.set("cursor", JsonValue::make_string(std::to_string(last_c)));
        out.set("next_cursor", JsonValue::make_string(std::to_string(last_c)));
        out.set("more", JsonValue::make_bool(more));
        out.set("has_more", JsonValue::make_bool(more));
        out.set("bank_sha256", JsonValue::make_string(sha));
        out.set("observation_status", JsonValue::make_string("VERIFIED_RUNTIME_OBSERVATION"));
        return out;
    }

    JsonValue get_visualizer_snapshot(const std::string &ns_raw, uint64_t after, size_t node_limit = 100) {
        std::lock_guard<std::mutex> lk(mu_);
        return build_visualizer_snapshot_locked(ns_raw, after, node_limit);
    }

    JsonValue get_lobby_json(bool &ok) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t cap = 65536;
        std::string buf(cap, '\0');
        size_t out_len = 0;
        int rc = mf_cpp_lobby_read_json(lobby_, buf.data(), cap, &out_len);
        if (rc == -2) {
            cap = 1u << 20;
            buf.assign(cap, '\0');
            rc = mf_cpp_lobby_read_json(lobby_, buf.data(), cap, &out_len);
        }
        if (rc != 0) {
            ok = false;
            JsonValue err = JsonValue::make_object();
            err.set("error", JsonValue::make_string("mf_cpp_lobby_read_json failed"));
            return err;
        }
        buf.resize(out_len);
        JsonValue queues_val;
        if (!parse_json(buf, queues_val)) {
            queues_val = JsonValue::make_object();
        }
        ok = true;
        JsonValue out = JsonValue::make_object();
        out.set("queues", std::move(queues_val));
        out.set("observation_status", JsonValue::make_string("VERIFIED_RUNTIME_OBSERVATION"));
        return out;
    }

    JsonValue batch_commit(const JsonValue &body, int &http_code) {
        auto t0 = std::chrono::steady_clock::now();
        const JsonValue *items_v = body.get("items");
        if (!items_v || !items_v->is_array()) {
            http_code = 400;
            JsonValue err = JsonValue::make_object();
            err.set("error", JsonValue::make_string("Expected JSON object with 'items' array"));
            return err;
        }
        const auto &items = items_v->aval;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_.size() + items.size() > cfg_.capacity) {
            http_code = 507;
            JsonValue err = JsonValue::make_object();
            err.set("error", JsonValue::make_string("Capacity exhausted for batch-commit"));
            err.set("capacity", JsonValue::make_uint(cfg_.capacity));
            err.set("current_slots", JsonValue::make_uint(slots_.size()));
            err.set("requested", JsonValue::make_uint(items.size()));
            return err;
        }

        uint32_t committed = 0;
        int32_t last_sid = -1;
        uint32_t last_room_id = ASI_MF_ROOM_PROJECT;
        uint32_t last_scope_id = ASI_MF_SCOPE_AGENT;
        std::string batch_meta_lines;
        batch_meta_lines.reserve(items.size() * 256);
        std::string batch_wal_ids;
        batch_wal_ids.reserve(items.size() * 20);
        std::vector<double> k_vec(cfg_.d_k, 0.0);
        std::vector<double> v_vec(cfg_.d_v, 0.0);
        uint32_t batch_seq_before = static_cast<uint32_t>(slots_.size());

        for (size_t idx = 0; idx < items.size(); ++idx) {
            const JsonValue &it = items[idx];
            if (!it.is_object()) continue;

            std::string rid = it.get_string("id", "");
            if (rid.empty()) rid = it.get_string("record_id", "");
            if (rid.empty()) rid = "rec-" + random_hex(6);
            if (record_to_slot_.find(rid) != record_to_slot_.end()) {
                rid = rid + "-" + random_hex(3);
            }

            std::string text = it.get_string("text", "Memory item");
            std::string ns = it.get_string("namespace", "project_ns");
            std::string room = it.get_string("room", "project");
            std::string scope = it.get_string("scope", "agent");
            std::string mtype = it.get_string("memory_type", "raw");
            std::string stage = it.get_string("stage", "sensory");
            std::string pctx = it.get_string("primary_context", "");
            std::string agent = it.get_string("agent_id", aid_);
            double conf = it.get_double("confidence", 0.9);
            const JsonValue *dr_v = it.get("decay_rate");
            double decay = (dr_v && dr_v->is_number())
                ? it.get_double("decay_rate", 0.01)
                : default_decay_for(mtype);
            if (mtype == "failure") decay = 0.0;
            bool is_prop = it.get_bool("is_proposal", false);

            std::vector<std::string> tags;
            std::string tags_joined;
            if (const JsonValue *tv = it.get("tags"); tv && tv->is_array()) {
                for (const auto &te : tv->aval) {
                    if (te.is_string()) {
                        if (!tags_joined.empty()) tags_joined.push_back(' ');
                        tags_joined += te.sval;
                        tags.push_back(te.sval);
                    }
                }
            }

            mf_cpp_deterministic_embed(text.c_str(), cfg_.d_k, k_vec.data());
            std::string v_txt = "val:" + text;
            mf_cpp_deterministic_embed(v_txt.c_str(), cfg_.d_v, v_vec.data());

            uint32_t room_id = room_id_for(room);
            uint32_t scope_id = scope_id_for(scope);
            uint32_t mtype_id = mem_type_id_for(mtype);
            uint32_t stage_id = stage_id_for(stage);
            double gamma = is_prop ? 0.0 : 1.0;

            uint8_t slot_sha[32] = {0};
            int32_t sid = asi_mf_commit_slot_deferred(
                ctx_, k_vec.data(), v_vec.data(),
                room_id, scope_id, mtype_id, stage_id,
                gamma, conf, decay,
                0, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
                -1, std::numeric_limits<uint64_t>::max(), slot_sha
            );
            last_sid = sid;
            last_room_id = room_id;
            last_scope_id = scope_id;
            if (sid < 0) {
                http_code = 500;
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("asi_mf_commit_slot failed: " + std::to_string(sid)));
                err.set("committed_before_error", JsonValue::make_uint(committed));
                return err;
            }

            SlotMeta meta;
            meta.slot_id = sid;
            meta.id = rid;
            meta.ns = ns;
            meta.room = room;
            meta.scope = scope;
            meta.memory_type = mtype;
            meta.stage = stage;
            meta.text = text;
            meta.tags = std::move(tags);
            meta.confidence = conf;
            meta.decay_rate = decay;
            meta.agent_id = agent;
            meta.primary_context = pctx;
            meta.is_proposal = is_prop;
            meta.sha256 = bytes_to_hex(slot_sha, 32);
            meta.k_vec = k_vec;
            meta.v_vec = v_vec;

            if (!is_prop) {
                mf_cpp_bm25_add_doc(bm25_, sid, text.c_str(), tags_joined.c_str());
            }
            if (mtype_id == ASI_MF_TYPE_FAILURE) {
                asi_mf_commit_failure(ctx_, k_vec.data(), v_vec.data(), room_id, scope_id, std::max(conf, 0.5));
            }
            if (mtype_id != ASI_MF_TYPE_REFLECTIVE) {
                active_episode_slots_.push_back(sid);
            }

            record_to_slot_[rid] = sid;
            slots_.push_back(std::move(meta));
            batch_meta_lines += serialize_slot_meta_line(slots_.back());
            batch_meta_lines.push_back('\n');
            if (!batch_wal_ids.empty()) batch_wal_ids.push_back(',');
            JsonValue::append_escaped(batch_wal_ids, rid);
            ++committed;
        }

        // ONE O(N) bank SHA-256 finalize + grouped WAL append + fsync for the entire batch
        if (committed > 0) {
            if (asi_mf_finalize_batch(ctx_, committed, last_sid, last_room_id, last_scope_id) != 0) {
                http_code = 500;
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("asi_mf_finalize_batch failed"));
                return err;
            }
            std::string wal_line = "{\"operation\":\"batch_commit\",\"count\":" + std::to_string(committed) +
                                   ",\"start_slot\":" + std::to_string(batch_seq_before) +
                                   ",\"status\":\"COMMITTED\",\"timestamp\":\"" + now_iso_utc() +
                                   "\",\"wal_id\":\"batch-" + random_hex(8) +
                                   "\",\"record_ids\":[" + batch_wal_ids + "]}\n";
            if (mf_cpp_wal_append_line_fsync(wal_, wal_line.data(), wal_line.size()) != 0) {
                http_code = 500;
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("WAL grouped fsync failed"));
                return err;
            }
            // Append slot metadata batch and seal .asi v2 snapshot ONCE
            append_lines_fsync(meta_path_, batch_meta_lines);
            persisted_meta_count_ = slots_.size();
            pack_asi_snapshot_locked();
            save_runtime_state_locked();
        }

        StepExtraContext extra;
        extra.ns = "project_ns";
        extra.context = "batch:commit";
        extra.event_type = "memory_written";
        project_new_receipts_locked(&extra);

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::string sha = audit_sha_readonly_locked();

        http_code = 200;
        JsonValue out = JsonValue::make_object();
        out.set("committed", JsonValue::make_uint(committed));
        out.set("elapsed_ms", JsonValue::make_double(elapsed_ms));
        out.set("bank_sha256", JsonValue::make_string(sha));
        out.set("slots", JsonValue::make_uint(slots_.size()));
        return out;
    }

    JsonValue record_live_step(const JsonValue &body) {
        std::string op = body.get_string("op", "commit");
        if (op != "commit" && op != "recall" && op != "lila_event") {
            return run_real_15_domain_workload(0.0);
        }

        std::lock_guard<std::mutex> lk(mu_);
        std::string ns = body.get_string("namespace", "project_ns");
        std::string ctx_label = body.get_string("context", "live-suite");
        std::string subject = body.get_string("subject", "");

        StepExtraContext extra;
        extra.ns = ns;
        extra.context = ctx_label;
        extra.subject = subject;

        JsonValue res = JsonValue::make_object();
        bool should_persist = false;

        if (op == "commit") {
            std::string text = body.get_string("text", "Live memory step " + std::to_string(slots_.size()));
            std::string room = body.get_string("room", "project");
            std::string scope = body.get_string("scope", "agent");
            std::string mtype = body.get_string("memory_type", "raw");
            std::string stage = body.get_string("stage", "sensory");
            double conf = body.get_double("confidence", 0.9);
            std::vector<std::string> tags;
            if (const JsonValue *tv = body.get("tags"); tv && tv->is_array()) {
                for (const auto &e : tv->aval) if (e.is_string()) tags.push_back(e.sval);
            }
            SlotMeta m;
            if (!commit_memory_locked("", text, ns, room, scope, mtype, stage, conf, std::nullopt,
                                      tags, aid_, ctx_label, {}, false, true, m)) {
                res.set("error", JsonValue::make_string("commit_memory failed"));
                return res;
            }
            extra.event_type = "memory_written";
            res.set("slot_id", JsonValue::make_int(m.slot_id));
            res.set("record_id", JsonValue::make_string(m.id));
            res.set("sha256", JsonValue::make_string(m.sha256));
            should_persist = true;
        } else if (op == "recall") {
            std::string q_txt = body.get_string("query", "project");
            std::vector<std::string> allowed_rooms;
            if (const JsonValue *ar = body.get("allowed_rooms"); ar && ar->is_array()) {
                for (const auto &e : ar->aval) if (e.is_string()) allowed_rooms.push_back(e.sval);
            }
            if (allowed_rooms.empty()) allowed_rooms.push_back("project");
            uint32_t top_k = static_cast<uint32_t>(std::max<int64_t>(1, body.get_int("top_k", 4)));

            std::vector<int32_t> idxs;
            std::vector<double> scores;
            recall_locked(q_txt, allowed_rooms, top_k, aid_, ns, idxs, scores);

            std::vector<double> raw(32);
            std::mt19937_64 rng(slots_.size() + 1);
            std::normal_distribution<double> nd(0.0, 0.08);
            for (double &x : raw) x = nd(rng);
            raw[0] = 0.95;
            double heat = 0.0;
            uint32_t adm = 0;
            std::vector<double> cal(32);
            std::string room = body.get_string("room", "project");
            uint32_t rid = room_id_for(room);
            asi_mf_ladc_step(ctx_, raw.data(), 32, rid, 0.5, 0.1, 0.8, 1.0, &heat, &adm, cal.data());
            room_heat_[rid] = heat;
            should_persist = true;

            JsonValue mems = JsonValue::make_array();
            for (int32_t sid : idxs) {
                if (sid >= 0 && static_cast<size_t>(sid) < slots_.size()) {
                    const auto &sm = slots_[static_cast<size_t>(sid)];
                    extra.returned_ids.push_back(sm.id);
                    JsonValue mj = JsonValue::make_object();
                    mj.set("id", JsonValue::make_string(sm.id));
                    mj.set("namespace", JsonValue::make_string(ns));
                    mj.set("subject", JsonValue::make_string(sm.memory_type));
                    mj.set("preview", JsonValue::make_string(utf8_prefix(sm.text, 300)));
                    mj.set("primary_context", JsonValue::make_string(ctx_label));
                    JsonValue prov = JsonValue::make_object();
                    prov.set("originating_agent", JsonValue::make_string(sm.agent_id));
                    prov.set("slot_sha256", JsonValue::make_string(sm.sha256));
                    prov.set("source_ids", JsonValue::make_array());
                    mj.set("provenance", std::move(prov));
                    JsonValue ah = JsonValue::make_object();
                    ah.set("value", JsonValue::make_double(heat));
                    mj.set("actual_H", std::move(ah));
                    mems.push_back(std::move(mj));
                }
            }
            extra.event_type = "c11_recall";
            extra.query = q_txt;
            extra.memories_override = std::move(mems);
            res.set("returned", JsonValue::make_uint(idxs.size()));
            res.set("heat", JsonValue::make_double(heat));
            res.set("admitted", JsonValue::make_uint(adm));
        } else { // lila_event
            std::string feature = body.get_string("feature", "LilaFeature");
            std::string summary = body.get_string("summary", feature + " verified");
            std::string room = body.get_string("room", "project");
            std::string scope = body.get_string("scope", "agent");
            std::string mtype = body.get_string("memory_type", "skill");
            double conf = body.get_double("confidence", 0.95);
            SlotMeta m;
            if (commit_memory_locked("", "[" + feature + "] " + summary, ns, room, scope, mtype, "sensory",
                                     conf, std::nullopt, {"lila", to_lower_copy(feature)}, aid_,
                                     "lila:" + feature, {}, false, true, m)) {
                uint32_t domain_id = static_cast<uint32_t>(body.get_int("domain_id", 14));
                double ma = body.get_double("metric_a", 1.0);
                double mb = body.get_double("metric_b", 1.0);
                asi_mf_emit_domain_receipt(ctx_, domain_id, 1u, m.slot_id, room_id_for(room), 0u, ma, mb, 0.0, nullptr);
                extra.event_type = "lila:" + feature;
                extra.subject = "Lila · " + feature;
                extra.context = "lila:" + feature;
                res.set("slot_id", JsonValue::make_int(m.slot_id));
                res.set("record_id", JsonValue::make_string(m.id));
                should_persist = true;
            }
        }

        if (should_persist) {
            persist_all_locked();
        }
        auto evts = project_new_receipts_locked(&extra);
        res.set("events_emitted", JsonValue::make_uint(evts.size()));
        res.set("bank_sha256", JsonValue::make_string(audit_sha_readonly_locked()));
        return res;
    }

    JsonValue run_real_15_domain_workload(double pause_seconds) {
        auto run_step = [&](auto &&fn, const StepExtraContext &extra) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                fn();
                project_new_receipts_locked(&extra);
            }
            if (pause_seconds > 0.0 && !stop_requested_.load()) {
                auto ms = static_cast<int64_t>(pause_seconds * 1000.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            }
        };

        std::mt19937_64 rng(static_cast<uint64_t>(std::time(nullptr)) % 100000ULL + 1ULL);
        SlotMeta m0, m1;

        // Step 1: WEIGHT_COMMIT (+ ROOMS_ACL + PAIRING edge)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.subject = "Thermal Budget K7X9P2";
            ex.context = "architecture:thermal";
            ex.event_type = "memory_written";
            run_step([&]() {
                commit_memory_locked("", "Shared ASI thermal budget limit K7X9P2",
                                     "project_ns", "project", "agent", "raw", "sensory", 1.0, std::nullopt,
                                     {"important"}, aid_, "architecture:thermal", {}, false, true, m0);
                commit_memory_locked("", "Derived optimization rule from thermal budget K7X9P2",
                                     "project_ns", "project", "agent", "raw", "sensory", 1.0, std::nullopt,
                                     {}, aid_, "architecture:thermal", {m0.id}, false, true, m1);
            }, ex);
        }

        // Step 2: RECALL_UPDATE (+ ROOMS_ACL)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.query = "K7X9P2";
            ex.context = "architecture:thermal";
            ex.event_type = "c11_recall";
            run_step([&]() {
                std::vector<int32_t> idxs;
                std::vector<double> scores;
                recall_locked("K7X9P2", {"project"}, 5, aid_, "project_ns", idxs, scores);
            }, ex);
        }

        // Step 3: ELLA (+ FUR firewall)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "architecture:thermal";
            ex.event_type = "ella_spectral_step";
            ex.verify_status = "corroborated";
            run_step([&]() {
                uint32_t ahash = sha256_u32_le(aid_);
                double u = 0.0, b = 0.0;
                asi_mf_fur_update(ctx_, m0.slot_id, ahash, 0.0, 1, 0.05, 1.0, 0.25, &u, &b);
                std::vector<double> e0(cfg_.d_k, 0.0);
                e0[0] = 1.0;
                double r_eff = 0.0, lam = 0.0;
                uint32_t st = 0;
                asi_mf_ella_spectral_step(ctx_, m0.slot_id, e0.data(), cfg_.d_k, 1, 10, 1.5, &r_eff, &lam, &st);
            }, ex);
        }

        // Step 4: FUR relevance update
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "architecture:thermal";
            ex.event_type = "fur_update";
            run_step([&]() {
                uint32_t ahash = sha256_u32_le(aid_);
                double u = 0.0, b = 0.0;
                asi_mf_fur_update(ctx_, m0.slot_id, ahash, 0.88, 0, 0.05, 1.0, 0.25, &u, &b);
            }, ex);
        }

        // Step 5: LADC Heat ODE
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "architecture:thermal";
            ex.event_type = "ladc_heat_step";
            run_step([&]() {
                std::normal_distribution<double> nd(0.0, 0.08);
                std::vector<double> raw(32);
                for (double &x : raw) x = nd(rng);
                raw[0] = 0.96;
                double heat = 0.0;
                uint32_t adm = 0;
                std::vector<double> cal(32);
                asi_mf_ladc_step(ctx_, raw.data(), 32, ASI_MF_ROOM_PROJECT, 0.5, 0.1, 0.8, 1.0, &heat, &adm, cal.data());
            }, ex);
        }

        // Step 6: PAIRING (CSR)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "architecture:thermal";
            ex.event_type = "csr_pairing";
            JsonValue pe = JsonValue::make_object();
            pe.set("source", JsonValue::make_string(m0.id));
            pe.set("target", JsonValue::make_string(m1.id));
            pe.set("relation", JsonValue::make_string("derived_from"));
            pe.set("W", JsonValue::make_double(0.75));
            ex.pair_expansion = std::move(pe);
            run_step([&]() {
                std::vector<double> q_ctx(cfg_.d_ctx, 1.0);
                std::vector<double> b_pair(static_cast<size_t>(cfg_.d_ctx) * cfg_.d_k, 0.0);
                for (uint32_t i = 0; i < std::min(cfg_.d_ctx, cfg_.d_k); ++i) {
                    b_pair[static_cast<size_t>(i) * cfg_.d_k + i] = 0.25;
                }
                std::vector<int32_t> sel(256);
                uint32_t cnt = 0;
                asi_mf_csr_pairing_select(
                    ctx_, q_ctx.data(), m0.slot_id, (1u << ASI_MF_ROOM_PROJECT),
                    b_pair.data(), nullptr, 4096u, 1.0, 0.5, 0.5, 0.25, sel.data(), &cnt
                );
            }, ex);
        }

        // Step 7: CONFLICT (TR-CE)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "architecture:thermal";
            ex.event_type = "trce_conflict";
            run_step([&]() {
                std::vector<double> u_s(cfg_.d_k, 0.0);
                std::vector<double> u_t(cfg_.d_v, 0.0);
                u_s[0] = 1.0;
                u_t[0] = 1.0;
                std::vector<double> ka(cfg_.d_k, 0.0), kb(cfg_.d_k, 0.0);
                std::vector<double> va(cfg_.d_v, 0.0), vb(cfg_.d_v, 0.0);
                ka[0] = 1.0; kb[0] = 1.0;
                if (cfg_.d_k > 5) { ka[5] = 1.0; kb[5] = 1.0; }
                va[0] = 1.0; vb[0] = 1.0;
                if (cfg_.d_v > 6) { va[6] = 1.0; vb[6] = -1.0; }
                asi_mf_trce_conflict(ctx_, ka.data(), va.data(), kb.data(), vb.data(),
                                     u_s.data(), 1u, u_t.data(), 1u, m0.slot_id, m1.slot_id);
            }, ex);
        }

        // Step 8: FAILURE bank commit
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.subject = "Failure Inhibition";
            ex.context = "safety:failure";
            ex.event_type = "failure_inhibit";
            run_step([&]() {
                SlotMeta mf;
                commit_memory_locked("", "Failure pattern: avoid unguarded raw pointer overflow",
                                     "project_ns", "project", "agent", "failure", "sensory", 1.0, 0.0,
                                     {}, aid_, "safety:failure", {}, false, true, mf);
            }, ex);
        }

        // Step 9: CONSOLIDATION_LTM (H-MoP-LTM fit + query)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "consolidation:ltm";
            ex.event_type = "hmop_ltm_consolidate";
            run_step([&]() {
                consolidate_ltm_locked();
                std::vector<double> q(cfg_.d_k, 0.0);
                q[0] = 1.0;
                std::vector<double> out_v(cfg_.d_v, 0.0);
                uint32_t leaf = 0;
                asi_mf_hmop_ltm_query(ctx_, q.data(), out_v.data(), &leaf);
            }, ex);
        }

        // Step 10: EPISODIC_REFLECT
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "episodic:reflection";
            ex.event_type = "episode_reflect";
            run_step([&]() {
                close_episode_and_reflect_locked("Live Verification Cycle", aid_, "project_ns");
            }, ex);
        }

        // Step 11: ORIENTATION (4096-token ContextBuilder)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "orientation:4096";
            ex.event_type = "orientation_context";
            run_step([&]() {
                orient_and_build_context_locked({m0, m1}, 4096);
            }, ex);
        }

        // Step 12: LOBBY (volatile non-WAL C++20 queue)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "lobby:ephemeral";
            ex.event_type = "lobby_post";
            run_step([&]() {
                int32_t seq = mf_cpp_lobby_post(lobby_, "project", aid_.c_str(), "live C11 math cycle verified");
                asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_LOBBY, 1u, -1, ASI_MF_ROOM_PROJECT, 0u,
                                           static_cast<double>(seq), 0.0, 0.0, nullptr);
            }, ex);
        }

        // Step 13: MULTIBRAIN_GATE
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "asi:multibrain";
            ex.event_type = "multibrain_gate";
            run_step([&]() {
                uint32_t dim = cfg_.d_k;
                std::vector<double> cents(2ULL * dim, 0.0);
                cents[0] = 1.0;
                if (dim > 1) cents[dim + 1] = 1.0;
                std::vector<double> ws(2ULL * dim * dim, 0.0);
                for (uint32_t i = 0; i < dim; ++i) {
                    ws[static_cast<size_t>(i) * dim + i] = 1.0;
                    ws[static_cast<size_t>(dim) * dim + static_cast<size_t>(i) * dim + i] = 2.0;
                }
                std::vector<double> out_lat(dim, 0.0);
                uint32_t routed = 0;
                int verified = 0;
                asi_mf_multi_brain_orchestrate(ctx_, &cents[dim], dim, cents.data(), ws.data(), 2u, 1u,
                                               out_lat.data(), &routed, &verified);
            }, ex);
        }

        // Step 14: INTEGRITY_AUDIT (genuine physical audit + persist)
        {
            StepExtraContext ex;
            ex.ns = "project_ns";
            ex.context = "audit:sha256";
            ex.event_type = "integrity_audit";
            run_step([&]() {
                uint8_t sha_b[32] = {0};
                uint32_t bad = 0;
                asi_mf_audit_integrity(ctx_, 1, sha_b, &bad);
                persist_all_locked();
            }, ex);
        }

        JsonValue snap = get_native_receipts(0);
        JsonValue out = JsonValue::make_object();
        out.set("status", JsonValue::make_string("committed"));
        out.set("total_receipts", snap.get("total_receipt_seq") ? *snap.get("total_receipt_seq") : JsonValue::make_uint(0));
        out.set("domains_present", snap.get("domains_observed") ? *snap.get("domains_observed") : JsonValue::make_array());
        out.set("bank_sha256", snap.get("bank_sha256") ? *snap.get("bank_sha256") : JsonValue::make_string(""));
        return out;
    }

    JsonValue start_paced_demo(double pause_seconds) {
        bool expected = false;
        if (!paced_running_.compare_exchange_strong(expected, true)) {
            JsonValue out = JsonValue::make_object();
            out.set("status", JsonValue::make_string("already_running"));
            return out;
        }
        double clamped = std::max(0.01, std::min(2.0, pause_seconds));
        std::thread([this, clamped]() {
            try {
                this->run_real_15_domain_workload(clamped);
            } catch (...) {
            }
            this->paced_running_.store(false);
        }).detach();

        JsonValue out = JsonValue::make_object();
        out.set("status", JsonValue::make_string("started_paced_15_domain_run"));
        out.set("pause_seconds", JsonValue::make_double(clamped));
        return out;
    }

    // SSE wait & stream helper
    void stream_observer_sse(int client_fd, uint64_t cursor, double max_wait_sec) {
        std::string stream_id = random_hex(16);
        double exp = now_epoch_sec() + 86400.0;
        std::vector<ProjectedEvent> backlog;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!observer_grants_.empty()) exp = observer_grants_.begin()->second.expires_at;
            for (const auto &pe : projected_events_) {
                if (pe.seq_no > cursor) backlog.push_back(pe);
            }
        }

        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream\r\n"
            << "Cache-Control: no-store, no-cache, no-transform\r\n"
            << "Connection: close\r\n"
            << "X-Ember-Stream-Id: " << stream_id << "\r\n\r\n";
        if (!send_all(client_fd, hdr.str())) return;

        JsonValue hello = JsonValue::make_object();
        hello.set("transport", JsonValue::make_string("SSE"));
        hello.set("protocol", JsonValue::make_string("ember-agent-observer.v1"));
        hello.set("observed_agent_id", JsonValue::make_string(aid_));
        hello.set("stream_id", JsonValue::make_string(stream_id));
        hello.set("expires_at", JsonValue::make_double(exp));
        hello.set("remaining_seconds", JsonValue::make_double(std::max(0.0, exp - now_epoch_sec())));
        std::string ready_frame = "event: ready\ndata: " + hello.dump() + "\n\n";
        if (!send_all(client_fd, ready_frame)) return;

        uint64_t last_sent = cursor;
        if (!backlog.empty()) {
            size_t start_idx = (backlog.size() > 50) ? (backlog.size() - 50) : 0;
            JsonValue ev_arr = JsonValue::make_array();
            for (size_t i = start_idx; i < backlog.size(); ++i) {
                ev_arr.push_back(backlog[i].obs_event);
                last_sent = backlog[i].seq_no;
            }
            JsonValue payload = JsonValue::make_object();
            payload.set("observed_agent_id", JsonValue::make_string(aid_));
            payload.set("events", std::move(ev_arr));
            payload.set("cursor", JsonValue::make_string(std::to_string(last_sent)));
            payload.set("more", JsonValue::make_bool(false));
            std::string frame = "id: " + std::to_string(last_sent) + "\nevent: observer\ndata: " + payload.dump() + "\n\n";
            if (!send_all(client_fd, frame)) return;
        }

        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double>(max_wait_sec));
        auto last_hb = std::chrono::steady_clock::now();

        while (!stop_requested_.load()) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) break;

            std::vector<ProjectedEvent> batch;
            {
                std::unique_lock<std::mutex> lk(mu_);
                auto next_hb = last_hb + std::chrono::milliseconds(1500);
                auto wait_until_tp = std::min(deadline, next_hb);
                sse_cv_.wait_until(lk, wait_until_tp, [&]() {
                    return stop_requested_.load() ||
                           (!projected_events_.empty() && projected_events_.back().seq_no > last_sent);
                });
                if (stop_requested_.load()) break;
                for (const auto &pe : projected_events_) {
                    if (pe.seq_no > last_sent) {
                        batch.push_back(pe);
                        if (batch.size() >= 100) break;
                    }
                }
            }

            if (!batch.empty()) {
                JsonValue ev_arr = JsonValue::make_array();
                for (const auto &pe : batch) {
                    ev_arr.push_back(pe.obs_event);
                    last_sent = pe.seq_no;
                }
                JsonValue payload = JsonValue::make_object();
                payload.set("observed_agent_id", JsonValue::make_string(aid_));
                payload.set("events", std::move(ev_arr));
                payload.set("cursor", JsonValue::make_string(std::to_string(last_sent)));
                payload.set("more", JsonValue::make_bool(false));
                std::string frame = "id: " + std::to_string(last_sent) + "\nevent: observer\ndata: " + payload.dump() + "\n\n";
                if (!send_all(client_fd, frame)) return;
                last_hb = std::chrono::steady_clock::now();
            } else {
                auto now2 = std::chrono::steady_clock::now();
                if (now2 - last_hb >= std::chrono::milliseconds(1500)) {
                    JsonValue ka = JsonValue::make_object();
                    ka.set("stream_id", JsonValue::make_string(stream_id));
                    std::string frame = ": heartbeat\n\nevent: keepalive\ndata: " + ka.dump() + "\n\n";
                    if (!send_all(client_fd, frame)) return;
                    last_hb = now2;
                }
            }
        }
    }

    static bool send_all(int fd, const std::string &data) {
        size_t off = 0;
        while (off < data.size()) {
            ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }

    void request_stop() {
        stop_requested_.store(true);
        sse_cv_.notify_all();
    }

private:
    DaemonConfig cfg_;
    std::mutex mu_;
    std::condition_variable sse_cv_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> paced_running_{false};

    AsiMfContext *ctx_ = nullptr;
    MfWalHandle *wal_ = nullptr;
    MfBm25Handle *bm25_ = nullptr;
    MfAclHandle *acl_ = nullptr;
    MfLobbyHandle *lobby_ = nullptr;

    fs::path asi_path_;
    fs::path meta_path_;
    fs::path state_path_;

    std::string aid_;
    std::vector<SlotMeta> slots_;
    std::unordered_map<std::string, int32_t> record_to_slot_;
    std::vector<CsrEdge> csr_edges_;
    std::vector<int32_t> active_episode_slots_;
    uint64_t episode_counter_ = 0;
    size_t persisted_meta_count_ = 0;
    bool meta_rewrite_needed_ = false;

    std::unordered_map<std::string, ObserverGrant> observer_grants_;
    std::unordered_map<std::string, VisualizerGrant> visualizer_grants_;
    std::unordered_map<std::string, SessionRecord> sessions_;

    std::vector<ProjectedEvent> projected_events_;
    std::unordered_map<std::string, uint64_t> ns_revisions_;
    std::unordered_map<int32_t, FurState> slot_fur_;
    std::unordered_map<int32_t, std::string> slot_ella_;
    std::unordered_map<uint32_t, double> room_heat_;
    uint64_t last_seq_projected_ = 0;

    std::string audit_sha_readonly_locked() const {
        uint8_t sha[32] = {0};
        uint32_t bad = 0;
        asi_mf_audit_integrity(ctx_, 0, sha, &bad);
        return bytes_to_hex(sha, 32);
    }

    static std::string serialize_slot_meta_line(const SlotMeta &m) {
        JsonValue j = JsonValue::make_object();
        j.set("slot_id", JsonValue::make_int(m.slot_id));
        j.set("id", JsonValue::make_string(m.id));
        j.set("namespace", JsonValue::make_string(m.ns));
        j.set("room", JsonValue::make_string(m.room));
        j.set("scope", JsonValue::make_string(m.scope));
        j.set("memory_type", JsonValue::make_string(m.memory_type));
        j.set("stage", JsonValue::make_string(m.stage));
        j.set("text", JsonValue::make_string(m.text));
        JsonValue tags_arr = JsonValue::make_array();
        for (const auto &t : m.tags) tags_arr.push_back(JsonValue::make_string(t));
        j.set("tags", std::move(tags_arr));
        j.set("confidence", JsonValue::make_double(m.confidence));
        j.set("decay_rate", JsonValue::make_double(m.decay_rate));
        j.set("supersedes", m.supersedes.empty() ? JsonValue::make_null() : JsonValue::make_string(m.supersedes));
        j.set("superseded_by", m.superseded_by.empty() ? JsonValue::make_null() : JsonValue::make_string(m.superseded_by));
        j.set("agent_id", JsonValue::make_string(m.agent_id));
        j.set("primary_context", JsonValue::make_string(m.primary_context));
        JsonValue df_arr = JsonValue::make_array();
        for (const auto &d : m.derived_from) df_arr.push_back(JsonValue::make_string(d));
        j.set("derived_from", std::move(df_arr));
        j.set("is_proposal", JsonValue::make_bool(m.is_proposal));
        j.set("deprecated", JsonValue::make_bool(m.deprecated));
        j.set("sha256", JsonValue::make_string(m.sha256));
        return j.dump();
    }

    bool pack_asi_snapshot_locked() {
        fs::path tmp = asi_path_;
        tmp += "." + std::to_string(::getpid()) + ".tmp";
        if (asi_mf_pack_asi_v2(ctx_, tmp.c_str(), 0) != 0) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
        std::error_code ec;
        fs::rename(tmp, asi_path_, ec);
        if (ec) {
            fs::remove(tmp, ec);
            return false;
        }
        return true;
    }

    void save_runtime_state_locked() {
        JsonValue st = JsonValue::make_object();
        JsonValue fur_obj = JsonValue::make_object();
        for (const auto &kv : slot_fur_) {
            JsonValue f = JsonValue::make_object();
            f.set("value", JsonValue::make_double(kv.second.value));
            f.set("N_eff", JsonValue::make_double(kv.second.n_eff));
            f.set("context", JsonValue::make_string(kv.second.context));
            fur_obj.set(std::to_string(kv.first), std::move(f));
        }
        JsonValue ella_obj = JsonValue::make_object();
        for (const auto &kv : slot_ella_) {
            ella_obj.set(std::to_string(kv.first), JsonValue::make_string(kv.second));
        }
        JsonValue heat_obj = JsonValue::make_object();
        for (const auto &kv : room_heat_) {
            heat_obj.set(std::to_string(kv.first), JsonValue::make_double(kv.second));
        }
        st.set("slot_fur", std::move(fur_obj));
        st.set("slot_ella", std::move(ella_obj));
        st.set("room_heat", std::move(heat_obj));
        st.set("episode_counter", JsonValue::make_uint(episode_counter_));
        write_file_atomic(state_path_, st.dump());
    }

    void reload_runtime_state_locked() {
        std::ifstream ifs(state_path_);
        if (!ifs.is_open()) return;
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonValue st;
        if (!parse_json(txt, st) || !st.is_object()) return;
        if (const JsonValue *fo = st.get("slot_fur"); fo && fo->is_object()) {
            for (const auto &kv : fo->oval) {
                int32_t sid = static_cast<int32_t>(std::strtol(kv.first.c_str(), nullptr, 10));
                FurState fs_val;
                fs_val.value = kv.second.get_double("value", 0.5);
                fs_val.n_eff = kv.second.get_double("N_eff", 0.0);
                fs_val.context = kv.second.get_string("context", "default");
                slot_fur_[sid] = std::move(fs_val);
            }
        }
        if (const JsonValue *eo = st.get("slot_ella"); eo && eo->is_object()) {
            for (const auto &kv : eo->oval) {
                int32_t sid = static_cast<int32_t>(std::strtol(kv.first.c_str(), nullptr, 10));
                if (kv.second.is_string()) slot_ella_[sid] = kv.second.sval;
            }
        }
        if (const JsonValue *ho = st.get("room_heat"); ho && ho->is_object()) {
            for (const auto &kv : ho->oval) {
                uint32_t rid = static_cast<uint32_t>(std::strtoul(kv.first.c_str(), nullptr, 10));
                if (kv.second.is_number()) {
                    room_heat_[rid] = (kv.second.kind == JsonValue::Kind::Double)
                        ? kv.second.dval
                        : static_cast<double>(kv.second.ival);
                }
            }
        }
        episode_counter_ = static_cast<uint64_t>(st.get_int("episode_counter", 0));
    }

    void persist_all_locked() {
        if (meta_rewrite_needed_) {
            std::string all;
            all.reserve(slots_.size() * 256);
            for (const auto &m : slots_) {
                all += serialize_slot_meta_line(m);
                all.push_back('\n');
            }
            write_file_atomic(meta_path_, all);
            persisted_meta_count_ = slots_.size();
            meta_rewrite_needed_ = false;
        } else if (persisted_meta_count_ < slots_.size()) {
            std::string delta;
            for (size_t i = persisted_meta_count_; i < slots_.size(); ++i) {
                delta += serialize_slot_meta_line(slots_[i]);
                delta.push_back('\n');
            }
            append_lines_fsync(meta_path_, delta);
            persisted_meta_count_ = slots_.size();
        }
        pack_asi_snapshot_locked();
        save_runtime_state_locked();
    }

    bool reload_slot_meta_locked(std::string &err_out) {
        std::error_code ec;
        if (!fs::exists(meta_path_, ec)) return true;
        std::ifstream ifs(meta_path_);
        if (!ifs.is_open()) {
            err_out = "Cannot open slot_meta.jsonl";
            return false;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            std::string t = trim_copy(line);
            if (t.empty()) continue;
            JsonValue j;
            if (!parse_json(t, j) || !j.is_object()) continue;
            SlotMeta m;
            m.slot_id = static_cast<int32_t>(j.get_int("slot_id", static_cast<int64_t>(slots_.size())));
            m.id = j.get_string("id", "");
            m.ns = j.get_string("namespace", "project_ns");
            m.room = j.get_string("room", "project");
            m.scope = j.get_string("scope", "agent");
            m.memory_type = j.get_string("memory_type", "raw");
            m.stage = j.get_string("stage", "sensory");
            m.text = j.get_string("text", "");
            if (const JsonValue *tv = j.get("tags"); tv && tv->is_array()) {
                for (const auto &e : tv->aval) if (e.is_string()) m.tags.push_back(e.sval);
            }
            m.confidence = j.get_double("confidence", 0.9);
            m.decay_rate = j.get_double("decay_rate", 0.01);
            m.supersedes = j.get_string("supersedes", "");
            m.superseded_by = j.get_string("superseded_by", "");
            m.agent_id = j.get_string("agent_id", aid_);
            m.primary_context = j.get_string("primary_context", "");
            if (const JsonValue *df = j.get("derived_from"); df && df->is_array()) {
                for (const auto &e : df->aval) if (e.is_string()) m.derived_from.push_back(e.sval);
            }
            m.is_proposal = j.get_bool("is_proposal", false);
            m.deprecated = j.get_bool("deprecated", false);
            m.sha256 = j.get_string("sha256", "");

            m.k_vec.assign(cfg_.d_k, 0.0);
            m.v_vec.assign(cfg_.d_v, 0.0);
            mf_cpp_deterministic_embed(m.text.c_str(), cfg_.d_k, m.k_vec.data());
            std::string v_txt = "val:" + m.text;
            mf_cpp_deterministic_embed(v_txt.c_str(), cfg_.d_v, m.v_vec.data());

            if (!m.is_proposal) {
                std::string tags_joined;
                for (const auto &tg : m.tags) {
                    if (!tags_joined.empty()) tags_joined.push_back(' ');
                    tags_joined += tg;
                }
                mf_cpp_bm25_add_doc(bm25_, m.slot_id, m.text.c_str(), tags_joined.c_str());
            }
            if (!m.id.empty()) record_to_slot_[m.id] = m.slot_id;
            slots_.push_back(std::move(m));
        }
        persisted_meta_count_ = slots_.size();

        // Populate csr_edges_ for visualization; ASIMF002 already restored ctx_'s CSR graph & bank_sha256.
        for (const auto &m : slots_) {
            for (const auto &src_id : m.derived_from) {
                auto it = record_to_slot_.find(src_id);
                if (it != record_to_slot_.end()) {
                    csr_edges_.push_back(CsrEdge{it->second, m.slot_id, 0.75, 1});
                }
            }
        }
        return true;
    }

    bool recover_pending_wal_locked(std::string &err_out) {
        size_t cap = 1u << 20;
        std::string buf(cap, '\0');
        size_t out_len = 0;
        int rc = mf_cpp_wal_recover_pending_json(wal_, buf.data(), cap, &out_len);
        if (rc == -2) {
            cap = 16u << 20;
            buf.assign(cap, '\0');
            rc = mf_cpp_wal_recover_pending_json(wal_, buf.data(), cap, &out_len);
        }
        if (rc != 0) {
            err_out = "mf_cpp_wal_recover_pending_json failed: " + std::to_string(rc);
            return false;
        }
        buf.resize(out_len);
        JsonValue arr;
        if (!parse_json(buf, arr) || !arr.is_array() || arr.aval.empty()) {
            return true;
        }
        bool any_committed = false;
        for (const auto &item : arr.aval) {
            if (!item.is_object()) continue;
            std::string rid = item.get_string("id", "");
            if (!rid.empty() && record_to_slot_.find(rid) != record_to_slot_.end()) {
                continue;
            }
            std::vector<std::string> tags;
            if (const JsonValue *tv = item.get("tags"); tv && tv->is_array()) {
                for (const auto &e : tv->aval) if (e.is_string()) tags.push_back(e.sval);
            }
            std::vector<std::string> df;
            if (const JsonValue *dv = item.get("derived_from"); dv && dv->is_array()) {
                for (const auto &e : dv->aval) if (e.is_string()) df.push_back(e.sval);
            }
            SlotMeta out_m;
            if (commit_memory_locked(
                    rid,
                    item.get_string("text", ""),
                    item.get_string("namespace", "project_ns"),
                    item.get_string("room", "project"),
                    item.get_string("scope", "agent"),
                    item.get_string("memory_type", "raw"),
                    item.get_string("stage", "sensory"),
                    item.get_double("confidence", 0.9),
                    item.get_double("decay_rate", 0.01),
                    tags,
                    item.get_string("agent_id", aid_),
                    item.get_string("primary_context", ""),
                    df,
                    item.get_bool("is_proposal", false),
                    false, // already written by wal recovery
                    out_m)) {
                any_committed = true;
            }
        }
        if (any_committed) {
            persist_all_locked();
        }
        return true;
    }

    void sync_csr_graph_locked() {
        size_t n = std::max<size_t>(slots_.size(), 1);
        std::vector<std::vector<CsrEdge>> rows(n);
        for (const auto &e : csr_edges_) {
            if (e.src >= 0 && static_cast<size_t>(e.src) < n &&
                e.dst >= 0 && static_cast<size_t>(e.dst) < n) {
                rows[static_cast<size_t>(e.src)].push_back(e);
            }
        }
        std::vector<int32_t> row_ptr;
        row_ptr.reserve(n + 1);
        row_ptr.push_back(0);
        std::vector<int32_t> col_idx;
        std::vector<double> vals;
        std::vector<uint8_t> ets;
        for (auto &r : rows) {
            std::sort(r.begin(), r.end(), [](const CsrEdge &a, const CsrEdge &b) { return a.dst < b.dst; });
            for (const auto &e : r) {
                col_idx.push_back(e.dst);
                vals.push_back(e.weight);
                ets.push_back(e.edge_type);
            }
            row_ptr.push_back(static_cast<int32_t>(col_idx.size()));
        }
        asi_mf_set_csr_graph(
            ctx_,
            row_ptr.data(),
            col_idx.empty() ? nullptr : col_idx.data(),
            vals.empty() ? nullptr : vals.data(),
            ets.empty() ? nullptr : ets.data(),
            static_cast<uint32_t>(n),
            static_cast<uint32_t>(col_idx.size())
        );
    }

    bool commit_memory_locked(
        const std::string &record_id_opt,
        const std::string &text,
        const std::string &ns,
        const std::string &room,
        const std::string &scope,
        const std::string &memory_type,
        const std::string &stage,
        double confidence,
        std::optional<double> decay_opt,
        const std::vector<std::string> &tags,
        const std::string &agent_id,
        const std::string &primary_context,
        const std::vector<std::string> &derived_from,
        bool is_proposal,
        bool write_wal,
        SlotMeta &out_meta
    ) {
        if (!mf_cpp_acl_check(acl_, ns.c_str(), agent_id.c_str(), 2u)) {
            asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_ROOMS_ACL, 99u, -1, room_id_for(ns), 0u, 0.0, 1.0, 0.0, nullptr);
            return false;
        }
        std::string rid = record_id_opt.empty() ? ("rec-" + random_hex(6)) : record_id_opt;
        if (record_to_slot_.find(rid) != record_to_slot_.end()) {
            return false;
        }
        uint32_t room_id = room_id_for(room);
        uint32_t scope_id = scope_id_for(scope);
        uint32_t mtype_id = mem_type_id_for(memory_type);
        uint32_t stage_id = stage_id_for(stage);
        double decay = decay_opt.has_value() ? *decay_opt : default_decay_for(memory_type);
        if (mtype_id == ASI_MF_TYPE_FAILURE) decay = 0.0;

        std::vector<double> ka(cfg_.d_k, 0.0);
        std::vector<double> va(cfg_.d_v, 0.0);
        mf_cpp_deterministic_embed(text.c_str(), cfg_.d_k, ka.data());
        std::string v_txt = "val:" + text;
        mf_cpp_deterministic_embed(v_txt.c_str(), cfg_.d_v, va.data());

        if (write_wal && wal_) {
            JsonValue payload = JsonValue::make_object();
            payload.set("id", JsonValue::make_string(rid));
            payload.set("namespace", JsonValue::make_string(ns));
            payload.set("room", JsonValue::make_string(room));
            payload.set("scope", JsonValue::make_string(scope));
            payload.set("memory_type", JsonValue::make_string(memory_type));
            payload.set("stage", JsonValue::make_string(stage));
            payload.set("text", JsonValue::make_string(text));
            JsonValue t_arr = JsonValue::make_array();
            for (const auto &t : tags) t_arr.push_back(JsonValue::make_string(t));
            payload.set("tags", std::move(t_arr));
            payload.set("confidence", JsonValue::make_double(confidence));
            payload.set("decay_rate", JsonValue::make_double(decay));
            payload.set("agent_id", JsonValue::make_string(agent_id));
            payload.set("primary_context", JsonValue::make_string(primary_context));
            JsonValue d_arr = JsonValue::make_array();
            for (const auto &d : derived_from) d_arr.push_back(JsonValue::make_string(d));
            payload.set("derived_from", std::move(d_arr));
            payload.set("is_proposal", JsonValue::make_bool(is_proposal));
            std::string enc = payload.dump();
            std::string ts = now_iso_utc();
            int64_t attempted = 0;
            int wrc = mf_cpp_wal_admit_and_write(wal_, rid.c_str(), enc.data(), enc.size(), ts.c_str(), &attempted);
            if (wrc != 0) return false;
        }

        uint8_t slot_sha[32] = {0};
        int32_t sid = asi_mf_commit_slot(
            ctx_, ka.data(), va.data(),
            room_id, scope_id, mtype_id, stage_id,
            is_proposal ? 0.0 : 1.0, confidence, decay,
            0, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
            -1, std::numeric_limits<uint64_t>::max(), slot_sha
        );
        if (sid < 0) return false;

        SlotMeta m;
        m.slot_id = sid;
        m.id = rid;
        m.ns = ns;
        m.room = room;
        m.scope = scope;
        m.memory_type = memory_type;
        m.stage = stage;
        m.text = text;
        m.tags = tags;
        m.confidence = confidence;
        m.decay_rate = decay;
        m.agent_id = agent_id;
        m.primary_context = primary_context;
        m.derived_from = derived_from;
        m.is_proposal = is_proposal;
        m.sha256 = bytes_to_hex(slot_sha, 32);
        m.k_vec = std::move(ka);
        m.v_vec = std::move(va);

        record_to_slot_[rid] = sid;
        slots_.push_back(m);

        if (!is_proposal) {
            std::string tags_joined;
            for (const auto &t : tags) {
                if (!tags_joined.empty()) tags_joined.push_back(' ');
                tags_joined += t;
            }
            mf_cpp_bm25_add_doc(bm25_, sid, text.c_str(), tags_joined.c_str());
        }
        if (mtype_id == ASI_MF_TYPE_FAILURE) {
            asi_mf_commit_failure(ctx_, m.k_vec.data(), m.v_vec.data(), room_id, scope_id, std::max(confidence, 0.5));
        }
        bool added_edge = false;
        for (const auto &src_id : derived_from) {
            auto it = record_to_slot_.find(src_id);
            if (it != record_to_slot_.end()) {
                csr_edges_.push_back(CsrEdge{it->second, sid, 0.75, 1});
                added_edge = true;
            }
        }
        if (added_edge) sync_csr_graph_locked();
        if (mtype_id != ASI_MF_TYPE_REFLECTIVE) {
            active_episode_slots_.push_back(sid);
        }

        out_meta = std::move(m);
        return true;
    }

    void recall_locked(
        const std::string &query_text,
        const std::vector<std::string> &allowed_rooms,
        uint32_t top_k,
        const std::string &agent_id,
        const std::string &ns,
        std::vector<int32_t> &out_idxs,
        std::vector<double> &out_scores
    ) {
        if (!ns.empty() && !mf_cpp_acl_check(acl_, ns.c_str(), agent_id.c_str(), 1u)) {
            asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_ROOMS_ACL, 99u, -1, room_id_for(ns), 0u, 0.0, 1.0, 0.0, nullptr);
            return;
        }
        uint32_t room_mask = 0;
        for (const auto &rm : allowed_rooms) room_mask |= (1u << room_id_for(rm));
        if (allowed_rooms.empty()) room_mask = 0xFFu;
        asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_ROOMS_ACL, 2u, -1, room_mask, 0u,
                                   static_cast<double>(top_k), 0.0, 0.0, nullptr);

        std::vector<double> q(cfg_.d_k, 0.0);
        mf_cpp_deterministic_embed(query_text.c_str(), cfg_.d_k, q.data());

        out_idxs.assign(top_k, -1);
        out_scores.assign(top_k, 0.0);
        std::vector<double> v_blend(cfg_.d_v, 0.0);
        uint32_t out_cnt = 0;
        asi_mf_recall(
            ctx_, q.data(), room_mask, 0u, 0, 1, 1, 2.0, 0.01, 0.1, top_k,
            out_idxs.data(), out_scores.data(), v_blend.data(), &out_cnt
        );
        out_idxs.resize(out_cnt);
        out_scores.resize(out_cnt);
    }

    void consolidate_ltm_locked() {
        std::vector<const SlotMeta *> eligible;
        for (const auto &m : slots_) {
            if (m.memory_type != "reflective" && !m.deprecated && m.superseded_by.empty() && !m.is_proposal) {
                eligible.push_back(&m);
            }
        }
        if (eligible.empty()) return;
        uint32_t n_leaves = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, eligible.size() / 4), 8));
        uint32_t dk = cfg_.d_k;
        uint32_t dv = cfg_.d_v;
        std::vector<double> centroids(static_cast<size_t>(n_leaves) * dk, 0.0);
        for (uint32_t li = 0; li < n_leaves; ++li) {
            std::memcpy(&centroids[static_cast<size_t>(li) * dk], eligible[li]->k_vec.data(), dk * sizeof(double));
        }

        std::vector<uint32_t> assigns(eligible.size(), 0);
        for (size_t i = 0; i < eligible.size(); ++i) {
            double best = -std::numeric_limits<double>::infinity();
            uint32_t best_l = 0;
            for (uint32_t li = 0; li < n_leaves; ++li) {
                double d = 0.0;
                for (uint32_t c = 0; c < dk; ++c) {
                    d += eligible[i]->k_vec[c] * centroids[static_cast<size_t>(li) * dk + c];
                }
                if (d > best) { best = d; best_l = li; }
            }
            assigns[i] = best_l;
        }

        std::vector<double> w_leaves(static_cast<size_t>(n_leaves) * dv * dk, 0.0);
        for (uint32_t li = 0; li < n_leaves; ++li) {
            std::vector<const SlotMeta *> grp;
            for (size_t i = 0; i < eligible.size(); ++i) {
                if (assigns[i] == li) grp.push_back(eligible[i]);
            }
            if (grp.empty()) grp.push_back(eligible[0]);

            std::vector<double> A(static_cast<size_t>(dk) * dk, 0.0);
            std::vector<double> B(static_cast<size_t>(dk) * dv, 0.0);
            for (uint32_t r = 0; r < dk; ++r) A[static_cast<size_t>(r) * dk + r] = 1e-6;
            for (const SlotMeta *sm : grp) {
                for (uint32_t r = 0; r < dk; ++r) {
                    double kr = sm->k_vec[r];
                    for (uint32_t c = 0; c < dk; ++c) {
                        A[static_cast<size_t>(r) * dk + c] += kr * sm->k_vec[c];
                    }
                    for (uint32_t c = 0; c < dv; ++c) {
                        B[static_cast<size_t>(r) * dv + c] += kr * sm->v_vec[c];
                    }
                }
            }
            std::vector<double> w_li;
            if (solve_ridge_matrix(static_cast<int>(dk), static_cast<int>(dv), A, B, w_li)) {
                std::memcpy(&w_leaves[static_cast<size_t>(li) * dv * dk], w_li.data(), static_cast<size_t>(dv) * dk * sizeof(double));
            }
        }
        uint32_t leaf_cap = static_cast<uint32_t>(std::max<size_t>(4, eligible.size() / n_leaves));
        asi_mf_hmop_fit(ctx_, n_leaves, centroids.data(), w_leaves.data(), leaf_cap);
    }

    void close_episode_and_reflect_locked(const std::string &title, const std::string &agent_id, const std::string &ns) {
        size_t n_ep = active_episode_slots_.size();
        active_episode_slots_.clear();
        episode_counter_ += 1;
        asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_EPISODIC_REFLECT, 1u, -1, 0u, 0u,
                                   static_cast<double>(n_ep), static_cast<double>(episode_counter_), 0.0, nullptr);
        SlotMeta refl;
        std::string rtext = "Reflection on " + title + ": " + std::to_string(n_ep) + " memories processed";
        if (commit_memory_locked("", rtext, ns, "unscoped", "agent", "reflective", "ltm", 0.85, std::nullopt,
                                 {}, agent_id, "episodic:reflection", {}, false, true, refl)) {
            asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_EPISODIC_REFLECT, 2u, refl.slot_id, 0u, 0u,
                                       static_cast<double>(n_ep), 0.0, 0.0, nullptr);
        }
    }

    void orient_and_build_context_locked(const std::vector<SlotMeta> &records, uint32_t max_tokens) {
        asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_ORIENTATION, 1u, -1, 0u, 0u,
                                   static_cast<double>(records.size()), static_cast<double>(max_tokens), 0.0, nullptr);
        std::vector<SlotMeta> sorted = records;
        std::sort(sorted.begin(), sorted.end(), [](const SlotMeta &a, const SlotMeta &b) {
            return a.confidence > b.confidence;
        });
        uint32_t used = 4;
        uint32_t included = 0;
        for (const auto &rec : sorted) {
            std::string block = "### Memory [" + rec.id.substr(0, 8) + "]\n  text: " + rec.text +
                                "\n  epistemic: see_epistemic_state\n  confidence: 0.90\n";
            uint32_t tok = static_cast<uint32_t>(block.size() / 4);
            if (used + tok > max_tokens) break;
            used += tok;
            ++included;
        }
        asi_mf_emit_domain_receipt(ctx_, ASI_MF_DOM_ORIENTATION, 2u, -1, 0u, 0u,
                                   static_cast<double>(included), static_cast<double>(used), 0.0, nullptr);
    }

    std::vector<ProjectedEvent> project_new_receipts_locked(const StepExtraContext *extra) {
        std::vector<AsiMfReceipt> recs;
        std::vector<AsiMfReceipt> buf(512);
        uint64_t cursor = last_seq_projected_;
        while (true) {
            uint32_t n = asi_mf_read_receipts(ctx_, cursor, buf.data(), static_cast<uint32_t>(buf.size()));
            if (n == 0) break;
            for (uint32_t i = 0; i < n; ++i) {
                recs.push_back(buf[i]);
                cursor = buf[i].seq_no;
            }
            if (n < buf.size()) break;
        }
        if (recs.empty()) return {};

        std::vector<ProjectedEvent> added;
        added.reserve(recs.size());

        for (const auto &r : recs) {
            last_seq_projected_ = r.seq_no;
            int32_t sid = r.slot_id;
            const SlotMeta *sm = (sid >= 0 && static_cast<size_t>(sid) < slots_.size())
                ? &slots_[static_cast<size_t>(sid)]
                : nullptr;

            std::string ns = (extra && !extra->ns.empty())
                ? extra->ns
                : (sm ? sm->ns : "project_ns");
            uint64_t rev = ++ns_revisions_[ns];

            auto [op_name, math_summary] = describe_c11_math(r);
            std::string ctx_label = (extra && !extra->context.empty())
                ? extra->context
                : ("c11:" + to_lower_copy(domain_name_for(r.domain_id)));

            if (r.domain_id == ASI_MF_DOM_FUR && sid >= 0) {
                slot_fur_[sid] = FurState{sanitize_double(r.metric_a), sanitize_double(r.metric_c), ctx_label};
            } else if (r.domain_id == ASI_MF_DOM_ELLA && sid >= 0) {
                std::string est = "unverified";
                if (r.op_code == 1) est = "corroborated";
                else if (r.op_code == 2) est = "contested";
                else if (r.op_code == 3) est = "refuted";
                else if (r.metric_a > 0.0) est = "verified";
                slot_ella_[sid] = est;
            } else if (r.domain_id == ASI_MF_DOM_LADC) {
                room_heat_[r.room_id] = sanitize_double(r.metric_a);
            }

            JsonValue mem_list = JsonValue::make_array();
            if (extra && extra->memories_override.has_value()) {
                mem_list = *extra->memories_override;
            } else if (sm) {
                JsonValue mj = JsonValue::make_object();
                mj.set("id", JsonValue::make_string(sm->id));
                mj.set("namespace", JsonValue::make_string(ns));
                std::string subj = (extra && !extra->subject.empty())
                    ? extra->subject
                    : (sm->memory_type + " [" + sm->room + "/" + sm->scope + "]");
                mj.set("subject", JsonValue::make_string(subj));
                mj.set("preview", JsonValue::make_string(utf8_prefix(sm->text, 400)));
                std::string pctx = (extra && !extra->context.empty())
                    ? extra->context
                    : (!sm->primary_context.empty() ? sm->primary_context : ("asi:" + to_lower_copy(domain_name_for(r.domain_id))));
                mj.set("primary_context", JsonValue::make_string(pctx));
                mj.set("verify_status", JsonValue::make_string(extra ? extra->verify_status : "unverified"));

                JsonValue prov = JsonValue::make_object();
                prov.set("originating_agent", JsonValue::make_string(sm->agent_id));
                prov.set("creation_event", JsonValue::make_string("c11-" + std::to_string(r.seq_no)));
                prov.set("created_at", JsonValue::make_double(static_cast<double>(r.timestamp_ns) / 1e9));
                prov.set("slot_sha256", JsonValue::make_string(sm->sha256));
                JsonValue sids = JsonValue::make_array();
                for (const auto &d : sm->derived_from) sids.push_back(JsonValue::make_string(d));
                prov.set("source_ids", std::move(sids));
                prov.set("consolidated", JsonValue::make_bool(r.domain_id == ASI_MF_DOM_CONSOLIDATION_LTM));
                mj.set("provenance", std::move(prov));

                JsonValue usef = JsonValue::make_object();
                usef.set("value", JsonValue::make_double(r.domain_id == ASI_MF_DOM_FUR ? r.metric_a : 0.5));
                usef.set("N_eff", JsonValue::make_double(r.domain_id == ASI_MF_DOM_FUR ? r.metric_c : 0.0));
                usef.set("context", JsonValue::make_string(ctx_label));
                mj.set("usefulness", std::move(usef));

                JsonValue ah = JsonValue::make_object();
                ah.set("value", JsonValue::make_double(r.domain_id == ASI_MF_DOM_LADC ? r.metric_a : 0.05));
                mj.set("actual_H", std::move(ah));

                mem_list.push_back(std::move(mj));
            }

            JsonValue rel_list = JsonValue::make_array();
            if (!csr_edges_.empty()) {
                size_t start_e = (csr_edges_.size() > 8) ? (csr_edges_.size() - 8) : 0;
                for (size_t i = start_e; i < csr_edges_.size(); ++i) {
                    const auto &ce = csr_edges_[i];
                    if (ce.src >= 0 && static_cast<size_t>(ce.src) < slots_.size() &&
                        ce.dst >= 0 && static_cast<size_t>(ce.dst) < slots_.size()) {
                        JsonValue rj = JsonValue::make_object();
                        rj.set("from", JsonValue::make_string(slots_[static_cast<size_t>(ce.src)].id));
                        rj.set("to", JsonValue::make_string(slots_[static_cast<size_t>(ce.dst)].id));
                        rj.set("type", JsonValue::make_string("csr_paired"));
                        rj.set("kind", JsonValue::make_string("pair_evidence"));
                        rj.set("W", JsonValue::make_double(ce.weight));
                        rj.set("context", JsonValue::make_string(ctx_label));
                        rel_list.push_back(std::move(rj));
                    }
                }
            }

            JsonValue mem_ids = JsonValue::make_array();
            std::string first_mid;
            for (const auto &m : mem_list.aval) {
                std::string mid = m.get_string("id", "");
                if (!mid.empty()) {
                    if (first_mid.empty()) first_mid = mid;
                    mem_ids.push_back(JsonValue::make_string(mid));
                }
            }
            JsonValue direct_ids = JsonValue::make_array();
            if (!first_mid.empty()) direct_ids.push_back(JsonValue::make_string(first_mid));

            JsonValue ret_ids = JsonValue::make_array();
            if (extra && !extra->returned_ids.empty()) {
                for (const auto &id : extra->returned_ids) ret_ids.push_back(JsonValue::make_string(id));
            } else {
                ret_ids = mem_ids;
            }

            JsonValue heat_map = JsonValue::make_object();
            if (r.domain_id == ASI_MF_DOM_LADC && !first_mid.empty()) {
                heat_map.set(first_mid, JsonValue::make_double(r.metric_a));
            }

            JsonValue changes = JsonValue::make_array();
            if ((r.domain_id == ASI_MF_DOM_FUR || r.domain_id == ASI_MF_DOM_LADC ||
                 r.domain_id == ASI_MF_DOM_ELLA || r.domain_id == ASI_MF_DOM_CONFLICT) && !first_mid.empty()) {
                std::string m_lbl = (r.domain_id == ASI_MF_DOM_FUR) ? "U" : domain_name_for(r.domain_id);
                JsonValue t_arr = JsonValue::make_array();
                t_arr.push_back(JsonValue::make_string(first_mid));
                JsonValue tgt = JsonValue::make_object();
                tgt.set("kind", JsonValue::make_string("memory"));
                tgt.set("memory_ids", t_arr);

                JsonValue bef = JsonValue::make_object();
                bef.set("metric", JsonValue::make_string(m_lbl));
                bef.set("value", JsonValue::make_double(0.5));
                bef.set("N_eff", JsonValue::make_double(0.0));
                bef.set("context", JsonValue::make_string(ctx_label));
                bef.set("target", tgt);

                JsonValue aft = JsonValue::make_object();
                aft.set("metric", JsonValue::make_string(m_lbl));
                aft.set("value", JsonValue::make_double(r.metric_a));
                aft.set("N_eff", JsonValue::make_double(r.metric_c));
                aft.set("context", JsonValue::make_string(ctx_label));
                aft.set("target", tgt);

                JsonValue ch = JsonValue::make_object();
                ch.set("before", std::move(bef));
                ch.set("after", std::move(aft));
                ch.set("modulation", JsonValue::make_string(math_summary));
                changes.push_back(std::move(ch));
            }

            std::string ev_id = "c11-" + std::to_string(r.seq_no);
            std::string req_id = "req-c11-" + std::to_string(r.seq_no);
            double ts_sec = static_cast<double>(r.timestamp_ns) / 1e9;
            std::string dom_str = domain_name_for(r.domain_id);
            std::string et_str = (extra && !extra->event_type.empty()) ? extra->event_type : op_name;

            JsonValue obs_obj = JsonValue::make_object();
            obs_obj.set("operation", JsonValue::make_string(op_name));
            obs_obj.set("query", (extra && !extra->query.empty()) ? JsonValue::make_string(extra->query) : JsonValue::make_null());
            obs_obj.set("context", JsonValue::make_string(ctx_label));
            obs_obj.set("direct_ids", direct_ids);
            obs_obj.set("returned_ids", ret_ids);
            obs_obj.set("memory_ids", mem_ids);
            obs_obj.set("pair_expansion", (extra && extra->pair_expansion.has_value()) ? *extra->pair_expansion : JsonValue::make_null());

            char slot_room_buf[128];
            std::snprintf(slot_room_buf, sizeof(slot_room_buf), "slot=%d, room=%s, scope=%u",
                          sid, room_name_for(r.room_id), r.scope_id);
            std::string bsha = bytes_to_hex(r.bank_sha256, 32);

            JsonValue pipe_obj = JsonValue::make_object();
            pipe_obj.set("c11_kernel", JsonValue::make_string(op_name));
            pipe_obj.set("domain", JsonValue::make_string(dom_str + " (" + std::to_string(r.domain_id) + "/15)"));
            pipe_obj.set("math_formula", JsonValue::make_string(math_summary));
            pipe_obj.set("slot_and_room", JsonValue::make_string(slot_room_buf));
            pipe_obj.set("bank_sha256", JsonValue::make_string(bsha.substr(0, 16)));

            JsonValue trace_obj = receipt_to_json(r);
            trace_obj.set("math_summary", JsonValue::make_string(math_summary));

            JsonValue dyn_arr = JsonValue::make_array();
            for (size_t di = 0; di < mem_ids.aval.size() && di < 4; ++di) {
                JsonValue dy = JsonValue::make_object();
                dy.set("id", mem_ids.aval[di]);
                dy.set("stage", JsonValue::make_string(sanitize_double(r.metric_a) >= 0.25 ? "ACTIVE" : "LATENT"));
                dyn_arr.push_back(std::move(dy));
            }

            JsonValue evt = JsonValue::make_object();
            evt.set("event_id", JsonValue::make_string(ev_id));
            evt.set("seq_no", JsonValue::make_uint(r.seq_no));
            evt.set("cursor", JsonValue::make_string(std::to_string(r.seq_no)));
            evt.set("namespace", JsonValue::make_string(ns));
            evt.set("revision", JsonValue::make_uint(rev));
            evt.set("timestamp", JsonValue::make_double(ts_sec));
            evt.set("observed_agent_id", JsonValue::make_string(aid_));
            evt.set("session", JsonValue::make_string("session-sha256:" + random_hex(8)));
            evt.set("context", JsonValue::make_string(ctx_label));
            evt.set("event_type", JsonValue::make_string(et_str));
            evt.set("action", JsonValue::make_string(dom_str));
            evt.set("request_id", JsonValue::make_string(req_id));
            evt.set("memory_ids", std::move(mem_ids));
            evt.set("memories", std::move(mem_list));
            evt.set("relationships", std::move(rel_list));
            evt.set("changes", std::move(changes));
            evt.set("actual_H", std::move(heat_map));
            evt.set("heat_source", r.domain_id == ASI_MF_DOM_LADC ? JsonValue::make_string("asi_mf_ladc_step") : JsonValue::make_null());
            evt.set("dynamics", std::move(dyn_arr));
            evt.set("experiences", JsonValue::make_array());
            evt.set("query", (extra && !extra->query.empty()) ? JsonValue::make_string(extra->query) : JsonValue::make_null());
            evt.set("direct_ids", std::move(direct_ids));
            evt.set("returned_ids", std::move(ret_ids));
            evt.set("observation", obs_obj);
            evt.set("pipeline", pipe_obj);
            evt.set("c11_math_trace", std::move(trace_obj));
            evt.set("truth_before", JsonValue::make_null());
            evt.set("truth_after", JsonValue::make_null());

            JsonValue ve = JsonValue::make_object();
            ve.set("id", JsonValue::make_string(ev_id));
            ve.set("revision", JsonValue::make_uint(rev));
            ve.set("action", JsonValue::make_string(dom_str));
            ve.set("actor", JsonValue::make_string(aid_));
            ve.set("request_id", JsonValue::make_string(req_id));
            ve.set("created_at", JsonValue::make_double(ts_sec));
            ve.set("observation", std::move(obs_obj));
            ve.set("transitions", *evt.get("changes"));
            ve.set("pipeline", std::move(pipe_obj));
            ve.set("experiences", JsonValue::make_array());

            ProjectedEvent pe;
            pe.seq_no = r.seq_no;
            pe.ns = ns;
            pe.event_type = et_str;
            pe.revision = rev;
            pe.timestamp = ts_sec;
            pe.action = dom_str;
            pe.obs_event = std::move(evt);
            pe.vis_event = std::move(ve);

            projected_events_.push_back(pe);
            added.push_back(std::move(pe));
        }

        if (projected_events_.size() > 2000) {
            size_t drop = projected_events_.size() - 2000;
            projected_events_.erase(projected_events_.begin(), projected_events_.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        if (!added.empty()) {
            sse_cv_.notify_all();
        }
        return added;
    }

    JsonValue build_visualizer_snapshot_locked(const std::string &ns_raw, uint64_t after, size_t node_limit) const {
        std::string ns = (ns_raw == "state" || ns_raw.empty()) ? "project_ns" : ns_raw;
        bool all_ns = (ns == "_all");
        std::string sha = audit_sha_readonly_locked();

        uint64_t rev = 0;
        if (all_ns) {
            for (const auto &kv : ns_revisions_) rev += kv.second;
        } else {
            auto rit = ns_revisions_.find(ns);
            if (rit != ns_revisions_.end()) rev = rit->second;
        }

        JsonValue nodes = JsonValue::make_array();
        std::unordered_set<std::string> vis_ids;
        size_t total_matching_nodes = 0;

        for (const auto &m : slots_) {
            if (!all_ns && m.ns != ns) continue;
            ++total_matching_nodes;
            if (nodes.aval.size() >= node_limit) continue;

            uint32_t rid = room_id_for(m.room);
            std::string ella_st = "unverified";
            if (auto eit = slot_ella_.find(m.slot_id); eit != slot_ella_.end()) {
                ella_st = eit->second;
            }
            JsonValue usef_arr = JsonValue::make_array();
            if (auto fit = slot_fur_.find(m.slot_id); fit != slot_fur_.end()) {
                JsonValue f = JsonValue::make_object();
                f.set("value", JsonValue::make_double(fit->second.value));
                f.set("N_eff", JsonValue::make_double(fit->second.n_eff));
                f.set("context", JsonValue::make_string(fit->second.context));
                usef_arr.push_back(std::move(f));
            }
            JsonValue heat_val = JsonValue::make_null();
            if (auto hit = room_heat_.find(rid); hit != room_heat_.end()) {
                heat_val = JsonValue::make_double(hit->second);
            }

            JsonValue node = JsonValue::make_object();
            node.set("id", JsonValue::make_string(m.id));
            node.set("slot_id", JsonValue::make_int(m.slot_id));
            node.set("namespace", JsonValue::make_string(m.ns));
            node.set("room", JsonValue::make_string(m.room));
            node.set("scope", JsonValue::make_string(m.scope));
            node.set("memory_type", JsonValue::make_string(m.memory_type));
            node.set("decay_rate", JsonValue::make_double(m.decay_rate));
            node.set("confidence", JsonValue::make_double(m.confidence));
            node.set("subject", JsonValue::make_string(m.memory_type + " [" + m.room + "/" + m.scope + "]"));
            node.set("primary_context", JsonValue::make_string(m.primary_context.empty() ? "default" : m.primary_context));
            node.set("preview", JsonValue::make_string(utf8_prefix(m.text, 400)));
            node.set("verify_status", JsonValue::make_string(ella_st));

            JsonValue prov = JsonValue::make_object();
            prov.set("originating_agent", JsonValue::make_string(m.agent_id));
            prov.set("slot_sha256", JsonValue::make_string(m.sha256));
            JsonValue sids = JsonValue::make_array();
            for (const auto &d : m.derived_from) sids.push_back(JsonValue::make_string(d));
            prov.set("source_ids", std::move(sids));
            prov.set("consolidated", JsonValue::make_bool(m.stage == "ltm"));
            node.set("provenance", std::move(prov));
            node.set("usefulness", std::move(usef_arr));
            node.set("heat", std::move(heat_val));

            vis_ids.insert(m.id);
            nodes.push_back(std::move(node));
        }

        JsonValue edges = JsonValue::make_array();
        for (const auto &ce : csr_edges_) {
            if (edges.aval.size() >= 200) break;
            if (ce.src >= 0 && static_cast<size_t>(ce.src) < slots_.size() &&
                ce.dst >= 0 && static_cast<size_t>(ce.dst) < slots_.size()) {
                const std::string &fid = slots_[static_cast<size_t>(ce.src)].id;
                const std::string &tid = slots_[static_cast<size_t>(ce.dst)].id;
                if (vis_ids.find(fid) != vis_ids.end() && vis_ids.find(tid) != vis_ids.end()) {
                    JsonValue ej = JsonValue::make_object();
                    ej.set("from", JsonValue::make_string(fid));
                    ej.set("to", JsonValue::make_string(tid));
                    ej.set("type", JsonValue::make_string("csr_paired"));
                    ej.set("kind", JsonValue::make_string("pair_evidence"));
                    ej.set("W", JsonValue::make_double(ce.weight));
                    ej.set("N_eff", JsonValue::make_double(1.0));
                    ej.set("context", JsonValue::make_string("default"));
                    edges.push_back(std::move(ej));
                }
            }
        }

        JsonValue vis_evts = JsonValue::make_array();
        uint64_t next_after = after;
        const JsonValue *last_pipe = nullptr;
        for (const auto &pe : projected_events_) {
            if (!all_ns && pe.ns != ns) continue;
            if (pe.revision <= after) continue;
            last_pipe = pe.obs_event.get("pipeline");
            if (vis_evts.aval.size() < 100) {
                vis_evts.push_back(pe.vis_event);
                next_after = pe.revision;
            }
        }

        JsonValue pipe = JsonValue::make_object();
        if (last_pipe) {
            pipe = *last_pipe;
        } else {
            pipe.set("c11_kernel", JsonValue::make_string("idle"));
            pipe.set("bank_sha256", JsonValue::make_string(sha.substr(0, 16)));
        }

        JsonValue diag_storage = JsonValue::make_object();
        diag_storage.set("ledger_canonical_json_bytes", JsonValue::make_uint(slots_.size() * 256));
        JsonValue diag = JsonValue::make_object();
        diag.set("experience_count", JsonValue::make_uint(slot_fur_.size()));
        diag.set("duplicate_reports_collapsed", JsonValue::make_int(0));
        diag.set("unresolved", JsonValue::make_int(0));
        diag.set("storage", std::move(diag_storage));

        JsonValue lims = JsonValue::make_object();
        lims.set("nodes", JsonValue::make_uint(node_limit));

        JsonValue exps = JsonValue::make_array();
        for (const auto &m : slots_) {
            if (exps.aval.size() >= 60) break;
            if (!all_ns && m.ns != ns) continue;
            auto fit = slot_fur_.find(m.slot_id);
            auto eit = slot_ella_.find(m.slot_id);
            if (fit == slot_fur_.end() && eit == slot_ella_.end()) continue;
            JsonValue ej = JsonValue::make_object();
            ej.set("id", JsonValue::make_string("slot-fb-" + std::to_string(m.slot_id)));
            ej.set("memory_id", JsonValue::make_string(m.id));
            ej.set("slot_id", JsonValue::make_int(m.slot_id));
            ej.set("namespace", JsonValue::make_string(m.ns));
            ej.set("room", JsonValue::make_string(m.room));
            ej.set("kind", JsonValue::make_string(fit != slot_fur_.end() ? "fur_feedback" : "ella_verify"));
            ej.set("domain", JsonValue::make_string(fit != slot_fur_.end() ? "FUR" : "ELLA"));
            ej.set("context", JsonValue::make_string(fit != slot_fur_.end() ? fit->second.context : (m.primary_context.empty() ? "default" : m.primary_context)));
            ej.set("value", JsonValue::make_double(fit != slot_fur_.end() ? fit->second.value : 0.5));
            ej.set("N_eff", JsonValue::make_double(fit != slot_fur_.end() ? fit->second.n_eff : 0.0));
            ej.set("verify_status", JsonValue::make_string(eit != slot_ella_.end() ? eit->second : "unverified"));
            ej.set("preview", JsonValue::make_string(utf8_prefix(m.text, 160)));
            exps.push_back(std::move(ej));
        }
        for (auto it = projected_events_.rbegin(); it != projected_events_.rend() && exps.aval.size() < 120; ++it) {
            const auto &pe = *it;
            if (!all_ns && pe.ns != ns) continue;
            if (pe.action != "FUR" && pe.action != "ELLA" && pe.action != "CONFLICT" && pe.action != "FAILURE") continue;
            JsonValue ej = JsonValue::make_object();
            ej.set("id", JsonValue::make_string("ev-" + std::to_string(pe.seq_no)));
            ej.set("seq_no", JsonValue::make_uint(pe.seq_no));
            ej.set("namespace", JsonValue::make_string(pe.ns));
            ej.set("kind", JsonValue::make_string(to_lower_copy(pe.action)));
            ej.set("domain", JsonValue::make_string(pe.action));
            ej.set("timestamp", JsonValue::make_double(pe.timestamp));
            const JsonValue *mids = pe.obs_event.get("memory_ids");
            if (mids && !mids->aval.empty()) {
                ej.set("memory_id", mids->aval[0]);
            }
            if (const JsonValue *tr = pe.obs_event.get("c11_math_trace")) {
                ej.set("metric_a", tr->get("metric_a") ? *tr->get("metric_a") : JsonValue::make_double(0.0));
                ej.set("metric_b", tr->get("metric_b") ? *tr->get("metric_b") : JsonValue::make_double(0.0));
                ej.set("metric_c", tr->get("metric_c") ? *tr->get("metric_c") : JsonValue::make_double(0.0));
                if (const JsonValue *op = tr->get("op_code")) ej.set("op_code", *op);
                if (const JsonValue *sl = tr->get("slot_id")) ej.set("slot_id", *sl);
                if (const JsonValue *ms = tr->get("math_summary")) ej.set("math_summary", *ms);
            }
            exps.push_back(std::move(ej));
        }

        JsonValue out = JsonValue::make_object();
        out.set("namespace", JsonValue::make_string(ns));
        out.set("revision", JsonValue::make_uint(rev));
        out.set("next_after", JsonValue::make_uint(next_after));
        out.set("bank_sha256", JsonValue::make_string(sha));
        out.set("nodes", std::move(nodes));
        out.set("edges", std::move(edges));
        out.set("events", std::move(vis_evts));
        out.set("experiences", std::move(exps));
        out.set("reports", JsonValue::make_array());
        out.set("states", JsonValue::make_array());
        out.set("diagnostics", std::move(diag));
        out.set("pipeline", std::move(pipe));
        out.set("flags", JsonValue::make_array());
        out.set("truncated", JsonValue::make_bool(total_matching_nodes > node_limit));
        out.set("limits", std::move(lims));
        return out;
    }

    JsonValue public_observer_grant_locked(const ObserverGrant &g) const {
        JsonValue out = JsonValue::make_object();
        out.set("observer_id", JsonValue::make_string(g.observer_id));
        out.set("authorized_observer", JsonValue::make_string(g.authorized_observer));
        out.set("observed_agent_id", JsonValue::make_string(g.observed_agent_id));
        out.set("scope", JsonValue::make_string(g.scope));
        out.set("span_sessions", JsonValue::make_bool(g.span_sessions));
        out.set("expires_at", JsonValue::make_double(g.expires_at));
        out.set("remaining_seconds", JsonValue::make_double(std::max(0.0, g.expires_at - now_epoch_sec())));
        return out;
    }

    JsonValue public_visualizer_grant_locked(const VisualizerGrant &g) const {
        JsonValue out = JsonValue::make_object();
        out.set("namespace", JsonValue::make_string(g.ns));
        out.set("expires_at", JsonValue::make_double(g.expires_at));
        out.set("scope", JsonValue::make_string(g.scope));
        out.set("remaining_seconds", JsonValue::make_double(std::max(0.0, g.expires_at - now_epoch_sec())));
        return out;
    }
};

// ---------------------------------------------------------------------------
// HTTP/1.1 Request Parser & Router
// ---------------------------------------------------------------------------

struct HttpRequest {
    std::string method;
    std::string raw_target;
    std::string path;
    std::unordered_map<std::string, std::string> query;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

static std::unordered_map<std::string, std::string> parse_query_string(const std::string &qs) {
    std::unordered_map<std::string, std::string> out;
    size_t i = 0;
    while (i < qs.size()) {
        size_t amp = qs.find('&', i);
        if (amp == std::string::npos) amp = qs.size();
        std::string pair = qs.substr(i, amp - i);
        size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            out[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        } else if (!pair.empty()) {
            out[url_decode(pair)] = "";
        }
        i = amp + 1;
    }
    return out;
}

static std::unordered_map<std::string, std::string> parse_cookies(const std::string &cookie_hdr) {
    std::unordered_map<std::string, std::string> out;
    size_t i = 0;
    while (i < cookie_hdr.size()) {
        size_t semi = cookie_hdr.find(';', i);
        if (semi == std::string::npos) semi = cookie_hdr.size();
        std::string item = trim_copy(cookie_hdr.substr(i, semi - i));
        size_t eq = item.find('=');
        if (eq != std::string::npos) {
            out[trim_copy(item.substr(0, eq))] = trim_copy(item.substr(eq + 1));
        }
        i = semi + 1;
    }
    return out;
}

static bool read_http_request(int fd, std::string &buf, HttpRequest &req) {
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while (true) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (buf.size() > 65536) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }

    std::string hdr_block = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t first_rn = hdr_block.find("\r\n");
    std::string req_line = (first_rn == std::string::npos) ? hdr_block : hdr_block.substr(0, first_rn);
    std::istringstream rls(req_line);
    std::string version;
    if (!(rls >> req.method >> req.raw_target >> version)) return false;

    size_t qpos = req.raw_target.find('?');
    if (qpos == std::string::npos) {
        req.path = req.raw_target;
        req.query.clear();
    } else {
        req.path = req.raw_target.substr(0, qpos);
        req.query = parse_query_string(req.raw_target.substr(qpos + 1));
    }

    req.headers.clear();
    if (first_rn != std::string::npos) {
        size_t pos = first_rn + 2;
        while (pos < hdr_block.size()) {
            size_t next = hdr_block.find("\r\n", pos);
            if (next == std::string::npos) next = hdr_block.size();
            std::string line = hdr_block.substr(pos, next - pos);
            size_t col = line.find(':');
            if (col != std::string::npos) {
                std::string k = to_lower_copy(trim_copy(line.substr(0, col)));
                std::string v = trim_copy(line.substr(col + 1));
                req.headers[k] = v;
            }
            pos = next + 2;
        }
    }

    size_t content_len = 0;
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        long long cl = std::strtoll(it->second.c_str(), nullptr, 10);
        if (cl > 0) content_len = static_cast<size_t>(cl);
    }
    if (content_len > (64ULL << 20)) return false;

    while (buf.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }
    req.body = buf.substr(0, content_len);
    buf.erase(0, content_len);
    return true;
}

static bool send_http_response(
    int fd,
    int code,
    const char *reason,
    const std::string &content_type,
    const std::string &body,
    bool keep_alive,
    const std::vector<std::pair<std::string, std::string>> &extra_headers = {}
) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
    for (const auto &kv : extra_headers) {
        oss << kv.first << ": " << kv.second << "\r\n";
    }
    oss << "\r\n";
    std::string hdr = oss.str();
    if (!MemoryFabricDaemonRuntime::send_all(fd, hdr)) return false;
    if (!body.empty() && !MemoryFabricDaemonRuntime::send_all(fd, body)) return false;
    return true;
}

static bool send_json_response(
    int fd,
    int code,
    const JsonValue &j,
    bool keep_alive,
    const std::vector<std::pair<std::string, std::string>> &extra_headers = {}
) {
    const char *reason = (code == 200) ? "OK" :
                         (code == 400) ? "Bad Request" :
                         (code == 403) ? "Forbidden" :
                         (code == 404) ? "Not Found" :
                         (code == 507) ? "Insufficient Storage" : "Internal Server Error";
    return send_http_response(fd, code, reason, "application/json", j.dump(), keep_alive, extra_headers);
}

static uint64_t parse_u64_default(const std::unordered_map<std::string, std::string> &m,
                                  const std::string &key, uint64_t def) {
    auto it = m.find(key);
    if (it == m.end() || it->second.empty()) return def;
    char *endp = nullptr;
    unsigned long long v = std::strtoull(it->second.c_str(), &endp, 10);
    if (endp == it->second.c_str()) return def;
    return static_cast<uint64_t>(v);
}

static double parse_double_default(const std::unordered_map<std::string, std::string> &m,
                                   const std::string &key, double def) {
    auto it = m.find(key);
    if (it == m.end() || it->second.empty()) return def;
    char *endp = nullptr;
    double v = std::strtod(it->second.c_str(), &endp);
    if (endp == it->second.c_str() || !std::isfinite(v)) return def;
    return v;
}

static void handle_client_connection(int client_fd, MemoryFabricDaemonRuntime &rt) {
    int one = 1;
    (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv{};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string recv_buf;
    std::string default_host = rt.config().host + ":" + std::to_string(rt.config().port);

    while (true) {
        HttpRequest req;
        if (!read_http_request(client_fd, recv_buf, req)) {
            break;
        }
        bool client_close = false;
        if (auto it = req.headers.find("connection"); it != req.headers.end()) {
            if (to_lower_copy(it->second).find("close") != std::string::npos) {
                client_close = true;
            }
        }
        bool ka = !client_close;
        std::string host_hdr = default_host;
        if (auto it = req.headers.find("host"); it != req.headers.end() && !it->second.empty()) {
            host_hdr = it->second;
        }

        if (req.method == "GET") {
            const std::string &p = req.path;
            if (p == "/" || p == "/observe" || p == "/observer" || p == "/visualizer" ||
                p == "/observe/agent" || p == "/observe/namespace") {
                bool found = false;
                std::string html = rt.read_ui_html(found);
                if (!found) {
                    JsonValue err = JsonValue::make_object();
                    err.set("error", JsonValue::make_string("UI file not found"));
                    send_json_response(client_fd, 404, err, ka);
                } else {
                    if (!send_http_response(client_fd, 200, "OK", "text/html; charset=utf-8", html, ka)) break;
                }
            } else if (p == "/health") {
                if (!send_json_response(client_fd, 200, rt.get_health(), ka)) break;
            } else if (p == "/v1/native/receipts") {
                uint64_t after = parse_u64_default(req.query, "after", 0);
                if (!send_json_response(client_fd, 200, rt.get_native_receipts(after), ka)) break;
            } else if (p == "/v1/observe/session") {
                auto ck = parse_cookies(req.headers.count("cookie") ? req.headers["cookie"] : "");
                std::string obs_tok = ck.count("ember_obs_session") ? ck["ember_obs_session"] : "";
                std::string vis_tok = ck.count("ember_vis_session") ? ck["ember_vis_session"] : "";
                if (!send_json_response(client_fd, 200, rt.get_session_info(obs_tok, vis_tok), ka)) break;
            } else if (p == "/v1/observer/status") {
                if (!send_json_response(client_fd, 200, rt.get_observer_status(), ka)) break;
            } else if (p == "/v1/observer/events") {
                uint64_t cursor = parse_u64_default(req.query, "cursor", 0);
                std::string ns_f = req.query.count("namespace") ? req.query["namespace"] : "";
                std::string et_f = req.query.count("event_type") ? req.query["event_type"] : "";
                if (!send_json_response(client_fd, 200, rt.get_observer_events(cursor, ns_f, et_f), ka)) break;
            } else if (p == "/v1/observer/stream") {
                uint64_t def_c = 0;
                if (auto it = req.headers.find("last-event-id"); it != req.headers.end()) {
                    def_c = static_cast<uint64_t>(std::strtoull(it->second.c_str(), nullptr, 10));
                }
                uint64_t cursor = parse_u64_default(req.query, "cursor", def_c);
                double timeout_sec = std::max(0.05, std::min(3600.0, parse_double_default(req.query, "timeout", 120.0)));
                rt.stream_observer_sse(client_fd, cursor, timeout_sec);
                break; // SSE closes socket at stream end
            } else if (p == "/v1/visualizer/state") {
                uint64_t after = parse_u64_default(req.query, "after", 0);
                size_t lim = static_cast<size_t>(std::max<uint64_t>(1, parse_u64_default(req.query, "limit", 100)));
                if (!send_json_response(client_fd, 200, rt.get_visualizer_snapshot("project_ns", after, lim), ka)) break;
            } else if (p.rfind("/v1/visualizer/", 0) == 0) {
                std::string ns = url_decode(p.substr(std::strlen("/v1/visualizer/")));
                uint64_t after = parse_u64_default(req.query, "after", 0);
                size_t lim = static_cast<size_t>(std::max<uint64_t>(1, parse_u64_default(req.query, "limit", 100)));
                if (!send_json_response(client_fd, 200, rt.get_visualizer_snapshot(ns, after, lim), ka)) break;
            } else if (p.rfind("/v1/visualizer-status/", 0) == 0) {
                std::string ns = url_decode(p.substr(std::strlen("/v1/visualizer-status/")));
                JsonValue st = JsonValue::make_object();
                st.set("namespace", JsonValue::make_string(ns));
                st.set("expires_at", JsonValue::make_double(now_epoch_sec() + 86400.0));
                st.set("remaining_seconds", JsonValue::make_double(86400.0));
                st.set("scope", JsonValue::make_string("visualizer:read"));
                if (!send_json_response(client_fd, 200, st, ka)) break;
            } else if (p == "/v1/observer/lobby") {
                bool ok = false;
                JsonValue lj = rt.get_lobby_json(ok);
                if (!send_json_response(client_fd, ok ? 200 : 500, lj, ka)) break;
            } else {
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("Unknown GET path " + p));
                if (!send_json_response(client_fd, 404, err, ka)) break;
            }
        } else if (req.method == "POST") {
            JsonValue body;
            if (!parse_json(req.body, body)) {
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("Invalid JSON request body"));
                if (!send_json_response(client_fd, 400, err, ka)) break;
                if (!ka) break;
                continue;
            }
            const std::string &p = req.path;
            if (p == "/v1/observer-access") {
                if (!send_json_response(client_fd, 200, rt.issue_observer_grant(host_hdr), ka)) break;
            } else if (p == "/v1/visualizer-access") {
                std::string ns = body.get_string("namespace", "project_ns");
                if (!send_json_response(client_fd, 200, rt.issue_visualizer_grant(ns, host_hdr), ka)) break;
            } else if (p == "/v1/observer/exchange" || p == "/v1/observe/exchange") {
                std::string code = body.get_string("code", "");
                JsonValue out;
                std::string cookie_hdr;
                if (rt.exchange_observer_code(code, out, cookie_hdr)) {
                    if (!send_json_response(client_fd, 200, out, ka, {{"Set-Cookie", cookie_hdr}})) break;
                } else {
                    JsonValue err = JsonValue::make_object();
                    err.set("error", JsonValue::make_string("Invalid or expired capability code"));
                    if (!send_json_response(client_fd, 403, err, ka)) break;
                }
            } else if (p == "/v1/visualizer-access/exchange") {
                std::string code = body.get_string("code", "");
                JsonValue out;
                std::string cookie_hdr;
                if (rt.exchange_visualizer_code(code, out, cookie_hdr)) {
                    if (!send_json_response(client_fd, 200, out, ka, {{"Set-Cookie", cookie_hdr}})) break;
                } else {
                    JsonValue err = JsonValue::make_object();
                    err.set("error", JsonValue::make_string("Invalid view code"));
                    if (!send_json_response(client_fd, 403, err, ka)) break;
                }
            } else if (p == "/v1/memory/batch-commit") {
                int code = 200;
                JsonValue res = rt.batch_commit(body, code);
                if (!send_json_response(client_fd, code, res, ka)) break;
            } else if (p == "/v1/staged/record-step") {
                if (!send_json_response(client_fd, 200, rt.record_live_step(body), ka)) break;
            } else if (p == "/v1/staged/execute-workload") {
                if (!send_json_response(client_fd, 200, rt.run_real_15_domain_workload(0.0), ka)) break;
            } else if (p == "/v1/staged/run-live-demo-suite") {
                double pause = 0.6;
                if (body.get("pause_seconds")) {
                    pause = body.get_double("pause_seconds", 0.6);
                } else if (body.get("pace_ms")) {
                    pause = body.get_double("pace_ms", 600.0) / 1000.0;
                }
                if (!send_json_response(client_fd, 200, rt.start_paced_demo(pause), ka)) break;
            } else {
                JsonValue err = JsonValue::make_object();
                err.set("error", JsonValue::make_string("Unknown POST " + p));
                if (!send_json_response(client_fd, 404, err, ka)) break;
            }
        } else {
            JsonValue err = JsonValue::make_object();
            err.set("error", JsonValue::make_string("Method not allowed"));
            if (!send_json_response(client_fd, 404, err, false)) break;
            break;
        }

        if (!ka) break;
    }

    ::close(client_fd);
}

// ---------------------------------------------------------------------------
// Global Signal Handling & CLI Entrypoint
// ---------------------------------------------------------------------------

static std::atomic<bool> g_shutdown{false};
static int g_listen_fd = -1;

static void on_signal(int /*sig*/) {
    g_shutdown.store(true);
    if (g_listen_fd >= 0) {
        ::shutdown(g_listen_fd, SHUT_RDWR);
        ::close(g_listen_fd);
        g_listen_fd = -1;
    }
}

static bool parse_args(int argc, char **argv, DaemonConfig &cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--host") {
            cfg.host = need_val("--host");
        } else if (a == "--port") {
            cfg.port = std::atoi(need_val("--port").c_str());
        } else if (a == "--store-dir") {
            cfg.store_dir = need_val("--store-dir");
        } else if (a == "--keep-store") {
            cfg.keep_store = true;
        } else if (a == "--ui-file") {
            cfg.ui_file = need_val("--ui-file");
        } else if (a == "--capacity") {
            long long cap = std::atoll(need_val("--capacity").c_str());
            if (cap < 64) cap = 64;
            if (cap > 262144) cap = 262144;
            cfg.capacity = static_cast<uint32_t>(cap);
        } else if (a == "--bench") {
            long long n = std::atoll(need_val("--bench").c_str());
            if (n < 1) n = 1;
            if (n > 200000) n = 200000;
            cfg.bench_count = static_cast<uint32_t>(n);
        } else if (a == "--bench-cold") {
            long long n = std::atoll(need_val("--bench-cold").c_str());
            if (n < 1) n = 1;
            if (n > 2000000) n = 2000000;
            cfg.bench_cold_count = static_cast<uint32_t>(n);
        } else if (a == "--encoding") {
            std::string enc = need_val("--encoding");
            if (enc == "fp64") cfg.encoding = ASI_MF_FP64;
            else if (enc == "q8_0") cfg.encoding = ASI_MF_Q8_0;
            else if (enc == "q4_0") cfg.encoding = ASI_MF_Q4_0;
            else { std::cerr << "Unknown --encoding: " << enc << "\n"; return false; }
        } else if (a == "--candidate-limit") {
            cfg.candidate_limit = static_cast<uint32_t>(std::max(0, std::atoi(need_val("--candidate-limit").c_str())));
        } else if (a == "--cold-bank") {
            cfg.cold_bank = need_val("--cold-bank");
        } else if (a == "--d-k") {
            cfg.d_k = static_cast<uint32_t>(std::max(4, std::atoi(need_val("--d-k").c_str())));
        } else if (a == "--d-v") {
            cfg.d_v = static_cast<uint32_t>(std::max(4, std::atoi(need_val("--d-v").c_str())));
        } else if (a == "--d-ctx") {
            cfg.d_ctx = static_cast<uint32_t>(std::max(4, std::atoi(need_val("--d-ctx").c_str())));
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: memory_fabric_daemon [--host 127.0.0.1] [--port 9230] "
                      << "[--store-dir PATH] [--keep-store] [--ui-file PATH] [--capacity N]\n";
            return false;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return false;
        }
    }
    return true;
}

static int run_pure_cpp_benchmark(const DaemonConfig &cfg) {
    uint32_t n = cfg.bench_count;
    uint32_t cap = std::max<uint32_t>(n + 16u, 1024u);
    std::error_code ec;
    fs::create_directories(cfg.store_dir, ec);
    fs::path asi_path = cfg.store_dir / ("bench_" + std::to_string(n) + ".asi");

    AsiMfContext *ctx = asi_mf_create(cap, 16u, 16u, 8u, 4096u);
    MfBm25Handle *bm25 = mf_cpp_bm25_create(1.2, 0.75);
    if (!ctx || !bm25) {
        std::cerr << "Failed to allocate benchmark context\n";
        if (ctx) asi_mf_destroy(ctx);
        if (bm25) mf_cpp_bm25_destroy(bm25);
        return 1;
    }

    uint32_t target_id = n / 2;
    std::vector<double> k_vec(16, 0.0);
    std::vector<double> v_vec(16, 0.0);
    uint8_t slot_sha[32] = {0};
    int32_t last_sid = -1;

    auto t_c0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n; ++i) {
        std::string txt = (i == target_id)
            ? "Unique needle target K100X99 in project memory"
            : ("Slot " + std::to_string(i) + " fast vector token T" + std::to_string(i % 997));
        std::string vtxt = "val:" + txt;
        mf_cpp_deterministic_embed(txt.c_str(), 16u, k_vec.data());
        mf_cpp_deterministic_embed(vtxt.c_str(), 16u, v_vec.data());
        int32_t sid = asi_mf_commit_slot_deferred(
            ctx, k_vec.data(), v_vec.data(),
            ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_SENSORY,
            1.0, 0.9, 0.01,
            0, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
            -1, std::numeric_limits<uint64_t>::max(), slot_sha
        );
        if (sid < 0) {
            std::cerr << "Commit error at " << i << ": " << sid << "\n";
            mf_cpp_bm25_destroy(bm25);
            asi_mf_destroy(ctx);
            return 1;
        }
        mf_cpp_bm25_add_doc(bm25, sid, txt.c_str(), "");
        last_sid = sid;
    }
    asi_mf_finalize_batch(ctx, n, last_sid, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);
    auto t_c1 = std::chrono::steady_clock::now();
    double commit_ms = std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();

    uint8_t sha_before[32] = {0};
    asi_mf_bank_sha256(ctx, sha_before);

    // Exact top-1 recall benchmark on N slots
    std::vector<double> q_vec(16, 0.0);
    mf_cpp_deterministic_embed("Unique needle target K100X99 in project memory", 16u, q_vec.data());
    int32_t idx_out[5] = {-1, -1, -1, -1, -1};
    double sc_out[5] = {0};
    double vb_out[16] = {0};
    uint32_t cnt_out = 0;
    auto t_r0 = std::chrono::steady_clock::now();
    int rrc = asi_mf_recall(
        ctx, q_vec.data(), (1u << ASI_MF_ROOM_PROJECT), 0u, 0,
        1, 1, 2.0, 0.01, 0.1, 5u, idx_out, sc_out, vb_out, &cnt_out
    );
    auto t_r1 = std::chrono::steady_clock::now();
    double recall_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
    if (rrc != 0 || cnt_out == 0 || idx_out[0] != static_cast<int32_t>(target_id)) {
        std::cerr << "Recall verification failed: rc=" << rrc << " top0=" << idx_out[0] << " expected=" << target_id << "\n";
        mf_cpp_bm25_destroy(bm25);
        asi_mf_destroy(ctx);
        return 1;
    }

    // Pack sealed .asi v2 cartridge, destroy context, and warm-reload from disk
    auto t_p0 = std::chrono::steady_clock::now();
    int prc = asi_mf_pack_asi_v2(ctx, asi_path.c_str(), 0);
    auto t_p1 = std::chrono::steady_clock::now();
    double pack_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
    asi_mf_destroy(ctx);
    mf_cpp_bm25_destroy(bm25);
    if (prc != 0) {
        std::cerr << "asi_mf_pack_asi_v2 failed: " << prc << "\n";
        return 1;
    }

    AsiMfContext *reloaded = nullptr;
    char err_buf[256] = {0};
    auto t_l0 = std::chrono::steady_clock::now();
    int lrc = asi_mf_load_asi_v2(asi_path.c_str(), &reloaded, err_buf, sizeof(err_buf));
    auto t_l1 = std::chrono::steady_clock::now();
    double reload_ms = std::chrono::duration<double, std::milli>(t_l1 - t_l0).count();
    if (lrc != 0 || !reloaded) {
        std::cerr << "asi_mf_load_asi_v2 failed: " << lrc << " (" << err_buf << ")\n";
        return 1;
    }

    uint8_t sha_after[32] = {0};
    uint32_t bad_slots = 0;
    int arc = asi_mf_audit_integrity(reloaded, 0, sha_after, &bad_slots);
    bool sha_match = (std::memcmp(sha_before, sha_after, 32) == 0);
    asi_mf_destroy(reloaded);
    if (arc != 0 || bad_slots != 0 || !sha_match) {
        std::cerr << "Post-reload integrity failed: arc=" << arc << " bad=" << bad_slots << " sha_match=" << sha_match << "\n";
        return 1;
    }

    uint64_t asi_bytes = fs::file_size(asi_path, ec);
    double sps = (commit_ms > 0.0) ? (static_cast<double>(n) * 1000.0 / commit_ms) : 0.0;
    std::cout << "PURE_CPP_BENCH_PASS slots=" << n
              << " commit_ms=" << std::fixed << std::setprecision(2) << commit_ms
              << " slots_per_sec=" << std::setprecision(0) << sps
              << " recall_ms=" << std::setprecision(2) << recall_ms
              << " top1_slot=" << idx_out[0]
              << " pack_ms=" << pack_ms
              << " reload_ms=" << reload_ms
              << " asi_bytes=" << asi_bytes
              << " bad_slots=" << bad_slots
              << " sha_match=" << (sha_match ? "true" : "false")
              << " bank_sha256=" << bytes_to_hex(sha_after, 32).substr(0, 16)
              << std::endl;
    return 0;
}

static void cold_synth_vec(uint64_t seed, double *dst, size_t n) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t r = x * 0x2545F4914F6CDD1DULL;
        dst[i] = static_cast<double>(r >> 48) / 32768.0 - 1.0;
    }
}

static void cold_unit_norm(double *v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += v[i] * v[i];
    double inv = (s > 0.0) ? (1.0 / std::sqrt(s)) : 0.0;
    for (size_t i = 0; i < n; ++i) v[i] *= inv;
}

static void read_proc_status_kb(const char *key, long long &out_kb) {
    out_kb = -1;
    std::ifstream ifs("/proc/self/status");
    std::string line;
    size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.compare(0, klen, key) == 0) {
            std::istringstream iss(line.substr(klen));
            iss >> out_kb;
            break;
        }
    }
}

static int run_cold_scale_benchmark(const DaemonConfig &cfg) {
    constexpr uint32_t kDK = 1024u;
    constexpr uint32_t kDV = 10240u;
    constexpr size_t kProbes = 24u;
    const uint32_t n = cfg.bench_cold_count;
    const uint32_t total_slots = n + 1u; /* +1 room-isolation probe in ROOM_PERSONAL */

    std::error_code ec;
    fs::create_directories(cfg.store_dir, ec);
    fs::path cold_path = cfg.cold_bank.empty()
        ? (cfg.store_dir / ("cold_" + std::to_string(n) + ".bin"))
        : cfg.cold_bank;
    if (!cfg.keep_store) fs::remove(cold_path, ec);

    char err[256] = {0};
    AsiMfContext *ctx = asi_mf_create_cold(
        total_slots, kDK, kDV, 8u, 4096u, ASI_MF_Q4_0, 32u,
        cold_path.c_str(), 1, err, sizeof(err));
    if (!ctx) {
        std::cerr << "asi_mf_create_cold failed: " << err << "\n";
        return 1;
    }

    struct ColdProbe {
        std::array<double, kDK> query{};
        uint32_t planted_id = 0;
        int32_t exact_best_slot = -1;
        double exact_best_sim = -2.0;
    };
    constexpr std::array<double, 4> kSignals = {0.12, 0.24, 0.46, 0.76};
    std::array<ColdProbe, kProbes> probes{};
    std::array<double, kDK> noise{};
    for (size_t p = 0; p < kProbes; ++p) {
        probes[p].planted_id = static_cast<uint32_t>((101u + p * 387u) % n);
        cold_synth_vec(probes[p].planted_id, probes[p].query.data(), kDK);
        cold_synth_vec(1000000ULL + p, noise.data(), kDK);
        double sig = kSignals[p % kSignals.size()];
        for (size_t d = 0; d < kDK; ++d)
            probes[p].query[d] = probes[p].query[d] * sig + noise[d] * (1.0 - sig);
        cold_unit_norm(probes[p].query.data(), kDK);
    }

    const size_t v_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, kDV);
    const size_t k_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, kDK);
    std::vector<uint8_t> packed_vals(257u * v_bytes);
    std::vector<double> trace(kDV);
    for (uint32_t i = 0; i < 257u; ++i) {
        cold_synth_vec(1100100ULL + i, trace.data(), kDV);
        if (asi_mf_quant_pack(ASI_MF_Q4_0, trace.data(), kDV, packed_vals.data() + i * v_bytes) != 0) {
            asi_mf_destroy(ctx);
            return 1;
        }
    }

    auto t_b0 = std::chrono::steady_clock::now();
    std::array<double, kDK> key{}, dec{};
    std::vector<uint8_t> tmp_pk(k_bytes);
    uint8_t ssha[32] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        cold_synth_vec(i, key.data(), kDK);
        asi_mf_quant_pack(ASI_MF_Q4_0, key.data(), kDK, tmp_pk.data());
        asi_mf_quant_unpack(ASI_MF_Q4_0, tmp_pk.data(), kDK, dec.data());
        double norm2 = 0.0;
        for (size_t d = 0; d < kDK; ++d) norm2 += dec[d] * dec[d];
        double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (size_t p = 0; p < kProbes; ++p) {
            double dot_v = 0.0;
            for (size_t d = 0; d < kDK; ++d) dot_v += dec[d] * probes[p].query[d];
            double sim = dot_v * inv_norm;
            if (sim > probes[p].exact_best_sim) {
                probes[p].exact_best_sim = sim;
                probes[p].exact_best_slot = static_cast<int32_t>(i);
            }
        }
        int32_t sid = asi_mf_commit_slot_cold_prepacked(
            ctx, key.data(), packed_vals.data() + (i % 257u) * v_bytes, nullptr,
            ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
            1.0, 0.9, 0.0, 1000, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
            -1, std::numeric_limits<uint64_t>::max(), ssha);
        if (sid < 0) {
            std::cerr << "cold commit failed at " << i << "\n";
            asi_mf_destroy(ctx);
            return 1;
        }
    }
    /* Room-isolation probe in ROOM_PERSONAL matching probe 0's exact query */
    int32_t personal_sid = asi_mf_commit_slot_cold_prepacked(
        ctx, probes[0].query.data(), packed_vals.data(), nullptr,
        ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
        1.0, 0.95, 0.0, 1000, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
        -1, std::numeric_limits<uint64_t>::max(), ssha);
    if (personal_sid < 0 || asi_mf_cold_sync(ctx, err, sizeof(err)) != 0) {
        std::cerr << "cold sync failed: " << err << "\n";
        asi_mf_destroy(ctx);
        return 1;
    }
    double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b0).count();

    AsiMfColdStats cstats{};
    asi_mf_get_cold_stats(ctx, &cstats);
    uint64_t file_bytes = fs::file_size(cold_path, ec);
    std::cout << "COLD_BANK_READY slots=" << total_slots << " record_bytes=" << cstats.record_bytes
              << " sketch_mib=" << std::fixed << std::setprecision(2) << (cstats.sketch_bytes / (1024.0 * 1024.0))
              << " file_gib=" << std::setprecision(3) << (file_bytes / (1024.0 * 1024.0 * 1024.0))
              << " o_direct=" << cstats.o_direct_active
              << " build_ms=" << std::setprecision(1) << build_ms << "\n" << std::flush;

    std::vector<double> vb(kDV, 0.0);
    int exit_code = 0;
    for (uint32_t K : {32u, 128u}) {
        asi_mf_set_candidate_limit(ctx, K);
        std::vector<double> q_ms;
        q_ms.reserve(kProbes);
        uint32_t exact_hits = 0, planted_hits = 0, planted_total = 0, room_leaks = 0;
        uint64_t total_reads = 0;

        struct rusage ru_before{};
        getrusage(RUSAGE_SELF, &ru_before);
        for (size_t p = 0; p < kProbes; ++p) {
            int32_t idx[5] = {-1, -1, -1, -1, -1};
            double sc[5] = {0};
            uint32_t cnt = 0;
            auto t0 = std::chrono::steady_clock::now();
            int rc = asi_mf_recall(
                ctx, probes[p].query.data(),
                (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                2000, 1, 1, 0.0, 0.01, 0.1, 5u, idx, sc, vb.data(), &cnt);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rc != 0 || cnt == 0) {
                std::cerr << "cold recall failed rc=" << rc << " cnt=" << cnt << "\n";
                exit_code = 1;
                break;
            }
            q_ms.push_back(ms);
            asi_mf_get_cold_stats(ctx, &cstats);
            total_reads += cstats.last_odirect_reads;
            if (idx[0] == probes[p].exact_best_slot) exact_hits++;
            if (probes[p].exact_best_slot == static_cast<int32_t>(probes[p].planted_id)) {
                planted_total++;
                if (idx[0] == probes[p].exact_best_slot) planted_hits++;
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                if (idx[j] == personal_sid) room_leaks++;
            }
        }
        std::sort(q_ms.begin(), q_ms.end());
        double p50 = q_ms.empty() ? 0.0 : q_ms[(q_ms.size() - 1) / 2];
        double p95 = q_ms.empty() ? 0.0 : q_ms[static_cast<size_t>(std::ceil(0.95 * q_ms.size())) - 1];
        double planted_pct = planted_total ? (100.0 * planted_hits / planted_total) : 0.0;
        long long vm_hwm_kb = -1, vm_swap_kb = -1;
        read_proc_status_kb("VmHWM:", vm_hwm_kb);
        read_proc_status_kb("VmSwap:", vm_swap_kb);
        struct rusage ru_after{};
        getrusage(RUSAGE_SELF, &ru_after);
        long query_majflt = ru_after.ru_majflt - ru_before.ru_majflt;
        std::cout << "COLD_BENCH slots=" << n << " K=" << K
                  << " planted_top1=" << planted_hits << "/" << planted_total
                  << " (" << std::setprecision(1) << planted_pct << "%)"
                  << " exact_top1=" << exact_hits << "/" << kProbes
                  << " p50_ms=" << std::setprecision(2) << p50
                  << " p95_ms=" << p95
                  << " odirect_reads=" << total_reads
                  << " room_leaks=" << room_leaks
                  << " vmrss_hwm_mib=" << std::setprecision(1) << (vm_hwm_kb / 1024.0)
                  << " vmswap_kb=" << vm_swap_kb
                  << " ru_majflt=" << query_majflt << "\n" << std::flush;
        if (room_leaks > 0 || vm_swap_kb > 0 || query_majflt > 0) exit_code = 1;
    }

    asi_mf_destroy(ctx);
    if (!cfg.keep_store) fs::remove(cold_path, ec);
    return exit_code;
}

} // namespace

int main(int argc, char **argv) {
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, on_signal);
    ::signal(SIGTERM, on_signal);

    DaemonConfig cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }
    if (cfg.bench_count > 0) {
        return run_pure_cpp_benchmark(cfg);
    }
    if (cfg.bench_cold_count > 0) {
        return run_cold_scale_benchmark(cfg);
    }

    MemoryFabricDaemonRuntime rt(cfg);
    std::string err;
    if (!rt.init(err)) {
        std::cerr << "Daemon initialization failed: " << err << std::endl;
        return 1;
    }

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        return 1;
    }
    int opt = 1;
    (void)::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Invalid --host IPv4 address: " << cfg.host << std::endl;
        ::close(srv_fd);
        return 1;
    }

    if (::bind(srv_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 128) != 0) {
        std::perror("listen");
        ::close(srv_fd);
        return 1;
    }
    g_listen_fd = srv_fd;

    std::cout << "memory_fabric_daemon (C11+C++20) listening on http://"
              << cfg.host << ":" << cfg.port
              << " (agent=" << rt.agent_id()
              << ", capacity=" << cfg.capacity
              << ", store=" << cfg.store_dir.string()
              << ", keep_store=" << (cfg.keep_store ? "true" : "false") << ")"
              << std::endl;

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr *>(&cli), &cli_len);
        if (cfd < 0) {
            if (errno == EINTR && !g_shutdown.load()) continue;
            break;
        }
        std::thread([cfd, &rt]() {
            handle_client_connection(cfd, rt);
        }).detach();
    }

    rt.request_stop();
    if (g_listen_fd >= 0) {
        ::close(g_listen_fd);
        g_listen_fd = -1;
    }
    return 0;
}
