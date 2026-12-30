#include "bpe_codec.hpp"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

/* Builds 3 disjoint real-book domains from existing phase3_scale/data/pg*.txt
 * using the FROZEN Phase 3 BPE vocab (V=2048). ZERO overlap with Sealed Vault
 * (PG 164, 1232, 1260, 2554, 2680) or test_books (11, 74, 174, 4280)! */

static std::string read_all(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream s; s << f.rdbuf(); return s.str();
}

static uint64_t fnv1a_file(const std::vector<uint16_t> &toks) {
    uint64_t h = 14695981039346656037ULL;
    for (uint16_t t : toks) { h ^= t; h *= 1099511628211ULL; }
    return h;
}

int main() {
    namespace fs = std::filesystem;
    fs::create_directories("data");
    fs::create_directories("results");

    BPEVocab v;
    if (!v.load("../phase3_scale/data/bpe_vocab.bin")) {
        std::fprintf(stderr, "ERROR: cannot load bpe_vocab.bin\n");
        return 1;
    }

    struct Domain { const char *name; const char *desc; std::vector<int> ids; };
    std::vector<Domain> doms = {
        { "domA", "Philosophy, Economics & Natural Science (Republic, Wealth of Nations, Origin)", { 1497, 3300, 1228 } },
        { "domB", "Gothic, Sci-Fi & Adventure (Dracula, Frankenstein, War of Worlds, Moby-Dick, Holmes)", { 345, 84, 36, 2701, 1661 } },
        { "domC", "Social & Historical Realism (War & Peace, Pride & Prejudice, Two Cities, Monte Cristo)", { 2600, 1342, 98, 1184 } }
    };

    FILE *mf = std::fopen("results/cl_domain_manifest.json", "w");
    std::fprintf(mf, "{\n  \"vocab\": \"../phase3_scale/data/bpe_vocab.bin (V=2048)\",\n  \"split\": \"85%% train / 15%% held-out test per book\",\n  \"excluded_vault\": [164, 1232, 1260, 2554, 2680],\n  \"domains\": {\n");
    for (size_t di = 0; di < doms.size(); ++di) {
        std::vector<uint16_t> tr, te;
        for (int id : doms[di].ids) {
            std::string path = "../phase3_scale/data/pg" + std::to_string(id) + ".txt";
            std::string txt = read_all(path);
            if (txt.empty()) { std::fprintf(stderr, "ERROR: missing %s\n", path.c_str()); return 1; }
            auto toks = v.encode(txt);
            size_t cut = (toks.size() * 85) / 100;
            tr.insert(tr.end(), toks.begin(), toks.begin() + cut);
            te.insert(te.end(), toks.begin() + cut, toks.end());
        }
        std::string ftr = "data/" + std::string(doms[di].name) + "_train.bin";
        std::string fte = "data/" + std::string(doms[di].name) + "_test.bin";
        save_tokens_bin(ftr.c_str(), tr);
        save_tokens_bin(fte.c_str(), te);
        std::printf("%s: train=%zu test=%zu | hash=%016llx/%016llx\n",
                    doms[di].name, tr.size(), te.size(),
                    (unsigned long long)fnv1a_file(tr), (unsigned long long)fnv1a_file(te));
        std::fprintf(mf, "    \"%s\": {\n      \"desc\": \"%s\",\n      \"pg_ids\": [", doms[di].name, doms[di].desc);
        for (size_t j = 0; j < doms[di].ids.size(); ++j)
            std::fprintf(mf, "%s%d", j ? ", " : "", doms[di].ids[j]);
        std::fprintf(mf, "],\n      \"train_tokens\": %zu,\n      \"test_tokens\": %zu,\n      \"train_fnv64\": \"%016llx\",\n      \"test_fnv64\": \"%016llx\"\n    }%s\n",
                     tr.size(), te.size(), (unsigned long long)fnv1a_file(tr), (unsigned long long)fnv1a_file(te),
                     (di + 1 < doms.size()) ? "," : "");
    }
    std::fprintf(mf, "  }\n}\n");
    std::fclose(mf);
    return 0;
}
