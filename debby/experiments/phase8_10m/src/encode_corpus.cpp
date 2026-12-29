#include "bpe_codec.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

/* Encode Phase 8 train/val/test text with the FROZEN Phase 3 BPE vocab (V=2048), so every
 * earlier number stays on the same tokenizer. No vocab retraining. */
static std::string slurp(const char *p) {
    std::ifstream f(p, std::ios::binary); std::ostringstream s; s << f.rdbuf(); return s.str();
}

int main() {
    BPEVocab v;
    if (!v.load("../phase3_scale/data/bpe_vocab.bin")) { std::fprintf(stderr, "ERROR: vocab\n"); return 1; }
    const char *names[3] = { "train", "val", "test" };
    for (const char *n : names) {
        std::string in = std::string("data/") + n + "_books.txt", out = std::string("data/") + n + "_tokens.bin";
        std::string txt = slurp(in.c_str());
        if (txt.empty()) { std::fprintf(stderr, "ERROR: %s empty\n", in.c_str()); return 1; }
        auto t = v.encode(txt);
        save_tokens_bin(out.c_str(), t);
        std::printf("%-5s: %12zu chars -> %11zu tokens (%.2f chars/token)\n", n, txt.size(), t.size(),
                    (double)txt.size() / (double)t.size());
    }
    return 0;
}
