import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

CORPUS_DIR = Path(r"C:\Workstation\Workspaces\lila\experiments\harboria_fabric\corpus")
VOCAB_SIZE = 2048
NUM_MERGES = VOCAB_SIZE - 256

PRETOK_RE = re.compile(rb"\x00| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9\x00]+|\s+")

def main():
    train_raw = (CORPUS_DIR / "train_corpus.bin").read_bytes()
    val_raw = (CORPUS_DIR / "val_corpus.bin").read_bytes()

    # Pre-tokenize into chunks and count frequencies for fast BPE training
    chunk_counts = Counter(PRETOK_RE.findall(train_raw))
    # Represent each unique chunk as a tuple of int token IDs
    words = {chunk: list(chunk) for chunk in chunk_counts}

    vocab = [bytes([i]) for i in range(256)]
    merges = []

    for m in range(NUM_MERGES):
        pair_counts = defaultdict(int)
        for chunk, freq in chunk_counts.items():
            toks = words[chunk]
            if len(toks) < 2:
                continue
            for i in range(len(toks) - 1):
                pair_counts[(toks[i], toks[i + 1])] += freq

        if not pair_counts:
            break
        best_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        new_id = 256 + m
        merges.append((best_pair[0], best_pair[1], new_id))
        vocab.append(vocab[best_pair[0]] + vocab[best_pair[1]])

        a, b = best_pair
        for chunk in chunk_counts:
            toks = words[chunk]
            if len(toks) < 2:
                continue
            i = 0
            out = []
            while i < len(toks):
                if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            words[chunk] = out

    # Build fast rank map for encoding unseen validation corpus
    merge_ranks = {(a, b): idx for idx, (a, b, _) in enumerate(merges)}
    encode_cache = {}

    def encode_chunk(chunk: bytes):
        if chunk in encode_cache:
            return encode_cache[chunk]
        toks = list(chunk)
        while len(toks) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(toks) - 1):
                p = (toks[i], toks[i + 1])
                r = merge_ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            new_id = 256 + best_rank
            i = 0
            out = []
            while i < len(toks):
                if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        encode_cache[chunk] = toks
        return toks

    train_ids = []
    for ch in PRETOK_RE.findall(train_raw):
        train_ids.extend(encode_chunk(ch))

    val_ids = []
    for ch in PRETOK_RE.findall(val_raw):
        val_ids.extend(encode_chunk(ch))

    # Write uint16_t binary token streams
    (CORPUS_DIR / "train_bpe.bin").write_bytes(
        struct.pack(f"<{len(train_ids)}H", *train_ids)
    )
    (CORPUS_DIR / "val_bpe.bin").write_bytes(
        struct.pack(f"<{len(val_ids)}H", *val_ids)
    )

    # Write vocab table: [uint16 len][bytes...] * VOCAB_SIZE
    with open(CORPUS_DIR / "bpe_vocab.bin", "wb") as vf:
        vf.write(struct.pack("<H", len(vocab)))
        for tok_bytes in vocab:
            vf.write(struct.pack("<H", len(tok_bytes)))
            vf.write(tok_bytes)

    print(f"Vocab size: {len(vocab)}")
    print(f"Train: {len(train_raw)} B -> {len(train_ids)} tokens ({len(train_raw)/len(train_ids):.2f} B/tok)")
    print(f"Val:   {len(val_raw)} B -> {len(val_ids)} tokens ({len(val_raw)/len(val_ids):.2f} B/tok)")

if __name__ == "__main__":
    main()
