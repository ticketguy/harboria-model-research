#!/usr/bin/env python3
"""Generates a full reproducible SHA-256 manifest for the Project Gutenberg corpus and BPE tokenizer."""
import hashlib
import json
import os
import struct

BOOKS_META = [
    # Train books (from fetch_books.py)
    (1342, "Pride and Prejudice (Jane Austen)", "train"),
    (84,   "Frankenstein (Mary Shelley)", "train"),
    (1661, "The Adventures of Sherlock Holmes (Arthur Conan Doyle)", "train"),
    (2701, "Moby-Dick (Herman Melville)", "train"),
    (98,   "A Tale of Two Cities (Charles Dickens)", "train"),
    (345,  "Dracula (Bram Stoker)", "train"),
    (1184, "The Count of Monte Cristo (Alexandre Dumas)", "train"),
    (2600, "War and Peace (Leo Tolstoy)", "train"),
    (1228, "On the Origin of Species (Charles Darwin)", "train"),
    (3300, "The Wealth of Nations (Adam Smith)", "train"),
    (1497, "The Republic (Plato)", "train"),
    (36,   "The War of the Worlds (H. G. Wells)", "train"),
    (4300, "Ulysses (James Joyce)", "train"),
    (5001, "Relativity (Albert Einstein) [FAILED DOWNLOAD / SKIPPED]", "train_skipped"),
    # Held-out test books
    (11,   "Alice's Adventures in Wonderland (Lewis Carroll)", "test"),
    (74,   "The Adventures of Tom Sawyer (Mark Twain)", "test"),
    (174,  "The Picture of Dorian Gray (Oscar Wilde)", "test"),
    (4280, "The Critique of Pure Reason (Immanuel Kant)", "test"),
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    out_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/corpus_manifest.json"))

    books = []
    for gid, title, split in BOOKS_META:
        fn = os.path.join(data_dir, f"pg{gid}.txt")
        url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
        if os.path.exists(fn):
            books.append({
                "gutenberg_id": gid,
                "title": title,
                "split": split,
                "url": url,
                "present": True,
                "bytes": os.path.getsize(fn),
                "sha256": sha256_file(fn),
            })
        else:
            books.append({
                "gutenberg_id": gid,
                "title": title,
                "split": split,
                "url": url,
                "present": False,
                "bytes": 0,
                "sha256": None,
                "note": "HTTP fetch failed during download; gracefully excluded before concatenation."
            })

    artifacts = {}
    for name in ["train_books.txt", "test_books.txt", "bpe_vocab.bin", "train_tokens.bin", "test_tokens.bin"]:
        p = os.path.join(data_dir, name)
        info = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
        if name.endswith("_tokens.bin"):
            with open(p, "rb") as f:
                n_toks = struct.unpack("<Q", f.read(8))[0]
            info["token_count"] = n_toks
        elif name == "bpe_vocab.bin":
            with open(p, "rb") as f:
                vocab_size = struct.unpack("<i", f.read(4))[0]
            info["vocab_size"] = vocab_size
        artifacts[name] = info

    manifest = {
        "corpus_name": "Harboria Debby Project Gutenberg 17-Book Corpus (Phase 3 & Phase 4)",
        "tokenizer": {
            "implementation": "debby/experiments/phase3_scale/src/bpe_tokenizer.cpp (C++20 byte-level BPE)",
            "vocab_size": artifacts["bpe_vocab.bin"]["vocab_size"],
            "vocab_sha256": artifacts["bpe_vocab.bin"]["sha256"],
        },
        "summary": {
            "train_books_included": sum(1 for b in books if b["present"] and b["split"] == "train"),
            "train_books_skipped": sum(1 for b in books if not b["present"]),
            "test_books_included": sum(1 for b in books if b["present"] and b["split"] == "test"),
            "train_tokens": artifacts["train_tokens.bin"]["token_count"],
            "test_tokens": artifacts["test_tokens.bin"]["token_count"],
        },
        "artifacts": artifacts,
        "books": books,
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote reproducible corpus manifest to {out_path}")
    print(json.dumps(manifest["summary"], indent=2))

if __name__ == "__main__":
    main()
