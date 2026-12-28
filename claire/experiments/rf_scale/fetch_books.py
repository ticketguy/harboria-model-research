#!/usr/bin/env python3
"""Fetch a diverse, reproducible ~12-15 MB public-domain corpus of full books and
scientific treatises from Project Gutenberg, splitting strictly by ENTIRE BOOK
into train_books.txt and test_books.txt (zero chapter/author overlap)."""

import os
import re
import hashlib
import urllib.request

# (gutenberg_id, short_title, split)
BOOKS = [
    # --- TRAIN BOOKS (14 full diverse books: fiction, science, philosophy, history) ---
    (1342,  "Pride_and_Prejudice_Austen",           "train"),
    (2701,  "Moby_Dick_Melville",                   "train"),
    (1661,  "Adventures_of_Sherlock_Holmes_Doyle",  "train"),
    (84,    "Frankenstein_Shelley",                 "train"),
    (1228,  "On_the_Origin_of_Species_Darwin",      "train"),
    (1497,  "The_Republic_Plato",                   "train"),
    (36,    "The_War_of_the_Worlds_Wells",          "train"),
    (98,    "A_Tale_of_Two_Cities_Dickens",         "train"),
    (1184,  "Count_of_Monte_Cristo_Dumas",          "train"),
    (2600,  "War_and_Peace_Tolstoy",                "train"),
    (345,   "Dracula_Stoker",                       "train"),
    (5001,  "Relativity_Einstein",                  "train"),
    (3300,  "Wealth_of_Nations_Adam_Smith",         "train"),
    (4300,  "Ulysses_Joyce",                        "train"),
    # --- UNSEEN HELD-OUT TEST BOOKS (4 completely separate authors & genres) ---
    (11,    "Alices_Adventures_in_Wonderland",      "test"),
    (74,    "Adventures_of_Tom_Sawyer_Twain",       "test"),
    (174,   "Picture_of_Dorian_Gray_Wilde",         "test"),
    (4280,  "Critique_of_Pure_Reason_Kant",         "test"),
]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def strip_gutenberg(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if end_m:
        text = text[:end_m.start()]
    # Normalize line endings & smart quotes to clean printable ASCII
    repls = {
        "\r\n": "\n", "\r": "\n",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2014": "--", "\u2013": "-", "\u2026": "...", "\ufeff": "",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    text = re.sub(r"[^\x20-\x7e\n]", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_book(gid: int, title: str) -> str:
    cache_path = os.path.join(OUT_DIR, f"pg{gid}.txt")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    urls = [
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}.txt",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HarboriaResearch/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
                if len(raw) > 5000:
                    cleaned = strip_gutenberg(raw)
                    with open(cache_path, "w", encoding="utf-8") as f:
                        f.write(cleaned)
                    return cleaned
        except Exception:
            continue
    print(f"  [WARN] Could not fetch {gid} ({title})")
    return ""


def main():
    train_parts, test_parts = [], []
    for gid, title, split in BOOKS:
        txt = fetch_book(gid, title)
        if not txt:
            continue
        print(f"  [{split:5s}] pg{gid:<4d} {title:<40s} {len(txt):10,d} chars")
        if split == "train":
            train_parts.append(txt)
        else:
            test_parts.append(txt)

    train_full = "\n\n".join(train_parts)
    test_full  = "\n\n".join(test_parts)

    train_path = os.path.join(OUT_DIR, "train_books.txt")
    test_path  = os.path.join(OUT_DIR, "test_books.txt")
    with open(train_path, "w", encoding="utf-8") as f:
        f.write(train_full)
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(test_full)

    h_tr = hashlib.sha256(train_full.encode()).hexdigest()[:16]
    h_te = hashlib.sha256(test_full.encode()).hexdigest()[:16]
    print(f"\nSaved train_books.txt: {len(train_full):,} chars ({len(train_full)/1e6:.2f} MB) sha256={h_tr}")
    print(f"Saved test_books.txt : {len(test_full):,} chars ({len(test_full)/1e6:.2f} MB) sha256={h_te}")


if __name__ == "__main__":
    main()
