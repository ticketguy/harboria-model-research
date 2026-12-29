#!/usr/bin/env python3
"""Phase 8 (10M) corpus builder: >=100 MB of public-domain English books from Project Gutenberg.

Rules (pre-registered):
  * Split strictly by WHOLE BOOK into train / val / test (no book appears in two splits).
  * TEST = the same 4 held-out books used in Phases 3-7 (continuity with every earlier number).
  * VAL  = separate whole books, used ONLY for early stopping / LR tuning (never for final claims).
  * The 5 Sealed Milestone Vault books and the 4 test books are EXCLUDED from train/val.
  * Final 10M claims are scored on the Sealed Vault, opened once at the end.
  * Deterministic: English 'Text' items from the Gutenberg catalog, shuffled with a fixed seed,
    downloaded in that order until the byte targets are met. Polite: 1 request/second, cached.
"""

import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
CACHE = os.path.join(OUT, "books")
os.makedirs(CACHE, exist_ok=True)

TRAIN_TARGET = int(float(os.environ.get("TRAIN_MB", "110")) * 1e6)
VAL_TARGET = int(float(os.environ.get("VAL_MB", "4")) * 1e6)
SEED = 20261228
MIN_CHARS, MAX_CHARS = 60_000, 4_000_000  # skip pamphlets and giant dictionaries/indexes

VAULT_IDS = {1232, 1260, 164, 2554, 2680}
TEST_IDS = [11, 74, 174, 4280]
OLD_TRAIN_IDS = {1342, 2701, 1661, 84, 1228, 1497, 36, 98, 1184, 2600, 345, 5001, 3300, 4300}
UA = {"User-Agent": "HarboriaResearch/1.0 (debby; polite 1 req/s)"}


def strip_gutenberg(text: str) -> str:
    s = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if s:
        text = text[s.end():]
    e = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if e:
        text = text[:e.start()]
    for k, v in {"\r\n": "\n", "\r": "\n", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                 "\u2014": "--", "\u2013": "-", "\u2026": "...", "\ufeff": ""}.items():
        text = text.replace(k, v)
    text = re.sub(r"[^\x20-\x7e\n]", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get(url: str, timeout: int = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def fetch_book(gid: int) -> str:
    path = os.path.join(CACHE, f"pg{gid}.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()
    old = os.path.join(HERE, "..", "phase3_scale", "data", f"pg{gid}.txt")
    if os.path.exists(old):
        with open(old, encoding="utf-8", errors="ignore") as f:
            return f.read()
    for url in (f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt"):
        try:
            time.sleep(1.0)
            raw = get(url).decode("utf-8", errors="ignore")
            if len(raw) > 5000:
                txt = strip_gutenberg(raw)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(txt)
                return txt
        except Exception:
            continue
    with open(path, "w", encoding="utf-8") as f:  # negative cache so resume skips it
        f.write("")
    return ""


def main() -> None:
    cat_path = os.path.join(OUT, "pg_catalog.csv")
    if not os.path.exists(cat_path):
        with open(cat_path, "wb") as f:
            f.write(get("https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv", 120))
    with open(cat_path, encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    excluded = VAULT_IDS | set(TEST_IDS)
    cands = sorted({int(r["Text#"]) for r in rows
                    if r.get("Type") == "Text" and r.get("Language", "").strip() == "en"
                    and r["Text#"].isdigit() and int(r["Text#"]) not in excluded})
    cands = [g for g in cands if g not in OLD_TRAIN_IDS]
    random.Random(SEED).shuffle(cands)
    order = sorted(OLD_TRAIN_IDS) + cands  # keep the old 14 train books in train

    train, val, train_b, val_b = [], [], 0, 0
    for gid in order:
        if train_b >= TRAIN_TARGET and val_b >= VAL_TARGET:
            break
        txt = fetch_book(gid)
        if not (MIN_CHARS <= len(txt) <= MAX_CHARS):
            continue
        # Every 25th accepted new book goes to VAL until VAL is full; old train books stay in train.
        to_val = (gid not in OLD_TRAIN_IDS and val_b < VAL_TARGET and (len(train) + len(val)) % 25 == 24)
        if to_val or train_b >= TRAIN_TARGET:
            val.append(gid); val_b += len(txt)
        else:
            train.append(gid); train_b += len(txt)
        print(f"  {'val  ' if gid in val else 'train'} pg{gid:<6d} {len(txt):>9,d}  "
              f"train={train_b/1e6:6.1f}MB val={val_b/1e6:4.1f}MB", flush=True)

    def write(name, ids):
        parts = [fetch_book(g) for g in ids]
        blob = "\n\n".join(parts)
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(blob)
        return {"file": name, "books": ids, "chars": len(blob),
                "sha256": hashlib.sha256(blob.encode()).hexdigest()}

    man = {"seed": SEED, "excluded_vault": sorted(VAULT_IDS), "test_ids": TEST_IDS,
           "train": write("train_books.txt", train), "val": write("val_books.txt", val),
           "test": write("test_books.txt", TEST_IDS)}
    assert not (set(train) & set(val)) and not ((set(train) | set(val)) & excluded)
    with open(os.path.join(OUT, "corpus_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    for k in ("train", "val", "test"):
        print(f"{k:5s}: {len(man[k]['books']):4d} books {man[k]['chars']/1e6:7.2f} MB sha256={man[k]['sha256'][:16]}")


if __name__ == "__main__":
    sys.exit(main())
