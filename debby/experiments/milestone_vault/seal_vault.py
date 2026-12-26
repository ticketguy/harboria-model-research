#!/usr/bin/env python3
"""
Fetch and cryptographically seal the Harboria Debby Milestone Test Vault.
ZERO author or title overlap with the 17-book Phase 3/4/5/6A dev corpus.
Strictly reserved for major scale milestones (10M, 100M) — NEVER tune on this vault!
"""
import hashlib
import json
import os
import re
import urllib.request

VAULT_BOOKS = [
    (1260, "Jane Eyre (Charlotte Bronte)", "novel"),
    (2554, "Crime and Punishment (Fyodor Dostoevsky)", "translated_fiction"),
    (164,  "Twenty Thousand Leagues Under the Sea (Jules Verne)", "science_adventure"),
    (1232, "The Prince (Niccolo Machiavelli)", "political_treatise"),
    (2680, "Meditations (Marcus Aurelius)", "philosophy"),
]

def strip_gutenberg(raw: str) -> str:
    start_m = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK .*? \*\*\*", raw)
    end_m = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK .*? \*\*\*", raw)
    s = start_m.end() if start_m else 0
    e = end_m.start() if end_m else len(raw)
    return raw[s:e].strip() + "\n"

def main():
    os.makedirs("data", exist_ok=True)
    manifest = {
        "vault_name": "Harboria Debby Sealed Milestone Test Vault v1",
        "policy": "SEALED — DO NOT RUN OR TUNE ON DURING ARCHITECTURE ITERATION. Reserved strictly for 10M and 100M milestone evaluations.",
        "author_overlap_with_dev_corpus": 0,
        "sealed_needle_protocol": {
            "eval_seed_base": 777000,
            "vocab_shift": "disjoint_milestone_key_value_pool_32x32",
            "distractor_source": "milestone_vault_books.txt (never seen in train or dev-test)",
            "evaluation_grid": {
                "distances": [256, 512, 1024, 2048, 4096],
                "item_loads": [4, 8, 16, 24],
                "operations": ["write", "multi_hop_overwrite", "unchanged_vs_superseded_split"]
            },
            "status": "LOCKED_UNRUN"
        },
        "books": [],
        "combined_vault": {}
    }

    combined = []
    for gid, title, genre in VAULT_BOOKS:
        url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
        out_path = os.path.join("data", f"pg{gid}.txt")
        if not os.path.exists(out_path):
            req = urllib.request.Request(url, headers={"User-Agent": "HarboriaLabs-ResearchVault/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            text = strip_gutenberg(raw_bytes.decode("utf-8", errors="replace"))
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
        with open(out_path, "rb") as f:
            b = f.read()
        sha = hashlib.sha256(b).hexdigest()
        combined.append(b)
        manifest["books"].append({
            "gutenberg_id": gid,
            "title": title,
            "genre": genre,
            "url": url,
            "bytes": len(b),
            "sha256": sha
        })
        print(f"  Sealed pg{gid} ({title}): {len(b):,} bytes | sha256={sha[:16]}...")

    all_bytes = b"\n".join(combined)
    comb_path = os.path.join("data", "milestone_vault_books.txt")
    with open(comb_path, "wb") as f:
        f.write(all_bytes)
    manifest["combined_vault"] = {
        "filename": "milestone_vault_books.txt",
        "book_count": len(VAULT_BOOKS),
        "bytes": len(all_bytes),
        "sha256": hashlib.sha256(all_bytes).hexdigest()
    }

    man_path = os.path.join("..", "..", "results", "milestone_vault_manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nSealed Milestone Vault written: {len(all_bytes):,} bytes total | sha256={manifest['combined_vault']['sha256']}")
    print(f"Manifest saved to: {man_path}")

if __name__ == "__main__":
    main()
