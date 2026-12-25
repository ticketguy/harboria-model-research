import os
from pathlib import Path

SOURCE_DIRS = [
    Path(r"C:\Workstation\Workspaces\lila\source\docs"),
    Path(r"C:\Workstation\Workspaces\lila\source\paper"),
    Path(r"C:\Workstation\Workspaces\memory-fabric\paper"),
]
OUT_DIR = Path(r"C:\Workstation\Workspaces\lila\experiments\harboria_fabric\corpus")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = []
for d in SOURCE_DIRS:
    if d.exists():
        for p in d.rglob("*.md"):
            if p.is_file():
                files.append(p)

# Deterministic sort by relative/full name
files.sort(key=lambda p: (p.name.lower(), str(p).lower()))

train_chunks = []
val_chunks = []
n_train = 0
n_val = 0

for idx, p in enumerate(files):
    raw = p.read_bytes()
    # Replace any null bytes in text with spaces so 0x00 is a clean <EOD> separator
    cleaned = raw.replace(b"\x00", b" ")
    if len(cleaned) < 64:
        continue
    chunk = cleaned + b"\x00"
    if idx % 10 == 0:
        val_chunks.append(chunk)
        n_val += 1
    else:
        train_chunks.append(chunk)
        n_train += 1

train_bytes = b"".join(train_chunks)
val_bytes = b"".join(val_chunks)

(OUT_DIR / "train_corpus.bin").write_bytes(train_bytes)
(OUT_DIR / "val_corpus.bin").write_bytes(val_bytes)

print(f"Total docs scanned: {len(files)}")
print(f"Train docs: {n_train} | Bytes: {len(train_bytes)} ({len(train_bytes)/1024:.1f} KB)")
print(f"Val docs:   {n_val} | Bytes: {len(val_bytes)} ({len(val_bytes)/1024:.1f} KB)")
