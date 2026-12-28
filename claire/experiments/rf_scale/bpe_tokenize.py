#!/usr/bin/env python3
"""Fast word-level BPE trainer + encoder for the RF-LM scaling runs.
Writes data/bpe_vocab.bin (uint32 V, uint32 nm, nm x (uint16 a, uint16 b)) and
data/train_tokens.bin / data/test_tokens.bin (uint64 n + n x uint16)."""
import collections, struct, time, array, sys

T0 = time.time()
V_TARGET = 2048
train = open("data/train_books.txt", "rb").read()
test = open("data/test_books.txt", "rb").read()

def base(uc):
    if uc == 10: return 0
    if 32 <= uc <= 126: return uc - 31
    return 1

def chunks(data):
    out = []; cur = bytearray()
    for uc in data:
        if uc in (32, 10):
            if cur: out.append(bytes(cur)); cur = bytearray()
            out.append(bytes([uc]))
        else:
            cur.append(uc)
            if len(cur) >= 32: out.append(bytes(cur)); cur = bytearray()
    if cur: out.append(bytes(cur))
    return out

# frequency table of chunks (train only)
freq = collections.Counter(chunks(train))
print(f"unique chunks {len(freq)} in {time.time()-T0:.1f}s", flush=True)
words = [[[base(u) for u in w], c] for w, c in freq.items()]

merges = []
# naive BPE: recompute pair counts per merge (fast enough for ~1k merges on ~100k chunks)
for m in range(V_TARGET - 96):
    pc = collections.Counter()
    for syms, c in words:
        for i in range(len(syms) - 1):
            pc[(syms[i], syms[i + 1])] += c
    if not pc: break
    (a, b), cnt = pc.most_common(1)[0]
    if cnt <= 1: break
    nid = 96 + len(merges); merges.append((a, b))
    for w in words:
        s = w[0]; out = []; i = 0
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                out.append(nid); i += 2
            else:
                out.append(s[i]); i += 1
        w[0] = out
    if (m + 1) % 256 == 0: print(f"merge {m+1} in {time.time()-T0:.1f}s", flush=True)

V = 96 + len(merges)
with open("data/bpe_vocab.bin", "wb") as f:
    f.write(struct.pack("<II", V, len(merges)))
    for a, b in merges: f.write(struct.pack("<HH", a, b))
print(f"vocab {V} merges {len(merges)} in {time.time()-T0:.1f}s", flush=True)

# rank lookup: (a,b) -> merge rank
rank = {(a, b): i for i, (a, b) in enumerate(merges)}

def enc_chunk(bs):
    syms = [base(u) for u in bs]
    while len(syms) >= 2:
        best = -1; br = 10**9
        for j in range(len(syms) - 1):
            r = rank.get((syms[j], syms[j + 1]))
            if r is not None and r < br: br = r; best = j
        if best < 0: break
        syms = syms[:best] + [96 + br] + syms[best + 2:]
    return syms

def encode(data):
    out = array.array("H"); cur = bytearray()
    for uc in data:
        if uc in (32, 10):
            if cur: out.extend(enc_chunk(cur)); cur = bytearray()
            out.append(base(uc))
        else:
            cur.append(uc)
            if len(cur) >= 32: out.extend(enc_chunk(cur)); cur = bytearray()
    if cur: out.extend(enc_chunk(cur))
    return out

tr = encode(train); te = encode(test)
print(f"train tokens {len(tr)} test tokens {len(te)} in {time.time()-T0:.1f}s", flush=True)
with open("data/train_tokens.bin", "wb") as f:
    f.write(struct.pack("<Q", len(tr))); f.write(tr.tobytes())
with open("data/test_tokens.bin", "wb") as f:
    f.write(struct.pack("<Q", len(te))); f.write(te.tobytes())
print(f"done in {time.time()-T0:.1f}s", flush=True)
