import os
import struct
import time
import numpy as np

TMP_DIR = "/tmp/ember-mf-phase-b"
DUMP_PATH = os.path.join(TMP_DIR, "calib_dump.bin")
BRIDGE_PATH = "/home/ticket/workspaces/memory-fabric/staging/build/bridges/bridge_L1_r256.asibrg"
OUT_PATH = os.path.join(TMP_DIR, "g2_codebooks.bin")


def load_l1_calib():
    with open(DUMP_PATH, "rb") as f:
        _ = f.read(32)
        H, nl = struct.unpack("<II", f.read(8))
        layers = list(struct.unpack(f"<{nl}I", f.read(4 * nl)))
        roles = list(struct.unpack(f"<{nl}i", f.read(4 * nl)))
        n_tok = struct.unpack("<I", f.read(4))[0]
        _ = f.read(n_tok * H * 4)  # E0
        l1_x = None
        for l, r in zip(layers, roles):
            buf = np.frombuffer(f.read(n_tok * H * 4), dtype=np.float32).reshape(n_tok, H)
            if l == 1 and r == 0:
                l1_x = buf.astype(np.float64)
        assert l1_x is not None, "Layer 1 role 0 not found in calib_dump.bin"
    return H, n_tok, l1_x


def load_bridge_u():
    with open(BRIDGE_PATH, "rb") as f:
        hdr = f.read(120)
        magic, fmt, src_l, src_r, d_in, d_slot, d_out, max_m, flags = struct.unpack("<8sIIIIIIII", hdr[:40])
        assert magic == b"ASIBRG01", f"bad magic: {magic}"
        assert d_slot == 256 and d_in == 1024
        U = np.frombuffer(f.read(d_slot * d_in * 4), dtype=np.float32).reshape(d_slot, d_in).astype(np.float64)
    return U


def kmeans_fit(X, K, n_iter=15, seed=20261208):
    rng = np.random.default_rng(seed)
    N, D = X.shape
    if K >= N:
        C = np.zeros((K, D), dtype=np.float64)
        C[:N] = X
        return C

    # Fast greedy k-means++ / farthest-point seeding on subsample for speed when K is large
    idx0 = rng.integers(0, N)
    centers = [X[idx0].copy()]
    x_norm2 = np.sum(X * X, axis=1)
    min_d2 = np.full(N, np.inf, dtype=np.float64)

    # Batch-update distances; for K >= 1024, use stratified random + k-means++ hybrid
    if K <= 1024:
        for _ in range(1, K):
            c = centers[-1]
            d2 = x_norm2 + np.dot(c, c) - 2.0 * (X @ c)
            min_d2 = np.minimum(min_d2, np.maximum(d2, 0.0))
            s = min_d2.sum()
            if s <= 1e-18:
                nxt = rng.integers(0, N)
            else:
                probs = min_d2 / s
                nxt = rng.choice(N, p=probs)
            centers.append(X[nxt].copy())
        C = np.stack(centers, axis=0)
    else:
        perm = rng.permutation(N)[:K]
        C = X[perm].copy()

    batch = 2048
    for _ in range(n_iter):
        c_norm2 = np.sum(C * C, axis=1)
        assign = np.empty(N, dtype=np.int32)
        for start in range(0, N, batch):
            end = min(N, start + batch)
            Xb = X[start:end]
            dists = x_norm2[start:end, None] + c_norm2[None, :] - 2.0 * (Xb @ C.T)
            assign[start:end] = np.argmin(dists, axis=1)

        new_C = np.zeros_like(C)
        counts = np.bincount(assign, minlength=K)
        np.add.at(new_C, assign, X)
        empty = counts == 0
        non_empty = ~empty
        new_C[non_empty] /= counts[non_empty, None]
        if np.any(empty):
            n_emp = int(np.sum(empty))
            new_C[empty] = X[rng.integers(0, N, size=n_emp)]
        C = new_C
    return C


def encode_nearest(X, C):
    x_norm2 = np.sum(X * X, axis=1)
    c_norm2 = np.sum(C * C, axis=1)
    N = X.shape[0]
    assign = np.empty(N, dtype=np.int32)
    batch = 2048
    for start in range(0, N, batch):
        end = min(N, start + batch)
        Xb = X[start:end]
        dists = x_norm2[start:end, None] + c_norm2[None, :] - 2.0 * (Xb @ C.T)
        assign[start:end] = np.argmin(dists, axis=1)
    return assign


def main():
    t0 = time.time()
    H, n_tok, l1_x = load_l1_calib()
    U = load_bridge_u()
    V = l1_x @ U.T  # (8138, 256)
    print(f"Loaded {n_tok} disjoint Layer-1 tokens, projected to V={V.shape}", flush=True)

    codebooks = []

    # 1. Candidate A1: RVQ 2 x 12-bit = 3 B/pos (K=4096)
    res = V.copy()
    rvq_2x12 = []
    for st in range(2):
        C = kmeans_fit(res, 4096, n_iter=12, seed=100 + st)
        idx = encode_nearest(res, C)
        res = res - C[idx]
        rvq_2x12.append(C)
    mse = float(np.mean(res ** 2))
    print(f"RVQ_2x12 (3.00 B/pos, K=4096x2): recon_mse={mse:.6f}", flush=True)
    codebooks.append(("RVQ_2x12", 0, 2, 4096, 256, 24, np.stack(rvq_2x12, axis=0)))

    # 2. Candidate A2: RVQ 3 x 10-bit = 3.75 B/pos (K=1024)
    res = V.copy()
    rvq_3x10 = []
    for st in range(3):
        C = kmeans_fit(res, 1024, n_iter=15, seed=200 + st)
        idx = encode_nearest(res, C)
        res = res - C[idx]
        rvq_3x10.append(C)
    mse = float(np.mean(res ** 2))
    print(f"RVQ_3x10 (3.75 B/pos, K=1024x3): recon_mse={mse:.6f}", flush=True)
    codebooks.append(("RVQ_3x10", 0, 3, 1024, 256, 30, np.stack(rvq_3x10, axis=0)))

    # 3. Candidate B1: PQ 4 x 8-bit = 4.00 B/pos (4 subspaces x 64-D, K=256)
    pq_4x8 = []
    pq_recon = np.zeros_like(V)
    for st in range(4):
        sub = V[:, st * 64 : (st + 1) * 64]
        C = kmeans_fit(sub, 256, n_iter=20, seed=300 + st)
        idx = encode_nearest(sub, C)
        pq_recon[:, st * 64 : (st + 1) * 64] = C[idx]
        pq_4x8.append(C)
    mse = float(np.mean((V - pq_recon) ** 2))
    print(f"PQ_4x8 (4.00 B/pos, 4x64D, K=256): recon_mse={mse:.6f}", flush=True)
    codebooks.append(("PQ_4x8", 1, 4, 256, 64, 32, np.stack(pq_4x8, axis=0)))

    # 4. Candidate B2: PQ 2 x 12-bit = 3.00 B/pos (2 subspaces x 128-D, K=4096)
    pq_2x12 = []
    pq2_recon = np.zeros_like(V)
    for st in range(2):
        sub = V[:, st * 128 : (st + 1) * 128]
        C = kmeans_fit(sub, 4096, n_iter=12, seed=400 + st)
        idx = encode_nearest(sub, C)
        pq2_recon[:, st * 128 : (st + 1) * 128] = C[idx]
        pq_2x12.append(C)
    mse = float(np.mean((V - pq2_recon) ** 2))
    print(f"PQ_2x12 (3.00 B/pos, 2x128D, K=4096): recon_mse={mse:.6f}", flush=True)
    codebooks.append(("PQ_2x12", 1, 2, 4096, 128, 24, np.stack(pq_2x12, axis=0)))

    # 5. Candidate C: Prototype 1 x 16-bit = 2.00 B/pos (K=4096 clusters)
    C_proto = kmeans_fit(V, 4096, n_iter=12, seed=500)
    idx_p = encode_nearest(V, C_proto)
    mse = float(np.mean((V - C_proto[idx_p]) ** 2))
    print(f"PROTO_1x16 (2.00 B/pos, K=4096): recon_mse={mse:.6f}", flush=True)
    codebooks.append(("PROTO_1x16", 2, 1, 4096, 256, 16, C_proto[None, :, :]))

    with open(OUT_PATH, "wb") as f:
        f.write(struct.pack("<I", len(codebooks)))
        for name, mode, n_st, K, sdim, bits, arr in codebooks:
            nb = name.encode("ascii")[:31].ljust(32, b"\x00")
            f.write(nb)
            f.write(struct.pack("<IIIII", mode, n_st, K, sdim, bits))
            f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    print(f"Saved {len(codebooks)} codebooks to {OUT_PATH} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
