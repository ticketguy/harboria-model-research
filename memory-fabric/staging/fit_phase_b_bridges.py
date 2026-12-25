import ctypes
import json
import os
import struct
import numpy as np

TMP_DIR = "/tmp/ember-mf-phase-b"
DUMP_PATH = os.path.join(TMP_DIR, "calib_dump.bin")
EVOCAB_PATH = os.path.join(TMP_DIR, "token_embd_f32.bin")
LIB_NR_PATH = "/home/ticket/workspaces/memory-fabric/staging/build/libphase_b_nr.so"


def load_calib_dump():
    with open(DUMP_PATH, "rb") as f:
        base_wsha = f.read(32)
        H, nl = struct.unpack("<II", f.read(8))
        layers = list(struct.unpack(f"<{nl}I", f.read(4 * nl)))
        roles = list(struct.unpack(f"<{nl}i", f.read(4 * nl)))
        n_tok = struct.unpack("<I", f.read(4))[0]
        E0 = np.frombuffer(f.read(n_tok * H * 4), dtype=np.float32).reshape(n_tok, H).astype(np.float64)
        Hl = [
            np.frombuffer(f.read(n_tok * H * 4), dtype=np.float32).reshape(n_tok, H).astype(np.float64)
            for _ in range(nl)
        ]
        tn = struct.unpack("<I", f.read(4))[0]
        test_ids = np.frombuffer(f.read(tn * 4), dtype=np.int32)
        test_Hl = [
            np.frombuffer(f.read(tn * H * 4), dtype=np.float32).reshape(tn, H).astype(np.float64)
            for _ in range(nl)
        ]
    return base_wsha, H, layers, roles, E0, Hl, test_ids, test_Hl


def load_evocab():
    with open(EVOCAB_PATH, "rb") as f:
        V, H = struct.unpack("<II", f.read(8))
        E = np.frombuffer(f.read(V * H * 4), dtype=np.float32).reshape(V, H)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    E_norm = E / norms
    return E, E_norm


def fit_ridge(X, Y, lam=1.0):
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    XtX = Xc.T @ Xc
    XtX[np.diag_indices_from(XtX)] += lam
    W_T = np.linalg.solve(XtX, Xc.T @ Yc)
    W = W_T.T
    b = my - W @ mx
    return W, b


def save_bridge(lib, layer, role, H, r, M, base_wsha, U_r, W_fused, b_out, e_neutral, out_path):
    U_f32 = np.ascontiguousarray(U_r, dtype=np.float32)
    W_f32 = np.ascontiguousarray(W_fused, dtype=np.float32)
    b_f32 = np.ascontiguousarray(b_out, dtype=np.float32)
    e_f32 = np.ascontiguousarray(e_neutral, dtype=np.float32)
    wsha_buf = (ctypes.c_uint8 * 32)(*base_wsha)
    br = lib.asi_mf_bridge_create(
        ctypes.c_uint32(layer), ctypes.c_uint32(role),
        ctypes.c_uint32(H), ctypes.c_uint32(r), ctypes.c_uint32(H), ctypes.c_uint32(M),
        wsha_buf,
        U_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        W_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        e_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert br, "asi_mf_bridge_create failed"
    rc = lib.asi_mf_bridge_save(br, out_path.encode())
    lib.asi_mf_bridge_free(br)
    assert rc == 0, f"asi_mf_bridge_save failed: {rc}"


def main():
    lib = ctypes.CDLL(LIB_NR_PATH)
    lib.asi_mf_bridge_create.restype = ctypes.c_void_p
    lib.asi_mf_bridge_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.asi_mf_bridge_save.restype = ctypes.c_int
    lib.asi_mf_bridge_free.argtypes = [ctypes.c_void_p]

    base_wsha, H, layers, roles, E0, Hl, test_ids, test_Hl = load_calib_dump()
    E_vocab, E_vocab_norm = load_evocab()
    e_neutral = E0.mean(axis=0)
    M = 20

    n_total = E0.shape[0]
    n_tr = int(0.85 * n_total)
    E0_tr, E0_va = E0[:n_tr], E0[n_tr:]
    E_gt = E_vocab[test_ids].astype(np.float64)
    eg_n = E_gt / (np.linalg.norm(E_gt, axis=1, keepdims=True) + 1e-12)

    results = {"n_calib_tokens": int(n_total), "n_train": n_tr, "n_val": int(n_total - n_tr),
               "n_test_tokens": int(len(test_ids)), "sweep": []}

    for li, (layer, role) in enumerate(zip(layers, roles)):
        if layer != 1:
            continue
        X = Hl[li]
        X_tr, X_va = X[:n_tr], X[n_tr:]
        Xc_tr = X_tr - X_tr.mean(axis=0)
        _, _, Vt_tr = np.linalg.svd(Xc_tr, full_matrices=False)
        Xc_all = X - X.mean(axis=0)
        _, _, Vt_all = np.linalg.svd(Xc_all, full_matrices=False)

        for r in [256, 512]:
            U_tr = Vt_tr[:r, :]
            V_tr = X_tr @ U_tr.T
            V_va = X_va @ U_tr.T
            best_lam = 1.0
            best_val_mse = 1e30
            for lam in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
                W_t, b_t = fit_ridge(V_tr, E0_tr, lam=lam)
                pred_va = V_va @ W_t.T + b_t
                mse = float(np.mean((pred_va - E0_va) ** 2))
                if mse < best_val_mse:
                    best_val_mse = mse
                    best_lam = lam

            # Refit on 100% of calibration tokens using selected lam
            U_r = Vt_all[:r, :]
            V_all = X @ U_r.T
            W_fused, b_full = fit_ridge(V_all, E0, lam=best_lam)

            # Evaluate on held-out test tokens
            V_test = test_Hl[li] @ U_r.T
            E_hat = V_test @ W_fused.T + b_full
            eh_n = E_hat / (np.linalg.norm(E_hat, axis=1, keepdims=True) + 1e-12)
            cos_mean = float((eh_n * eg_n).sum(axis=1).mean())
            rel_l2 = float(np.linalg.norm(E_hat - E_gt) / (np.linalg.norm(E_gt) + 1e-12))
            sims = eh_n.astype(np.float32) @ E_vocab_norm.T
            nn_ids = np.argmax(sims, axis=1)
            nn_top1 = float((nn_ids == test_ids).mean())

            row = {
                "layer": int(layer), "role": int(role), "rank": int(r),
                "lam": best_lam, "val_mse": round(best_val_mse, 6),
                "test_cos": round(cos_mean, 5), "test_rel_l2": round(rel_l2, 5),
                "test_nn_top1": round(nn_top1, 4),
            }
            results["sweep"].append(row)
            print(f"layer={layer:2d} role={role} rank={r:4d} lam={best_lam:<5g} | cos={cos_mean:.4f} rel_l2={rel_l2:.4f} nn_top1={nn_top1:.3f}")

            out_p = os.path.join(TMP_DIR, f"bridge_L{layer}_r{r}.asibrg")
            save_bridge(lib, layer, role, H, r, M, base_wsha, U_r, W_fused, b_full, e_neutral, out_p)

    with open(os.path.join(TMP_DIR, "bridge_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved all ASIBRG01 bridges and bridge_sweep.json")


if __name__ == "__main__":
    main()
