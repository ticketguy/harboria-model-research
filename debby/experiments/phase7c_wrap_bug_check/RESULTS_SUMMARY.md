# Phase 7C Wrap-Bug Audit: Cross-Head vs. Within-Head Cyclic Shift (`bind_norm`)

**Agent:** `debby` · **Date:** 2026-12-29 · **Directory:** `debby/experiments/phase7c_wrap_bug_check/`  
**Historical Code Preserved:** `debby/experiments/phase5_capacity/src/p5_engine.c` was left 100% untouched.

## 1. Is the "Cross-Head Wrap Bug" a Real Bug?

**Yes — it is a real head-isolation bug, NOT a gradient or memory-bounds bug.**

In [`phase5_capacity/src/p5_engine.c`](../phase5_capacity/src/p5_engine.c#L664-L696) (and identically in `colab_harboria_debby_fair_10m.py:199-205` via `torch.roll(v0, shifts=-1, dims=-1)`):

```c
for (int i = 0; i < D; ++i) {
    int ip = (i + 1 == D) ? 0 : (i + 1);
    vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
}
```

- Because `i` loops over the full width `D` *before* splitting into `H` heads of width `d = D / H`, channel `d - 1` of head `h` pulls in channel `0` of head `(h + 1) % H`.
- At `d = 16`, **1 in 16 channels (6.25%)** of every head leaks across a head boundary.
- Forward and backward matched each other identically (no BPTT bug, no out-of-bounds read/write).

**Fixed Within-Head Wrap (`-DP5_WITHIN_HEAD_WRAP`):**
```c
for (int h = 0; h < H; ++h) {
    int base = h * d;
    for (int j = 0; j < d; ++j) {
        int i  = base + j;
        int ip = base + ((j + 1 == d) ? 0 : (j + 1));
        vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
    }
}
```

## 2. FP64 Central-Difference Verification (`eps = 1e-6`)

From [`results/gradcheck_within_fp64.log`](results/gradcheck_within_fp64.log): **10 / 10 PASS** (`atol = 1e-8, rtol = 1e-6`).
- `KHL-v3 (HPH^T)`: `1,634 / 1,634` params checked, `MaxRelErr = 3.48e-07`, `MaxAbsErr = 6.22e-10` — **PASS**.
- `KHL-v3 (d=32)`: `6,946 / 6,946` params checked, `MaxRelErr = 4.41e-07`, `MaxAbsErr = 6.63e-10` — **PASS**.

## 3. Paired 3-Seed A/B Results

### 3.1 1M Real Gutenberg Books (Same-Data: `204,800` tokens, `400` steps)

| Config | Seed 1 (C / W) | Seed 2 (C / W) | Seed 3 (C / W) | Mean PPL@1x (Cross → Within) | Mean Δ | Wins (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KHL-v3 (StagDec)`** | `135.32 / 135.09` | `137.65 / 135.16` | `132.42 / 133.71` | `135.13 → 134.65` | `-0.48` | `2/3` |
| **`KHL-v3 (Default)`** | `136.06 / 136.57` | `137.65 / 136.14` | `133.37 / 134.29` | `135.69 → 135.67` | `-0.02` | `1/3` |

`Delta(4x - 1x)` remained flat (`-0.02` to `+0.02`) in every run. Speed was identical (`3,012` vs `3,018` tok/s StagDec; `3,459` vs `3,492` tok/s Default).

### 3.2 1M Real Gutenberg Books (Same-Time: `45.0s` CPU, interleaved per seed, `StagDec`)

| Seed | Cross-Head (`steps`, `tok/s`) | Within-Head (`steps`, `tok/s`) | Δ PPL@1x (W − C) |
| :---: | :---: | :---: | :---: |
| 1 | `157.83` (`297`, `3,375`) | `158.37` (`289`, `3,281`) | `+0.54` |
| 2 | `156.64` (`298`, `3,384`) | `154.14` (`304`, `3,458`) | `-2.50` |
| 3 | `153.42` (`298`, `3,388`) | `149.73` (`312`, `3,543`) | `-3.69` |
| **Mean** | **`155.96`** (`3,382 tok/s`) | **`154.08`** (`3,427 tok/s`) | **`-1.88`** (`2/3` W) |

### 3.3 Phase 7A Frozen Passcode Ladder (`StagDec + Dense 2..12p`, `17 KB`, 3 seeds)

- **Dist `16..2K` & Upd `16..2K`:** **`100.0%`** on all 3 seeds for both Cross-Head and Within-Head.
- **Crowded `12p` / `16p` Recall:**

| Seed | `Cap@512` `16p` (C → W) | `Cap@1K OOD` `16p` (C → W) | `Δ @1K 16p` |
| :---: | :---: | :---: | :---: |
| 1 | `89.1% → 93.6%` | `90.0% → 91.0%` | `+1.0 pp` |
| 2 | `94.2% → 91.2%` | `93.0% → 93.5%` | `+0.5 pp` |
| 3 | `93.0% → 92.7%` | `89.8% → 93.2%` | `+3.4 pp` |
| **Mean** | **`92.10% → 92.50%`** (`+0.40 pp`) | **`90.93% → 92.57%`** | **`+1.63 pp` (3/3 W)** |

## 4. Verdict

1. **Confirmed real head-isolation bug** (`1/16` channels cross head boundaries at `d = 16`).
2. **Harmless on past conclusions, modestly positive when fixed:** zero regression on books (Same-Data `-0.02` to `-0.48 PPL`, Same-Time `-1.88 PPL` interleaved within noise), `100.0%` preserved through `2K`, and **`+1.63 pp` on `16p @1K OOD` across `3/3` seeds**.
3. **Policy:** Leave historical `phase5_capacity/src/p5_engine.c` untouched for exact reproducibility of Phases 5–7B. **Adopt within-head wrap** (or replace `W_bind` with per-head causal depthwise conv `k=4` in new KHL-native engines) for the 10M run and all new architectures.
