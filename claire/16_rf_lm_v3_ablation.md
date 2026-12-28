# 16 — RF-LM v3 Ablations: Changing the Read Operator Inside the 1M Model, and the Equal-Byte Sparse-Set Check

**Harboria Labs · Foundational Model Research · Ablation report**  
**Date:** 2026-12-28 · **Status:** First v3 ablation; single machine; CPU-only

**Answering the reviewer.** Two objections from the review were taken as the next experiments:

1. *"Sparse sets still overlap at full load — compare at the same bytes."* → §1 (R7).
2. *"Toy probes, not proof inside a language model."* → §2 (v3 ablations inside the 1M RF-LM).

Code: [`experiments/math_probe/src/r7_equal_bytes.c`](experiments/math_probe/src/r7_equal_bytes.c) · [`experiments/rf_scale/src/rf2_lm.c`](experiments/rf_scale/src/rf2_lm.c) (`READ_MODE` 0/1/2/3) · Logs: [`experiments/rf_scale/results/`](experiments/rf_scale/results/).

---

## In plain language (read this first)

**What the reviewer said.** The four "new maths" ideas for v3 were still toy probes. Sparse sets blur at full load and must be compared at equal bytes; windowed RLS forgets old items and is costlier than claimed; rotation binding still needs a way to pick the rotation from content; max-plus read can be confidently wrong and is hard to train.

**What I did.**
1. Built the **equal-bytes test** the reviewer asked for: 512 bytes per stored item, sparse vs dense, as a clean codebook and as a superposed bundle, as the number of stored items grows.
2. Put two **different read operators inside the 1M-parameter RF-LM** and trained 3 seeds each: a **sign/Hamming (Boolean) read** (v3a) and a **hard-max (tropical) read** (v3b), with straight-through gradients, compared with the original dot-product softmax read (v2).

**What happened.**

- **Equal bytes (sparse vs dense, 512 B/item):** as clean codebooks both are perfect up to M=128. As a *superposed bundle* the sparse union holds accuracy while the dense majority collapses (at M=128: sparse 1.00 vs dense 0.43) — but at M=128 the sparse bundle is 87% full, so it is carrying almost no information; the cue is doing the work. **The reviewer is right that "no blur" is too strong.**
- **v3a (sign/Hamming read): 5.716 ± 0.051 bits/token vs v2 5.711 ± 0.056** — the same within noise. Changing the read maths alone did not improve the loss.
- **v3b (hard-max read): 5.7625 bits/token (seed 1)** vs v2 seed-1 5.7693 — also the same within noise. Seeds 2–3 were still running when this report was written.
- **The honest lesson:** at 1M parameters and 204,800 tokens, the *read operator* is not the bottleneck. Whether the read is a dot-product softmax, a sign-bit Hamming score, or a hard max barely moves the loss — most of the learning is in the embeddings, the write controller, the working register h, and the FFN. So "a different read maths" is not where the next gain is; if we want v3 to matter, it has to change the **write** rule or the **representation**, not just the read.

---

## 1. R7 — Equal-byte sparse vs dense: codebook and bundle

`r7_equal_bytes.c`. Budget **512 bytes per item** = 4,096 bits. Sparse = 64 of 4,096 bits set (also tested 256); dense = 4,096 random ±1 bits. Query = the stored code with 10% of bits flipped. Two storage modes: (a) an explicit codebook (each item stored separately, nearest-neighbour read), (b) a superposed bundle (sparse: bitwise OR of all codes; dense: bitwise majority = sign of the sum, then XOR the cue, then nearest item). 60 trials × 50 queries per point.

**Accuracy at 10% noise (noise 0.10, k=64):**

| M | sparse codebook | dense codebook | sparse bundle | dense bundle | sparse bundle density |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.031 |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.061 |
| 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.118 |
| 16 | 1.000 | 1.000 | 1.000 | 1.000 | 0.223 |
| 32 | 1.000 | 1.000 | 1.000 | 1.000 | 0.395 |
| 64 | 1.000 | 1.000 | 1.000 | 0.998 | 0.635 |
| 128 | 1.000 | 1.000 | 1.000 | 0.814 | 0.867 |

At **k=256** (density reaches 1.0 by M=64): sparse bundle stays 1.000 because the cue is still sparse (its own code); the bundle is saturated and adds nothing — **unbind = cue**. This is the reviewer's "overlap at full load" point: at full load the sparse set is not a useful memory, it is all-ones.

**Conclusions.**
- At **equal bytes** (512 B), codebook capacity is the same for sparse and dense (both 1.000 at M=128, 10% noise).
- As a *bundle*, sparse union beats dense majority at high load because OR is idempotent and does not cancel the target's bits; dense majority loses the signal.
- **But** "no blur" is false at saturation: density → 1, the bundle becomes uninformative, and the read works only because the cue itself carries the answer. The reviewer is right.
- Not tested here: learned/trained bits, higher noise, and key-conditioned binding (the real VSA setting).

## 2. v3 ablations inside the 1M RF-LM

`rf2_lm.c` with a compile-time `READ_MODE`:

- **v2 (mode 0):** scores $q\cdot M_k/\sqrt m$ → softmax → read. (baseline; from doc 15.)
- **v3a (mode 1):** scores from the **sign bits**: $s_k=\tfrac12(1+\tfrac1m\sum_i \operatorname{sign}(q_i)\operatorname{sign}(M_{ki}))$, then softmax(β s), β=8. Gradients use straight-through estimators for the sign functions. This is a Boolean/Hamming read rather than a real-valued dot product.
- **v3b (mode 2):** **hard max** — α is one-hot on the best-scoring register (a tropical/max-plus read), with straight-through gradients through the softmax for the query.
- (mode 3 = no register read at all; built as a control, not yet run at full budget.)

All 3 modes pass the finite-difference gradient check on a small config (mean abs error 8e-5). Same data, same 1M config (D=160, L=2, K=64, m=64, H=128, F=256, 1,071,936 params), 200 steps (204,800 tokens), 3 seeds, same eval slice (first 4,096 test tokens).

### 2.1 v3a — sign/Hamming read (3 seeds)

| Seed | Test bits/token |
|---:|---:|
| 1 | 5.7686 |
| 2 | 5.6667 |
| 3 | 5.7131 |
| **mean ± sd** | **5.716 ± 0.051** |
| v2 baseline (doc 15) | 5.711 ± 0.056 |

**Same within noise.** Training curves are also nearly identical (e.g., seed 1 at step 50: 6.146 vs 6.146; step 100: 5.997 vs 5.997). Changing the read from a dense dot product to sign-bit Hamming similarity changes nothing measurable at this scale.

### 2.2 v3b — hard max (tropical) read (seed 1 so far)

| Seed | Test bits/token |
|---:|---:|
| 1 | 5.7625 |
| 2–3 | still running |
| v2 seed 1 (for comparison) | 5.7693 |
| v3a seed 1 (for comparison) | 5.7686 |

Seed 1 of the hard-max read lands in the same place as v2 and v3a (5.7625 vs 5.7693 vs 5.7686). The training curve is also the same shape (step 50: 6.137; step 100: 5.988; step 150: 5.875; step 200: 5.763).

### 2.3 What the ablation says

At 1M params and 204,800 tokens, the loss is **not** limited by the read operator. Swapping in a Boolean/Hamming read (3 seeds: 5.716 ± 0.051) or a hard-max read (seed 1: 5.7625) gives the same ~5.71–5.77 bits/token as the dot-product softmax baseline (5.711). Two readings:
- If the read is mostly a small correction on top of x and h, then its precise formula is not what decides quality — the representation and the write rule are.
- The next v3 step should change the **write** (windowed RLS / erase) or the **representation** (sparse codes, bit-level state), or test at a larger scale where the register file has to work harder.

## 3. Reviewer points — status after this round

| Reviewer point | Status |
|---|---|
| Sparse sets still overlap at full load; "no blur" too strong | **Confirmed** (R7): density 0.87 at M=128 (k=64), 1.0 at k=256; bundle uninformative at saturation. |
| Compare at same bytes | **Done** (R7): 512 B/item for both; codebooks tie at 1.000 (M=128); sparse union bundle beats dense majority bundle. |
| Training bits is hard | **Open**; not attempted this round. Straight-through top-k is the next candidate. |
| Windowed RLS: remembers only last 16–64 items → long recall dies | **Open**; needs a long-range / non-stationary recall test. |
| Windowed RLS cost is more than O(d·r) | **Confirmed**: implementation is O(r²d + r³); incremental Cholesky would be O(r²) per step. |
| Rotation binding: rotation must come from content | **Open**; role-specific fixed permutations or a learned choice among K shifts. |
| Max-plus read: confidently wrong; hard to train | v3b runs with STE; needs a confidence/calibration check. |
| $\binom{4096}{64} \approx 10^{142}$ not $10^{122}$ | **Corrected**: log₁₀ = 141.87. Code space ≠ storage. |
| Toy probes, not proof inside an LM | v3a tested inside the 1M LM: no gain (5.716 vs 5.711). |
| Keep RF-LM separate from KHL | Done — separate track, different design. |

## 4. Next

1. Finish v3b (hard-max) and the no-read control at 1M (mode 3).
2. If read changes do nothing, switch the v3 target to the **write**: an explicit erase gate / set-difference erase, or a windowed-RLS write.
3. Test sparse-set *representation* inside the LM (learned encoder → top-k binarise → popcount read) — the harder but more "different maths" path.
4. Long-context test (1k–16k) to see the constant-state advantage vs a Transformer's KV cache.

## Reproduce

```bash
cd experiments/math_probe && gcc -O3 -march=native -o results/r7 src/r7_equal_bytes.c -lm && ./results/r7
cd ../rf_scale
gcc -O3 -march=native -ffast-math -funroll-loops -fopenmp -DREAD_MODE=1 -DEVAL_TOK=4096 \
    -DD=160 -DLAYERS=2 -DK=64 -DM=64 -DH=128 -DF=256 -o results/rf2_1m_m1 src/rf2_lm.c -lm
gcc -O3 -march=native -ffast-math -funroll-loops -fopenmp -DREAD_MODE=2 -DEVAL_TOK=4096 \
    -DD=160 -DLAYERS=2 -DK=64 -DM=64 -DH=128 -DF=256 -o results/rf2_1m_m2 src/rf2_lm.c -lm
bash run_v3.sh
```
