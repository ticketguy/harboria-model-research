# 11 — First Experimental Round: Mathematics & Physics Probes in C11

**Harboria Labs · Foundational Model Research · Experimental report**  
**Date:** 2026-12-25 · **Status:** First round of measurements; small scale, single machine; results are preliminary and noisy

**Question tested.** From the other research agent's proposal: can the "lost" mathematics and physics (sets/combinations, sparse VSA, sheaf/group actions, phase resonance, Hamiltonian conservation, Kuramoto binding, non-normal operators, write rules) beat current AI operations (dense softmax attention, additive memory, dense vectors, backprop-trained recurrence) or beat their limits — on a CPU, in C11?

All code: [`experiments/math_probe/src/`](experiments/math_probe/src/). Raw outputs: [`experiments/math_probe/results/`](experiments/math_probe/results/). Build: `gcc -O3 -march=native -fopenmp … -lm` in WSL2 Ubuntu 24.04 on an Intel i5-5300U (2 cores / 4 threads, AVX2, 5.7 GB RAM), no GPU.

> **Caveat on timing.** The machine was shared/noisy: identical runs varied by up to ~10× (E0). Timing rows are indicative orderings, not precise benchmarks. Accuracy results are deterministic given seeds and are the reliable part.

---

## 0. Executive findings

1. **The one candidate that beat the vector baselines decisively was the explicit structured one.** Sheaf/group-action Fabric with explicit erase-on-supersession scored **100%** on the 3-event "who has the red key?" update task, while dense VSA, phase resonance and sparse-set bundling all scored **24–55%**. The advantage came from an exact *set-difference/erase* operation plus a group permutation — the precise operations the other agent flagged as lost.
2. **Supersession is the killer test for superposition memories.** Bundling (superposition) cannot retract a fact; only explicit deletion or versioning can. Any Fabric built on pure superposition needs an explicit erase/supersession operator to pass update tasks.
3. **Dense softmax attention remains the strongest associative reader.** At d=64 it recovered all 256 keys with 20% noise; Hopfield failed at M≈0.125·D (exact 0.325 at M=64, 0 at 128), matching the theoretical 0.138·D capacity. Hopfield needs ~8 settling iterations (1 iteration reached only 10% at M=128).
4. **RLS is the only write rule robust to correlated keys.** Exact recall stayed ~0.70 at coherence α=0→0.8, while additive fell from 0.59 to 0.08 and delta from 0.45 to 0.07. The delta-rule-helps-at-moderate-coherence prediction (H2) held at α=0.6 but not at α=0 or 0.8. Cheap approximations of RLS are the most valuable write-rule target.
5. **CPU roofline:** dense int8 is ~2–4× faster than fp32 at the same logical shape; dense int8 and int8-layout ternary are equal (the compiler already vectorises `w*x`); 2-bit packed ternary is ~30× *slower* without a LUT kernel; block-sparse int8 at 1/8 density is only ~2× faster than dense int8 (index gather eats the rest); product-key lookup (1M slots, d=64) is the fastest large-capacity primitive (~0.03–0.2 ms/query); bit-parallel Hamming search is ~2–3 GB/s but still a linear scan (17–24 ms for 100k×4096-bit) — fine for a one-shot lookup, too slow per token.
6. **Non-normal (Jordan-like) recurrence extends memory horizon** from 227 to 364–400 steps at equal dimension, but with unbounded transient growth (×15 at off-diagonal 0.03, ×3.5×10⁴ at 0.05, ×5×10¹² at 0.1). Usable only with bounding (normalisation or damping).
7. **Physics:** leapfrog/Hamiltonian integration conserves energy (ratio 1.22 bounded at all step sizes) while the plain residual/Euler form decays to zero (ratio 0.000) — but a naive **Kuramoto** coupling *destroys* a stored phase pattern (order parameter → 1.0, pattern distance 1.42): uncoupled phases retain perfectly (distance 0). Naive phase-locking is not binding; it collapses to synchrony.

---

## 1. E0 — CPU roofline of primitives

`src/e0_roofline.c`, results `results/e0_roofline.json`. Matrix 1024×1024, 200 reps; Hamming 100k codes × 4096 bits × 20 queries; product-key 1024×1024 slots, d=64; fast-weight d=256; attention decode T=1024, d=256.

| Primitive | Time (run, noise) | Effective rate | Reading |
|---|---|---|---|
| dense fp32 GEMV | 0.05–0.78 s | 0.5–15.7 GB/s, 0.3–7.8 GFLOP/s | baseline |
| dense int8 GEMV | 0.03–0.13 s | 3.3–12.5 GOP/s | **2–4× faster than fp32** at same shape |
| ternary, int8 layout | 0.03–0.13 s | same as int8 | compiler already vectorises; no gain from zero-multiply |
| ternary, 2-bit packed | 1.0–3.7 s | 0.1–0.4 GOP/s | **~30× slower** without a LUT kernel |
| block-sparse int8, 1/8 density | 0.016–0.054 s | 0.97–3.2 GOP/s | only ~2× faster than dense int8 |
| Hamming search 100k×4096-bit | 17–24 ms/query | 2.1–2.9 GB/s | bit-parallel but linear |
| product-key 1M slots, d=64 | 0.03–0.21 ms/query | 4.8k–32k q/s | **best capacity-per-latency** |
| fast-weight read, d=256 | 8.6–158 µs | 1.7–30 GB/s | state 256 KB, cache-resident |
| fast-weight delta update, d=256 | 20–167 µs | — | update ≈ 1–5× a read |
| attention decode, T=1024, d=256 | 0.12–0.9 ms/token | 3–18 GB/s | grows linearly with T |

**Conclusions.**
- Integer/low-bit dense is a real CPU lever; "ternary" only pays if it is actually stored smaller *and* has a LUT path (the 2-bit attempt was 30× slower).
- Block sparsity at 1/8 density does not deliver 8×; it delivers ~2×. Random index gathers cost most of the theoretical saving. Fixed-layout structure (Monarch/low-rank) is more promising than index-based sparsity.
- Product-key memory is the only primitive that gives million-slot capacity at sub-millisecond query. This supports the survey's priority for product-key memory layers.
- Hamming search over 100k 4096-bit codes is ~17 ms — acceptable for an explicit memory lookup, not for a per-token inner loop.

---

## 2. E1 — Exact-recall capacity: Hopfield vs VSA vs sparse sets vs attention

`src/e1_recall.c`, results `results/e1_recall.json`. Task: store M random key→value pairs, query with 20% bit flips, return the matching value by cleanup. 200 reps.

| Model | M=8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Hopfield dense bipolar, D=512, **exact recovery** | 1.000 | 1.000 | 1.000 | **0.325** | 0.000 | 0.000 |
| Hopfield, nearest-to-cue baseline (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Dense VSA XOR, D=512 | 1.000 | 0.995 | 0.815 | 0.400 | 0.155 | — |
| Sparse set memory, N=4096, k=64 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Sparse VSA XOR (k=64), N=4096 | 0.145 | 0.100 | 0.000 | 0.045 | 0.000 | — |
| Softmax attention, d=64 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**Findings.**
- Hopfield exact capacity collapses at M≈0.125·D (32/512 → 64/512), matching the classic ~0.138·D result. The `cue_nearest_baseline` control shows why the "nearest" metric is misleading: at 20% flips the nearest pattern is always the right one, so only exact fixed-point recovery discriminates.
- Dense VSA (XOR binding, bundle, cleanup) degrades around M≈D/8–D/4.
- **Sparse set memory (intersection-overlap retrieval) did not saturate up to M=256** and uses far fewer active bits per item (k=64 of 4096). This supports the combinatorial set-memory hypothesis for capacity.
- **Sparse XOR binding failed** (≤15%): XOR of two sparse sets is dense-ish (weight ≈ 2k − 2·overlap), so the codebook loses its sparse structure. Sparse VSA needs a sparsity-preserving binding operator (permutation-based, or intersection/union with role indexing), not XOR.
- Softmax attention as an associative reader is unbeaten here — but it stores M separate keys/values (growing memory), while the sparse set memory stores M k-subsets (fixed-width each). The comparison is capacity-per-item, not per-byte; the byte comparison remains open.

---

## 3. E2 — Write rules under correlated keys

`src/e2_writes.c`, results `results/e2_writes.json`. d=128, N=256 (overdetermined: 2× more pairs than dimensions), 200 reps. Keys are `alpha·shared + (1−alpha)·random`, α = coherence. Reported: cosine on exact key (exact) and cosine with 5% noise (noisy).

| coherence α | additive exact | delta exact | RLS exact | additive noisy | delta noisy | RLS noisy |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.586 | 0.449 | **0.714** | 0.531 | 0.374 | 0.558 |
| 0.3 | 0.375 | 0.389 | **0.709** | 0.359 | 0.371 | 0.537 |
| 0.6 | 0.086 | 0.224 | **0.697** | 0.084 | 0.212 | 0.410 |
| 0.8 | 0.079 | 0.074 | **0.702** | 0.076 | 0.062 | 0.236 |

Hopfield iteration capacity, D=2048, 50 reps, exact recovery:

| M | iters=1 | iters=8 |
|---:|---:|---:|
| 64 | 0.920 | 1.000 |
| 128 | 0.100 | 0.920 |
| 256 | 0.000 | 0.000 |
| 512 | 0.000 | 0.000 |
| 1024 | 0.000 | 0.000 |

**Findings.**
- **RLS dominates and is coherence-invariant** (exact ≈0.70 at every α). It solves the least-squares storage problem with λ=0.01 regularisation.
- The **delta rule beats additive at moderate coherence** (α=0.6: 0.224 vs 0.086 exact; 0.212 vs 0.084 noisy) — the H2 prediction — but at α=0 both additive and delta are poor for N>d, and at α=0.8 both collapse. Delta with η=1 over-corrects when keys are very correlated; a smaller step or gating is required.
- **One-shot Hopfield read is not enough**: 8 settling iterations raise capacity from M≈D/64 to M≈D/16. At D=2048 the empirical threshold with 8 iterations is ~D/16, below the asymptotic 0.138D.
- Practical implication: a cheap low-rank approximation of RLS (preconditioned delta) is the strongest write-rule target, not plain delta.

---

## 4. E3 — The Fabric candidate stress test (the other agent's micro-problem)

`src/e3_fabric_bench.c`, results `results/e3_fabric_bench.json` and `results/e3_dimension_sweep.txt`. Task (500 trials with fresh random codebooks each trial):

> `Alice gave the red key to Bob`; `Bob gave the blue key to Carol`; `Carol gave the red key to Dave`.
> Query: who has the red key? (→ Dave, supersedes) and who has the blue key? (→ Carol).

All candidates got the same logical content; dimensions swept D ∈ {1024, 4096, 16384, 65536} (k = D/32 for sparse sets; dense/phase dims equal D).

| Candidate (D=8192 default build) | Accuracy | Bytes | ns/trial |
|---|---:|---:|---:|
| Combinatorial set fabric (sparse k-of-N, XOR bind, bundle, Hamming cleanup) | 0.366 | 17,408 | 116,547 |
| Phase-resonance fabric (uint8 phases mod 256, add/sub bind, circular-mean bundle) | 0.486 | 2,176 | 78,004 |
| Dense vector baseline (d=128 float, elementwise product bind) | 0.504 | 8,704 | 2,994 |
| **Sheaf / group-action fabric** (entity stalks, permutation shift, explicit supersession erase) | **1.000** | 7,936 | **764** |

Dimension sweep (accuracy):

| D | sparse set | phase | dense vector | sheaf |
|---:|---:|---:|---:|---:|
| 1024 | 0.240 | 0.472 | 0.482 | 1.000 |
| 4096 | 0.454 | 0.494 | 0.538 | 1.000 |
| 16384 | 0.548 | 0.510 | 0.498 | 1.000 |
| 65536 | 0.470 | 0.494 | 0.522 | 1.000 |

Worst-case timing at D=65536: sparse set 2.85 ms/trial, phase 111 ms/trial (the `cos/sin` circular mean), dense vector 10.6 ms/trial, sheaf 3.1 µs/trial (its stalk width is fixed at 32, so it does not scale with D).

**Findings.**
- **Only the sheaf/group-action fabric solved the update task**, and it did so at ~1000× lower latency than the superposition candidates. It works because it combines (a) exact **set-difference/erase** on supersession and (b) a **group permutation** (the role shift) that keeps bindings separable. That is precisely the "lost" set-algebra + group-structured operation the other agent identified.
- **Linear superposition memories (VSA, phase, dense bundle) cannot supersede.** They bundle all facts; the latest fact competes with the older ones and accuracy caps at ~50% even as D grows to 65536. This confirms that recency/supersession is a structural operation, not a capacity problem.
- The dense vector baseline was the fastest superposition candidate but never exceeded ~0.54.
- Phase resonance is ~10–100× slower because of circular means; a pure integer phase update without trig would be much faster, but it still cannot supersede.
- Sparse set memory improved with D until k = D/32 made the XOR binding overlap noise grow (D=65536 dropped to 0.47).

**Verdict for the other agent's candidate A–D comparison:** Candidate C (algebraic sheaf/group action) is the strongest on this problem; A (combinatorial set) is promising on capacity but needs a sparsity-preserving binding operator and an explicit supersession rule; D (phase) needs a binding mechanism that does not collapse to synchrony; B (reaction-diffusion) was not implemented in this round.

---

## 5. E4 — Non-normal operators: longer memory horizon

`src/e4_nonnormal.c`, results `results/e4_nonnormal.json`. d=128, 400 steps, impulse response, horizon = last step where response > 1% of max.

| Operator | horizon | max amplitude |
|---|---:|---:|
| normal contractive (rotation + 0.98 scale) | 227 | 0.98 |
| gated recurrence (g=0.02) | 227 | 0.98 |
| Jordan-like, off-diagonal 0.01 | 364 | 0.98 |
| Jordan-like, off-diagonal 0.03 | 399 | 15.5 |
| Jordan-like, off-diagonal 0.05 | 399 | 3.5×10⁴ |
| Jordan-like, off-diagonal 0.1 | 399 | 5.2×10¹² |

**Findings.** Non-normal coupling extends the transient memory horizon (+60–75% at d=128) but produces runaway amplification. It is usable only with a bounding mechanism (normalisation, damping, gating). Confirms M5 as a real but numerically fragile effect.

---

## 6. E5 — Physics probes

`src/e5_physics.c`, results `results/e5_physics.json`.

**P1 — symplectic vs Euler (residual) state evolution.** Harmonic oscillator, d=64, 2000 steps. Energy ratio at end:

| dt | Euler residual energy ratio | leapfrog energy ratio | leaky (damped) ratio |
|---:|---:|---:|---:|
| 0.01 | 0.0000 | 1.2221 | 0.138 |
| 0.05 | 0.0000 | 1.2219 | 0.000 |
| 0.10 | 0.0000 | 1.2209 | 0.000 |
| 0.20 | 0.0000 | 1.2176 | 0.000 |

The residual form `q ← q + dt·f(q)` decays energy to zero (stable but dissipative for this conservative force); leapfrog conserves energy (ratio stays ~1.22, bounded, no drift). The damped version gives controlled forgetting. This confirms the other agent's claim that the residual connection is a poor integrator, and that a symplectic form gives conservation "for free" — at the cost of needing a momentum variable.

**P2 — Kuramoto binding.** 64 oscillators, zero natural frequencies, initial phases = pattern, 200 steps. Result: at K=0 the pattern is preserved exactly (mean circular distance 0.000); for any K>0 the oscillators synchronise (order parameter r → 1.0) and the pattern is destroyed (distance 1.42–1.44, i.e. near random). **Naive Kuramoto phase-locking collapses a bundle rather than binding it.** Binding would need frequency-offset/hierarchical/frustrated coupling, not a single all-to-all positive K.

---

## 7. What the data says about the other agent's claims

| Claim from the proposal | Status after this round |
|---|---|
| Combinations/sparse sets give better capacity-per-item than dense | **Supported** (E1: sparse set memory 1.0 at M=256 vs Hopfield 0 at 128; E3: sparse set improved with D) — but per-byte parity and a sparsity-preserving binding operator are open. |
| Set algebra (difference, supersession) is the missing operation | **Strongly supported** (E3: only the candidate with explicit erase solved the update task). |
| XOR/sparse VSA binding works | **Falsified for sparse codes** (E1: ≤15%); dense XOR works to M≈D/8. |
| Non-abelian group actions (permutations) help role tracking | **Supported** (E3 sheaf/group: 100% with permutation shifts). |
| Tropical/zero-multiplication arithmetic helps CPU | **Not supported in this form**: ternary int8 layout equals int8; 2-bit packing is 30× slower without LUT. |
| Symplectic/Hamiltonian dynamics stabilise state | **Supported** (E5: energy bounded vs Euler decay to 0), with the cost of a momentum state. |
| Phase resonance / Kuramoto solves binding | **Falsified in the simple form** (E5: synchronization destroys the pattern). |
| Non-normal operators extend memory | **Supported but fragile** (E4: horizon +60–75%, unbounded amplification). |
| Softmax attention is weak / replaceable | **Not supported** (E1: attention 1.0 at M=256; runs faster than all exotic memories per operation except sheaf). |

---

## 8. Next experiments (round 2)

1. **Sparsity-preserving binding operator** for sparse VSA (permutation/index-addressed binding instead of XOR), measured at matched bytes against dense VSA.
2. **Cheap RLS approximation**: low-rank Woodbury update (rank 4/16/64) vs full RLS vs delta, same d=128/N=256 setup. Target: top-1 exact recall ≥0.65 at α=0.8 with O(d·r) state.
3. **Supersession/versioning semantics in a hybrid fabric**: add an explicit erase/version op to the set fabric and re-run E3; test whether it reaches 1.0 while keeping sparse sets' capacity advantage.
4. **Byte-normalised comparison**: re-run E1/E3 with explicit bytes per stored fact and latency per query at fixed bytes.
5. **Reaction-diffusion fabric (candidate B)** — not yet tested; start with a 2D stencil reaction-diffusion update and measure whether wave interference can answer the E3 query.
6. **Bounded non-normal recurrence**: add per-step normalisation or a soft gate to the Jordan-like layer and test whether the extended horizon survives without blow-up.
7. **RLS/attention read vs Hopfield reverse at equal state bytes** to see whether expensive read rules ever beat cheap reads in accuracy-per-byte.

---

## Reproducing

```bash
# WSL2 Ubuntu 24.04, gcc 13.3
cd experiments/math_probe
gcc -O3 -march=native -fopenmp -o results/e0 src/e0_roofline.c -lm && ./results/e0
gcc -O3 -march=native -fopenmp -o results/e1 src/e1_recall.c -lm && ./results/e1
gcc -O3 -march=native -fopenmp -o results/e2 src/e2_writes.c -lm && ./results/e2
gcc -O3 -march=native -fopenmp -o results/e3 src/e3_fabric_bench.c -lm && ./results/e3
bash run_dim_sweep.sh     # E3 dimension sweep
bash run_e4.sh            # E4 non-normal sweep
gcc -O3 -march=native -fopenmp -o results/e5 src/e5_physics.c -lm && ./results/e5
```
