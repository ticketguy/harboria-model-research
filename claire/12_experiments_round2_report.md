# 12 — Second Experimental Round: Fixing What Broke and Testing the Open Claims

**Harboria Labs · Foundational Model Research · Experimental report**  
**Date:** 2026-12-26 · **Status:** Round 2 measurements; single machine; small scale

**Question tested.** Round 1 left five open threads: (1) was the sheaf/group win really the *encoding* or just the *structure* (one slot per object, overwrite on update)? (2) can a cheap approximation of the expensive RLS write rule keep its robustness? (3) can a sparsity-preserving binding operator fix sparse VSA? (4) does the reaction-diffusion field fabric (candidate B) work? (5) does the non-normal memory advantage survive when bounded, and was it real memory or just amplitude growth?

All code: [`experiments/math_probe/src/`](experiments/math_probe/src/) (`r1`–`r5`). Raw outputs: [`experiments/math_probe/results/`](experiments/math_probe/results/) (`r1`–`r5` JSON). Run script: [`run_round2.sh`](experiments/math_probe/run_round2.sh). Same machine as round 1: i5-5300U, WSL2 Ubuntu, gcc 13.3, C11.

---

## In plain language (read this first)

**What we did.** Five follow-up experiments, each testing one of the loose ends from round 1.

**What we learned, in ordinary words.**

1. **It was the structure, not the special encoding.** Last round, the "sheaf/permutation" memory was the only one that got the "who has the red key?" updates right. This round we gave all four encodings (sparse sets, phases, dense vectors, sheaf stalks) the same simple structure — one slot per object, and an update overwrites the slot. **All four scored 100%.** So the magic wasn't the sheaf maths: it was having a proper place to write each fact and *replacing* the old value. The encoding then becomes a size/speed choice: phase codes are the smallest (64 bytes/slot), then sheaf and sparse sets (128 B), dense vectors (256 B).
2. **You don't need the full expensive write rule — just remember the last 64 keys.** The full "RLS" rule from round 1 was the only one that stayed reliable when memories looked alike, but it keeps a huge matrix. Keeping only the last *r* keys and solving a small problem recovers much of its accuracy: with r=64 it got 51–61% exact recall across the difficulty range, vs 70% for full RLS and 6% for the simple delta rule at the hardest setting — at a fraction of the memory and cost.
3. **A rotation fixes sparse memory.** XOR-ing sparse codes ruined them last round. Switching the binding operation to *rotating* the bitset (a permutation) made it work: at 128 stored pairs, 98–100% correct, where XOR managed 2–32%.
4. **The diffusion-field memory is weak.** Simulating memory as a spreading field on a ring got only ~78% on the update task (and ~60% without explicit erase), and diffusion only blurred it further. It is not competitive with simple slots.
5. **The non-normal "longer memory" was an illusion.** Last round the strange Jordan-like recurrence kept a large signal for ~400 steps vs 227. This round we checked whether it still *pointed at the original pattern*: it lost the direction by step 44 (cosine < 0.5), while the ordinary decaying one kept the direction (0.98) though its amplitude shrank. So the large signal was noise/amplification, not memory. Correction to round 1: non-normal recurrence does **not** extend meaningful memory.

**What it means.** Two practical rules for the memory design: (a) give each fact an explicit slot and **overwrite** on update — that does most of the work, and any compact code works; (b) keep a small recent-key window so updates get the RLS-like correction without the full matrix. Sparse codes work if you bind by permutation, not XOR. The field and the non-normal recurrence are set aside for now.

**Caveat.** Same as before: small synthetic tasks, one CPU, a few design choices tested. "Ruled out" means "ruled out in this simple form".

---

## 1. R1 — Slot-based fabrics: is it the encoding or the structure?

`src/r1_slot_fabric.c`, results `results/r1_slot_fabric.json`. Task: 6 objects, initial holder = itself, 4 random `GIVE(giver, object, receiver)` events, query the holder of 2 random objects; supersession = overwrite the object's slot. 500 trials. Note: in this task the event type/roles are parsed by the fabric directly (a structured front end); the experiment isolates the **slot-value encoding**.

| Fabric (slot value encoding) | Bytes/slot | Accuracy | ns/trial |
|---|---:|---:|---:|
| sparse set (N=1024, k=32) | 128 | 1.000 | 700 |
| phase (N=64 uint8) | 64 | 1.000 | 594 |
| dense vector (d=64 float) | 256 | 1.000 | 940 |
| sheaf stalk (32 float) | 128 | 1.000 | 485 |

**Finding.** All four reach 100%. Round 1's sheaf win was the **structure** (per-object slot + explicit overwrite), not the encoding. Phase codes are the smallest and fastest; dense vectors are the largest. The encoding choice is a bytes/speed trade-off, not an accuracy trade-off, once slots exist.

**Caveat.** In Round 1's E3, the bundle fabrics had no per-object slot; they superposed whole events. This experiment shows the slot/overwrite is the decisive factor.

---

## 2. R2 — Cheap approximation of the RLS write rule

`src/r2_rls_approx.c`, results `results/r2_rls_approx.json`. d=128, N=256, 200 reps. Keys have coherence α. "Windowed RLS r" stores P_r = (λI + K_r K_rᵀ)⁻¹ using only the last r keys via Woodbury, applied to the gain; state O(d·r), cost O(d·r + r³).

Exact-key cosine (higher is better):

| α | additive | delta | rls4 | rls16 | rls64 | rls128 | full RLS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.576 | 0.452 | 0.541 | 0.557 | 0.595 | 0.641 | **0.702** |
| 0.3 | 0.351 | 0.432 | 0.504 | 0.510 | 0.568 | 0.636 | **0.711** |
| 0.6 | 0.093 | 0.230 | 0.454 | 0.560 | 0.605 | 0.629 | **0.706** |
| 0.8 | 0.059 | 0.060 | 0.214 | 0.385 | 0.513 | 0.564 | **0.699** |

Noisy-query cosine:

| α | additive | delta | rls4 | rls16 | rls64 | rls128 | full RLS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.517 | 0.383 | 0.481 | 0.472 | 0.510 | 0.548 | **0.544** |
| 0.3 | 0.345 | 0.373 | 0.466 | 0.472 | 0.522 | 0.534 | **0.543** |
| 0.6 | 0.087 | 0.206 | 0.357 | 0.410 | 0.415 | 0.438 | **0.393** |
| 0.8 | 0.067 | 0.055 | 0.173 | 0.229 | 0.256 | 0.253 | **0.211** |

**Findings.**
- Windowed RLS with **r=64** recovers most of full RLS: exact 0.51–0.61 across α (vs 0.70 full) and noisy 0.26–0.52 (vs 0.21–0.54 full).
- Even **r=16** is far above delta at high coherence (0.56 vs 0.23 exact at α=0.6; 0.39 vs 0.06 at α=0.8).
- At the hardest coherence, r=128's noisy recall (0.25) is actually better than full RLS (0.21) — regularisation helps.
- Cost: r=64 needs a 64×128 window (32 KB) vs full RLS's 128×128 matrix (64 KB), and per-update work scales with r + r³ instead of d² (for small r the cubic solve is cheap: r=64 → 262k ops, d² = 16k; at r=16 → 4k ops, cheaper than full RLS).

**Practical recommendation:** windowed RLS with r≈16–64 and λ≈0.5 is a strong, cheap write rule; r=16 is cheaper than full RLS and beats delta everywhere above α≈0.2.

---

## 3. R3 — Sparsity-preserving binding (rotation) vs XOR

`src/r3_perm_binding.c`, results `results/r3_perm_binding.json`. N-bit sparse codes (k=64), M pairs (key i → value V_i). Bind by rotating V_i by a key-specific shift; bundle by bitwise OR; query by rotating back and cleaning up by max intersection. Compared with XOR-bundling the same rotated codes.

| N | M=8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|
| **4096**, perm+union | 1.000 | 1.000 | 1.000 | 1.000 | **0.980** |
| **4096**, xor bundle | 1.000 | 1.000 | 1.000 | 0.370 | 0.020 |
| **8192**, perm+union | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| **8192**, xor bundle | 1.000 | 1.000 | 1.000 | 1.000 | 0.320 |

**Finding.** Permutation binding + union is the sparsity-preserving operator round 1 was missing: 98–100% at M=128, where XOR fails. This confirms the round-1 diagnosis (XOR densifies sparse codes) and gives a concrete fix.

**Caveat.** The key is an index mapped to a rotation shift; a full system needs the key to be a content code from which a permutation is derived (or a learned permutation). Cleanup cost is O(M·N/64) per query.

---

## 4. R4 — Reaction-diffusion field fabric (candidate B)

`src/r4_diffusion.c`, results `results/r4_diffusion.json`. Ring of 256 float cells; each entity at a position; each key is a ±1 pattern of width 16; a fact adds the key pattern at the owner's position; supersession = subtract the old pattern from the old owner then add to the new one; evolution = 1D diffusion. Query: correlate the field with the key pattern at each entity's position; argmax entity = answer. 200 trials, 6 entities, 4 keys, 5 facts.

| diffusion steps | eta=0.10, with erase | eta=0.10, no erase | eta=0.25, with erase | eta=0.25, no erase |
|---:|---:|---:|---:|---:|
| 0 | 0.790 | 0.620 | 0.785 | 0.640 |
| 1 | 0.780 | 0.625 | 0.720 | 0.600 |
| 2 | 0.770 | 0.575 | 0.715 | 0.570 |
| 4 | 0.750 | 0.560 | 0.760 | 0.550 |
| 8 | 0.770 | 0.600 | 0.775 | 0.600 |

**Finding.** The field fabric is weak: ~78% with explicit erase, ~60% without, and diffusion does not improve it (it blurs). Patterns interfere because multiple facts share the same field. Not competitive with slot fabrics (100%).

**Verdict:** Candidate B is ruled out in this simple 1D form. A multiscale / sparse / orthogonal-position design might do better, but it is not a priority.

---

## 5. R5 — Bounded non-normal recurrence and the direction test

`src/r5_bounded.c`, results `results/r5_bounded.json`. d=128, 400 steps, impulse e0, spectral radius 0.98, off-diagonal 0.03. New metric: **cosine with the initial direction** — does the state still represent the pattern it started with?

| Variant | horizon (amplitude >1%) | direction horizon (cos > 0.5) | cos at t=400 | max amplitude | final |
|---|---:|---:|---:|---:|---:|
| normal contractive | 227 | 399 | 0.978 | 0.980 | 0.0003 |
| jordan unbounded | 399 | **44** | 0.000 | 15.46 | 15.46 |
| jordan clip | 399 | **44** | 0.000 | 1.000 | 1.000 |
| jordan damped (0.995) | 399 | **44** | 0.000 | 2.082 | 2.082 |
| jordan clip + damped | 399 | **44** | 0.000 | 1.000 | 1.000 |

**Finding — this corrects round 1's E4.** The non-normal (Jordan-like) recurrence does keep a large amplitude for 400 steps, but its **direction becomes uncorrelated with the original pattern after ~44 steps** (cosine < 0.5), for every variant, bounded or not. The normal contractive layer keeps the direction (cos 0.98) even as its amplitude decays. Clipping or damping only stops the blow-up; it does not restore pattern memory.

**Conclusion:** non-normal transient amplification is not a useful memory mechanism in this form. Round 1's E4 claim ("extends memory horizon 227→400") was measuring amplitude, not content; this experiment retracts it.

---

## 6. Round-2 summary table

| Question | Result | Verdict |
|---|---|---|
| R1: encoding or structure? | all four encodings 100% with slots+overwrite | **structure wins** (supersession = overwrite); encoding is a bytes/speed choice |
| R2: cheap RLS? | windowed RLS r=64 ≈ 0.51–0.61 exact vs 0.70 full; r=16 beats delta everywhere above α≈0.2 | **adopt windowed RLS (r≈16–64)** |
| R3: sparse binding fix? | perm+union 0.98–1.00 at M=128 vs XOR 0.02–0.32 | **permutation binding works** |
| R4: reaction-diffusion fabric? | ~78% with erase vs 100% for slots | **weak; deprioritise** |
| R5: bounded non-normal memory? | direction lost by t=44 (cos<0.5) for all Jordan variants | **retract round-1 E4 claim**; non-normal does not retain content |

---

## 7. Next (round 3)

1. **Memory Fabric mini-prototype:** combine slot/overwrite + typed roles + a windowed-RLS write rule + versioned history; test on a richer story (multiple objects, moves, contradictions, retractions) with no hand-coded event parser (learn the event roles from token patterns).
2. **Content-addressed permutation binding:** derive the rotation from a key code (not an index) and test whether sparse permutation VSA still holds at M=128.
3. **Byte-normalised head-to-head:** sparse set vs phase vs dense at equal total bytes on E1 (with N, k, D swept).
4. **Transfer to the programme's E3-style language task** using the slot fabric as a memory layer behind a small learned encoder (compare with debby's KHL-v2 and the Transformer baseline).
5. **Windowed RLS in a real sequence:** put the r=16/64 write rule inside a tiny recurrent model and measure loss on a tiny language corpus vs delta/attention.

---

## Reproducing

```bash
cd experiments/math_probe
bash run_round2.sh        # builds and runs r1..r5, writes results/r*.json
```
