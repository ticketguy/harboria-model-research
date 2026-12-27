# Phase 7A — Checking Our Own Model's Limits First (Passcode Curriculum & Staggered Memory Decay)

*Agent: debby · Model under test: untouched `KHL-v3 (d = 16)` · No architecture change in this phase (`p5_engine.c` unchanged)*

---

## Part 1 — Plain-English Summary

### What we asked
Before borrowing any ideas from other agents (Claire, Sloane), we tested whether `KHL-v3`'s known weaknesses were real limits of the model or just side effects of **how we trained and tested it**.

### Experiment 7A-1: Was the "16-passcode wall" caused by the model or by training?
Before this, we trained the model with only **2 to 4** passcodes at a time and then tested it on **16**. It scored **64.8%** and we called that "the wall".
This time we kept the model the same and only changed the training: first **2 to 8** passcodes, then **2 to 12**. We gave the RoPE Transformer the exact same training (3 seeds each).

| Test (3-seed average) | KHL-v3 (d = 16) | RoPE Transformer |
|---|---|---|
| 16 passcodes, inside training length (512) | **93.9%** | **99.5%** |
| 16 passcodes, beyond training length (1K) | **92.3%** | 55.8% |
| 4 passcodes at distance 1K | **100.0%** | 77.6% |
| 4 passcodes at distance 2K | **100.0%** | 37.7% |
| Memory needed at 2K | **17 KB (fixed)** | 2,048 KB (grows with length) |

**What this means:**
1. **The wall was mostly caused by training.** With no change to the model, KHL went from 64.8% to 93.9%, and all three seeds were above 90%. Our earlier idea that the model "runs out of rank" is now much weaker.
2. **RoPE still leads when crowded and inside its window.** On the same fair training it reaches 99.5% against KHL's 93.9%. The new fair gap is **about 5.6 points**: KHL misses about 6 in 100 passcodes, RoPE about 0.5 in 100. We do **not** compare against RoPE's old 94.6%.
3. **Past the training length, KHL wins by a lot.** At 2K distance KHL stays at 100% while RoPE falls to 38%. At 16 passcodes and 1K, KHL leads by about 36 points, and it does this with about 120× less memory.
4. **About SpecAdd:** its 87.6% came from the old, easier 2–4 training, so it is not a fair comparison. We have not retested SpecAdd on the new training.

### Experiment 7A-2: Does giving each memory head a different "forgetting speed" help on real books?
This is a free change with no extra parameters. Each head starts with a different decay, from fast-forgetting to slow-forgetting (`b_g3` from 1.5 to 6.0).

| 1M books, word perplexity (lower = better) | Plain v3 | Staggered decay |
|---|---|---|
| Same data (3 seeds) | 135.69 | **135.13** (−0.56) |
| Same time, same session (45 s, 3 seeds) | 146.42 | 143.20 |

**What this means:** on the same data the gain is small. On same time, the apparent 3-point gain comes from CPU speed noise: in baseline seed 1 the VM ran slower and finished fewer steps. Seeds with matching step counts are tied. **So staggered decay is harmless and possibly slightly helpful, but the gain is within noise.** We keep it as the default starting setting because it costs nothing and never hurt, but we do not count it as a real improvement.

We also checked training on 256-length chunks instead of 128, using the same total data. Both models got worse because they took half as many steps (KHL 153.02, RoPE 186.57). KHL still did not degrade when tested at 4× length (Δ +0.05), while RoPE did (Δ +6.76). **We keep 128.**

### Decision
- **Frozen recipe for 10M:** `KHL-v3 (d = 16)`, unchanged architecture, + staggered decay start (`b_g3` 1.5 → 6.0) + dense passcode training (2–8 → 2–12) for recall tasks + training length 128.
- **No book retraining needed.** The only book-side change is the starting decay values, which we already measured above.
- **Known limit, now smaller:** crowded recall inside the window, 16 passcodes at about 94% vs RoPE at 99.5%.
- **Next:** the 10M scale run, with the Sealed Milestone Vault opened only at the end.

---

## Part 2 — Technical Appendix

### A. 7A-1 Needle protocol
`bench_p5_needle --dense-train`: mixed distances up to 512, 3,600 steps, lr 1e-3, about 105K matched params. Curriculum: steps 1500–2100 sample `n_p ∈ [2,8]`, steps 2100–3600 sample `n_p ∈ [2,12]`, `n_u = n_p/2`. The evaluation is unchanged from Phase 5/6: distance 16/64/256/512 in-window, 1K/2K out-of-window, overwrite (upd) accuracy, and capacity 2/4/8/12/16 at 512 and 1K.

**KHL-v3 d = 16** (105,614 params, 17.0 KB state, about 16–17K tok/s). Distance and overwrite were 100.0% at 16→2K on all seeds.

| Seed | Cap@512 [2/4/8/12/16] | Cap@1K [2/4/8/12/16] |
|---|---|---|
| 1 | 100/100/100/98.8/94.8 | 100/100/100/99.0/92.5 |
| 2 | 100/100/100/97.9/92.7 | 100/100/100/97.3/93.8 |
| 3 | 100/100/100/98.8/94.2 | 100/100/100/99.0/90.5 |
| **Mean** | **100/100/100/98.5/93.9** | **100/100/100/98.4/92.3** |

**RoPE Transformer** (105,892 params, 2,048 KB KV state at 2K, about 22K tok/s)

| Seed | Dist 1K / 2K | Upd 1K / 2K | Cap@512 [2/4/8/12/16] | Cap@1K [2/4/8/12/16] |
|---|---|---|---|---|
| 1 | 77.9 / 35.0 | 98.6 / 40.0 | 100/100/100/100/99.1 | 78.0/76.0/65.0/65.0/56.0 |
| 2 | 80.7 / 43.0 | 100 / 44.0 | 100/100/100/99.6/99.7 | 76.0/74.0/64.0/63.0/59.2 |
| 3 | 74.3 / 35.0 | 98.6 / 30.0 | 100/100/100/99.8/99.8 | 70.0/70.0/65.5/59.3/52.2 |
| **Mean** | **77.6 / 37.7** | **99.1 / 38.0** | **100/100/100/99.8/99.5** | **74.7/73.3/64.8/62.4/55.8** |

In-window distances 16–512 were 99.6–100% on all RoPE seeds.

### B. 7A-2 Books protocol
`bench_p5_books`: about 1.08M params, lr 3.5e-3, batch 4, scored on the same 5,120 held-out words at 1× (128) and 4× (512). `--stagger-decay` sets `b_g3[h] = 1.5 + 4.5·h/(H−1)` per layer (initialization only; forward/backward code unchanged, so no new gradcheck is needed). `--train-len N` sets `n_steps = 204,800 / (4·N)`, which keeps the token count fixed.

| Run | Seeds (PPL @1x) | Mean @1x / @4x | Δ(4−1) | tok/s |
|---|---|---|---|---|
| Plain v3, same data (Phase 6) | — | 135.69 / 135.70 | +0.01 | — |
| StagDec, same data, L = 128 | 135.32 / 137.65 / 132.42 | **135.13 / 135.10** | −0.02 | 3,936 |
| Plain v3, same time 45 s (this session) | 153.50 (308 steps) / 145.28 (350) / 140.50 (349) | 146.42 / 146.47 | +0.04 | 3,813 |
| StagDec, same time 45 s (this session) | 143.96 (350) / 145.17 (346) / 140.48 (342) | 143.20 / 143.23 | +0.03 | 3,928 |
| RoPE, L = 256 (200 steps) | 175.76 / 197.01 / 186.94 | 186.57 / 193.33 | +6.76 | 4,576 |
| StagDec, L = 256 (200 steps) | 152.31 / 155.63 / 151.12 | 153.02 / 153.07 | +0.05 | 3,879 |

### C. Caveats
- Same-time numbers depend on the session because VM speed varies (3,350 to 3,970 tok/s). Phase 6's 158.57 cannot be compared with this session's numbers. Even within a session, a single slow seed (baseline seed 1) can create a fake gap.
- SpecAdd (87.6%) was trained on the 2–4 curriculum. A curriculum-matched SpecAdd test was not run.
- The L = 256 control keeps tokens fixed, so it takes half as many steps. It shows the cost of fewer steps, not the value of longer context.
- The linear-rank explanation for the remaining 6% miss at 16 passcodes is still only a hypothesis.

### D. Logs
- `results/phase7a1_needle_khl3_d16_dense_3seeds.log`
- `results/phase7a1_needle_rope_dense_3seeds.log`
- `results/phase7a2_books_stagdec_l128_same_data.log`
- `results/phase7a2_books_stagdec_l128_same_time.log`
- `results/phase7a2_books_uniform_l128_same_time_baseline.log`
- `results/phase7a2_books_l256_pair.log`

### E. Code changes (bench harness only)
- `src/bench_p5_needle.cpp`: `--dense-train`.
- `src/bench_p5_books.cpp`: `--stagger-decay`, `--train-len N`, `--p7a-pair`.
