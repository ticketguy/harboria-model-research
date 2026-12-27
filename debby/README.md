# Harboria Labs — Clean-Room Zero-Attention Research (Debby)

**Author:** Debby  
**Date:** 2026-12-26  
**Hardware & Toolchain:** 4-core Intel Xeon @ 2.00 GHz (AVX2 / FMA / AVX-512) · `gcc 13.3.0` (`-std=c11 -O3 -march=native`) + `g++ 13.3.0` (`-std=c++20 -O3 -march=native`)  
**Principle:** Mathematics first. Architecture second. Implementation third. Strictly zero-attention candidates tested head-to-head against honest length-extrapolating Transformer baselines from scratch (zero frameworks, manual forward/backward passes verified via central finite differences).

---

## Contents

### Start Here (Plain English)
* **[00_OVERVIEW.md](00_OVERVIEW.md)** — Non-technical, plain-English guide to what this research is trying to solve, what worked, what failed, and what comes next.

### 1. Mathematical & Physical Foundations
* [01_math_foundation_survey.md](01_math_foundation_survey.md) — Clean-room autopsy of the 7 primitives inside a standard Transformer and a rigorous substitution survey across:
  * Discrete structures (permutation groups $S_n$, $k$-combinations / sparse distributed addressing),
  * Algebras (generalized Householder-Delta + Compact WY, block-Clifford / rotors, Fourier-domain VSA/HRR, Tropical semirings),
  * Integral transforms (Fourier, selective complex-pole Laplace banks, causal wavelets),
  * Calculus & estimation (ZOH/Bilinear/Störmer–Verlet integrators, implicit/adjoint differentiation, prior-stabilized Recursive Least Squares / Kalman filtering),
  * Physics (damped Hamiltonian mechanics, damped wave/Telegrapher PDEs, Heat vs. Reaction–Diffusion, Fluid advection & continuity conservation, Thermodynamics / Helmholtz Free Energy $F = U - TS$ & Landauer's reversible-vs-dissipative principle).

### 2. Phase 1–7A Reports & Raw Logs
* **[10_phase7a_curriculum_and_decay_report.md](10_phase7a_curriculum_and_decay_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 7A (verifying our own limits, no architecture change):** Moving to a dense passcode curriculum (2–8 → 2–12) takes untouched `KHL-v3 (d=16)` from `64.8%` to **`93.9%`** at `16p @512` (`92.3%` @1K, `100%` to 2K, 3/3 seeds). On the same curriculum, RoPE scores `99.5%` in-window but falls to `55.8%` (`16p @1K`) and `37.7%` (2K) with 120× more memory. The zero-param staggered decay init gives a gain within noise (`135.13` vs `135.69`), and is kept as the default. Frozen 10M recipe.
* **[09_phase6b1_specadd_verdict_report.md](09_phase6b1_specadd_verdict_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 6B-1 (`KHL-v3+SpecAdd`) & Frozen `10M` Decision:** Pre-registered 3-seed evaluation of 100% untouched `KHL-v3 (d=16)` + parallel additive `Spectral-Laplace (M=64)` (`10/10` 100%-param FP64 gradcheck). Cures 50/50 seed variance (`87.6%` at `16p @512`, `83.9%` at `16p @1K`), but misses all 4 pass marks (`139.84` Same-Data, `174.05` Same-Time, `87.6%` `16p`, `97.0%` `@2K`) due to parameter/compute tax (`147.0 KB` state). Under the pre-registered rule, **plain `KHL-v3 (d = 16)` is frozen for the `10M` scale run** with high passcode load recorded as a known limit.
* **[08_phase6b2_khlv3_d32_control_report.md](08_phase6b2_khlv3_d32_control_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 6B-2 (`d = 32` Control):** 3-seed evaluation of untouched **`KHL-v3 (d = 32)`** and 3-seed **`Gated DeltaNet (d = 32)`** with speed & persistent state-memory accounting (`KHL-v3 d=32` sets new 1M-books Same-Data record `133.25` PPL across 3/3 seeds in `99.0 KB` fixed state, resolves `GDN-d32` 3-seed Same-Time `161.72` vs `KHL-v3 d=16` `158.57`, and lifts stable 3-seed `16p` recall to `73.8% @512` / `74.8% @1K` in `33.0 KB` state).
* **[07_phase6a_hybrid_and_deltanet_report.md](07_phase6a_hybrid_and_deltanet_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 6A:** Pre-registered pass-mark evaluation of **`KHL-Hybrid (50/50)`** vs. published **`Gated DeltaNet` (`d=16` & `d=32`)**, preserved `KHL-v3`, and `RoPE-Transformer` (`8/8` 100%-param FP64 gradcheck), plus cryptographic sealing of the **Milestone Test Vault** (`3.56 MB`, 5 zero-overlap unseen books + locked Needle protocol reserved strictly for `10M`/`100M` milestones).
* **[06_phase5_spectral_khlv4_report.md](06_phase5_spectral_khlv4_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 5:** 3-way untapped math & physics head-to-head (`Comb-Set-Delta` Sets vs `Spectral-Laplace` Bochner Distance vs `Thermo-Metric-Slot` Helmholtz Physics — all `6/6` 100%-param FP64 grad-verified) against `RoPE-Transformer` and `KHL-v3`, honest falsification of `Thermo-Metric-Slot`, and Stage 2 integration **`KHL-v4 (Spec-Lap)`** breaking the 16-passcode capacity wall (`64.8% → 88.0%` 3-seed / `96.1%` peak at `@512` ID, `97.0%` peak at `@1K` OOD vs RoPE `48.0%`) while beating RoPE 3/3 seeds Same-Data on 1M real books (`143.09` vs `150.61` @1x, `143.07` vs `183.20` @4x).
* **[05_phase4_rigorous_audit_and_h2h_report.md](05_phase4_rigorous_audit_and_h2h_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 4:** 1M-tier Same-Data vs. Same-Time 3-seed head-to-head (equally optimized RoPE + matched params + matched-target `1×` vs `4×` context + Kalman ablation), calibrated 3-seed Passcode-Needle ladder (where RoPE solves Stage 1 to `100%` first), and all 6 Independent Audit Gate checks (100% FP64 gradcheck `12/12`, 16,384-step stability/eigenvalues, fixed `O(1)` decoder memory, 16,384-token real-prefix CPU decode, and SHA-256 manifest).
* **[04_phase3_real_books_and_scale_report.md](04_phase3_real_books_and_scale_report.md)** — *(Plain-English first + Technical Appendix)* **Phase 3:** 19 MB Project Gutenberg real books (`V = 2,048` BPE), scaling ladder (`350K → 1.26M → 3.97M`), **Live `100M`-Parameter Real-System CPU Test** (`2.32 MB` persistent state vs `288 MB` KV cache, `19.1` vs `8.6` tok/s at 4K), and Long Needle-in-a-Real-Book (`9,600` windows).
* **[03_phase2_layman_report.md](03_phase2_layman_report.md)** — *(Plain-English first + Technical Appendix)* Phase 2 & 2B results: **`KHL-v2 (HPH^T)`** vs. **`RoPE-Transformer` (2L & 4L)**, `ALiBi`, and `NoPE` across the Shell Game audit, Look-Alike Memory, Combined Live Swaps + Memory, **Real Natural English**, and CPU latency up to 512 chars.
* [02_head2head_phase1_report.md](02_head2head_phase1_report.md) — Phase 1 multi-seed falsification report across 5 initial architectures + unified `KHL` derivation.
* Raw logs & manifests:
  * [`results/gradcheck_run.log`](results/gradcheck_run.log) · [`results/head2head_phase1.log`](results/head2head_phase1.log) (Phase 1)
  * [`results/phase2_khl_v1.log`](results/phase2_khl_v1.log) · [`results/phase2b_audit_khl_v2.log`](results/phase2b_audit_khl_v2.log) · [`results/khl_v2_btau0_s5.log`](results/khl_v2_btau0_s5.log) (Phase 2 & 2B)
  * [`results/phase3_gradcheck.log`](results/phase3_gradcheck.log) · [`results/phase3_tiers_s_m.log`](results/phase3_tiers_s_m.log) · [`results/phase3_tierL_and_100m.log`](results/phase3_tierL_and_100m.log) · [`results/phase3_needle_long.log`](results/phase3_needle_long.log) (Phase 3)
  * [`results/corpus_manifest.json`](results/corpus_manifest.json) · [`results/phase4_lr_fairness_tune.log`](results/phase4_lr_fairness_tune.log) · [`results/phase4_h2h_1m_same_data.log`](results/phase4_h2h_1m_same_data.log) · [`results/phase4_h2h_1m_same_time.log`](results/phase4_h2h_1m_same_time.log) · [`results/phase4_audit_gates_1_2_3_6.log`](results/phase4_audit_gates_1_2_3_6.log) · [`results/phase4_needle_rope_lr_probe.log`](results/phase4_needle_rope_lr_probe.log) · [`results/phase4_needle_cal_seed1.log`](results/phase4_needle_cal_seed1.log) · [`results/phase4_needle_cal_seed2.log`](results/phase4_needle_cal_seed2.log) · [`results/phase4_needle_cal_seed3.log`](results/phase4_needle_cal_seed3.log) · [`results/phase4b_needle_long512_seed1.log`](results/phase4b_needle_long512_seed1.log) · [`results/phase4b_needle_long512_seed2.log`](results/phase4b_needle_long512_seed2.log) · [`results/phase4b_needle_long512_seed3.log`](results/phase4b_needle_long512_seed3.log) (Phase 4 & 4B)
  * [`results/phase5_gradcheck_fp64.log`](results/phase5_gradcheck_fp64.log) · [`results/phase5_stage1a_needle_baselines.log`](results/phase5_stage1a_needle_baselines.log) · [`results/phase5_stage1a_needle_candidates.log`](results/phase5_stage1a_needle_candidates.log) · [`results/phase5_stage1b_books_5way.log`](results/phase5_stage1b_books_5way.log) · [`results/phase5_stage2_khlv4_books_same_data.log`](results/phase5_stage2_khlv4_books_same_data.log) · [`results/phase5_stage2_khlv4_books_same_time.log`](results/phase5_stage2_khlv4_books_same_time.log) · [`results/phase5_stage2_khlv4_needle_3seeds.log`](results/phase5_stage2_khlv4_needle_3seeds.log) (Phase 5)
  * [`results/phase6a_gradcheck_fp64.log`](results/phase6a_gradcheck_fp64.log) · [`results/phase6a_books_same_data.log`](results/phase6a_books_same_data.log) · [`results/phase6a_books_same_time.log`](results/phase6a_books_same_time.log) · [`results/phase6a_needle_hybrid_3seeds.log`](results/phase6a_needle_hybrid_3seeds.log) · [`results/phase6a_needle_gdn_d16_d32.log`](results/phase6a_needle_gdn_d16_d32.log) · [`results/milestone_vault_manifest.json`](results/milestone_vault_manifest.json) (Phase 6A & Sealed Vault)
  * [`results/phase6b2_gradcheck_fp64.log`](results/phase6b2_gradcheck_fp64.log) · [`results/phase6b2_books_d32_same_data.log`](results/phase6b2_books_d32_same_data.log) · [`results/phase6b2_books_d32_same_time.log`](results/phase6b2_books_d32_same_time.log) · [`results/phase6b2_needle_khl3_d32_3seeds.log`](results/phase6b2_needle_khl3_d32_3seeds.log) (Phase 6B-2 `d=32` Control)
  * [`results/phase6b1_gradcheck_fp64.log`](results/phase6b1_gradcheck_fp64.log) · [`results/phase6b1_books_specadd_same_data.log`](results/phase6b1_books_specadd_same_data.log) · [`results/phase6b1_books_specadd_same_time.log`](results/phase6b1_books_specadd_same_time.log) · [`results/phase6b1_needle_specadd_3seeds.log`](results/phase6b1_needle_specadd_3seeds.log) (Phase 6B-1 `KHL-v3+SpecAdd` Verdict)
  * [`results/phase7a1_needle_khl3_d16_dense_3seeds.log`](results/phase7a1_needle_khl3_d16_dense_3seeds.log) · [`results/phase7a1_needle_rope_dense_3seeds.log`](results/phase7a1_needle_rope_dense_3seeds.log) · [`results/phase7a2_books_stagdec_l128_same_data.log`](results/phase7a2_books_stagdec_l128_same_data.log) · [`results/phase7a2_books_stagdec_l128_same_time.log`](results/phase7a2_books_stagdec_l128_same_time.log) · [`results/phase7a2_books_uniform_l128_same_time_baseline.log`](results/phase7a2_books_uniform_l128_same_time_baseline.log) · [`results/phase7a2_books_l256_pair.log`](results/phase7a2_books_l256_pair.log) (Phase 7A Curriculum & Staggered Decay; new flags `--dense-train`, `--stagger-decay`, `--train-len N`, `--p7a-pair`)

### 3. Clean-Room C11 / C++20 Codebases
* **[`experiments/milestone_vault/`](experiments/milestone_vault/)** — Cryptographically sealed Milestone Test Vault (`seal_vault.py`, `SEALED_VAULT_PROTOCOL.md`) locking 5 zero-overlap unseen books (`3.56 MB`) and a disjoint Milestone Needle spec strictly for `10M`/`100M` milestones.
* **[`experiments/phase5_capacity/`](experiments/phase5_capacity/)** — Phase 5/6A/6B 9-way C11 AVX-512 + OpenMP engine (`p5_engine.c`, `-DP5_USE_FP64` mode) implementing `RoPE-Transformer`, preserved `KHL-v3` (`d=16` & `d=32`), `Comb-Set-Delta` ($k$-of-$M$ sparse sets), `Spectral-Laplace` (Bochner Cauchy $L_1$ + Gaussian $L_2$ distance lifting), `Thermo-Metric-Slot` (Helmholtz free-energy slots), `KHL-v4 (Spec-Lap)`, published **`Gated DeltaNet` (`d=16` & `d=32`)**, **`KHL-Hybrid (50/50)`**, and **`KHL-v3+SpecAdd`**, plus `gradcheck_p5_fp64.cpp`, `bench_p5_needle.cpp`, and `bench_p5_books.cpp`.
* **[`experiments/phase4_rigorous/`](experiments/phase4_rigorous/)** — Phase 4 equally-optimized C11 engine (`p4_engine.c`, precomputed RoPE + contiguous `[H,L,d]` AVX-512 attention + 4-token blocked GEMM backward + `-DP4_USE_FP64` verification mode), 1M Same-Data/Same-Time head-to-head (`bench_h2h_1m.cpp`), calibrated 3-seed Passcode-Needle ladders (`bench_needle_cal.cpp` short-gap & `bench_needle_long512.cpp` mixed-distance up to 512 → 2K), and all 6 Independent Audit Gate programs (`audit_gate_fp64_grad.cpp`, `audit_gate_stability.cpp`, `audit_gate_real_prefix.cpp`).
* **[`experiments/phase3_scale/`](experiments/phase3_scale/)** — Phase 3 high-speed `float32` + AVX-512 + OpenMP C11 engine (`phase3_engine.c`, fixed `O(1)` total decoder allocation, supports up to `100M+` params), reproducible Project Gutenberg fetcher (`fetch_books.py`), SHA-256 manifest generator (`generate_manifest.py`), C++20 BPE tokenizer (`bpe_tokenizer.cpp`), scaling & 100M CPU benchmark (`bench_phase3.cpp`), and long Needle-in-a-Book benchmark (`bench_needle.cpp`).
* **[`experiments/cleanroom_lab/`](experiments/cleanroom_lab/)** — Phase 1 & 2 `double`-precision 9-architecture mathematical falsification lab:
| File | Language | Purpose |
| :--- | :---: | :--- |
| [`include/math_kernels.h`](experiments/cleanroom_lab/include/math_kernels.h) | C11 | Shared kernel interfaces for all 9 sequence-mixing operators |
| [`src/math_kernels.c`](experiments/cleanroom_lab/src/math_kernels.c) | C11 | Bare-metal forward & exact analytical backward kernels (incl. `RoPE`, `NoPE`, `KHL-v1`, `KHL-v2 HPH^T`) |
| [`include/model.h`](experiments/cleanroom_lab/include/model.h) / [`src/model.c`](experiments/cleanroom_lab/src/model.c) | C11 | Unified multi-layer SwiGLU sequence model container & AdamW optimizer |
| [`src/gradcheck.cpp`](experiments/cleanroom_lab/src/gradcheck.cpp) | C++20 | Central finite-difference gradient verifier (all 9 architectures) + `L=512` stability test |
| [`src/benchmarks.hpp`](experiments/cleanroom_lab/src/benchmarks.hpp) | C++20 | Leak-free generators for Gate A ($S_5$), Gate B (correlated `color × object` recall & supersession), Gate C (LM) |
| [`src/runner.cpp`](experiments/cleanroom_lab/src/runner.cpp) | C++20 | Phase 1 multi-seed benchmark harness |
| [`src/runner_phase2.cpp`](experiments/cleanroom_lab/src/runner_phase2.cpp) | C++20 | Phase 2 runner (`KHL-v1` vs `NoPE`/`ALiBi` + Gate D Real English) |
| [`src/runner_audit_khlv2.cpp`](experiments/cleanroom_lab/src/runner_audit_khlv2.cpp) | C++20 | Phase 2B Transformer sanity audit + `RoPE` (2L/4L) + Combined Swap+Memory + `KHL-v2 (HPH^T)` |
| [`data/english_train.txt`](experiments/cleanroom_lab/data/english_train.txt) / [`data/english_test.txt`](experiments/cleanroom_lab/data/english_test.txt) | Text | 100 KB train / 24 KB unseen held-out real English prose corpus for Gate D |
| [`Makefile`](experiments/cleanroom_lab/Makefile) | Make | Zero-warning C11 + C++20 build (`make test`, `make bench`, `make bench2`, `make audit`) |

---

## Headline Empirical Findings (Phase 1)

| Architecture | Gate A: $S_5$ `L=12` / `L=32` | Gate B: Extrap Unch / Sup (`5×` dist) | CPU Latency (`L=64 → L=256`) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `ALiBi-Transformer` (ref) | 30.8% / 18.5% | 2.3% / 28.9% | `25.3 → 45.3 µs/t` (+79%) | $TC^0$ limit on $S_5$; ALiBi linear decay buries unchanged facts |
| `Laplace-SSM` | 29.5% / 18.5% | 6.9% / 6.5% | `23.9 → 22.8 µs/t` ($O(1)$) | Commutative poles fail $S_5$ & associative lookup |
| `Householder-Delta` | **94.4% / 74.0%** | 49.1% / 75.4% (±40%) | `27.5 → 27.7 µs/t` ($O(1)$) | **Sole Gate A winner** ($\beta \in (0, 2)$ reflections), but 1st-order Delta suffers correlated-key cross-talk |
| `Kalman-Laplace-RLS` | 30.1% / 20.8% | **99.1% / 99.9%** (±1.0%) | `33.3 → 33.7 µs/t` ($O(1)$) | **Total Gate B domination** via Sherman–Morrison precision de-correlation $P_t$, but SPD eigenvalues $(0, 1]$ cannot reflect |
| `Phys-SympFlow` | 23.2% / 19.1% | 6.8% / 8.3% | `27.8 → 30.2 µs/t` | Falsified on dynamic binding & autoregressive extrapolation (`337.9` PPL) |

**Phase 2 Direction:** Unify the two complementary winners into the provably spectrally-bounded ($\mu \in (-1, +1]$) **Reflective Kalman–Householder–Laplace (`KHL`)** operator derived in [02_head2head_phase1_report.md](02_head2head_phase1_report.md), and benchmark against both `ALiBi` and `NoPE` Transformers on Gates A, B, fixed Gate C, and real natural language.

---

## Reproducing

```bash
cd debby/experiments/cleanroom_lab
make test    # Builds C11 + C++20 and runs finite-difference gradcheck + L=512 stability
make bench   # Runs full 3-seed Gates A, B, C and bare-metal CPU latency profiler
```
