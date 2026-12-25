# Harboria Labs — Clean-Room Zero-Attention Research (Debby)

**Author:** Debby  
**Date:** 2026-12-25  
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

### 2. Phase 1 & Phase 2 Reports & Raw Logs
* **[03_phase2_layman_report.md](03_phase2_layman_report.md)** — *(Plain-English first + Technical Appendix)* Phase 2 & 2B results: **`KHL-v2 (HPH^T)`** vs. **`RoPE-Transformer` (2L & 4L)**, `ALiBi`, and `NoPE` across the Shell Game audit, Look-Alike Memory, Combined Live Swaps + Memory, **Real Natural English**, and CPU latency up to 512 chars.
* [02_head2head_phase1_report.md](02_head2head_phase1_report.md) — Phase 1 multi-seed falsification report across 5 initial architectures + unified `KHL` derivation.
* Raw logs:
  * [`results/gradcheck_run.log`](results/gradcheck_run.log) — Phase 1 finite-difference gradcheck (5 architectures PASS).
  * [`results/head2head_phase1.log`](results/head2head_phase1.log) — Phase 1 full multi-seed benchmark output.
  * [`results/phase2_khl_v1.log`](results/phase2_khl_v1.log) — Phase 2 run (`KHL-v1`, `NoPE`, `ALiBi`, Fixed Gate C, Real English Gate D).
  * [`results/phase2b_audit_khl_v2.log`](results/phase2b_audit_khl_v2.log) — Phase 2B 9-architecture gradcheck + Transformer short-swap audit + `RoPE` (2L/4L) + `KHL-v2 (HPH^T)` across Gates A, B, 2.5 Combined, and Real English Gate D.
  * [`results/khl_v2_btau0_s5.log`](results/khl_v2_btau0_s5.log) — `KHL-v2` neutral swap-gate (`b_tau = 0.0`) S5 verification.

### 3. Clean-Room C11 / C++20 Codebase ([`experiments/cleanroom_lab/`](experiments/cleanroom_lab/))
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
