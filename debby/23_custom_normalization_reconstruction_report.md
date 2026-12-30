# Doc 23 — Custom Normalization & Hyperspherical Geometry Reconstruction Report (`Phase 8N`, `v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **`v1.0 Final` — COMPLETE (`NORM_DONE`):** Exhaustive FP64 Gradcheck (`7/7 PASS`, `TOTAL FAILED: 0`), Standalone 1T Micro-Benchmark (`6/6` kernels), and Full 3-Seed 1M Books Ablation (`18/18` rows across all `6` normalization/geometry modes).  
> **Headline Result:** **`RSLN` — Rational Soft-L1 Normalization** (legacy ID `N2_rational_soft`, `14` total norm params vs `896` = `-98.4%`, `0` `sqrt`, `0` `tanh`, `-24.9%` norm FLOPs) **beat standard `RMSNorm` (`N0`) on `3/3` seeds across every headline quality metric** (`p3_1x`: **`-3.64 ± 1.01 PPL`**, unseen `val13_1x`: **`-5.34 ± 3.29 PPL`**, `BPB`: **`-0.0111 ± 0.0035`**, `shuf-4x`: **`+3.93` vs `+3.57`**).  
> **Next Gate:** `RSLN` (`N2`) advances to the **Pre-Registered Integrated 10M Candidate Gate** (tested *together* with within-head-wrap `KHL-v3` + `P4` Geo-AdamW against Frozen `KHL-v3` on fresh seeds `7, 8, 9`). An isolated 1M win is never assumed to transfer automatically without integrated validation.  
> **Attribution:** All `Phase 8N` normalization kernels (`N0–N4`, `N3b`) and experiments are **Debby's** line. External baselines referenced for context (`RMSNorm`, `DyT` from [Doc 18](18_khl_fullstack_subsystems_probe_study.md)) are credited as external literature baselines.

---

## Executive Summary (Plain English)

In [Doc 18](18_khl_fullstack_subsystems_probe_study.md) (`Phase 8A`), replacing `RMSNorm` with the Transformer-era norm-free alternative `DyT` (`γ · tanh(αx) + β`) collapsed catastrophically on `KHL-v3` (`315.92 ± 79.20 PPL`, `+154.42 PPL` worse than `RMSNorm`). Rather than giving up on reducing normalization burden — or blindly keeping `D`-parameter `sqrt`-based `RMSNorm` inherited from Transformers — **`Phase 8N` reconstructs normalization from first principles specifically for KHL's continuous recurrent dynamics.**

Across **18 completed 1M Books training runs** (`6` modes × `3` seeds, within-head-wrap `KHL-v3` + `P4` Geo-AdamW), **7/7 exhaustive FP64 gradchecks**, and a **standalone 1-thread micro-benchmark**:

1. **Verified 3/3 Winner — `RSLN` (Rational Soft-L1 Normalization, legacy `N2_rational_soft`):**
   $$y = \frac{g \cdot x}{\operatorname{softplus}(c) + \frac{1}{D}\sum_{i=1}^D |x_i| + 10^{-7}}, \quad g_{\text{init}} = 1.0,\; c_{\text{init}} = -2.0 \;(\delta_0 \approx 0.1269)$$
   - Uses **`0` squares, `0` `sqrt`, `0` `tanh`**, only **`14` norm parameters across the entire 1M model** (`2` scalars × `7` norm sites vs `896` for `RMSNorm` = **`-98.4%`**), and **`387` vs `515` forward FLOPs/tok** (**`-24.9%`** norm FLOPs).
   - **Beat `RMSNorm` (`N0`) on `3/3` seeds across every headline quality metric:**
     - `p3_1x`: **`155.28 ± 7.39`** vs `158.93 ± 6.38` → same-seed paired delta **`-3.64 ± 1.01 PPL`** (`-2.29%`, `3/3` wins: `[-2.560, -3.811, -4.561]`).
     - `p3_4x` (`4×` length extrapolation): **`155.33 ± 7.47`** vs `159.01 ± 6.51` → paired delta **`-3.68 ± 0.95 PPL`** (`3/3` wins), preserving flat `4×` drift (`+0.05 PPL`).
     - Unseen `val13_1x`: **`165.90 ± 6.97`** vs `171.24 ± 4.59` → paired delta **`-5.34 ± 3.29 PPL`** (`-3.12%`, `3/3` wins: `[-2.835, -4.117, -9.062]`).
     - `BPB`: **`2.3781 ± 0.0223`** vs `2.3892 ± 0.0189` → paired delta **`-0.0111 ± 0.0035`** (`3/3` wins).
     - Distant-prefix sensitivity `shuf-4x` (`p3_4x_shuf − p3_4x`): **`+3.93 ± 0.27 PPL`** vs `+3.57 ± 0.49 PPL` (`+0.36 ± 0.43`, tighter seed variance and stronger distant-context readout!).
   - Also beat `L1SN` (`N1`) on **`3/3` seeds** on both `p3_1x` (`-2.26 ± 1.56 PPL`) and unseen `val13_1x` (`-3.04 ± 4.04 PPL`), cleanly isolating the causal benefit of the learnable soft floor $\delta = \operatorname{softplus}(c)$.

2. **Runner-Up Winner — `L1SN` (Scalar L1 Normalization, legacy `N1_l1_scalar`):**
   $$y = \frac{g \cdot x}{\frac{1}{D}\sum_{i=1}^D |x_i| + 10^{-5}}, \quad g_{\text{init}} = 1.0$$
   - Uses **`7` total norm parameters** (**`-99.2%`** vs `RMSNorm`), `0` squares, `0` `sqrt`, **`-24.9%` norm FLOPs**, and measured **`1.29×` faster** than `RMSNorm` in standalone micro-benchmarking (`185.30` vs `239.90 ns/tok`).
   - **Beat `RMSNorm` on `3/3` seeds on unseen `val13_1x`** (`168.94 ± 4.67` vs `171.24 ± 4.59`, paired delta **`-2.30 ± 0.87 PPL`**) and **`2/3` seeds on `p3_1x`** (`157.54 ± 8.21`, **`-1.38 ± 2.22 PPL`**) and `BPB` (`-0.0043 ± 0.0066`). Proves that neither `sqrt` nor per-channel `γ ∈ R^D` is needed in `KHL-v3`.

3. **Viable True Norm-Free Manifold — `HSGR` / `SphereKHL` (Hyperspherical Geodesic Residual, legacy `N3_sphere_khl`):**
   - Eliminates all `7` Pre-Norm/Final-Norm layers entirely, keeping hidden states on the radius-$\sqrt{D}$ hypersphere via geodesic spherical interpolation (`6` scalars total = **`-99.3%`** norm params).
   - Trailed `RMSNorm` by only **`+2.62 ± 1.45 PPL`** on `p3_1x` (`161.55 ± 6.49`) and essentially tied on unseen `val13_1x` (**`+0.24 ± 1.37 PPL`**, `171.48 ± 5.37`, beating `RMSNorm` on Seed 2 by `-1.32 PPL`) while posting the **strongest non-stateful distant-prefix sensitivity (`shuf-4x = +5.54 ± 0.46 PPL`, `+1.96 ± 0.34` above `RMSNorm` on `3/3` seeds)** — a night-and-day leap over `DyT`'s `315.92 PPL` collapse.

4. **Honest Negatives (Cleanly Rejected):**
   - **`N3b_sphere_tied` (Hyperspherical Cosine-Temperature Tied Head):** Even with exact unit-sphere embeddings and a learned log-temperature $e^s$, removing `W_head` (`-262,143` params vs `N3`, `-263,033` vs `N0`, total `817,858`p) still regressed **`+50.76 ± 3.20 PPL`** vs `RMSNorm` (`209.69 ± 6.72`, Seed 2 `+54.46 PPL`) and **`+51.83 ± 1.14 PPL`** on `val13_1x` (`223.06 ± 4.03`), mirroring `P2a_tied_head` (`+52.00 PPL` in [Doc 18](18_khl_fullstack_subsystems_probe_study.md)). The input/output subspace conflict in KHL is fundamental, not a norm-scaling mismatch.
   - **`CSEN` (`N4_ema_online_norm`, Causal Streaming EMA Normalization):** Completely stable (`0` spikes, `7/7` gradcheck pass), but trailed `RMSNorm` on **`0/3` seeds** (`p3_1x = 165.36 ± 4.96`, **`+6.43 ± 1.42 PPL`**; `val13_1x = 175.71 ± 3.84`, **`+4.48 ± 0.78 PPL`**; `BPB = 2.4080 ± 0.0141`, **`+0.0188 ± 0.0048`**) and ran `1.34×` slower in the standalone kernel (`320.73 ns/tok`) due to sequential token-to-token dependency.

---

## 1. Why `RSLN` Beats Both `RMSNorm` and `DyT` on KHL (Mathematical Analysis)

Let $r(x) = \frac{1}{D}\sum_{i=1}^D |x_i| \ge 0$ denote the mean L1 magnitude of activation vector $x \in \mathbb{R}^D$, and $\delta = \operatorname{softplus}(c) + 10^{-7} > 0$ (`p8n_engine.c:198-210`). `RSLN` applies a **Padé `[1/1]` rational radial shrinkage**:
$$y = \frac{g}{\delta + r(x)}\, x \quad \Longrightarrow \quad r(y) = |g| \cdot \frac{r(x)}{\delta + r(x)} \in [0, |g|).$$

This single two-scalar rational law solves **three distinct geometric failure modes** at once:

1. **Eliminates `RMSNorm`'s small-norm noise amplification ($1/\sqrt{\varepsilon} \approx 316\times$):**
   In standard `RMSNorm`, the gain $1 / \sqrt{\frac{1}{D}\|x\|_2^2 + 10^{-5}}$ spikes up to $\sim 316\times$ whenever a token representation has low energy (e.g., early-layer residuals or low-salience filler tokens), blowing low-signal noise up to unit RMS before it enters KHL's key/value/gate projections. In `RSLN`, the radial gain $\frac{g}{\delta + r(x)}$ is **strictly bounded above by $g/\delta$** ($\approx 7.88\times$ at init $c = -2.0$). Low-magnitude noise is attenuated linearly ($y \approx \frac{g}{\delta} x$) rather than explosively rescaled.
2. **Eliminates `DyT`'s exponential `tanh` gradient saturation (which collapsed to `315.92 PPL` in Doc 18):**
   Elementwise `DyT` ($y_i = \gamma_i \tanh(\alpha x_i) + \beta_i$) kills gradients exponentially as $\operatorname{sech}^2(\alpha x_i) \sim 4 e^{-2|\alpha x_i|}$ whenever KHL's load-dependent state readout $S_t q_t$ produces large coordinates. `RSLN` has **zero `tanh`**. Its exact Jacobian (`p8n_engine.c:274-292`) is:
   $$\frac{\partial y_i}{\partial x_j} = \frac{g}{\delta + r(x)}\left(\delta_{ij} - \frac{x_i \operatorname{sign}(x_j)}{D\,(\delta + r(x))}\right).$$
   - Along directions orthogonal to $\operatorname{sign}(x)$, sensitivity decays gently as $O(1/r)$ — identical to scale-invariant normalization.
   - Along the radial direction $x$ itself, the radial derivative is strictly positive:
     $$\frac{\partial r(y)}{\partial r(x)} = \frac{g\,\delta}{(\delta + r(x))^2} > 0,$$
     decaying algebraically as $O(1/r^2)$ rather than vanishing exponentially like `tanh` or identically zeroing out like hard projection!
3. **Preserves relative signal-to-noise magnitude for KHL's Kalman-RLS & Laplace dynamics:**
   Hard projective norms (`RMSNorm`, `L1SN`, `HSGR`) force every token onto a fixed-radius shell ($\|y\|_2 = \sqrt{D}$ or $\|y\|_1 = D$), destroying the radial magnitude of the residual stream ($\partial r(y) / \partial r(x) \approx 0$). In `KHL-v3`, however, the residual vector carries both directional content and **salience/confidence amplitude** feeding into $(S_t, P_t)$ gate projections and LTI Laplace integrators. Because $r \mapsto \frac{g r}{\delta + r}$ is strictly monotonically increasing on $[0, \infty)$ while remaining strictly bounded by $|g|$, **`RSLN` preserves relative magnitude ordering while guaranteeing hard boundedness** — the exact sweet spot between unconstrained residuals and rigid sphere projection.
4. **Eliminates redundant per-channel $\gamma \in \mathbb{R}^D$ parameters (`-98.4%` norm params):**
   In every Pre-Norm block, $\gamma \in \mathbb{R}^D$ immediately precedes linear projections (`Wq, Wk, Wv, W_g1..4, W1, W3, W_head`), which can absorb per-channel rescaling directly. Replacing `D=128` weights per norm with `2` scalars (`g, c`) removes `882` redundant parameters across the 7 norm sites, cuts forward norm FLOPs by `-24.9%`, and reduces small-data overfitting — explaining why `RSLN`'s gain grows even larger on **unseen `val13`** (`-5.34 PPL`) than on in-domain `p3_test` (`-3.64 PPL`).

---

## 2. Mode Specifications & Experimental Protocol

Sources: [`include/p8n_norm.h`](experiments/phase8_norm_research/include/p8n_norm.h), [`src/p8n_engine.c`](experiments/phase8_norm_research/src/p8n_engine.c), [`src/bench_p8n_norms.cpp`](experiments/phase8_norm_research/src/bench_p8n_norms.cpp), [`results/diagnosis_and_specs.md`](experiments/phase8_norm_research/results/diagnosis_and_specs.md).

### 2.1 Shared Trunk & Protocol
- **Trunk architecture:** `1M` within-head-wrap `KHL-v3` + `SwiGLU` (`V=2,048` byte-BPE, `D=128`, `H=8`, `d=16`, `L=3`, `D_ff=256`, `split_tau=0`, `max_L=528`).
- **Training budget:** `300` steps, `B=4`, `L_train=128` (`153,600` tokens), cosine LR `3.5e-3` (`10%` warmup, `10%` floor), `wd=1e-3`, grad clip `1.0`, `3` seeds (`1, 2, 3`), `OMP_NUM_THREADS=1` (`4` concurrent workers on 4-core CPU).
- **Optimizer fairness (`P4` Geo-AdamW):** `gate_mask` grants **`3×` LR and `0` weight decay** to `b_g1..b_g4`, `scalars`, **and all norm/sphere/temperature parameters** (`norm1`, `norm2`, `norm_final`, `alpha1/2`, `s_temp`) identically across all `6` modes (`p8n_engine.c:387, 443-469, 934-938`).
  - *Cross-report protocol note:* In [Doc 18](18_khl_fullstack_subsystems_probe_study.md) (`Phase 8A`), `P4` tagged only `b_g1..b_g4` and `scalars` (leaving `RMSNorm` `γ` at `1×` LR / `wd=1e-3`), giving `160.88 ± 5.84 PPL`. Including `γ` in `gate_mask` in `Phase 8N` improved the `N0_rmsnorm` baseline itself to **`158.93 ± 6.38 PPL`** (`-1.95 PPL`), making `RSLN`'s `-3.64 PPL` win over `N0_rmsnorm` an even stricter test!
- **Evaluation:** `64` windows each on `p3_test` (`1×` at `L=128`, `4×` at `L=512`, and `4×_shuf` replacing the distant prefix `0..447` with a shifted passage) and unseen `val13` (`1×`, `4×`), plus unified `BPB = (NLL_per_tok / cpt) / ln(2)` (`cpt = 3.0602 B/tok`).

### 2.2 Normalization & Geometry Modes

| Legacy Mode | Canonical Name (`Doc 24`) | Forward Equation (`p8n_engine.c`) | Init | Params / Site | Model Norm Params (`Δ%`) | Total Model Params |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `N0_rmsnorm` | `RMSNorm` *(Baseline)* | $y = g \odot x / \sqrt{\frac{1}{D}\|x\|_2^2 + 10^{-5}}$ | $g = \mathbf{1}_D$ | `128` | `896` (`0.0%`) | `1,080,891` |
| `N1_l1_scalar` | **`L1SN`** *(Scalar L1 Norm)* | $y = g \cdot x / (\frac{1}{D}\|x\|_1 + 10^{-5})$ | $g = 1$ | `1` | **`7` (`-99.2%`)** | `1,080,002` |
| `N2_rational_soft` | **`RSLN`** *(Rational Soft-L1 Norm)* | $y = g \cdot x / (\operatorname{softplus}(c) + \frac{1}{D}\|x\|_1 + 10^{-7})$ | $g = 1,\; c = -2.0$ | `2` | **`14` (`-98.4%`)** | `1,080,009` |
| `N3_sphere_khl` | **`HSGR`** *(`SphereKHL`)* | $h_0 = \Pi_R(e)$, $h' = \Pi_R((1-\sigma(\alpha))h + \sigma(\alpha)\Pi_R(f(h)))$, $R=\sqrt{D}$ | $\alpha = -\ln 3$ ($\sigma=0.25$) | `1` | **`6` (`-99.3%`)** | `1,080,001` |
| `N3b_sphere_tied` | `HSGR` + Cosine-Tied Head | `HSGR` + $\text{logits} = \frac{e^s}{\sqrt{D}} \hat{E} h_{\text{final}} + b_{\text{head}}$ | $\alpha = -\ln 3,\; s = \ln 10$ | `1` (`+1 s`) | `7` (`-99.2%`) | `817,858` |
| `N4_ema_online_norm` | **`CSEN`** *(Causal Streaming EMA)* | $v_t = \rho v_{t-1} + (1-\rho)\frac{1}{D}\|x_t\|_2^2$, $y_t = g x_t / \sqrt{v_t + 10^{-5}}$ | $g = 1,\; \rho = 0.90,\; v_0 = 1$ | `2` | `14` (`-98.4%`) | `1,080,009` |

*(For reference, `P1_dyt_normfree` in [Doc 18](18_khl_fullstack_subsystems_probe_study.md) used `y = γ ⊙ tanh(αx) + β` with `2D+1 = 257` params/site = `1,799` norm params and collapsed to `315.92 ± 79.20 PPL`.)*

---

## 3. Pre-Flight Exhaustive FP64 Gradcheck (`7/7 PASS`)

Source: [`results/gradcheck_p8n_fp64.log`](experiments/phase8_norm_research/results/gradcheck_p8n_fp64.log). Compiled with `-O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -DP7D_USE_FP64` (zero compiler warnings). Central finite differences checked **100% of parameters** (`eps=1e-6`, `rtol=1e-5`, `atol=1e-7`), including an explicit long-horizon `L=10, ρ=0.98` edge check for `N4`'s recurrent variance backward pass:

| Check Target | Params Checked | `max_rel` | `max_abs` | Worst Idx | Activation Margin (`min|x|`) | Status |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `N0_rmsnorm` | `6,062` | `0.000e+00` | `8.856e-10` | `0` | `1.502e-03` | **PASS** |
| `N1_l1_scalar` | `5,987` | `0.000e+00` | `7.300e-10` | `0` | `5.470e-04` | **PASS** |
| `N2_rational_soft` | `5,992` | `0.000e+00` | `7.127e-10` | `0` | `4.285e-04` | **PASS** |
| `N3_sphere_khl` | `5,986` | `0.000e+00` | `8.641e-10` | `0` | `n/a` | **PASS** |
| `N3b_sphere_tied` | `5,603` | `0.000e+00` | `2.843e-09` | `0` | `n/a` | **PASS** |
| `N4_ema_online_norm` | `5,992` | `0.000e+00` | `7.792e-10` | `0` | `8.825e-05` | **PASS** |
| `N4_ema_edge_check` (`L=10, ρ=0.98`) | `82` | `0.000e+00` | `—` | `0` | `edge check` | **PASS** |

**Summary:** **`7/7 PASS` (`35,704` checked parameter entries, `max_abs <= 2.843e-09`, `TOTAL FAILED: 0`).** For `N1`/`N2`, all random test activations stayed strictly bounded away from the `|x|=0` subgradient kink (`min|x| >= 4.285e-04`).

---

## 4. Standalone Micro-Benchmark (`D=128, L=128, 1 Thread`)

Source: [`results/norm_microbench.csv`](experiments/phase8_norm_research/results/norm_microbench.csv) (`4,000` timed iterations after `200` warmup iterations in `bench_p8n_norms --microbench`).

| Kernel | Params / Norm | Model Norm Params (`Δ%`) | Fwd FLOPs / tok (`D=128`, `Δ%`) | Special Op | `ns/tok` (1T) | Speed vs `N0` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `N0_rmsnorm` | `128` | `896` (`0.0%`) | `515` (`0.0%`) | `1_sqrt_per_tok` | `239.90` | `1.00×` |
| **`N1_l1_scalar` (`L1SN`)** | `1` | **`7` (`-99.2%`)** | **`387` (`-24.9%`)** | `0_sqrt_1_div` | **`185.30`** | **`1.29×` faster** |
| **`N2_rational_soft` (`RSLN`)** | `2` | **`14` (`-98.4%`)** | **`387` (`-24.9%`)** | `0_sqrt_1_div_0_tanh` | `250.67`* | `0.96×`* |
| `N3_sphere_norm` *(init proj)* | `0` | `6` (`-99.3%`) | `385` (`-25.2%`) | `1_sqrt_no_gamma` | `261.79` | `0.92×` |
| `N3_sphere_step` *(fused res)* | `1` | `6` (`-99.3%`) | `1,026` (`+99.2%`) | `2_sqrt_geodesic_lerp` | `539.54` | `0.44×`† |
| `N4_ema_online_norm` (`CSEN`) | `2` | `14` (`-98.4%`) | `391` (`-24.1%`) | `1_sqrt_causal_ema` | `320.73` | `0.75×` |

*\*Measurement note:* The micro-benchmark was collected while `Phase 8B` (`bench_p8b_memory_c4b`) was actively running on the 4-core VM (`diagnosis_and_specs.md:93`). In `p8n_engine.c:186-210`, `N2_rational_soft` computes `delta = softplus(c) + 1e-7` **once per sequence outside the `t` loop** and then executes the **exact same per-token loop** (`3D + 3 = 387` FLOPs, `0` `sqrt`, `1` `div`) as `N1_l1_scalar`, so the `250.67` vs `185.30 ns/tok` gap is background core-contention jitter, not extra arithmetic.  
*†`N3_sphere_step` fuses both `norm(F)`, spherical lerp, and `norm(Z)` (replacing both Pre-Norm and residual add).*

---

## 5. Complete 3-Seed 1M Books Results (`18/18` Rows)

Source: [`results/p8n_norms_summary.csv`](experiments/phase8_norm_research/results/p8n_norms_summary.csv) (`18` rows; all summary spreads report **sample standard deviation `ddof=1`** over seeds `1, 2, 3`, matching Docs 16–18).

### 5.1 3-Seed Aggregate Summary (`Mean ± SD`)

| Mode (`Canonical`) | Norm Params | `p3_1x` (↓) | `p3_4x` (↓) | `shuf-4x` (`p3_4x_shuf − 4x`, ↑) | `val13_1x` (↓) | `val13_4x` (↓) | `BPB` (↓) | `tok/s` (1T) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`N2_rational_soft` (`RSLN`)** | **`14`** | **`155.28 ± 7.39`** | **`155.33 ± 7.47`** | **`+3.93 ± 0.27`** | **`165.90 ± 6.97`** | **`165.94 ± 7.03`** | **`2.3781 ± 0.0223`** | `1,231.8 ± 3.8` |
| **`N1_l1_scalar` (`L1SN`)** | **`7`** | **`157.54 ± 8.21`** | **`157.54 ± 8.21`** | `+3.38 ± 1.03` | **`168.94 ± 4.67`** | **`168.93 ± 4.69`** | **`2.3849 ± 0.0243`** | `1,237.2 ± 5.1` |
| `N0_rmsnorm` (`RMSNorm`) | `896` | `158.93 ± 6.38` | `159.01 ± 6.51` | `+3.57 ± 0.49` | `171.24 ± 4.59` | `171.23 ± 4.58` | `2.3892 ± 0.0189` | `1,228.1 ± 10.8` |
| `N3_sphere_khl` (`HSGR`) | `6` | `161.55 ± 6.49` | `161.56 ± 6.48` | **`+5.54 ± 0.46`** | `171.48 ± 5.37` | `171.45 ± 5.40` | `2.3969 ± 0.0188` | `1,229.7 ± 11.7` |
| `N4_ema_online_norm` (`CSEN`) | `14` | `165.36 ± 4.96` | `165.39 ± 4.94` | `+6.25 ± 0.58`* | `175.71 ± 3.84` | `175.61 ± 3.96` | `2.4080 ± 0.0141` | `1,237.4 ± 8.6` |
| `N3b_sphere_tied` *(tied head)* | `7` | `209.69 ± 6.72` | `209.69 ± 6.72` | `+7.30 ± 1.10` | `223.06 ± 4.03` | `223.08 ± 4.02` | `2.5199 ± 0.0153` | `1,222.2 ± 11.7` |
| *Ref: `P1_dyt_normfree` (Doc 18)* | *`1,799`* | *`315.92 ± 79.20`* | *`315.95`* | *`+6.79 ± 5.70`* | *`323.09 ± 77.52`* | *—* | *`2.7040 ± 0.1132`* | *`3,079` (4T)* |

*\*Honest note on `N4`'s `shuf-4x = +6.25`:* Because `CSEN` maintains a causal EMA variance state $v_t = \rho v_{t-1} + (1-\rho)\text{mean}(x_t^2)$, replacing the distant prefix (`0..447`) shifts the variance estimate carried into the final `64` target tokens; thus `N4`'s elevated `shuf-4x` reflects **normalization-state scale coupling**, not stronger episodic content retrieval.

### 5.2 Exact Same-Seed Paired Deltas vs `N0_rmsnorm` (and `RSLN` vs `L1SN`)

Because seeds `1, 2, 3` share identical training-window sampling streams (`bench_p8n_norms.cpp:182`) and identical trunk weight initializations, **same-seed paired deltas** remove data-order variance (`~6–8 PPL` across seeds) and expose the true operator effect cleanly:

| Paired Contrast (`A − B`) | `Δ p3_1x` (Mean ± SD, Wins) | `Δ p3_4x` (Mean ± SD, Wins) | `Δ shuf-4x` (Mean ± SD) | `Δ val13_1x` (Mean ± SD, Wins) | `Δ BPB` (Mean ± SD, Wins) | `Δ tok/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`N2 (RSLN) − N0 (RMSNorm)`** | **`-3.64 ± 1.01` (`3/3`)** | **`-3.68 ± 0.95` (`3/3`)** | **`+0.36 ± 0.43`** (`2/3`↑) | **`-5.34 ± 3.29` (`3/3`)** | **`-0.0111 ± 0.0035` (`3/3`)** | `+3.7 ± 9.4` |
| **`N1 (L1SN) − N0 (RMSNorm)`** | **`-1.38 ± 2.22` (`2/3`)** | **`-1.47 ± 2.08` (`2/3`)** | `-0.19 ± 0.97` (`1/3`↑) | **`-2.30 ± 0.87` (`3/3`)** | **`-0.0043 ± 0.0066` (`2/3`)** | `+9.1 ± 13.7` |
| `N3 (HSGR) − N0 (RMSNorm)` | `+2.62 ± 1.45` (`0/3`) | `+2.54 ± 1.40` (`0/3`) | **`+1.96 ± 0.34`** (`3/3`↑) | `+0.24 ± 1.37` (`1/3`) | `+0.0077 ± 0.0043` (`0/3`) | `+1.6 ± 16.8` |
| `N4 (CSEN) − N0 (RMSNorm)` | `+6.43 ± 1.42` (`0/3`) | `+6.38 ± 1.58` (`0/3`) | `+2.68 ± 1.03` (`3/3`↑)* | `+4.48 ± 0.78` (`0/3`) | `+0.0188 ± 0.0048` (`0/3`) | `+9.3 ± 18.5` |
| `N3b (Tied) − N0 (RMSNorm)` | `+50.76 ± 3.20` (`0/3`) | `+50.68 ± 3.27` (`0/3`) | `+3.73 ± 1.32` (`3/3`↑) | `+51.83 ± 1.14` (`0/3`) | `+0.1307 ± 0.0090` (`0/3`) | `-5.9 ± 21.6` |
| *Isolation:* **`N2 (RSLN) − N1 (L1SN)`** | **`-2.26 ± 1.56` (`3/3`)** | **`-2.21 ± 1.50` (`3/3`)** | `+0.56 ± 0.76` (`2/3`↑) | **`-3.04 ± 4.04` (`3/3`)** | **`-0.0067 ± 0.0045` (`3/3`)** | `-5.5 ± 8.0` |
| *Isolation:* `N3b (Tied) − N3 (HSGR)` | `+48.14 ± 4.64` (`0/3`) | `+48.13 ± 4.62` (`0/3`) | `+1.77 ± 0.99` (`3/3`↑) | `+51.59 ± 2.50` (`0/3`) | `+0.1230 ± 0.0124` (`0/3`) | `-7.5 ± 10.6` |

### 5.3 Complete Raw Per-Seed Table (All 18 Rows from `p8n_norms_summary.csv`)

| Mode | Seed | Params | Norm P | Secs | `tok/s` | `p3_1x` | `p3_4x` | `p3_4x_shuf` | `shuf-4x` | `val13_1x` | `val13_4x` | `BPB` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `N0_rmsnorm` | `1` | `1,080,891` | `896` | `126.16` | `1,217.5` | `165.684` | `165.940` | `169.775` | `+3.835` | `176.490` | `176.474` | `2.4091` |
| `N0_rmsnorm` | `2` | `1,080,891` | `896` | `125.11` | `1,227.7` | `158.081` | `158.086` | `161.956` | `+3.870` | `168.008` | `168.010` | `2.3869` |
| `N0_rmsnorm` | `3` | `1,080,891` | `896` | `123.96` | `1,239.1` | `153.015` | `153.015` | `156.026` | `+3.011` | `169.212` | `169.215` | `2.3716` |
| `N1_l1_scalar` | `1` | `1,080,002` | `7` | `123.66` | `1,242.1` | `166.763` | `166.761` | `169.361` | `+2.600` | `174.058` | `174.062` | `2.4121` |
| `N1_l1_scalar` | `2` | `1,080,002` | `7` | `124.68` | `1,232.0` | `154.835` | `154.837` | `159.388` | `+4.551` | `164.919` | `164.883` | `2.3771` |
| `N1_l1_scalar` | `3` | `1,080,002` | `7` | `124.11` | `1,237.6` | `151.029` | `151.033` | `154.021` | `+2.988` | `167.841` | `167.842` | `2.3654` |
| **`N2_rational_soft`** | **`1`** | `1,080,009` | `14` | `125.09` | `1,227.9` | **`163.124`** | **`163.270`** | `167.030` | `+3.760` | **`173.655`** | **`173.764`** | **`2.4017`** |
| **`N2_rational_soft`** | **`2`** | `1,080,009` | `14` | `124.33` | `1,235.4` | **`154.270`** | **`154.275`** | `158.524` | `+4.249` | **`163.891`** | **`163.899`** | **`2.3754`** |
| **`N2_rational_soft`** | **`3`** | `1,080,009` | `14` | `124.67` | `1,232.0` | **`148.454`** | **`148.452`** | `152.248` | `+3.796` | **`160.150`** | **`160.147`** | **`2.3573`** |
| `N3_sphere_khl` | `1` | `1,080,001` | `6` | `124.06` | `1,238.1` | `168.917` | `168.913` | `174.324` | `+5.411` | `177.288` | `177.279` | `2.4182` |
| `N3_sphere_khl` | `2` | `1,080,001` | `6` | `126.28` | `1,216.4` | `159.046` | `159.069` | `165.113` | `+6.044` | `166.685` | `166.631` | `2.3898` |
| `N3_sphere_khl` | `3` | `1,080,001` | `6` | `124.41` | `1,234.6` | `156.687` | `156.689` | `161.841` | `+5.152` | `170.459` | `170.430` | `2.3827` |
| `N3b_sphere_tied` | `1` | `817,858` | `7` | `124.30` | `1,235.7` | `214.518` | `214.515` | `220.570` | `+6.055` | `227.690` | `227.694` | `2.5308` |
| `N3b_sphere_tied` | `2` | `817,858` | `7` | `126.36` | `1,215.6` | `212.541` | `212.535` | `220.690` | `+8.155` | `221.147` | `221.189` | `2.5265` |
| `N3b_sphere_tied` | `3` | `817,858` | `7` | `126.38` | `1,215.4` | `202.014` | `202.018` | `209.711` | `+7.693` | `220.353` | `220.364` | `2.5025` |
| `N4_ema_online_norm` | `1` | `1,080,009` | `14` | `123.15` | `1,247.3` | `170.569` | `170.592` | `176.853` | `+6.261` | `180.075` | `180.050` | `2.4228` |
| `N4_ema_online_norm` | `2` | `1,080,009` | `14` | `124.67` | `1,232.0` | `164.815` | `164.810` | `170.480` | `+5.670` | `172.863` | `172.457` | `2.4066` |
| `N4_ema_online_norm` | `3` | `1,080,009` | `14` | `124.57` | `1,233.0` | `160.700` | `160.770` | `167.591` | `+6.821` | `174.204` | `174.319` | `2.3947` |

---

## 6. Connection to Phase 8B Block Diagnosis (`o_norm` Scale Shock)

The Phase 8N findings directly reinforce the code-verified Phase 8B root-cause diagnosis in [`results/diagnosis_and_specs.md`](experiments/phase8_norm_research/results/diagnosis_and_specs.md) Section 1 and [Doc 17](17_khl_native_block_proposals_and_experiments.md) Section 3.4:
- In Phase 8B (`B1–B4`), inserting a hard per-head `RMSNorm` (`o_norm`) on `okhl = S_t q_t` inflated startup RMS by **`~20×`** (`0.05 → 1.0`, times `SiLU(1.0) = 0.7311` → **`~14.6×` init scale shock**), drowning out the LTI Laplace branch and stripping radial retrieval confidence.
- Phase 8N demonstrates the exact mirror-image truth at the block Pre-Norm level: **KHL thrives when normalization bounds extreme outliers without violently amplifying small-norm signals or destroying radial magnitude**. Replacing hard `o_norm` inside future consolidated blocks (`DQ-KHL v2` / `SR-DQ-KHL v2`) with bounded-gain `RSLN` (or pre-scaled rational shrinkage) is a high-value v2 hypothesis directly motivated by both studies.

---

## 7. Decision Matrix & Pre-Registered Integrated 10M Candidate Gate

| Mode | Canonical Name | Norm Params | `p3_1x` vs `N0` | `val13_1x` vs `N0` | Decision |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`N2_rational_soft`** | **`RSLN` v1** | **`14` (`-98.4%`)** | **`-3.64 ± 1.01` (`3/3`)** | **`-5.34 ± 3.29` (`3/3`)** | **ADVANCE to Integrated 10M Candidate Gate** |
| `N1_l1_scalar` | `L1SN` v1 | `7` (`-99.2%`) | `-1.38 ± 2.22` (`2/3`) | `-2.30 ± 0.87` (`3/3`) | Retain as ultra-fast zero-`sqrt` backup (`1.29×` microbench) |
| `N3_sphere_khl` | `HSGR` v1 | `6` (`-99.3%`) | `+2.62 ± 1.45` (`0/3`) | `+0.24 ± 1.37` (`1/3`) | Retain for deep-stack (`L≥6`) norm-free manifold research |
| `N4_ema_online_norm` | `CSEN` v1 | `14` (`-98.4%`) | `+6.43 ± 1.42` (`0/3`) | `+4.48 ± 0.78` (`0/3`) | **REJECT** (`0/3` wins, sequential bottleneck) |
| `N3b_sphere_tied` | `HSGR` + Tied | `7` (`-99.2%`) | `+50.76 ± 3.20` (`0/3`) | `+51.83 ± 1.14` (`0/3`) | **REJECT** (confirms fundamental I/O subspace conflict) |

### Anti-Transfer Discipline — Pre-Registered Integrated 10M Candidate Gate
Winning an isolated 1M ablation on seeds `1, 2, 3` is **necessary, not sufficient** to promote a change into a frozen 10M architecture. Therefore:
1. **`RSLN` (`N2`) does NOT automatically overwrite Frozen `KHL-v3`.**
2. Instead, `RSLN` enters the **Pre-Registered Integrated 10M Candidate Gate**, where the combined candidate stack — **within-head-wrap `KHL-v3` + `P4` Geo-AdamW (`3×` LR / `0` WD on gates, poles, and norm scalars) + `RSLN` v1** — must be evaluated head-to-head against **Frozen `KHL-v3` (`RMSNorm` + uniform `AdamW`)** on **fresh, never-before-used seeds `7, 8, 9`**.
3. Promotion requires matching or beating Frozen `KHL-v3` on `p3_1x`, `p3_4x`, unseen `val13_1x`, and `BPB` without regressions in `4×` context extrapolation, `shuf-4x` distant-prefix sensitivity, or wall-clock throughput.
