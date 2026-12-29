# Phase 7B — KHL-v3 Memory Capacity, Saturation & Interference Characterisation

**Author:** Debby · **Date:** 2026-12-29 · **Programme:** KHL-v3 (`17 KB` fixed recurrent memory vs. RoPE-Transformer)  
**Status:** Complete (all Experiments A–E, White-Box Failure Probe F, and Section 9 Architectural Scaling G executed, verified, and archived)  
**Frozen 10M Baseline Preserved:** This investigation ran entirely in its own isolated benchmark suite ([`experiments/phase7b_capacity_study/`](experiments/phase7b_capacity_study/)). The frozen Phase 7A / 10M training recipe (`KHL-v3 d=16` + staggered decay init + dense curriculum) and the Sealed Milestone Test Vault were **not altered**.

---

## Plain-English Summary (Start Here)

> **Scope note:** Phase 7B is a **memory-capacity, saturation, and interference characterisation of `KHL-v3`** on controlled associative retrieval—not a general-purpose language-modelling verdict against Transformers (which belongs to the 10M language-modelling tournament).

Earlier in this project, a `17 KB` `KHL-v3` model only recalled `64.8%` of 16 simultaneous passcodes, which looked like a hard architectural wall—until Phase 7A showed that simply training on denser passcodes lifted the exact same untouched model to `93.9%`. That raised a fundamental scientific question: **where is `KHL-v3`'s real memory boundary, what actually breaks when you overload it, and how much of the limit is fixed math versus training or initialization?**

To find out honestly, we upgraded the benchmark from `16` unique passcodes to **`128` unique passcodes and `64` unique values**, holding out **25% of all `(passcode, value)` combinations (`2,048 / 8,192`) strictly for testing** (unseen pairings of constituent vocabulary tokens, providing a strict associative-generalization test without memorization), and tested **untouched `KHL-v3 (d=16, 17 KB)`** head-to-head against a parameter-matched **`RoPE-Transformer`** across 3 independent seeds (`126,254` vs. `126,532` params, identical `7.68M` training tokens):

1. **Untouched `17 KB` `KHL-v3` reliably holds `32` simultaneous unseen fact combinations (`98.1%`)—double our old 16-fact ceiling.**
   * `4` to `16` passcodes: **`100.0% / 100.0% / 99.95%`** (near-perfect).
   * `24` to `32` passcodes: **`99.65%` → `98.12%`** (**demonstrated reliable capacity boundary: `N = 32`**).
   * `48` passcodes: **`88.2%–88.7%`** (measurable degradation onset).
   * `64` passcodes: **`74.5%`** (saturation plateau: `~47.4` effective stored facts inside `17 KB`).
   * `96` to `128` passcodes: **`48.6%` → `34.7%`** (crosses `<50%` failure boundary at `N = 96`, yet effective stored facts stay gently flat at `45.9 → 43.0`—**smooth graceful crowding, never sudden collapse**).
2. **Training curriculum and duration dramatically expand usable memory capacity on the exact same `17 KB` brain.**
   * **Matched-step curriculum control (step `5,200`, `L=512`):** Exposing `KHL-v3` to `2..48` passcodes (`high_cap`) instead of `2..12` (`low_cap`) jumped `N=64` recall from **`16.5%` → `57.0%`** ($N_{\text{eff}}$ `9.7 → 36.1`, **`3.72×`**)—even before training directly on `64`-fact episodes!
   * **Full-run comparison (`low_cap @5,200` vs. `high_cap @7,600`, combining curriculum + extended training):** Peak effective stored facts rose from `~14.9` to **`~47.4` (`3.18×`)** (`44.5% → 98.1%` at `N=32`, `16.1% → 74.5%` at `N=64`), accompanied by **`+65%` higher state-matrix rank usage (`erank(S): 5.07 → 8.35`)** and nearly halved write-on-write interference (`1.37 → 0.78`), while key geometry stayed near-orthogonal from init.
3. **Capacity stays rock-solid over huge distances where vanilla RoPE collapses (within this tested protocol).**
   * Inside RoPE's training window (`512` tokens), RoPE holds `99.6%` at `N=64` (using `512 KB` KV cache vs. KHL's `17 KB`).
   * Beyond its `512`-token training gap (`2,048` → `4,096` → `8,192` tokens, without YaRN/NTK scaling), vanilla RoPE drops to chance (`0.3%–1.6%`) while ballooning to **`8,192 KB`** and **`1,704 µs/query`**.
   * Meanwhile, `KHL-v3` stays locked at **`17 KB` (`482×` smaller)** and flat **`~130 µs/query` (`13.1×` faster)**, holding **`99.9%` at `16` facts and `95.6%` at `32` facts at `4,096` tokens**, and **`95.6%` at `16` facts (`100.0%` on 4-fact overwrites) all the way out to `8,192` tokens**.
4. **KHL-v3 shows flat write-order retention, and write-on-write crowding—not writing failure—is the dominant bottleneck.**
   * In sequential insertion tests (`L=1K`), `KHL-v3`'s oldest written facts (`bin 0`) and newest written facts (`bin 7`) are recalled equally well (`98.1%` vs. `98.1%` at `N=32`). *(Note: `RoPE`'s `37.5`-point drop on older bins at `L=1K` is confounded with retrieval distance exceeding its `512`-token training gap, not an isolated age-decay effect.)*
   * White-box probing showed `KHL-v3` successfully writes `93.0%` of facts immediately even at `N=64`. Degradation arises from **subsequent writes interfering inside the fixed `16×16` state matrix** (`write_interf_rel = 0.791` vs. filler-gap decay `0.091`—`8.7×` larger at `L=512`, and `3.1×` larger at `L=2,048`).
5. **Section 9 findings — Exploratory width-vs-depth screens (`n=1`) and a 3-seed verified zero-parameter `low_tau` discovery (`n=3`):**
   * **Exploratory single-seed screens (`n=1`, matched step `5,200`):** At `33–34 KB` state, doubling depth (`L=4`) gave **zero gain** (`55.3%` at `N=64` vs. 2L base `55.4%`), whereas widening head size (`d=32, H=2`, fewer parameters) reached **`75.4%`**, widening heads+width (`D=128, H=8, d=16`) reached **`83.2%`**, and `D=128, H=4, d=32` (`66 KB`) reached **`98.4%` at `N=48` and `91.3%` at `N=64`** (zero-shot above `N=48`). These single-seed screens point strongly toward per-layer matrix area ($H d^2$) over depth, pending multi-seed confirmation.
   * **3-seed verified zero-parameter discovery (`arch_low_tau`, `b_g4 = -2.0`, `n=3`):** Initializing the Householder reflection bias gentler (`b_g4 = -2.0` instead of `0.0`) adds **zero parameters, zero compute, and keeps exact `17 KB` state**, yet jumped `KHL-v3` at step `5,200` from `55.4 ± 2.8%` to **`76.4 ± 1.9%` at `N=64` (`+21.0 pp` across 3/3 seeds)** and **`98.4 ± 0.1%` at `N=32`**—already surpassing default `KHL-v3` at step `7,600` (`74.5%`). Probe F supports a plausible mechanism—lowering write-time $\tau$ (`0.548 → 0.102`), slashing filler drift **`14.6×`** (`0.117 → 0.008`), and raising effective state rank (`7.86 → 9.15`)—though targeted swap and real-book tests are required before adopting `b_g4 = -2.0` into the frozen 10M recipe.

---

## 1. Benchmark Infrastructure Upgrade & Experimental Controls

### 1.1 Starting Reference Baseline (Phase 7A)
Phase 7A ([`10_phase7a_curriculum_and_decay_report.md`](10_phase7a_curriculum_and_decay_report.md)) established the starting reference on the older `N_KEYS=16, N_VALS=16` benchmark:

| Phase 7A Reference Metric | `KHL-v3 (d=16)` | `RoPE-Transformer` |
| :--- | :---: | :---: |
| `16` passcodes at `512` tokens (old `2–4p` curriculum) | `64.8%` | `94.6%` |
| `16` passcodes at `512` tokens (Phase 7A `2–12p` curriculum) | `93.9%` | `99.5%` |
| `16` passcodes at `1K` tokens (Phase 7A `2–12p` curriculum) | `92.3%` | `55.8%` |
| `4` passcodes at `2K` distance | `100.0%` | `37.7%` |
| Persistent state memory at `2K` | `17 KB` | `2,048 KB` |

### 1.2 Upgraded Phase 7B Infrastructure (`N_KEYS=128, N_VALS=64`, Held-Out Fact Pairs)
The Phase 7A generator could represent at most `16` distinct passcodes (`N_KEYS=16, N_VALS=16`). To test `N = 4..128` without benchmark artefacts or fact memorization, we built a dedicated clean-room suite in [`experiments/phase7b_capacity_study/`](experiments/phase7b_capacity_study/):

* **Vocabulary (`V = 260`):** `64` book-filler distractor tokens (drawn from separate train/test Project Gutenberg splits), `4` control opcodes (`OP_WRITE`, `OP_UPDATE`, `OP_QUERY`, `OP_PAD`), **`128` unique key tokens**, and **`64` unique value tokens** (random chance = `1/64 = 1.5625%`).
* **Strict Held-Out `(Key, Value)` Combination Split:** Of the `128 × 64 = 8,192` possible `(key, val)` pairings, an exact deterministic `25%` (`2,048` pairs; `16` held-out values per key, verified at startup with `uniq64=64/64 PASS`) are excluded from all training episodes and used **exclusively** for evaluation. Note that the constituent key and value tokens are part of the shared vocabulary; holding out `25%` of pairings tests true associative generalization (preventing memorized `(key, val)` lookup tables) rather than out-of-vocabulary generalization.
* **Exact Streaming Equivalence Self-Test:** Before every evaluation run, [`eval_cap.cpp`](experiments/phase7b_capacity_study/src/eval_cap.cpp) and [`probe_cap.cpp`](experiments/phase7b_capacity_study/src/probe_cap.cpp) assert exact numerical equivalence between the batched training forward pass (`p5_forward`) and the true step-by-step $O(1)$ / $O(L)$ streaming evaluator (`max_abs_logit_diff ≤ 1.31e-6 PASS`), guaranteeing that reported latency and state bytes reflect genuine autoregressive streaming inference.
* **Matched Architectures & Budgets (`results/meta/*.json`):**
  * **`KHL-v3 (d=16)` baseline (`khl3_*`):** `D=64, H=4, d=16, L=2, D_ff=128`, **`126,254` parameters**, **`17,408 B` (`17.0 KB`)** constant persistent state (two layers × `4` heads × `[S (16×16) + P (16×16)]` + Laplace filter state).
  * **`RoPE-Transformer` baseline (`rope_*`):** `D=64, H=4, d=16, L=2, D_ff=156`, **`126,532` parameters** (`+0.22%` matched), **`1,024 B/token`** growing FP32 KV cache (`512 KB` at `512`, `1,024 KB` at `1K`, `2,048 KB` at `2K`, `4,096 KB` at `4K`, `8,192 KB` at `8K`).
  * **Two Controlled Training Curricula (`3` seeds each, deterministic per-step RNG):**
    * **`low_cap` (`0 → 5,200` steps, `2,748,567` tokens):** Ramps to `2..12` passcodes (`N/2` updates, distractor gap `16..512`, `L ≤ 700`)—reproducing the Phase 7A density ceiling inside the upgraded `128×64` vocabulary.
    * **`high_cap` (`0 → 7,600` steps, `7,683,109` tokens):** Identical bootstrap (`0..3,000`), then ramps `2..16p` (`3,000..3,600`), `2..48p` (`3,600..5,200`, `L ≤ 800`), and `2..64p` (`5,200..7,600`, distractor gap `16..512`, `L ≤ 1,024`).
  * **Crucial Fairness Note on `L = 512` vs. `L = 1,024` for RoPE:** In `high_cap`, training distractor gaps are drawn from `16..512` and total length is capped at `1,024`. Consequently, **`fixed_L512` is 100% strictly in-window for RoPE across all `N = 4..64`**, whereas in `fixed_L1024`, small `N` (e.g., `N = 4..32`) forces a distractor gap of `864–1,004` tokens—exceeding RoPE's `512`-token training gap—while `N = 128` consumes `640` fact/query tokens and shrinks the gap back to `384` tokens (producing RoPE's U-shaped `L = 1,024` curve). We report **both** `L = 512` and `L = 1,024` transparently throughout.

---

## 2. Experiment A — Memory Saturation Curve (`N = 4` to `128`)

![Experiment A — KHL-v3 vs RoPE Passcode Saturation Curve](experiments/phase7b_capacity_study/figures/fig1_capacity_saturation_curve.png)

*Figure 1 ([PNG](experiments/phase7b_capacity_study/figures/fig1_capacity_saturation_curve.png) · [SVG](experiments/phase7b_capacity_study/figures/fig1_capacity_saturation_curve.svg)): Left — Exact held-out retrieval accuracy vs. simultaneous passcodes $N$ (`3` seeds, shaded 95% $t$-interval with $t_{0.025,2} = 4.303$). Right — Chance-corrected effective stored facts $N_{\text{eff}} = N \cdot \frac{\text{acc} - 1/64}{1 - 1/64}$. Raw data: [`exp_a_saturation.csv`](experiments/phase7b_capacity_study/results/exp_a_saturation.csv) (`40` episodes/seed/point = `120` episodes per cell; `480` to `15,360` queries per cell).*

### 2.1 Complete 3-Seed Saturation Results (`high_cap @7,600`)

| Passcodes ($N$) | `KHL-v3` `L=512` Mean ± SD (95% CI) | `KHL-v3` `L=1024` Mean ± SD (95% CI) | `KHL-v3` Seeds (`L=1024`) | `KHL` $N_{\text{eff}}$ | `KHL` Cross-Fact Err | `KHL` First-4 Ret. | `RoPE` `L=512` (In-Win) | `RoPE` `L=1024` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | `100.00 ± 0.00` (`±0.00`) | **`100.00 ± 0.00`** (`±0.00`) | `100.0 / 100.0 / 100.0` | `4.0` | `0.00%` | `100.0%` | `100.00 ± 0.00` | `85.00 ± 4.38` |
| **8** | `100.00 ± 0.00` (`±0.00`) | **`100.00 ± 0.00`** (`±0.00`) | `100.0 / 100.0 / 100.0` | `8.0` | `0.00%` | `100.0%` | `99.79 ± 0.36` | `76.35 ± 6.82` |
| **16** | `100.00 ± 0.00` (`±0.00`) | **`99.95 ± 0.09`** (`±0.22`) | `99.84 / 100.0 / 100.0` | `16.0` | `0.05%` | `100.0%` | `99.95 ± 0.09` | `67.97 ± 2.50` |
| **24** | `99.69 ± 0.21` (`±0.52`) | **`99.65 ± 0.06`** (`±0.15`) | `99.69 / 99.58 / 99.69` | `23.9` | `0.31%` | `99.8%` | `99.79 ± 0.21` | `64.24 ± 4.59` |
| **32** | `98.00 ± 0.78` (`±1.94`) | **`98.12 ± 0.69`** (`±1.72`) | `98.91 / 97.89 / 97.58` | `31.4` | `1.54%` | `98.5%` | `99.51 ± 0.43` | `61.02 ± 5.77` |
| **48** | `88.66 ± 2.02` (`±5.02`) | **`88.19 ± 0.84`** (`±2.07`) | `89.06 / 87.40 / 88.12` | `42.2` | `10.66%` | `86.7%` | `99.79 ± 0.18` | `62.83 ± 5.92` |
| **64** | `74.51 ± 1.67` (`±4.15`) | **`74.45 ± 3.19`** (`±7.91`) | `76.48 / 70.78 / 76.09` | **`47.4`** | `25.55%` | `71.2%` | `99.64 ± 0.34` | `66.93 ± 5.50` |
| **96** | *(L=512 < 5N)* | **`48.63 ± 2.29`** (`±5.69`) | `49.01 / 46.17 / 50.70` | `45.9` | `51.37%` | `41.2%` | *(L=512 < 5N)* | `77.39 ± 4.21` |
| **128** | *(L=512 < 5N)* | **`34.67 ± 1.70`** (`±4.22`) | `33.87 / 33.52 / 36.62` | `43.0` | `65.33%` | `28.3%` | *(L=512 < 5N)* | `83.74 ± 3.51` |

*Additional `exp_a_saturation.csv` metrics:*
* **False-Retrieval Taxonomy:** Across every failure above `N = 24`, **`89%–100%` of errors are cross-fact confusions** (returning another currently stored value from the same episode; `false_nonval_pct = 0.00%` everywhere, and `false_unstored_pct ≤ 1.15%`). `KHL-v3` never loses syntax or outputs garbage—failures are strictly associative crosstalk between competing stored facts.
* **Latency & Memory:** `KHL-v3` stays flat at **`126.7–144.7 µs/query`** and **`17.0 KB`** across all `N = 4..128` and both `L = 512` & `L = 1,024`. `RoPE` uses **`512 KB` / `202 µs`** at `L = 512` and **`1,024 KB` / `285 µs`** at `L = 1,024`.
* **With `N/2` Live Overwrites (`p7a_upd_gap512`):** `KHL-v3 high_cap @7,600` scores `N=4: 99.2%`, `N=8: 97.2%`, `N=16: 96.3%`, `N=24: 90.5%`, `N=32: 84.6%`, `N=48: 64.9%`, `N=64: 51.7%` (vs. `RoPE`: `99.8% / 99.6% / 99.8% / 99.9% / 99.8% / 98.4% / 91.4%`), confirming that overwriting `N/2` facts imposes a ~`13–23 pp` crosstalk load at `N ≥ 32` inside `17 KB`.

### 2.2 Statistically Defined Capacity Regimes (`KHL-v3 d=16`, `17 KB`, `high_cap @7,600`)
Rather than picking arbitrary cutoffs, we define four explicit operational regimes using 3-seed mean accuracy, 95% confidence intervals, cross-fact error rate, and effective-fact slope $\Delta N_{\text{eff}} / \Delta N$:

1. **Reliable Capacity Region (`N = 4` to `32`):** Mean accuracy $\ge 98.0\%$, cross-fact confusion $< 2\%$, and near-unit marginal storage efficiency ($\Delta N_{\text{eff}} / \Delta N = 0.96$ from `N=4` to `32`). `N=4..16` is statistically indistinguishable from `100.0%`; `N=24` (`99.65 ± 0.06%`) and `N=32` (`98.12 ± 0.69%`) remain reliably above `98%` across all 3 seeds.
2. **Measurable Degradation Onset (`N = 48`):** Accuracy drops cleanly below `90%` (`88.19 ± 0.84%`, 95% CI `[86.1%, 90.3%]`, cross-fact error jumps `6.9×` from `1.54% → 10.66%`, marginal storage efficiency drops to `0.68`).
3. **Saturation Plateau (`N = 64`):** Accuracy falls to `74.45 ± 3.19%` (`25.55%` cross-fact error), while **chance-corrected effective facts peak at $N_{\text{eff}} \approx 47.4$** (`47.4` at `L=512` and `L=1,024`). Adding `16` more facts from `48 → 64` only nets `+5.2` additional effective facts ($\Delta N_{\text{eff}}/\Delta N = 0.32$).
4. **Failure Region (`N ≥ 96`, tested to `128`):** Exact retrieval drops below `50%` at `N = 96` (`48.63 ± 2.29%`) and reaches `34.67 ± 1.70%` at `N = 128`. Crucially, **$N_{\text{eff}}$ plateaus gently (`47.4 → 45.9 → 43.0`) rather than crashing toward zero**—confirming smooth signal-to-noise crowding (`SNR ∝ 1/√N`) rather than catastrophic memory collapse.

---

## 3. Experiment B — Training Progress & Curriculum vs. Effective Capacity

![Experiment B — Training Progress vs Effective Capacity](experiments/phase7b_capacity_study/figures/fig2_training_vs_capacity.png)

*Figure 2 ([PNG](experiments/phase7b_capacity_study/figures/fig2_training_vs_capacity.png) · [SVG](experiments/phase7b_capacity_study/figures/fig2_training_vs_capacity.svg)): Left — Effective stored facts $N_{\text{eff}}$ across training checkpoints (`0..7,600`) for `high_cap (2..64p)` vs. `low_cap (2..12p)`. Center — Full `KHL-v3 high_cap` saturation curve shifting upward with training. Right — White-box Probe F internal metrics at `N=32, L=512`: state matrix effective rank `erank(S)` rises (`5.07 → 8.35`) and write-on-write interference plunges (`1.37 → 0.78`), while Layer-0 key effective rank stays flat (`~11/16`). Raw data: [`exp_b_training_curve.csv`](experiments/phase7b_capacity_study/results/exp_b_training_curve.csv) & [`exp_f_failure_probe.csv`](experiments/phase7b_capacity_study/results/exp_f_failure_probe.csv).*

### 3.1 Controlled Checkpoint Progression (`fixed_L512`, 3-Seed Mean)

| Model & Curriculum | Step | `N=4` | `N=16` | `N=24` | `N=32` | `N=48` | `N=64` | $N_{\text{eff}}$ (`@64`) | Probe `erank(S)` (`@32`) | Probe `W_Intf` (`@32`) | Probe `τ_w` (`@32`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KHL-v3 high_cap`** | `0` | `0.8%` | `0.3%` | `0.7%` | `0.4%` | `0.4%` | `0.5%` | `0.0` | `5.37` | `1.373` | `0.999` |
| **`KHL-v3 high_cap`** | `3,000` | `92.5%` | `42.8%` | `24.4%` | `15.9%` | `8.9%` | `5.7%` | `2.7` | `5.07` | `1.139` | `0.736` |
| **`KHL-v3 high_cap`** | `4,000` | `100.0%` | `98.3%` | `88.2%` | `74.3%` | `48.9%` | `34.0%` | `21.1` | `6.80` | `0.889` | `0.572` |
| **`KHL-v3 high_cap`** | `5,200` | `100.0%` | `99.8%` | `98.0%` | `93.8%` | `75.7%` | `57.0%` | `36.1` | `7.91` | `0.812` | `0.548` |
| **`KHL-v3 high_cap`** | `6,400` | `100.0%` | `100.0%` | `99.3%` | `97.3%` | `85.3%` | `69.4%` | `44.1` | `8.24` | `0.794` | `0.532` |
| **`KHL-v3 high_cap`** | `7,600` | **`100.0%`** | **`99.9%`** | **`99.4%`** | **`98.2%`** | **`88.0%`** | **`74.2%`** | **`47.2`** | **`8.35`** | **`0.784`** | **`0.528`** |
| **`KHL-v3 low_cap`** *(2–12p)* | `5,200` | `99.7%` | `88.1%` | `63.9%` | `44.2%` | `24.6%` | `16.5%` | `9.7` | `5.59`* | `1.125`* | `0.658`* |
| **`RoPE high_cap`** | `4,000` | `100.0%` | `99.7%` | `99.4%` | `99.2%` | `98.4%` | `98.4%` | `63.0` | — | — | — |
| **`RoPE high_cap`** | `7,600` | `100.0%` | `100.0%` | `99.8%` | `99.9%` | `99.8%` | `99.6%` | `63.7` | — | — | — |
| **`RoPE low_cap`** *(2–12p)* | `5,200` | `98.6%` | `95.1%` | `92.6%` | `90.7%` | `84.2%` | `78.4%` | `49.9` | — | — | — |

*\*`khl3_low_cap` Probe F values shown at `N=64, L=512` (step `5,200`): `erank(S) = 5.59` vs. `7.86` for `high_cap @5,200` and `8.41` for `high_cap @7,600`.*

### 3.2 What Training Actually Changes (Separating Curriculum Density From Duration)
1. **Clean Matched-Step Curriculum Control (Step `5,200`, `L=512`):** Holding optimizer step count (`5,200`), architecture (`17 KB`), parameters (`126,254`), and evaluation protocol fixed, switching from `low_cap (2..12p)` to `high_cap (2..48p)` jumped **`N=32` from `44.2% → 93.8%` (`+49.6 pp`)**, **`N=48` from `24.6% → 75.7%` (`+51.1 pp`)**, and **`N=64` from `16.5% → 57.0%` (`+40.5 pp`, $N_{\text{eff}}$ `9.7 → 36.1` = `3.72×`)**—even before `high_cap` had ever trained on `N > 48` episodes! *(Note: `high_cap @5,200` processed `3.40M` tokens vs. `2.75M` for `low_cap @5,200` because denser episodes are slightly longer.)*
2. **Additional Gain From Extended Duration (`5,200 → 7,600` steps, `high_cap`):** Extending training from `5,200` to `7,600` steps (and introducing `2..64p`) added a further **`+4.4 pp` at `N=32` (`93.8% → 98.2%`)**, **`+12.3 pp` at `N=48` (`75.7% → 88.0%`)**, and **`+17.2 pp` at `N=64` (`57.0% → 74.2%`)**. Comparing full runs (`low_cap @5,200` vs. `high_cap @7,600`, which reflects both curriculum density and longer training) lifts peak $N_{\text{eff}}$ from **`14.9` → `47.4` (`3.18×`)**.
3. **RoPE Acquires In-Window Capacity Abruptly; KHL-v3 Packs Progressively:** Once `RoPE` learns induction attention by step `4,000`, it immediately jumps to `98.4%` at `N=64` (`L=512`) because every past token already has a dedicated slot in its `O(L)` KV buffer. `KHL-v3`, by contrast, learns progressively across steps `3,000 → 7,600` (`N_eff@64: 2.7 → 21.1 → 36.1 → 44.1 → 47.2`)—and is still gently climbing at step `7,600` (`+4.8 pp` from `6,400 → 7,600`).
4. **Mechanistic Signal — Training Improves *State Utilisation & Gate Calibration*, Not Key Orthogonality:** Counter-intuitively, Layer-0 key geometry (`key_erank_l0`: `11.42 → 10.77`, `mean |cos|`: `0.227 → 0.240`) changed **almost not at all** from random initialization because random unit vectors in $\mathbb{R}^{16}$ already sit near the Welch bound for 128 keys. Instead, training increased effective capacity alongside three internal changes:
   * **State-matrix rank utilization (`erank(S)`):** jumped `+65%` from `5.07` (step `3,000`) to `8.35` (step `7,600`), indicating that the model spreads writes across more independent singular directions of $S_t$.
   * **Write-on-write interference suppression (`write_interf_rel`):** fell from `1.373 → 0.784`.
   * **Householder reflection gate reduction (`tau_w`):** SGD steadily pushed write-time $\tau$ down from `0.999` (init) → `0.736` → `0.528`, motivating our Section 9 `low_tau` intervention!

---

## 4. Experiment C — Sequential Write Interference, Overwrites & Age Retention

![Experiment C — Sequential Write Interference](experiments/phase7b_capacity_study/figures/fig5_sequential_interference.png)

*Figure 3 ([PNG](experiments/phase7b_capacity_study/figures/fig5_sequential_interference.png) · [SVG](experiments/phase7b_capacity_study/figures/fig5_sequential_interference.svg)): Left — Retention of an initial set of 8 verified base facts as `+4` to `+56` additional facts are inserted sequentially (`C1`–`C3b`). Center — Conflicting overwrites using `OP_UPDATE` (`C4a`) vs. unflagged raw `OP_WRITE` (`C4b`), showing both new-value accuracy and stale-value intrusion. Right — Write-order age retention (`C6`, bin `0` = oldest, bin `7` = newest, `L = 1,024`). Raw data: [`exp_c_interference.csv`](experiments/phase7b_capacity_study/results/exp_c_interference.csv) (`3` seeds).*

### 4.1 Sequential Retention & Interference Conditions (3-Seed Means, `high_cap @7,600`)

| Condition | What Is Inserted After Base 8 Facts | Model | Base-8 @ `N=8` | @ `N=16` | @ `N=24` | @ `N=32` | @ `N=48` | @ `N=64` | Key Finding |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`C1_unrelated`** | Random unrelated keys & values | **`KHL-v3`** | `100.0%` | `100.0%` | `99.7%` | `98.9%` | `88.6%` | `74.3%` | Smooth gradual decay; **zero sudden collapse** |
| **`C1_unrelated`** | Random unrelated keys & values | `RoPE` | `90.8%` | `90.1%` | `90.4%` | `90.1%` | `89.6%` | `90.3%` | Flat across `N`, slightly depressed by episode buffer |
| **`C2_similar`** | Highest-cosine-similarity keys (`mean cos`) | **`KHL-v3`** | `99.7%` | `100.0%` | `99.6%` | `97.4%` | `87.5%` | `70.4%` | Only `-3.9 pp` vs. `C1` at `N=64`: **Kalman $P_t$ absorbs key similarity!** |
| **`C3a_ctx_overlap`** | Identical 4-token context prefix before each write | **`KHL-v3`** | `100.0%` | `100.0%` | `99.7%` | `97.6%` | `82.1%` | `58.3%` | `-16.0 pp` at `N=64` — shared local context correlates keys at layer 1 |
| **`C3b_val_overlap`** | Multiple distinct keys mapped to shared values | **`KHL-v3`** | `99.0%` | `97.1%` | `92.9%` | `87.8%` | `73.5%` | `60.6%` | `-13.7 pp` at `N=64` (`-11.1 pp` at `N=32`) — value-space crowding hits earlier |

### 4.2 Conflicting Overwrites (`C4`), Repeated Writes (`C5`), and Write-Order Retention (`C6`)
* **Conflicting Overwrites (`C4a` `OP_UPDATE` vs. `C4b` unflagged `OP_WRITE`):**
  * With explicit `OP_UPDATE` (`C4a`), `KHL-v3` **beats `RoPE` on updated-value recall from `N = 8` through `N = 24`** (`86.7% / 85.6% / 81.9% / 77.5%` vs. `RoPE`'s `74.7% / 74.7% / 74.4% / 74.2%`), while preserving `100.0%` of the non-overwritten base facts through `N = 24` (`96.1%` at `N = 32`, `82.2%` at `N = 48`). Above `N = 32`, stale-value intrusion rises gently (`13.3% → 25.3% → 26.4%`).
  * Without an update opcode (`C4b`, raw second `OP_WRITE` on the same key), **both** architectures struggle with roughly half stale intrusion (`KHL-v3`: `43.9%–47.5%` new / `45.3%–55.6%` stale; `RoPE`: `31.1%–42.8%` new / `35.8%–47.8%` stale) because training taught `OP_UPDATE`—not `OP_WRITE`—as the supersession signal.
* **Repeated Writes (`C5_repeated`, repeating 4 base facts `R = 1, 2, 4` times before adding `+16` unrelated facts):**
  * Repeating facts locks the repeated facts themselves at **`100.0%`** (`R=1: 100.0%`, `R=2: 100.0%`, `R=4: 100.0%`), at a mild `-6.9 pp` crowding cost to the 4 non-repeated base facts (`99.7% → 97.5% → 92.8%`) and `-8.6 pp` to the `+16` subsequent facts (`99.7% → 98.2% → 91.1%`). Repeating the same key consumes a small fraction of precision budget $P_t$, confirming smooth resource trade-off rather than overwrite destruction.
* **Flat Write-Order Retention in `KHL-v3` (`C6_age_N32` & `C6_age_N48` at `L = 1,024`, random insertion order):**
  * **`KHL-v3` (`N=32`):** Bin `0` (oldest) **`98.1%`** → Bin `3` `97.7%` → Bin `7` (newest) **`98.1%`** (`Δ = 0.0 pp`).
  * **`KHL-v3` (`N=48`):** Bin `0` (oldest) **`87.5%`** → Bin `4` `87.8%` → Bin `7` (newest) **`90.4%`** (`Δ = +2.9 pp`).
  * **`RoPE` (`N=48`):** Bin `0` (oldest) **`44.9%`** → Bin `7` (newest) **`82.4%`** (`37.5 pp` drop). **Important methodological caveat:** Because `C6` evaluates at `L = 1,024`, older write bins sit at larger token distances that exceed RoPE's `512`-token training gap; thus RoPE's `37.5`-point slope is **confounded with retrieval distance** and is **not** an isolated demonstration of age decay. By contrast, `KHL-v3` exhibits flat retention across both write order and distance simultaneously.

---

## 5. Experiment D & E — Retrieval Distance (`512` → `8,192` Tokens) & Fair RoPE Comparison

![Experiment D — Retrieval Accuracy vs Sequence Distance](experiments/phase7b_capacity_study/figures/fig3_capacity_vs_distance.png)

*Figure 4 ([PNG](experiments/phase7b_capacity_study/figures/fig3_capacity_vs_distance.png) · [SVG](experiments/phase7b_capacity_study/figures/fig3_capacity_vs_distance.svg)): Left — Retrieval accuracy across `512` to `8,192` tokens (`log₂` scale; shaded OOD region $> 1,024$ trained). Right — Full `7 × 5` heatmap of `KHL-v3 minus RoPE` accuracy advantage (percentage points; blue = KHL ahead, orange = RoPE ahead). Raw data: [`exp_d_distance_grid.csv`](experiments/phase7b_capacity_study/results/exp_d_distance_grid.csv) (`3` seeds).*

### 5.1 Full Distance × Capacity Grid (3-Seed Mean ± SD, `high_cap @7,600`)

| Seq. Len ($L$) | Model | State Memory | Query Latency (`N=16`) | `N=4` | `N=8` | `N=16` | `N=24` | `N=32` | `N=48` | `N=64` | `4p + 2u` (`dist_4p2u`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`512`** | **`KHL-v3`** | **`17 KB`** | **`134 µs`** | `100.0 ± 0.0` | `100.0 ± 0.0` | `100.0 ± 0.0` | `99.6 ± 0.4` | `97.7 ± 0.6` | `89.8 ± 1.4` | `75.0 ± 1.8` | `99.2 ± 0.0` |
| **`512`** | `RoPE` *(in-win)* | `512 KB` | `299 µs` | `100.0 ± 0.0` | `100.0 ± 0.0` | `100.0 ± 0.0` | `99.8 ± 0.2` | `99.9 ± 0.2` | **`99.9 ± 0.1`** | **`99.7 ± 0.3`** | `99.7 ± 0.5` |
| **`1,024`** | **`KHL-v3`** | **`17 KB`** | **`130 µs`** | **`100.0 ± 0.0`** | **`100.0 ± 0.0`** | **`100.0 ± 0.0`** | **`99.5 ± 0.1`** | **`97.7 ± 0.5`** | **`88.5 ± 1.0`** | **`75.0 ± 2.4`** | **`99.2 ± 0.8`** |
| **`1,024`** | `RoPE` | `1,024 KB` | `291 µs` | `82.8 ± 4.7` | `75.3 ± 3.2` | `69.2 ± 6.8` | `63.3 ± 6.7` | `61.9 ± 6.0` | `62.7 ± 7.2` | `67.6 ± 5.8` | `90.0 ± 0.8` |
| **`2,048`** | **`KHL-v3`** | **`17 KB`** | **`137 µs`** | **`100.0 ± 0.0`** | **`100.0 ± 0.0`** | **`99.9 ± 0.1`** | **`99.5 ± 0.1`** | **`97.2 ± 0.7`** | **`87.5 ± 1.5`** | **`72.1 ± 3.0`** | **`99.7 ± 0.5`** |
| **`2,048`** | `RoPE` | `2,048 KB` | `462 µs` | `40.0 ± 6.8` | `27.2 ± 3.5` | `17.6 ± 0.5` | `11.7 ± 1.9` | `8.3 ± 1.4` | `3.7 ± 0.5` | `2.2 ± 0.3` | `47.5 ± 2.2` |
| **`4,096`** | **`KHL-v3`** | **`17 KB`** | **`128 µs`** | **`100.0 ± 0.0`** | **`100.0 ± 0.0`** | **`99.9 ± 0.2`** | **`98.6 ± 0.7`** | **`95.6 ± 1.7`** | **`81.4 ± 2.5`** | **`65.9 ± 1.6`** | **`100.0 ± 0.0`** |
| **`4,096`** | `RoPE` | `4,096 KB` | `824 µs` | `0.6 ± 1.0` | `1.1 ± 0.5` | `0.4 ± 0.4` | `0.7 ± 0.4` | `0.3 ± 0.2` | `0.6 ± 0.2` | `0.6 ± 0.3` | `14.4 ± 4.8` |
| **`8,192`** | **`KHL-v3`** | **`17 KB`** | **`130 µs`** | **`99.0 ± 1.8`** | **`97.4 ± 2.4`** | **`95.6 ± 3.7`** | **`89.4 ± 5.7`** | **`81.2 ± 7.5`** | **`63.2 ± 10.1`** | **`46.3 ± 7.0`** | **`100.0 ± 0.0`** |
| **`8,192`** | `RoPE` | `8,192 KB` | `1,704 µs` | `1.0 ± 1.8` | `0.5 ± 0.9` | `1.6 ± 0.0` | `1.4 ± 0.3` | `0.4 ± 0.4` | `0.5 ± 0.7` | `0.6 ± 0.3` | `4.2 ± 4.8` |

![Memory, Latency & Pareto Efficiency Frontier](experiments/phase7b_capacity_study/figures/fig4_memory_vs_capacity.png)

*Figure 5 ([PNG](experiments/phase7b_capacity_study/figures/fig4_memory_vs_capacity.png) · [SVG](experiments/phase7b_capacity_study/figures/fig4_memory_vs_capacity.svg)): Left — Persistent state memory vs. sequence length (`log-log`: `17 KB` flat vs. `8,192 KB` at `8K` = `482×` smaller). Center — Measured single-query streaming latency (`~130 µs` flat vs. `1,704 µs` at `8K` = `13.1×` faster). Right — Memory-vs-accuracy Pareto frontier across Section 9 architectural variants at `N = 48, L = 1,024` (matched step `5,200`).*

### 5.2 Separating Distance From Capacity — Honest Trade-Off Summary
* **Where `RoPE` Wins:** Inside its training distance (`L = 512`) and at very high simultaneous fact density (`N = 48` and `N = 64`), `RoPE` leads `KHL-v3` by `+10.1 pp` (`99.9% vs. 89.8%`) and `+24.7 pp` (`99.7% vs. 75.0%`), because an explicit `O(L)` KV cache suffers zero fixed-matrix crowding inside its trained positional range—at the cost of **`30×` more state memory (`512 KB` vs. `17 KB`)** and **`2.2×` slower query latency**.
* **Where `KHL-v3` Wins:** Everywhere at `L ≥ 1,024` (`28` of `35` cells in the `7 × 5` grid, plus ties at `100%` on `L=512, N=4..16`). `KHL-v3`'s capacity is **nearly invariant from `L = 512` to `L = 2,048`** (`N=32`: `97.7% → 97.7% → 97.2%`; `N=64`: `75.0% → 75.0% → 72.1%`), exhibits only mild drift by **`L = 4,096`** (`N=16: 99.9%`, `N=32: 95.6%`, `N=64: 65.9%`), and still achieves **`99.0% / 95.6% / 81.2%`** (`N=4 / 16 / 32`) and **`100.0%` on `4p+2u` overwrites at `L = 8,192`**—using **`482×` less memory** and **`13.1×` less query latency** than `RoPE` (which is at chance `0.4%–1.6%`).
* **Architectural Asymmetry Documented Openly:** `RoPE` used unmodified rotary frequencies ($\theta = 10{,}000$) without post-hoc YaRN/NTK context-extension scaling, and both models trained with identical distractor gap `≤ 512`. Extending `RoPE`'s context via YaRN or longer-window training would shift its distance boundary outward, but can never eliminate its linear $O(L)$ KV memory and $O(L)$ query latency growth.

---

## 6. White-Box Failure Attribution (Probe F) & Section 9 Architectural Scaling (Exp G)

![White-Box Failure Attribution & Section 9 Architectural Scaling](experiments/phase7b_capacity_study/figures/fig6_failure_analysis_and_arch_scaling.png)

*Figure 6 ([PNG](experiments/phase7b_capacity_study/figures/fig6_failure_analysis_and_arch_scaling.png) · [SVG](experiments/phase7b_capacity_study/figures/fig6_failure_analysis_and_arch_scaling.svg)): Left — Immediate post-write recall (`93.0%` even at `N=64`) vs. final recall (`74.2%`) and cross-fact error (`25.5%`). Center — Relative readout shift from subsequent writes (`W_Intf = 0.791`) vs. distractor gap (`GapDec = 0.091`) with state effective rank `erank(S)`. Right — Section 9 single-variable scaling at matched step `5,200` (`L = 1,024`; `*` = 3-seed verified with 95% CI).*

### 6.1 White-Box Failure Attribution (`khl3_high_cap @7,600`, 3-Seed Mean)

| `N` | `L` | Immediate Write Recall | Final Recall | Write-on-Write Shift (`W_Intf`) | Distractor Gap Shift (`GapDec`) | State Rank `erank(S)` (max 16) | Precision Trace `tr(P)/d` | Key Rank `L0` | Mean `|cos|` `L0` | Margin (OK / Fail) |
| :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `512` | `100.0%` | `100.0%` | `0.400` | `0.311` | `3.64` | `0.84` | `3.52` | `0.241` | `+10.86 / —` |
| `16` | `512` | `99.8%` | `99.9%` | `0.676` | `0.180` | `7.34` | `0.73` | `8.74` | `0.239` | `+8.43 / —` |
| `32` | `512` | `99.4%` | `98.4%` | `0.784` | `0.142` | `8.35` | `0.66` | `10.77` | `0.240` | `+5.52 / -1.15` |
| `48` | `512` | `96.9%` | `89.2%` | `0.785` | `0.118` | `8.48` | `0.62` | `11.54` | `0.241` | `+3.85 / -1.46` |
| `64` | `512` | **`93.0%`** | **`74.2%`** | **`0.791`** | **`0.091`** | **`8.41`** | **`0.59`** | `11.94` | `0.241` | `+2.96 / -1.79` |
| `64` | `2048` | **`92.7%`** | **`72.6%`** | **`0.787`** | **`0.255`** | **`8.44`** | **`0.59`** | `11.95` | `0.241` | `+3.03 / -1.80` |

**Causal Diagnosis (Eliminating Competing Hypotheses):**
1. **Not a Writing Failure:** Immediately after each fact is written (before later writes arrive), readout accuracy is still **`93.0%`** even at `N = 64` (and `99.4%` at `N = 32`).
2. **Not Primarily Distractor Forgetting:** At `N = 64, L = 512`, readout perturbation caused by subsequent writes (`W_Intf = 0.791`) is **`8.7×` larger** than perturbation during the entire distractor gap (`GapDec = 0.091`)—and remains **`3.1×` larger** even at `L = 2,048` (`0.787` vs. `0.255`). Only out at `L = 8,192` does cumulative filler decay begin to add meaningfully (`75.0% → 46.3%` at `N=64`).
3. **Dominant Cause — Fixed-Rank Matrix Crowding + Gratuitous Householder Churn:** Inside each `16×16` head state $S_t$, effective rank saturates at **`erank(S) ≈ 8.4 / 16`** starting around `N = 32–48` while precision trace `tr(P)/d` compresses from `0.84 → 0.59` under Welch-bound key overlap (`|cos| ≈ 0.241`). Simultaneously, default `b_g4 = 0.0` leaves write-time Householder reflection $\tau_w \approx 0.53$, injecting unnecessary rotation/reflection disturbance on non-swap writes.

### 6.2 Section 9 Single-Variable Architectural Capacity Sweep (`Exp G`, Matched Step `5,200`, `L = 1,024`)
Every variant below trained under the exact same `high_cap` schedule up to step `5,200` (`3.40M` tokens, `--lr-total 7600`, **note:** step `5,200` is *before* `N = 49..64` enters training, so `N ≥ 64` is zero-shot extrapolation!). Transparent sample sizes: `khl3_high_cap` base and `arch_low_tau` are **3-seed verified (`n=3`)**; the other 7 single-variable exploratory screens are **`n=1`** (Seed 1). Raw data: [`exp_g_arch_scaling.csv`](experiments/phase7b_capacity_study/results/exp_g_arch_scaling.csv) & [`exp_f_failure_probe.csv`](experiments/phase7b_capacity_study/results/exp_f_failure_probe.csv).

| Variant (`step 5,200`) | Variable Changed | `n` | Params | State (`KB`) | `N=16` | `N=32` | `N=48` | `N=64` *(0-shot)* | `N=96` | `N=128` | Probe `erank(S)` | Probe `W_Intf` / `GapDec` | Probe `τ_w` |
| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch_d8_H8` | `d=8, H=8` (fixed `D=64`, ½ matrix area) | `1` | `128,342` | `9 KB` | `96.9%` | `67.5%` | `42.9%` | `30.6%` | `17.8%` | `13.6%` | `3.94` | `0.923 / 0.134` | `0.578` |
| **`khl3_high_cap` (base)** | Reference (`D=64, H=4, d=16, L=2`) | **`3`** | `126,254` | `17 KB` | `99.8 ± 0.0` | `92.7 ± 1.2` | `75.1 ± 1.4` | `55.4 ± 2.8` | `34.7 ± 1.7` | — | `7.86` | `0.858 / 0.117` | `0.548` |
| `arch_stagger` | Staggered `b_g3` decay init (`1.5→6.0`) | `1` | `126,254` | `17 KB` | `99.8%` | `92.5%` | `73.3%` | `52.0%` | `30.3%` | `23.0%` | `6.90` | `1.006 / 0.368` | `0.589` |
| `arch_high_ret` | Higher retention `b_g3 = 4.5` | `1` | `126,254` | `17 KB` | `100.0%` | `90.7%` | `69.2%` | `51.9%` | `31.5%` | `22.9%` | `7.42` | `0.839 / 0.108` | `0.542` |
| **`arch_low_tau`** ★ | **Householder init `b_g4 = -2.0` (0 params!)** | **`3`** | **`126,254`** | **`17 KB`** | **`100.0 ± 0.0`** | **`98.4 ± 0.1`** | **`89.5 ± 0.9`** | **`76.4 ± 1.9`** | **`48.3 ± 2.6`** | **`32.6 ± 2.6`** | **`9.15`** | **`0.676 / 0.008`** | **`0.102`** |
| `arch_L4_d16_H4` | Depth doubled (`L=2 → 4`, fixed `D=64`) | `1` | `218,904` | `34 KB` | `100.0%` | `92.7%` | `72.7%` | `55.3%` | `33.3%` | `23.4%` | `7.79` | `0.776 / 0.043` | `0.758` |
| `arch_d32_H2` | `d=32, H=2` (fixed `D=64`, 2× matrix area) | `1` | `125,210` | `33 KB` | `100.0%` | `99.1%` | `90.2%` | `75.4%` | `48.1%` | `32.3%` | `11.88` | `0.867 / 0.099` | `0.690` |
| `arch_d16_H8` | Heads+width doubled (`D=128, H=8, d=16`) | `1` | `338,262` | `34 KB` | `100.0%` | `98.6%` | `92.2%` | `83.2%` | `53.6%` | `37.3%` | `7.76` | `1.014 / 0.122` | `0.603` |
| **`arch_d32_H4`** | **Width+head doubled (`D=128, H=4, d=32`)** | `1` | `334,126` | **`66 KB`** | **`100.0%`** | **`99.8%`** | **`98.4%`** | **`91.3%`** | **`65.5%`** | **`44.6%`** | **`13.48`** | `0.917 / 0.046` | `0.774` |

**Individual seeds for 3-seed verified `arch_low_tau` (`17 KB`, step `5,200`, `L=1,024`):**
* `N=16`: `100.00 / 100.00 / 100.00%` (`100.00 ± 0.00%`, 95% CI `±0.00`)
* `N=32`: `98.33 / 98.54 / 98.33%` (`98.40 ± 0.12%`, 95% CI `±0.30`)
* `N=48`: `88.47 / 90.07 / 90.00%` (`89.51 ± 0.90%`, 95% CI `±2.25`)
* `N=64`: `75.05 / 78.59 / 75.47%` (`76.37 ± 1.93%`, 95% CI `±4.80`) — **beats `khl3_high_cap @5,200` (`55.4%`) by `+21.0 pp` across `3/3` seeds and already surpasses `khl3_high_cap @7,600` (`74.5%`) in 32% fewer steps!**
* `N=96`: `45.45 / 50.49 / 48.82%` (`48.25 ± 2.57%`, 95% CI `±6.38`)

### 6.3 Exploratory Architectural Trends (`n=1`) & 3-Seed `low_tau` Discovery (`n=3`)
1. **Exploratory Screen (`n=1`) — Per-Layer State Area $H d^2$ Tracks Capacity (`30.6% → 55.4% → 75.4% → 83.2% → 91.3%` at `N=64`):** Across single-seed screens, halving $H d^2$ (`d8_H8`, `9 KB`) dropped `N=64` accuracy from `55.4% → 30.6%`; doubling $H d^2$ at **fixed `D=64`** (`d32_H2`, `33 KB`, *fewer* parameters than base) jumped to `75.4%`; doubling heads + width (`d16_H8`, `34 KB`) jumped to `83.2%`; quadrupling $H d^2$ (`d32_H4`, `66 KB`) reached **`98.4%` at `N = 48`** and **`91.3%` at `N = 64`** (`N_eff = 62.3` at `N = 96`) zero-shot above `N=48`. Because these 7 width/depth variants are `n=1` screens, they represent strong exploratory evidence rather than multi-seed-confirmed scaling laws.
2. **Exploratory Screen (`n=1`) — Depth Alone (`L=4`, `34 KB`) Gave Zero Gain (`55.3%` vs. `55.4%`):** At identical `34 KB` state memory, spending kilobytes on **depth** (`L=4, D=64`) yielded zero gain over `L=2`, whereas spending the same `33–34 KB` on **width/head size** (`d32_H2`: `75.4%`, `d16_H8`: `83.2%`) added `+20` to `+28 pp`, suggesting that stacking layers behind the same `D=64, d=16` key bottleneck does not widen the associative channel.
3. **3-Seed Verified Discovery (`n=3`) — Householder Initialization (`b_g4 = -2.0`) Unlocks `+21.0 pp` at Zero Cost:** Neither staggered retention (`arch_stagger`, `n=1`: `52.0%`) nor high retention (`arch_high_ret`, `n=1`: `51.9%`) improved crowded capacity—`stagger` slightly increased `GapDec` (`0.117 → 0.368`) because its fast-decay head forgets filler faster. By contrast, lowering the Householder reflection bias `b_g4 = 0.0 → -2.0` (`arch_low_tau`, **`n=3` seeds**) reproducibly unlocked **`+21.0 pp` at `N=64` (`55.4 ± 2.8% → 76.4 ± 1.9%`, 3/3 seeds)** with zero parameter or memory cost. The intervention effect is firmly established across all three seeds; Probe F provides supporting evidence for a plausible mechanism—reduced write-time Householder activity (`tau_w: 0.548 → 0.102`), `14.6×` lower filler drift (`GapDec: 0.117 → 0.008`), lower write-on-write shift (`W_Intf: 0.858 → 0.676`), and higher state effective rank (`erank(S): 7.86 → 9.15`)—which now merits targeted ablation and permutation-tracking verification.

---

## 7. Direct Answers to All 7 Research Questions (Section 11)

1. **What is KHL-v3's demonstrated reliable memory capacity under the tested conditions?**  
   For untouched `KHL-v3 (d=16, 17 KB, 126K params)` trained on `high_cap (7.68M tokens)` and evaluated on 100% held-out `(key, val)` combinations, **maximum demonstrated reliable capacity ($\ge 98\%$ exact recall) is `N = 32` simultaneous independent facts** (`98.00 ± 0.78%` at `L=512`; `98.12 ± 0.69%` at `L=1,024`; `97.2 ± 0.7%` at `L=2,048`), with **`100.0%` / `99.95%` / `99.65%`** across `N = 4, 8, 16, 24`. **Separately, the tested failure boundary ($< 50\%$ exact recall) occurs at `N = 96`** (`48.63 ± 2.29%`), with effective stored facts plateauing smoothly around $N_{\text{eff}} \approx 47.4$ at `N = 64` (`45.9` at `N = 96`, `43.0` at `N = 128`). We explicitly do **not** claim `N = 32` or $N_{\text{eff}} \approx 47$ as a universal theoretical ceiling: our own Section 9 `arch_low_tau` result (`17 KB`, step `5,200`) already exceeded base step `7,600` at `N = 32, 48, 64` without changing the state size, proving optimization/initialization still left capacity on the table.

2. **At what point does measurable interference begin?**  
   Tiny non-zero cross-fact interference first appears at **`N = 24`** (`0.31%` cross-fact error, `99.65%` accuracy) and `N = 32` (`1.54%` cross-fact error, `98.12%` accuracy). **Measurable degradation onset occurs at `N = 48`**, where accuracy drops below `90%` (`88.19 ± 0.84%`) and cross-fact confusion jumps `6.9×` to `10.66%`. Under sequential insertion (`Exp C`), interference is **strictly gradual** (`100.0% → 98.9% → 88.6% → 74.3%`) with zero cliff or catastrophic collapse, and is strongest when facts share values (`C3b`: onset by `N = 16–24`, `92.9%`) or identical local prefixes (`C3a`: `82.1%` at `N = 48`) rather than merely similar keys (`C2`: `87.5%` at `N = 48`).

3. **Does training significantly increase effective memory capacity?**  
   **Yes—both curriculum density and training duration substantially expand usable capacity on the fixed `17 KB` architecture.** Separating the two factors:
   * **Matched-step curriculum control (step `5,200`, `L=512`):** Switching from `low_cap (2..12p)` to `high_cap (2..48p)` jumped `N = 64` accuracy from **`16.5% → 57.0%`** ($N_{\text{eff}}$ `9.7 → 36.1`, **`3.72×`**) and `N = 32` from `44.2% → 93.8%` (`+49.6 pp`), even before seeing `N > 48` during training.
   * **Extended training (`5,200 → 7,600` steps, `high_cap`):** Further raised `N = 64` from `57.0% → 74.2%` (`+17.2 pp`), giving a combined full-run peak $N_{\text{eff}}$ increase from `14.9 → 47.4` (`3.18×`).
   * White-box probing shows these gains track **higher state-matrix rank utilisation (`erank(S) 5.07 → 8.35`)** and **interference suppression (`W_Intf 1.37 → 0.78`, `τ_w 1.00 → 0.53`)**, rather than making key embeddings more orthogonal.

4. **Is capacity limited primarily by fixed state dimensions, learned representations, update mechanism, or retrieval process?**  
   **Primarily by a coupled interaction between (a) fixed per-layer state matrix area $H d^2$ (causing write-on-write crowding once `erank(S)` saturates) and (b) the update mechanism's Householder reflection dynamics (`b_g4`).** Probe F rules out writing failure (`93.0%` immediate post-write recall at `N = 64`), retrieval syntax failure (`0.00%` non-value errors), and key-representation collapse (`k_er0 ≈ 11/16`, near Welch-bound optimality at init). Section 9 supports both primary levers: exploratory single-seed screens across $H d^2$ (`9 KB → 66 KB`) scaled `N = 64` accuracy monotonically from `30.6% → 91.3%`, while the 3-seed `b_g4 = -2.0` initialization intervention added **`+21.0 pp`** at `N = 64` inside fixed `17 KB` state.

5. **How does capacity change as retrieval distance increases?**  
   For `KHL-v3`, capacity is **essentially decoupled from distance up to `2,048` tokens** (`N = 32`: `97.7% → 97.7% → 97.2%`; `N = 64`: `75.0% → 75.0% → 72.1%`), degrades modestly at **`4,096` tokens** (`N = 16: 99.9%`, `N = 32: 95.6%`, `N = 64: 65.9%`), and shows gradual multiplicative interaction between distance and load at **`8,192` tokens** (`N = 4: 99.0%`, `N = 16: 95.6%`, `N = 32: 81.2%`, `N = 64: 46.3%`, while `4p+2u` overwrites stay **`100.0%`**). For vanilla `RoPE` (without YaRN/NTK rescaling), capacity drops abruptly once distance exceeds the `512`-token training gap (`61–85%` at `1K`, `2–40%` at `2K`, `0.3–1.6%` at `4K–8K`).

6. **How does KHL's memory efficiency compare with RoPE at equivalent retrieval accuracy?**  
   * At **`L = 512`, `N = 4..32` (`98%–100%` equivalent accuracy):** `KHL-v3` uses **`17 KB` vs. `512 KB`** (**`30×` less memory**) and runs **`2.2×` faster** (`134 µs` vs. `299 µs`).
   * At **`L = 512`, `N = 64` (`>99%` accuracy):** `17 KB` `KHL-v3` does **not** match `RoPE`'s `99.6%` (`74.5%` for `17 KB` base); scaling to `66 KB` (`arch_d32_H4`, still **`7.8×` smaller than RoPE's `512 KB`**) already reached `91.3%` zero-shot at step `5,200` (single-seed screen).
   * At **`L ≥ 1,024` (`1K` to `8K`):** Vanilla `RoPE` cannot match `KHL-v3`'s accuracy at any tested load `N = 4..64`; at `L = 8,192`, `KHL-v3` achieves `95.6%` (`N=16`) and `100.0%` (`4p+2u`) in **`17 KB` vs. `8,192 KB` (`482×` smaller)** and **`130 µs` vs. `1,704 µs` (`13.1×` faster)**.

7. **What is the next scientifically justified experiment?**  
   **A strictly controlled 3-seed validation of `low_tau` (`b_g4 = -2.0`) vs. default (`b_g4 = 0.0`) under identical training windows, optimizer schedules, and evaluation episodes across four axes:**
   1. **Full `7,600`-step `high_cap` saturation (`17 KB`, 3 seeds):** Evaluate at `N = 16, 32, 48, 64, 96, 128` and `L = 512..8,192` to isolate the full-horizon initialization gain cleanly against default `khl3_high_cap @7,600`.
   2. **Non-abelian $S_5$ Shell Game / live permutation tracking (3 seeds):** Verify whether lowering initial reflection activity compromises genuine swap tracking (and test split-head `b_g4` init if a trade-off appears).
   3. **1M real-book language modelling (Same-Data & Same-Time, 3 seeds):** Check whether `b_g4 = -2.0` helps, ties, or hurts real prose perplexity.
   4. **`66 KB` wider configuration (`d32_H4`) with `low_tau` vs. default:** Test whether the width and initialization gains compound.  
   **Policy:** Keep the currently frozen 10M recipe (`KHL-v3 d=16` + staggered decay init + dense curriculum) completely unchanged until all four validation gates pass.

---

## 8. Limitations & Open Questions

* **Exploratory Section 9 Variants (`n = 1`):** While all principal experiments (`Exp A–E`, `Probe F`, and our headline `arch_low_tau` discovery) are fully **3-seed verified**, the remaining 7 Section 9 architectural variants (`d8_H8`, `d32_H2`, `d16_H8`, `d32_H4`, `L4`, `stagger`, `high_ret`) were run on 1 seed at step `5,200` as controlled single-variable screens. Their directional trends (`30.6% → 91.3%`) far exceed observed seed noise (`σ ≈ 1–3%`), but exact numbers for those 7 variants should be treated as single-seed estimates.
* **RoPE Positional Extrapolation:** `RoPE` was evaluated in its standard clean-room formulation matching the training horizon (`gap ≤ 512`), without YaRN/NTK inference-time rescaling.
* **Unresolved Questions:** (1) How high does `arch_low_tau` (`17 KB`) or `arch_d32_H4 + low_tau` (`66 KB`) climb when trained the full `7,600` steps (including `N = 49..64`)? (2) Does `b_g4 = -2.0` preserve `100%` $S_5$ permutation tracking, or does a **split-init** (half heads `b_g4 = -2.0` for low-interference associative storage, half heads `b_g4 = 0.0` for non-abelian swaps) achieve both simultaneously?

---

## 9. Complete Reproducible Deliverables

All source code, configurations, logs, machine-readable outputs, and figures live under [`debby/experiments/phase7b_capacity_study/`](experiments/phase7b_capacity_study/):

* **C++20 / C11 Source & Plotting Code:**
  * [`include/cap_common.hpp`](experiments/phase7b_capacity_study/include/cap_common.hpp) — `128×64` held-out generator, exact streaming `KHL-v3` & `RoPE` evaluators, self-test assertions, checkpoint I/O.
  * [`src/train_cap.cpp`](experiments/phase7b_capacity_study/src/train_cap.cpp) — Deterministic multi-stage trainer (`low_cap` / `high_cap`, resume, `--init uniform|stagger|high_ret|low_tau`).
  * [`src/eval_cap.cpp`](experiments/phase7b_capacity_study/src/eval_cap.cpp) — Evaluators for Experiments A, B, C (`C1`–`C6`), D (`512..8,192`), E, and G.
  * [`src/probe_cap.cpp`](experiments/phase7b_capacity_study/src/probe_cap.cpp) — White-box internal failure attribution probe (`erank(S)`, `tr(P)/d`, `W_Intf`, `GapDec`, key geometry, gate statistics).
  * [`scripts/analyze_and_plot.py`](experiments/phase7b_capacity_study/scripts/analyze_and_plot.py) · [`Makefile`](experiments/phase7b_capacity_study/Makefile)
* **Machine-Readable Data & Configs (`2,270` evaluation rows + `22` run configs):**
  * [`results/exp_a_saturation.csv`](experiments/phase7b_capacity_study/results/exp_a_saturation.csv) (`276` rows)
  * [`results/exp_b_training_curve.csv`](experiments/phase7b_capacity_study/results/exp_b_training_curve.csv) (`720` rows)
  * [`results/exp_c_interference.csv`](experiments/phase7b_capacity_study/results/exp_c_interference.csv) (`390` rows)
  * [`results/exp_d_distance_grid.csv`](experiments/phase7b_capacity_study/results/exp_d_distance_grid.csv) (`240` rows)
  * [`results/exp_f_failure_probe.csv`](experiments/phase7b_capacity_study/results/exp_f_failure_probe.csv) (`364` rows)
  * [`results/exp_g_arch_scaling.csv`](experiments/phase7b_capacity_study/results/exp_g_arch_scaling.csv) (`280` rows)
  * [`results/summary_stats.json`](experiments/phase7b_capacity_study/results/summary_stats.json) · [`results/meta/`](experiments/phase7b_capacity_study/results/meta/) (`22` JSON run manifests)
* **Publication Figures (`SVG` vector + `2× PNG`):**
  * [`fig1_capacity_saturation_curve`](experiments/phase7b_capacity_study/figures/fig1_capacity_saturation_curve.png) ([SVG](experiments/phase7b_capacity_study/figures/fig1_capacity_saturation_curve.svg))
  * [`fig2_training_vs_capacity`](experiments/phase7b_capacity_study/figures/fig2_training_vs_capacity.png) ([SVG](experiments/phase7b_capacity_study/figures/fig2_training_vs_capacity.svg))
  * [`fig3_capacity_vs_distance`](experiments/phase7b_capacity_study/figures/fig3_capacity_vs_distance.png) ([SVG](experiments/phase7b_capacity_study/figures/fig3_capacity_vs_distance.svg))
  * [`fig4_memory_vs_capacity`](experiments/phase7b_capacity_study/figures/fig4_memory_vs_capacity.png) ([SVG](experiments/phase7b_capacity_study/figures/fig4_memory_vs_capacity.svg))
  * [`fig5_sequential_interference`](experiments/phase7b_capacity_study/figures/fig5_sequential_interference.png) ([SVG](experiments/phase7b_capacity_study/figures/fig5_sequential_interference.svg))
  * [`fig6_failure_analysis_and_arch_scaling`](experiments/phase7b_capacity_study/figures/fig6_failure_analysis_and_arch_scaling.png) ([SVG](experiments/phase7b_capacity_study/figures/fig6_failure_analysis_and_arch_scaling.svg))
