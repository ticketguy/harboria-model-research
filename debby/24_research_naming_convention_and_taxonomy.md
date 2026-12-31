# Doc 24 — Research Naming Convention & Canonical Architecture Taxonomy (`v1.0`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **ACTIVE STANDARD** — Adopted across all Debby reports (`Doc 23+`, `Doc 15`, `Doc 20`, `Doc 25`, `Doc 26`) and future experiments.  
> **Scope:** Establishes mathematics-first canonical names for Harboria Labs / Debby research candidates (`FFN replacements`, `normalization/geometry operators`, `consolidated block architectures`, and `optimizer rules`), while preserving **100% traceability** to historical experiment identifiers (`F1–F11`, `N0–N4`, `B1–B4`, `P0–P7`).  
> **Attribution Rule:** External literature baselines (`SwiGLU`, `RMSNorm`, `DyT`, `RoPE`) are explicitly marked as external. `Givens-CRF` is strictly credited to **Sloane** (`External Anchor B`). All other `KHL`-native operators documented here belong to **Debby's** line.

---

## 1. Why We Are Retiring `F1, F2, F3` as Architecture Names

Labels like `F1`, `F2`, `F3`, `N2`, `B4`, and `P4` are **experiment-slot identifiers**, not architectural identities. They tell a reader the order in which a benchmark was registered — not what mathematical operator runs, what computational responsibility it performs, or how it relates to `KHL`.

Just as **`KHL` (Kalman-Hopfield-Laplace)** immediately communicates its three mathematical pillars, every Harboria Labs research contribution should follow one core rule:

> **The mathematics comes first. The name must express what the mechanism actually computes.**

### What This Standard Does NOT Change
- **Zero discarded research:** All historical CSVs, logs, C enum identifiers, CLI flags, and reports (`Docs 01–22`) remain untouched so every published number stays 100% reproducible.
- **No premature promotion:** Giving a candidate a proper mathematical name does **not** make it a proven replacement. Validation status (`Validated`, `Promising / Not Efficiency-Proven`, `Diagnostic / Exploratory`, or `Rejected — Honest Negative`) is recorded explicitly beside every name.

---

## 2. The 4-Level Research Naming Hierarchy

Every table entry, figure label, and experiment record must separate **identity**, **version**, **configuration**, and **run ID**:

```text
<Architecture Name / Acronym>  v<Major>  (<Key Structural Config>)  [Exp: <Experiment ID>]
```

| Level | Purpose | Examples |
| :--- | :--- | :--- |
| **1. Architecture Name** | Mathematical identity of the operator (acronym **only** if earned & concise) | `State-Gated Bilinear (SGB)`, `Rational Soft-L1 Normalization (RSLN)`, `Sweldens Lifting Wavelet Shrinkage` |
| **2. Version** | Distinct mathematical revision to equations/coupling (not mere width changes) | `v1` (initial tested formulation), `v2` (e.g., future `RSLN`-normed revision) |
| **3. Configuration** | Dimensions, width/budget, sparsity, head count, or scale tier | `(B=8, r=16, half-width)`, `(M=191, K=16, half-width)`, `(14 scalar params, 3L)` |
| **4. Experiment ID** | Unique run key tying back to CSVs, logs, seeds, and legacy code flags | `[Exp: p7d_s1b_f2_50_s4]`, `[Exp: p8n_N2_s3]`, `[Exp: p8g_candB_s7]` |

**Concrete migration examples:**
- Instead of bare `F2@50` → **`SGB v1 (B=8, r=16, half-width)`** `[legacy: f2_state_gated_bilinear@50]`
- Instead of bare `F1@50` → **`SCAD v1 (M=191, K=16, half-width)`** `[legacy: f1_sparse_hopfield@50]`
- Instead of bare `N2` → **`RSLN v1 (2 scalars/site, g=1, c=-2)`** `[legacy: N2_rational_soft]`
- Instead of bare `B1 lean` → **`DQ-KHL v1 (lean, d_mem=16, zero-FFN)`** `[legacy: b1_consolidated_lean]`
- Instead of bare `P4` → **`Geo-AdamW v1 (3× LR, 0 WD on gates/poles/norms)`** `[legacy: P4_geo_adamw_3x_wd0]`

---

## 3. Acronym Policy (Earned Only — Never Forced)

An acronym is assigned **only** when all three criteria hold:
1. The formulation has a crisp, distinct mathematical identity.
2. The mechanism is recurring in active reports, code, or design roadmaps (either validated, finalist, or foundational building block).
3. The acronym reads cleanly and faithfully maps to the operator's exact math.

Candidates that are **honest negatives**, **early exploratory probes**, or **one-off screens** keep **clean descriptive mathematical names without forced acronyms**.

---

## 4. KHL-Native Nonlinear Computation Candidates (Former `F1–F11` + Anchors)

All exact formulas below are verified directly against [`debby/experiments/phase7d_ffn_research/include/p7d_ffn.h`](experiments/phase7d_ffn_research/include/p7d_ffn.h) and [`src/p7d_ffn_kernels.c`](experiments/phase7d_ffn_research/src/p7d_ffn_kernels.c).

### 4.1 External & Reference Anchors

| Legacy ID | Canonical Name | Origin / Attribution | Mathematical Principle & 1M Config (`D=128, H=8`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `swiglu` (`Anchor A`) | **`SwiGLU`** *(Gated Linear Unit)* | External literature baseline (Shazeer, 2020) | $W_2(\operatorname{SiLU}(W_1 x) \odot W_3 x)$; `D_ff=256` (`100%`, `98,304` FFN p/L) / `D_ff=128` (`50%`, `49,152` p/L) | **Reference Baseline** (`133.56 PPL@100`, `143.41@50`) |
| `sloane_givens_crf` (`Anchor B`) | **`Givens-CRF`** *(2-Layer Givens + Top-k tanh Dictionary)* | **External Anchor B — strictly credited to Sloane** | 2-layer planar Givens orthogonal mixing + sparse top-$k$ `tanh`-gated dictionary; `E=380, k=64` (`98,172` FFN p/L) | **External Anchor** (`147.83 PPL` Stage 1B) |

### 4.2 Debby Native Nonlinear Computation Taxonomy (5-Point Justifications)

#### 1. **`SCAD`** — Sparse Competitive Associative Dictionary *(legacy: `f1_sparse_hopfield` / `F1`)*
- **Mathematical Principle:** Top-$K$ competitive sparse coding over learned key/value atoms with squared-ReLU soft-boundary weighting: $y = s \odot \sum_{i \in \operatorname{TopK}(Kx + b_k)} \operatorname{ReLU}(k_i^\top x + b_{k,i})^2 v_i$.
- **Computational Responsibility:** Selective nonlinear feature recall and sparse content-addressed value lookup (high memory/recall efficiency, reduced active weight traffic).
- **Distinctiveness vs Other Candidates:** Unlike dense `SwiGLU`, only $K$ of $M$ dictionary slots activate per token (`M=382, K=32` at `100%`; `M=191, K=16` at `50%`). Unlike `Sloane Givens-CRF`, omits the Givens rotation preprocessor and uses squared-ReLU competition instead of `tanh`. Unlike `PKAH`, uses flat exact keys rather than factored 2D product keys.
- **Name Accuracy:** Accurately describes the exact operator (`Sparse` top-$K$, `Competitive` winner-take-most $\operatorname{ReLU}^2$, `Associative Dictionary` $K, V$). Note: the legacy label "Hopfield" was slightly loose because this is a single-step feed-forward lookup without iterative energy relaxation; `SCAD` is mathematically sharper.
- **Acronym Decision:** **Earned (`SCAD`)** — Stage 1B finalist, recurring efficiency/recall anchor (`-13.6%` params, `-25.3%` FFN FLOPs, `-19.8%` active BW at half-width, strong Passcode/C3b recall), **explicitly NOT yet a full-SwiGLU Books PPL replacement** (`146.60` vs `133.56 PPL`).

#### 2. **`SGB`** — State-Gated Bilinear *(legacy: `f2_state_gated_bilinear` / `F2`)*
- **Mathematical Principle:** Low-rank gated-bilinear expert bank whose soft mixture weights $g = \operatorname{softmax}(W_{rx} x + W_{rs} s_t + b_r)$ are conditioned directly on the **live KHL recurrent state summary** $s_t = [\operatorname{tr}(P_t)/d,\; \|S_t\|_F/\sqrt{d},\; \|o_t\|_2/\sqrt{d}] \in \mathbb{R}^{3H}$, computing $y = \sum_{b=1}^{B} g_b \, U_b \big(\operatorname{SiLU}(G_b x) \odot (V_b x)\big)$ (with end-to-end BPTT gradients into $(S_t, P_t, o_t)$).
- **Computational Responsibility:** Context- and memory-state-conditioned multiplicative feature composition.
- **Distinctiveness vs Other Candidates:** The **only** candidate in Wave 1A/1B with explicit two-way gradient coupling to KHL's live Kalman covariance trace, memory norm, and readout norm.
- **Name Accuracy:** Literally states the three pillars: `State-Gated` (routed by $s_t$ and $x$), `Bilinear` (elementwise product of $V_b x$ and $G_b x$).
- **Acronym Decision:** **Earned (`SGB`)** — Stage 1B Books quality leader (`133.01` vs `133.56` `SwiGLU@100` at `+0.34%` params) and candidate in the Pre-Registered 10M Gate (`SGB@100`). Half-width `SGB@50` (`142.89` vs `143.41` `SwiGLU@50`) is **not** an efficiency-proven replacement for `SwiGLU@100`.

#### 3. **`LISTA-Clean`** — Proximal Sparse Coding Cleanup *(legacy: `f3_lista_cleanup` / `F3`)*
- **Mathematical Principle:** 2-step unrolled Learned Iterative Shrinkage-Thresholding Algorithm (LISTA) solving $\min_z \frac{1}{2}\|x - W_{\text{dec}} z\|_2^2 + \lambda\|z\|_1$ via smooth $C^\infty$ soft-thresholding shrinkage $S_\theta(u) = \frac{1}{\beta}(\operatorname{softplus}(\beta(u-\theta)) - \operatorname{softplus}(\beta(-u-\theta)))$ with learned thresholds $\theta_1, \theta_2$ and step sizes $\eta$.
- **Computational Responsibility:** Iterative denoising and sparse basis decomposition (recovering clean latent features from superposed representations).
- **Distinctiveness vs Other Candidates:** Uses iterative proximal descent with shared decoder synthesis rather than single-pass gating (`SwiGLU`, `SGB`) or hard top-$K$ competition (`SCAD`).
- **Name Accuracy:** Directly names the optimization algorithm (`LISTA`) and its functional role (`Clean` / sparse coding cleanup).
- **Acronym Decision:** **Earned (`LISTA-Clean`)** — uses the established mathematical abbreviation `LISTA`. Status: **Too slow on CPU** (`1,739 tok/s`, `66.1%` FFN wall time in Stage 1A; `154.39 PPL`).

#### 4. **`PKAH`** — Product-Key Associative Hybrid *(legacy: `f4_product_key_hybrid` / `F4`)*
- **Mathematical Principle:** Factored 2D Product-Key attention lookup ($m \times m$ virtual slots from two $d_k$-dim sub-keys, selecting top-$r$ per axis $\to r^2$ candidates $\to$ top-$k$ composite values) summed in parallel with a compact dense `SwiGLU` residual core (`D_core=82` at 1M, `~32%` of dense FFN FLOPs).
- **Computational Responsibility:** Sub-linear associative capacity expansion for rare/factual lookup paired with a lean dense nonlinear core for smooth feature mixing.
- **Distinctiveness vs Other Candidates:** The only hybrid separating dense feature composition from factored $O(\sqrt{M})$ sparse retrieval; directly motivates the **cold-slab storage-native** design hypothesis in [Doc 21](21_lila_asi_storage_native_codesign.md) and [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md).
- **Name Accuracy:** Exact match (`Product-Key`, `Associative`, `Hybrid`).
- **Acronym Decision:** **Earned (`PKAH`)** — fastest CPU Stage 1A candidate (`4,124 tok/s`, `20.6%` FFN time) and core storage-native architectural reference, though Books PPL lagged (`147.36` at 1M).

#### 5. **Polar Householder Cascade** *(legacy: `f5_polar_householder` / `F5`)*
- **Mathematical Principle:** Cascade of $R=4$ input-conditioned orthogonal Householder reflections $H_r(x) = I - 2\frac{u_r(x) u_r(x)^\top}{\|u_r(x)\|_2^2}$ followed by a learned diagonal stretch and output projection $W_{\text{out}}$.
- **Computational Responsibility:** Norm-preserving dynamic coordinate rotation + anisotropic scaling (polar-like decomposition).
- **Distinctiveness vs Other Candidates:** Acts in $O(D)$ state space via orthogonal group reflections rather than expanding into width $M > D$.
- **Name Accuracy:** Exact description of the matrix factorization structure.
- **Acronym Decision:** **No acronym forced** (screened in Stage 1A at `144.80 PPL`, `3,812 tok/s`; not advancing as primary branch).

#### 6. **Sweldens Lifting Wavelet Shrinkage** *(legacy: `f6_wavelet_shrink` / `F6`)*
- **Mathematical Principle:** 3-scale invertible Sweldens lifting wavelet transform (predict/update butterflies on `D_w=384` channels) with smooth $C^\infty$ soft-threshold shrinkage across detail subbands, followed by inverse lifting reconstruction.
- **Computational Responsibility:** Multi-resolution frequency/scale separation and detail denoising.
- **Distinctiveness vs Other Candidates:** Only multi-scale lifting-scheme operator in the suite; preserves invertibility prior to shrinkage.
- **Name Accuracy:** Credits Sweldens' exact lifting-scheme formulation.
- **Acronym Decision:** **No acronym forced** (honest negative in Stage 1A: `163.86 PPL`, `2,542 tok/s`).

#### 7. **Walsh-Hadamard Padé Spectral Filter** *(legacy: `f7_pade_spectral` / `F7`)*
- **Mathematical Principle:** Fast orthogonal Walsh-Hadamard Transform (`WHT`, $O(D \log D)$) across $K_{\text{ch}}=3$ parallel channels followed by elementwise stable rational Padé `[2/2]` pole-zero nonlinear filtering and inverse WHT.
- **Computational Responsibility:** Structured global channel mixing without dense $D \times M$ expansion, using rational transfer functions instead of transcendental activations.
- **Distinctiveness vs Other Candidates:** Only candidate combining dyadic spectral basis (`WHT`) with rational Padé `[2/2]` nonlinearity.
- **Name Accuracy:** Names both the exact transform (`Walsh-Hadamard`) and filter (`Padé [2/2]`).
- **Acronym Decision:** **No acronym forced** (respectable Stage 1A Books quality `140.30 PPL`, slow on unoptimized CPU `2,700 tok/s`).

#### 8. **Grouped Potts Attractor Network** *(legacy: `f8_potts_attractor` / `F8`)*
- **Mathematical Principle:** $G=44$ groups of $Q=8$-state categorical Potts spins coupled via a low-rank lateral interaction matrix (rank $R_J=20$), updated via mean-field softmax relaxation.
- **Computational Responsibility:** Discrete categorical competition / spin-glass energy minimization.
- **Distinctiveness vs Other Candidates:** Operates on probability simplices (grouped softmax spins) rather than continuous Euclidean activations.
- **Name Accuracy:** Exact statistical-physics model name.
- **Acronym Decision:** **No acronym forced** (honest negative: weak prose `157.28 PPL` in Stage 1A).

#### 9. **Bounded Ginzburg-Landau Reaction-Diffusion** *(legacy: `f9_ginzburg_landau` / `F9`)*
- **Mathematical Principle:** 2-step explicit integration of a bounded discrete reaction-diffusion PDE field ($M=376$) combining double-well cubic reaction potential with local Laplacian diffusion smoothing.
- **Computational Responsibility:** Continuous dynamical-system relaxation and spatial smoothing of latent features.
- **Distinctiveness vs Other Candidates:** Explicit PDE time-stepper rather than algebraic gating or lookup.
- **Name Accuracy:** Names the exact continuum equation (`Ginzburg-Landau`) and discretization (`Reaction-Diffusion`).
- **Acronym Decision:** **No acronym forced** (screened in Stage 1A; not advancing).

#### 10. **Smooth Tropical Max-Plus Network** *(legacy: `f10_tropical_poly` / `F10`)*
- **Mathematical Principle:** Smooth log-sum-exp relaxation (temperature $\tau=0.25$) of tropical semiring `(max, +)` polynomial evaluation over $M=256$ affine linear pieces.
- **Computational Responsibility:** Piecewise-linear convex/max-plus decision boundary composition without multiplicative gating.
- **Distinctiveness vs Other Candidates:** Replaces multiplication with addition in the inner algebra (`(ℝ ∪ {-∞}, max, +)`).
- **Name Accuracy:** Exact algebraic characterization.
- **Acronym Decision:** **No acronym forced** (honest negative: weak prose in Stage 1A).

#### 11. **`Cl3-Net`** — Block-Wise Clifford `Cl(3,0)` Geometric Network *(legacy: `f11_clifford_cl3` / `F11`)*
- **Mathematical Principle:** Partitions channels into $G=32$ 8-dimensional multivectors in the 3D Euclidean Clifford algebra $\operatorname{Cl}(3,0)$ (basis $\{1, e_1, e_2, e_3, e_{12}, e_{13}, e_{23}, e_{123}\}$), performing exact bilinear geometric product mixing across scalar, vector, bivector, and trivector grades.
- **Computational Responsibility:** Grade-aware rotational/relational feature binding with structured algebraic parameter sharing.
- **Distinctiveness vs Other Candidates:** The only non-commutative hypercomplex geometric algebra operator in the suite.
- **Name Accuracy:** Directly cites the exact signature $\operatorname{Cl}(3,0)$.
- **Acronym Decision:** **Earned (`Cl3-Net`)** — concise standard notation for the algebra. Note: honest Stage 1A finding showed weak associative memory (`Passcode`), so it was not promoted to Stage 1B.

#### 12. **`HBC`** — Hadamard Butterfly Coordinator *(legacy: `d2_v2_par50` / `d2_v2_par75` / `PBCC-v2`; v0: `d2_compact_coord`)*
- **Mathematical Principle:** Orthogonal Fast Walsh–Hadamard global channel mixing ($H_D$) paired with two butterfly stages of $G=4$ disjoint parallel slice-chunks (1 CPU core per slice, zero inner barriers, width $r_g$) coupled via a live **KHL state-conditioned bilinear cross-coordinator**:
  $$X^{(0)} = H_D X,\quad u_1 = \mathrm{Stage1}_G(X^{(0)}),\quad h_1 = X + H_D u_1,\quad s_2 = H_D\,\mathrm{Stage2}_G(h_1),$$
  $$Y = H_D\Big(u_1 + s_2 + (\alpha_1 + W_{\alpha s} S_t) \odot \mathrm{SiLU}(u_1) \odot s_2\Big).$$
- **Computational Responsibility:** Full-rank nonlinear feature composition and state-aware reasoning at **50.1% of dense SwiGLU parameters, FLOPs, and RAM bandwidth**.
- **Distinctiveness vs Other Candidates:** Replaces dense $D \times D_{\text{ff}}$ matrices with $G=4$ L1-friendly parallel butterfly slices mixed globally by zero-parameter orthogonal $H_D$, plus two-way BPTT state coupling into KHL's live $(S_t, P_t, o_t)$.
- **Name Accuracy:** Expresses all three pillars literally — **H**adamard ($H_D$), **B**utterfly (2-stage parallel slices), **C**oordinator (state-conditioned bilinear coupling).
- **Acronym Decision:** **Earned (`HBC`)** — **Promoted Primary Ruby FFN Candidate (`HBC v1 (50%)`, [Doc 28](28_parallel_d2_and_merged_kestrel_ffn_report.md))**: `+9.7%` faster than `SwiGLU@100` on `4T` CPU (`3,745 tok/s`), **beats `SwiGLU@100` on `45s 4T` Same-Time Books (`146.74 / 151.05` vs `147.39 / 155.90`, `−4.85 PPL` on unseen `val13`)**, all-time Harboria `S5 L=64` record (`92.34 ± 1.66%` vs `49.63%`), `#1` lowest Passcode `C3b` drop (`−0.69 pp`), while honestly noting a `+2.27` unseen `val13` fixed-step gap to `SwiGLU@100` on `400` exact steps.

#### 13. **`HBC-Slab`** — Hadamard Butterfly Core + Cold Slab Sieve *(legacy: `d12_merged_sieve`, v0 cold-only: `d1_chunk_coord_sieve`)*
- **Mathematical Principle:** **Storage-Native MoE sibling of `HBC`:** merges a `25%` Hot RAM-pinned **`HBC`** butterfly core with $M$ contiguous Cold Slabs (`Top-k` active per token). At `10M`/`100M`/`300M` scale, uses a **`2-Bit` coarse-to-fine router shortlist** (`M=8 → Top-4` via per-row symmetric `2-bit` router weights `{-1.5, -0.5, +0.5, +1.5}` + exact `FP32` rerank `Top-4 → Top-2`, upgrading the `1M` `1-bit` prototype to avoid sign-only routing noise) paired with a **Switch-Transformer load-balancing auxiliary loss** (`λ = 0.01`) to prevent slab collapse.
- **Computational Responsibility:** Storage-native sparse capacity expansion (`Dense HBC` vs `MoE HBC-Slab`) for `100B–1T` NVMe SSD streaming (`1.000×` `256 KiB` wafer alignment; `9.3%` SSD read traffic at `100B`) while keeping syntax/reasoning hot in RAM. **Architecture vs Runtime Distinction:** `HBC-Slab` is the *model architecture*; **`Kestrel`** (inside Lila ASI) is the *inference streaming runtime* that streams `HBC-Slab` wafers from SSD.
- **Distinctiveness vs Other Candidates:** Separates hot RAM butterfly compute from cold contiguous disk slabs (avoiding `SCAD`'s `5.70×` random-read amplification).
- **Name Accuracy:** Directly expresses the hybrid `HBC` core + contiguous `Slab` architecture.
- **Acronym Decision:** **Earned (`HBC-Slab`)** — **Storage-Native MoE Track ([Doc 28](28_parallel_d2_and_merged_kestrel_ffn_report.md))**: beat `SwiGLU@50` and pure Design 1 on `1M` SD (`136.45 / 140.25`) and hit `90.12% / 95.25%` `S5 L=64` on `2/3` seeds; now wired with `2-bit` router shortlist + Switch load-balancing in the `10M` (`ruby_v1_hbc_slab`), `100M` (`colab_ruby_100m_h2h.py`), and `300M` (`300m_slab`) training suites.

#### 14. **`Q2-Sieve`** — 2-Bit Quantized Coarse-to-Fine LM-Head Sieve *(legacy: `2-bit LM-Head Sieve`)*
- **Mathematical Principle:** Two-stage inference output projection: Stage 1 scans the entire vocabulary $V$ with `2-bit` quantized weights (`{-3, -1, +1, +3}` × row scale) against `int16`/FP32 activations to shortlist `Top-K` (`128` or `256`) candidates; Stage 2 computes exact FP32/Q4 logits strictly on those `Top-K` rows.
- **Computational Responsibility:** Eliminates the $V \times D$ vocabulary bandwidth wall during CPU/SSD autoregressive decoding without retraining (`−87.1%` at `V=2048`, `−89.1%` at `V=16,384`, **`−93.0%`** at `V=32,768`).
- **Acronym Decision:** **Earned (`Q2-Sieve`)** — **Validated Inference Accelerator ([Docs 27–28](28_parallel_d2_and_merged_kestrel_ffn_report.md))**: **`4.39×` real CPU wall-clock speedup** (`297.4 → 67.8 µs/tok`), **`100.00%` Top-1 match**, `KL = 0.016`.

---

### 4.3 Full End-to-End Stack Identity (`Ruby-v1` Dense vs `Ruby-v1` Slab MoE)
- **`Ruby-v1` Dense Main (`HBC v1`):** `KHL-v3 (within-head wrap)` + `RSLN v1` + **`HBC v1 (50%)`** + **`Q2-Sieve v1`** + `Geo-AdamW v1`. *(Wired at `10M` `7.62M`, `100M` `82.49M`, and **`Ruby-Inception-300M`** `299.99M`.)*
- **`Ruby-v1` Storage-Native MoE (`HBC-Slab v1`):** `KHL-v3 (within-head wrap)` + `RSLN v1` + **`HBC-Slab v1` (`25%` Hot `HBC` + `M=8 Top-2` Cold Slabs w/ `2-Bit` Router Sieve + Switch Balance)** + **`Q2-Sieve v1`** + `Geo-AdamW v1`. *(Wired at `10M` `9.73M`, `100M` `107.80M` stored / `~81.9M` active, and **`Ruby-Inception-300M-Slab`** `428.77M` stored / `294.29M` active.)*
- **`Combo A` (Protected 10M Dense Reference):** `KHL-v3 (within-head wrap)` + `RSLN v1` + `SwiGLU (100%)` + `Geo-AdamW v1` (`5/5` Gate Winner, locked baseline).

---

## 5. Normalization, Consolidated Blocks, and Optimizer Taxonomy

Verified directly against [`phase8_norm_research/include/p8n_norm.h`](experiments/phase8_norm_research/include/p8n_norm.h), [`phase8_khl_native_blocks/include/p8b_blocks.h`](experiments/phase8_khl_native_blocks/include/p8b_blocks.h), and [`phase8_fullstack_probes/`](experiments/phase8_fullstack_probes/).

### 5.1 Normalization & Hyperspherical Geometry (Former `N0–N4`, `P1`)

| Legacy ID | Canonical Name | Acronym | Exact Equation | Params / Site (`1M` Total) | Status (`Doc 23`) |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `N0_rmsnorm` | Root-Mean-Square Normalization | `RMSNorm` *(ext.)* | $y = g \odot x / \sqrt{\frac{1}{D}\|x\|_2^2 + 10^{-5}}$ | `128` (`896`) | Baseline (`158.93 p3`) |
| `N1_l1_scalar` | **Scalar L1 Normalization** | **`L1SN`** | $y = g \cdot x / (\frac{1}{D}\|x\|_1 + 10^{-5})$ | **`1` (`7`, `-99.2%`)** | Runner-Up (`3/3` val13 win, `1.29×` microbench) |
| `N2_rational_soft` | **Rational Soft-L1 Normalization** | **`RSLN`** | $y = g \cdot x / (\operatorname{softplus}(c) + \frac{1}{D}\|x\|_1 + 10^{-7})$ | **`2` (`14`, `-98.4%`)** | **Phase 8N Winner (`3/3` p3 & val13; Gate Candidate)** |
| `N3_sphere_khl` | **Hyperspherical Geodesic Residual** | **`HSGR`** *(alias `SphereKHL`)* | $h' = \Pi_{\sqrt{D}}((1-\sigma(\alpha))h + \sigma(\alpha)\Pi_{\sqrt{D}}(f(h)))$ | **`1` (`6`, `-99.3%`)** | Viable Norm-Free Manifold (`+0.24` val13 vs RMSNorm) |
| `N3b_sphere_tied` | Hyperspherical Cosine-Temp Tied Head | *(no extra acronym)* | `HSGR` + $\frac{e^s}{\sqrt{D}} \hat{E} h_{\text{final}} + b_{\text{head}}$ | `1 + 1` (`7`) | **Rejected** (`+50.76 PPL` I/O subspace conflict) |
| `N4_ema_online_norm` | **Causal Streaming EMA Normalization** | **`CSEN`** | $v_t = \rho v_{t-1} + (1-\rho)\frac{1}{D}\|x_t\|_2^2,\; y_t = g x_t / \sqrt{v_t + 10^{-5}}$ | `2` (`14`) | **Rejected** (`0/3` wins, sequential bottleneck) |
| `P1_dyt_normfree` | Dynamic Tanh *(ext. literature)* | `DyT` *(ext.)* | $y = \gamma \odot \tanh(\alpha x) + \beta$ | `257` (`1,799`) | **Rejected** (`315.92 PPL` collapse, Doc 18) |

### 5.2 Complete Block Architectures (Former `B1–B4`)

| Legacy ID | Canonical Name | Acronym | Core Mechanism | Status (`Doc 17`) |
| :--- | :--- | :--- | :--- | :--- |
| `khl_v3_base` | **KHL-v3** *(Control — Frozen)* | **`KHL-v3`** | Kalman-Hopfield-Laplace `(S_t, P_t)` + `W_bind` cyclic shift + `RMSNorm` + `SwiGLU` | **Frozen Baseline** (`135.69` Books, `98.09%` `S5`) |
| `b1_unified_noffn` | **Dual-Query KHL** *(expanded)* | **`DQ-KHL`** | Single-sublayer dual-query (`q1, q2`) memory-gated zero-FFN block; `d_mem=29` reinvesting FFN budget | **Memory Record** (`98.38% N32`, `88.75% C4b`), lags Books (`184–205`) |
| `b1_consolidated_lean` | **Dual-Query KHL** *(lean)* | **`DQ-KHL (lean)`** | Same zero-FFN single-sublayer operator at `d_mem=16` (`-31.1%` params, `103.0 µs/tok`) | Fast lean memory control (`80.88% N32`, `2/3` `S5`), lags Books |
| `b2_native_v4` | **KHL-v4 Native Block** | **`KHL-v4`** | `dwconv4` (no wrap) + `split_tau` + per-head `o_norm` + `SiLU` gate + FFN slot (`SwiGLU`/`SGB`) | Diagnosed `o_norm` `14.6×` startup shock (`Doc 17 / 23`) |
| `b3_surprise_routed` | **Surprise-Routed KHL** | **`SR-KHL`** | `KHL-v4` + innovation-surprise write gate (`tanh(\|e\|/\sqrt{d})`) + cross-layer surprise residual | `-24.8 PPL` on `B3` vs `B2`; **untested on `KHL-v3`** (excluded from 10M Gate) |
| `b4_consolidated_surp` | **Surprise-Routed Dual-Query KHL** | **`SR-DQ-KHL`** | Zero-FFN `DQ-KHL` + innovation-surprise write gate + cross-layer surprise residual | `-27.2 PPL` vs `DQ-KHL`; **untested on `KHL-v3`** (excluded from 10M Gate) |

### 5.3 Optimizer & Subsystem Probes (Former `P0–P7`)

| Legacy ID | Canonical Name | Acronym | Mathematical Rule | Status (`Doc 18`) |
| :--- | :--- | :--- | :--- | :--- |
| `P4_geo_adamw_3x_wd0` | **Geometric-Scale AdamW** | **`Geo-AdamW`** | `3×` learning rate & `0` weight decay on gate biases (`b_g1..4`), Laplace/Kalman poles (`scalars`), and scalar norm params | **Winner (`3/3` seeds, free); in 10M Gate** |
| `P2a_tied_head_L4` | Tied Input/Output Head | *(descriptive)* | `W_head = E` | **Rejected** (`+52.0 PPL`) |
| `P2b_lowrank_r64` | Low-Rank Output Head (`r=64`) | *(descriptive)* | `W_head = A B` (`r=64`) | **Rejected** (`+15.7 PPL`) |
| `P3_mhc_2stream` | 2-Stream Manifold Residual | *(descriptive)* | Doubly-stochastic 2-stream mixing | Neutral (`-0.06 PPL`, slower) |
| `P5a_byte_stride1` | Byte-Level Stride-1 Vocabulary | *(descriptive)* | Raw `V=256` byte input/output | Ties BPE BPB (`2.4047` vs `2.3968`), `3.55×` slower CPU |
| `P5b_byte_patch2` | Byte Patch-2 Compression | *(descriptive)* | Non-overlapping 2-byte patches | **Rejected** (`2.751 BPB`) |
| `P6_L512_stag_split` | Staggered `L=512` Window Training | *(descriptive)* | Long-window batching probe | Diagnostic control |
| `P7` | Precision & Chunked-WY Audit | *(descriptive)* | `FP16` `(S, P)` SPD safety + `C=64` ckpt | **Verified**: `min_eig=0.229`, `4.63×` VRAM cut; frozen-`P` WY **rejected** (`21.5–35%` err) |

---

## 6. Complete Legacy-to-Canonical Traceability Crosswalk

Use this lookup table whenever reading older CSV files, logs, or `Docs 14–22`:

| Legacy Code / CLI String | Canonical Name (`v1`) | Category | First Introduced |
| :--- | :--- | :--- | :--- |
| `swiglu` / `Anchor A` | `SwiGLU` *(ext.)* | FFN Baseline | Phase 7D (`Doc 14`) |
| `sloane_givens_crf` / `Anchor B` | `Sloane Givens-CRF` *(ext.)* | External FFN Anchor | Sloane / Phase 7D |
| `f1` / `f1_sparse_hopfield` | `SCAD` (Sparse Competitive Associative Dictionary) | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f2` / `f2_state_gated_bilinear` | `SGB` (State-Gated Bilinear) | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f3` / `f3_lista_cleanup` | `LISTA-Clean` (Proximal Sparse Coding Cleanup) | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f4` / `f4_product_key_hybrid` | `PKAH` (Product-Key Associative Hybrid) | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f5` / `f5_polar_householder` | Polar Householder Cascade | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f6` / `f6_wavelet_shrink` | Sweldens Lifting Wavelet Shrinkage | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f7` / `f7_pade_spectral` | Walsh-Hadamard Padé Spectral Filter | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f8` / `f8_potts_attractor` | Grouped Potts Attractor Network | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f9` / `f9_ginzburg_landau` | Bounded Ginzburg-Landau Reaction-Diffusion | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f10` / `f10_tropical_poly` | Smooth Tropical Max-Plus Network | Native Nonlinear | Phase 7D (`Doc 16`) |
| `f11` / `f11_clifford_cl3` | `Cl3-Net` (Block-Wise Clifford `Cl(3,0)`) | Native Nonlinear | Phase 7D (`Doc 16`) |
| `N0_rmsnorm` | `RMSNorm` *(ext.)* | Normalization | Phase 8N (`Doc 23`) |
| `N1_l1_scalar` | `L1SN` (Scalar L1 Normalization) | Normalization | Phase 8N (`Doc 23`) |
| `N2_rational_soft` | `RSLN` (Rational Soft-L1 Normalization) | Normalization | Phase 8N (`Doc 23`) |
| `N3_sphere_khl` | `HSGR` / `SphereKHL` (Hyperspherical Geodesic Residual) | Manifold Geometry | Phase 8N (`Doc 23`) |
| `N3b_sphere_tied` | `HSGR` + Cosine-Temp Tied Head | Manifold + Head | Phase 8N (`Doc 23`) |
| `N4_ema_online_norm` | `CSEN` (Causal Streaming EMA Normalization) | Normalization | Phase 8N (`Doc 23`) |
| `b1_unified_noffn` / `b1_consolidated_lean` | `DQ-KHL` (`expanded` / `lean`) | Unified Block | Phase 8B (`Doc 17`) |
| `b2_native_v4` | `KHL-v4` Native Block | Complete Block | Phase 8B (`Doc 17`) |
| `b3_surprise_routed` | `SR-KHL` (Surprise-Routed KHL) | Complete Block | Phase 8B (`Doc 17`) |
| `b4_consolidated_surp` | `SR-DQ-KHL` (Surprise-Routed Dual-Query KHL) | Unified Block | Phase 8B (`Doc 17`) |
| `P4_geo_adamw_3x_wd0` | `Geo-AdamW` (Geometric-Scale AdamW) | Optimizer | Phase 8A (`Doc 18`) |
| `P1_dyt_normfree` | `DyT` *(ext.)* | Normalization | Phase 8A (`Doc 18`) |
| `d2_compact_coord` | `HBC v0` (Un-parallelized Hadamard Butterfly Coordinator) | Native Nonlinear | Phase 8 (`Doc 27`) |
| `d2_v2_par50` / `PBCC-v2` | **`HBC v1 (50%)`** (Hadamard Butterfly Coordinator — Main) | Native Nonlinear | Phase 8 (`Doc 28`) |
| `d2_v2_par75` | **`HBC v1 (75%)`** (Hadamard Butterfly Coordinator — 3/4 Width) | Native Nonlinear | Phase 8 (`Doc 28`) |
| `d12_merged_sieve` | **`HBC-Slab v1`** (Hadamard Butterfly Core + Cold Slab Sieve) | Storage-Native FFN | Phase 8 (`Doc 28`) |
| `2-bit LM-Head Sieve` | **`Q2-Sieve v1`** (2-Bit Quantized Coarse-to-Fine LM-Head Sieve) | Output Accelerator | Phase 8 (`Docs 27–28`) |
| `KHL-v3 + RSLN + HBC + Q2-Sieve + Geo-AdamW` | **`Ruby-v1`** (Full 100% Harboria-Native Stack) | Foundation Architecture | Phase 8 (`Doc 28`) |

---

## 7. Governance Rules for Future Documents & Code

1. **Prose & tables** use the canonical name/acronym + version + configuration (e.g., `HBC v1 (G=4, 50%)`, `SGB v1 (B=8, r=16, half-width)`), mentioning legacy IDs in parentheses or a footnote when citing pre-Doc-24 CSVs.
2. **Existing C/Python CLI flags and CSV files** (`p7d_ffn.h`, `p8n_norm.h`, `p8v2.h`, `stage1_confirm_books.csv`, `v2_books.csv`, etc.) are **frozen** so old scripts keep reproducing identical numbers.
3. **New code (`phase8_ffn_diagnostics/`, `phase8_10m_gate/`, `phase8_systems_kernel_ssd/`, and `Doc 20+`)** uses canonical names (`hbc_v1`, `hbc_slab`, `q2_sieve`, `ruby_v1`, `scad_50`, `sgb_100`, `rsln`, `geo_adamw`) natively in output labels and reports.
4. **Never claim a naming upgrade is a scientific upgrade.** Keep `Validated`, `Diagnostic`, `Exploratory (n=1)`, and `Rejected` badges crystal clear.
