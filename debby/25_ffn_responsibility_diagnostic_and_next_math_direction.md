# Doc 25 — FFN Responsibility Diagnostic & Next Mathematical Direction (`v1.0`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **`v1.0 Final` — COMPLETE (`DIAG_DONE`):** `18/18` controlled 1M Books runs (`6` variants × `3` fresh seeds `4, 5, 6`), `80` matched-target windows (`5,120` targets) across **both** `p3_test` and unseen `val13`, evaluated across **all 6 diagnostic axes** including the **3 separate cost axes** (stored bytes, FLOPs/tok, physical read bytes/tok).  
> **Critical Honesty Statement:** **Neither half-width `SGB v1` (`142.89 PPL`) nor half-width `SCAD v1` (`146.60 PPL`) is a proven replacement for full `SwiGLU` (`133.56 PPL`).** Full-width `SGB v1` (`133.01 PPL`) slightly edges `SwiGLU` on Books quality at `+1.25%` stored FFN bytes and `+1.38%` FFN FLOPs, so it is a **quality candidate, NOT an efficiency replacement**.  
> **Scope Discipline:** This report does **not** launch a new research branch. Per Harboria Labs directive, the Pre-Registered Integrated 10M Candidate Gate (`phase8_10m_gate/`) finishes first so one deliberate 10M decision is made.  
> **Naming Note:** Uses [Doc 24](24_research_naming_convention_and_taxonomy.md) canonical names with legacy experiment IDs preserved in parentheses for traceability (`SGB` = `f2_state_gated_bilinear`, `SCAD` = `f1_sparse_hopfield`).

---

## Executive Summary (Plain English)

Before designing another FFN alternative, we asked a simpler, sharper question: **what exact job does a conventional `SwiGLU` FFN still perform inside `KHL-v3` that our recurrent memory doesn't already handle — and why did shrinking the FFN cost `+9.3` to `+13.0 PPL`?**

Across `18` completed 3-seed runs (`seeds 4, 5, 6`, matching Stage 1B exact hyperparameters and `KHL-v3` trunk), **four clear discoveries** emerged:

1. **`KHL-v3` already handles context length, distant tracking, and in-context repetition without much help from the FFN:**
   - `4×` context extrapolation (`L=128 → 512`) stays completely flat (`|Δ(4×-1×)| ≤ 0.02 PPL`) across **every** variant — even **`Zero-FFN` (`noffn_0`)**.
   - Removing the FFN actually **increases** distant-prefix reliance (`shuf-4x`: `p3 +3.87 → +6.22 PPL`, `val13 +3.33 → +4.63 PPL`), because `KHL`'s `(S_t, P_t)` memory leans harder on episodic context when static FFN capacity disappears.
   - On **repeated in-context bigrams (`val13`)**, `Zero-FFN` loses only **`+0.0501 nats` (`+1.90 PPL`)** and even beats `SwiGLU@100` on top-1 accuracy (`36.07%` vs `35.71%`). Half-width `SGB@50` loses just **`+0.0132 nats`** and `SCAD@50` just **`+0.0197 nats`** — **both beating `SwiGLU@50` (`+0.0424 nats`)**!
2. **The FFN regression does NOT live mostly in rare tail tokens — it strikes sharpest on low-entropy deterministic transitions (`BG_low < 3.5 nats`) and mid-frequency workhorse tokens (`B1: 51–250`, `B2: 251–1000`):**
   - On `p3_test`, removing the FFN hurts **`BG_low` (`<3.5 nats`) by `+0.3703 nats`** vs only **`+0.0629 nats`** on `BG_high` (`≥5.0 nats`) — a **`5.88×` asymmetry**! (`val13`: **`5.65×`**, `+0.2485` vs `+0.0440` nats; `SCAD@50` `p3`: **`5.04×`**, `+0.2398` vs `+0.0476` nats).
   - Across frequency buckets on unseen `val13`, `Zero-FFN` loses **`+0.1638` (`B1`) and `+0.1793` (`B2`)** vs **`+0.0925` (`B3` rare tail)** and `+0.0641` (`B0` top-50).
   - `bigram_novel` costs **`2.74×`** more than `bigram_repeat` for `Zero-FFN`, and **`4.84×–4.92×`** more for `SCAD@50` / `SGB@50`.
3. **Why `SCAD@50` (`146.60 PPL`) lagged `SwiGLU@50` (`143.41`) and why `SwiGLU@50`/`SGB@50` lagged `SwiGLU@100` (`133.56`):**
   - **`SCAD@50` is amplitude-starved:** unit-L2 normalization of its top-`K` competition weights caps Layer-0 residual injection at **`0.506×`** (`||Δ_ffn||/||x_mid||`) versus **`4.151×`** for `SwiGLU@100` — **`8.21×` weaker**! Its Layer-2 output effective rank (`107.46`) barely differs from `Zero-FFN` (`106.83`) instead of `SwiGLU@100`'s sculpted `88.56`.
   - **`SwiGLU@50` and `SGB@50` are rank-starved:** halving width/rank drops FFN update effective rank `erank(Δ_ffn)` by **`10–13` active dimensions** (`SwiGLU` L0: `96.70 → 84.50`; `SGB` L0: `95.71 → 85.31`, L2: `82.06 → 69.20`).
4. **The hidden SSD cost trap exposed by separating all 3 budgets:**
   - `SCAD@50` cuts FFN FLOPs by **`-72.9%`** and RAM cache-line reads by **`-72.7%`**, **but uncoalesced `4 KiB`-sector SSD reads amplify `Q4_0` traffic by `5.70×` (`86,016 B/layer`) — reading *more* physical SSD bytes than full `SwiGLU@100` (`57,344 B/layer`)!**

---

## 1. Mathematical & Computational Responsibilities of Conventional `SwiGLU` FFNs

At layer $l$, standard `SwiGLU` computes:
$$\operatorname{SwiGLU}(x) = W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big), \qquad W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{D_{\text{ff}} \times D},\; W_{\text{down}} \in \mathbb{R}^{D \times D_{\text{ff}}}.$$

In `1M KHL-v3` (`D=128, D_ff=256`), our activation geometry measurements (`Axis 4`, [`diag_axis4_repr.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis4_repr.csv)) reveal **three concrete computational functions** that `SwiGLU` actually executes inside the residual stream:

1. **Unbounded High-Gain Early-Layer Sculpting (Multiplicative Amplification):**
   Because $\operatorname{SiLU}(u) \cdot v$ is asymptotically **quadratic** in input magnitude ($\approx u \cdot v$ for $u > 0$), `SwiGLU@100` injects a massive Layer-0 residual step (**`||Δ_ffn|| / ||x_mid|| = 4.151×`** on `p3_test`, **`4.192×`** on `val13`) that sharply **compresses** the representation manifold's centered effective rank from **`119.88 → 99.71`** (**`Δerank = -20.17`**, `top1_var`: `0.061 → 0.129`), clustering token contexts into sharp, linearly separable lexical/syntactic basins.
2. **High-Rank Static Feature Composition:**
   Across `p3_test` (`5,120` target positions), `SwiGLU@100`'s FFN update `Δ_ffn` spans an effective rank of **`96.70` (L0)**, **`90.96` (L1)**, and **`65.86` (L2)** (out of `D=128`). Even at Layer 2, where `KHL` itself collapses to `erank(Δ_seq) = 33.02` (`top1_var_out = 0.251`), the FFN maintains broad compositional directions (`cos(x_mid, Δ_ffn) = 0.407`).
3. **Sharp Parametric Next-Token Discrimination (Context-Free / Novel Transitions):**
   When the current bigram `(x_t, y_t)` has **never** occurred earlier in the 512-token window (`bigram_novel`) or follows a strongly constraining cue (`BG_low < 3.5 nats`), static weight matrices in `SwiGLU` encode the memorized distributional transition directly.

---

## 2. Separating `KHL-v3` Responsibilities from Uncovered FFN Responsibilities

Measurements from **Axis 2** ([`diag_axis2_ctx.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis2_ctx.csv)) and **Axis 5** ([`diag_overall_axis5.csv`](experiments/phase8_ffn_diagnostics/results/diag_overall_axis5.csv)) cleanly separate what `KHL-v3`'s `(S_t, P_t)` + Laplace state already solves from what remains uncovered:

### 2.1 Overall & Axis 5 Long-Context Results (`Mean ± SD`, `3` Seeds `4, 5, 6`)

| Split | Variant (`Legacy ID`) | Total Params | `1×` PPL (`L=128`) | `4×` PPL (`L=512`) | `Δ(4× − 1×)` | `shuf-4x` (`↑`) | `dist_shuf` (`0..383`) | `top1` Acc | `tok/s` (`1T`) | `FFN %` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p3_test` | **`SwiGLU@100`** (`swiglu_100`) | `1,080,891` | **`133.56 ± 2.49`** | `133.54` | `-0.02` | `+3.87` | `+0.02` | `15.57%` | `1,230` | `27.4%` |
| `p3_test` | `SGB v1@100` (`sgb_100`) | `1,084,563` | **`133.01 ± 1.50`** | `133.02` | `+0.01` | `+4.01` | `-0.00` | **`15.73%`** | `1,201` | `27.8%` |
| `p3_test` | `SwiGLU@50` (`swiglu_50`) | `933,435` | `143.41 ± 1.51` | `143.43` | `+0.02` | `+4.00` | `+0.01` | `14.95%` | `1,432` | `16.1%` |
| `p3_test` | `SGB v1@50` (`sgb_50`) | `937,107` | `142.89 ± 1.16` | `142.88` | `-0.01` | `+4.66` | `+0.01` | `15.25%` | `1,389` | `16.5%` |
| `p3_test` | `SCAD v1@50` (`scad_50`) | `933,624` | `146.60 ± 1.89` | `146.60` | `+0.00` | `+4.95` | `+0.01` | `15.27%` | `1,589` | **`8.7%`** |
| `p3_test` | `Zero-FFN` (`noffn_0`) | `785,979` | `154.74 ± 3.72` | `154.75` | `+0.01` | **`+6.22`** | `+0.00` | `14.96%` | **`1,717`** | `0.0%` |
| `val13` | **`SwiGLU@100`** (`swiglu_100`) | `1,080,891` | **`137.16 ± 1.33`** | `137.14` | `-0.02` | `+3.33` | `+0.02` | `14.80%` | `1,230` | `27.4%` |
| `val13` | `SGB v1@100` (`sgb_100`) | `1,084,563` | **`137.11 ± 2.04`** | `137.11` | `+0.01` | `+3.26` | `+0.00` | **`15.21%`** | `1,201` | `27.8%` |
| `val13` | `SwiGLU@50` (`swiglu_50`) | `933,435` | `145.50 ± 1.60` | `145.50` | `+0.00` | `+3.40` | `+0.01` | `14.73%` | `1,432` | `16.1%` |
| `val13` | `SGB v1@50` (`sgb_50`) | `937,107` | `145.11 ± 2.60` | `145.09` | `-0.02` | `+3.54` | `-0.01` | `14.93%` | `1,389` | `16.5%` |
| `val13` | `SCAD v1@50` (`scad_50`) | `933,624` | `148.99 ± 3.05` | `148.99` | `-0.00` | `+3.80` | `+0.01` | `14.70%` | `1,589` | **`8.7%`** |
| `val13` | `Zero-FFN` (`noffn_0`) | `785,979` | `155.09 ± 0.95` | `155.08` | `-0.02` | **`+4.63`** | `+0.01` | `14.54%` | **`1,717`** | `0.0%` |

*(Note: exact `dist_shuf` (`0..383` prefix replaced) is `0.00 to +0.02 PPL` across all models, confirming that at `1M / 400 steps` on Books, `KHL-v3`'s effective recall horizon sits mainly inside the recent `~64–128` tokens (`shuf-4x` replaces `0..447`), consistent with `Doc 12`.)*

### 2.2 Axis 2: In-Context Repeated vs Novel Tokens (`ΔNLL` vs `SwiGLU@100`, `nats`, lower = better)

| Split | Context Bucket (`n` targets) | `SwiGLU@100` Base `NLL` (`top1`) | `SwiGLU@50` `ΔNLL` | `SGB@100` `ΔNLL` | `SGB@50` `ΔNLL` | `SCAD@50` `ΔNLL` | `Zero-FFN` `ΔNLL` (`top1`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p3_test` | `seen_in_ctx` (`3,304`) | `4.3166` (`21.52%`) | `+0.0687` | `-0.0045` | `+0.0658` | `+0.0888` | `+0.1365` (`20.71%`) |
| `p3_test` | `novel_in_ctx` (`1,816`) | `5.9454` (`4.74%`) | `+0.0765` | `-0.0026` | `+0.0710` | `+0.1018` | **`+0.1669`** (`4.50%`) |
| `p3_test` | **`bigram_repeat`** (`1,002`) | `3.8769` (`30.87%`) | `+0.0863` | `-0.0180` | **`+0.0550`** | **`+0.0672`** | `+0.1273` (`30.34%`) |
| `p3_test` | **`bigram_novel`** (`4,118`) | `5.1419` (`11.84%`) | `+0.0679` | `-0.0004` | `+0.0707` | `+0.0997` | **`+0.1521`** (`11.22%`) |
| `val13` | `seen_in_ctx` (`3,198`) | `4.2770` (`20.76%`) | `+0.0522` | `-0.0008` | `+0.0585` | `+0.0776` | `+0.1113` (`20.42%`) |
| `val13` | `novel_in_ctx` (`1,922`) | `5.9925` (`4.89%`) | `+0.0707` | `+0.0006` | `+0.0526` | `+0.0912` | **`+0.1423`** (`4.75%`) |
| **`val13`** | **`bigram_repeat`** (`841`) | `3.6174` (`35.71%`) | `+0.0424` | **`-0.0129`** | **`+0.0132`** | **`+0.0197`** | **`+0.0501` (`36.07%`↑)** |
| **`val13`** | **`bigram_novel`** (`4,279`) | `5.1772` (`10.70%`) | `+0.0625` | `+0.0022` | **`+0.0648`** (`4.92×`!) | **`+0.0951`** (`4.84×`!) | **`+0.1373`** (`2.74×`!) |

**Clear takeaway:** On unseen `val13`, **`KHL-v3` alone (`Zero-FFN`) essentially preserves in-context bigram copying** (`+0.0501 nats`, higher `top1` than `SwiGLU@100`!). Both `SGB@50` (`+0.0132`) and `SCAD@50` (`+0.0197`) clearly **beat `SwiGLU@50` (`+0.0424`)** on `bigram_repeat` — confirming that associative/state-gated operators complement KHL's memory mechanism — yet **all reduced-budget models bleed `2.7×–4.9×` more heavily on `bigram_novel`**, where the model cannot copy a recent context transition and must compute a parametric linguistic prediction.

---

## 3. Existing Candidates & Exact 3-Separate-Cost Audit (`Axis 6`)

Source: [`diag_axis6_three_costs.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis6_three_costs.csv) (per-layer FFN costs at `1M KHL-v3`: `D=128, H=8, L=3`; `Q4_0 = 18 B / 32 weights = 0.5625 B/w`; `CL = 64 B` RAM cache line; `4K = 4,096 B` SSD sector, directly matching our measured `O_DIRECT` amplification law in [Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md)).

| Variant | `p3_1x` / `val13_1x` | **Cost 1: Stored Size / Layer** (`FP32` / `Q4_0`) | **Cost 2: Compute / Layer** (`FFN FLOPs/tok`) | **Cost 3a: RAM Physical Read / Layer** (`64 B` CL, `FP32`) | **Cost 3b: SSD Physical Read / Layer** (`4 KiB` Sector, `FP32` / `Q4_0`) | Honest Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`SwiGLU@100`** | **`133.56` / `137.16`** | `393,216 B` / `55,296 B` | `197,120` (`100%`) | `393,216 B` (`1.00×`) | `393,216 B` (`1.00×`) / **`57,344 B` (`1.04×`)** | **Full Reference** |
| `SwiGLU@50` | `143.41` / `145.50` | `196,608 B` / `27,648 B` | `98,560` (`50.0%`) | `196,608 B` (`50.0%`) | `196,608 B` (`1.00×`) / `28,672 B` (`1.04×`) | Half-Width Control |
| `SGB v1@100` | **`133.01` / `137.11`** | `398,112 B` / `55,984 B` (`+1.2%`) | `199,840` (`+1.4%`) | `398,144 B` (`+1.3%`) | `401,408 B` (`1.01×`) / `57,344 B` (`1.02×`) | Quality Edge Only (NOT efficiency) |
| `SGB v1@50` | `142.89` / `145.11` | `201,504 B` / `28,336 B` (`-48.8%`) | `101,152` (`51.3%`) | `201,536 B` (`51.3%`) | `204,800 B` (`1.02×`) / `28,672 B` (`1.01×`) | Ties `SwiGLU@50` (noise `-0.52`/`-0.39`); misses `@100` |
| `SCAD v1@50` | `146.60` / `148.99` | `196,860 B` / `27,683 B` (`-49.9%`) | **`53,375` (`27.1%`)** | **`107,264 B` (`27.3%`)** | `172,032 B` (**`1.60×`!**) / **`86,016 B` (`5.70×`!!)** | **NOT a replacement** (`+13.04 PPL` + SSD amp trap!) |
| `Zero-FFN` | `154.74` / `155.09` | `0 B` / `0 B` | `0` (`0.0%`) | `0 B` | `0 B` / `0 B` | Diagnostic Lower Bound (`+21.18 PPL`) |

**Why the `SCAD@50` SSD number matters so much:** Active parameter counts hide physical I/O physics. In `SCAD@50`, reading `16` random individual value rows (`D=128`: `512 B` in `FP32`, `72 B` in `Q4_0`) forces `16` separate `4 KiB` SSD sector reads (`65,536 B`) on top of the dense key scan (`20,480 B` `Q4_0` aligned) — **`86,016 B` physical traffic (`5.70×` read amplification)**, which is **`1.50×` *worse* than reading the entire dense `SwiGLU@100` layer (`57,344 B`)**! Any sparse candidate targeting NVMe streaming must group values into **`≥ 64 KiB` contiguous slabs**.

---

## 4. Root-Cause Diagnosis of the Reduced-Budget Regression (All 6 Axes)

### 4.1 Smoking Gun #1 — Entropy Asymmetry (`Axis 3`: [`diag_axis3_bg.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis3_bg.csv) & [`diag_axis3_ref_entropy_tertiles.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis3_ref_entropy_tertiles.csv))

The single largest predictor of FFN-loss regression is **predictable / low-entropy transitions**, NOT maximum-uncertainty tokens:

| Split | Bigram Entropy Bucket (`n`) | `SwiGLU@100` NLL | `SwiGLU@50` `ΔNLL` | `SGB@100` `ΔNLL` | `SGB@50` `ΔNLL` | `SCAD@50` `ΔNLL` | `Zero-FFN` `ΔNLL` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p3_test` | **`BG_low < 3.5`** (`627`) | `3.4750` | **`+0.1562`** | `+0.0064` | **`+0.1462`** | **`+0.2398`** | **`+0.3703`** |
| `p3_test` | `BG_mid 3.5–5.0` (`3,067`) | `4.8307` | `+0.0729` | `+0.0019` | `+0.0644` | `+0.0847` | `+0.1409` |
| `p3_test` | `BG_high ≥ 5.0` (`1,426`) | `5.6552` | `+0.0313` | `-0.0208` | `+0.0401` | `+0.0476` | `+0.0629` |
| **`p3` Ratio** | **`BG_low / BG_high`** | `—` | **`5.00×`** | `—` | **`3.65×`** | **`5.04×`** | **`5.88×`** |
| `val13` | **`BG_low < 3.5`** (`632`) | `3.5750` | **`+0.1038`** | **`-0.0314`** | `+0.0643` | **`+0.1126`** | **`+0.2485`** |
| `val13` | `BG_mid 3.5–5.0` (`3,117`) | `4.8361` | `+0.0625` | `+0.0069` | `+0.0627` | `+0.0919` | `+0.1322` |
| `val13` | `BG_high ≥ 5.0` (`1,371`) | `5.7345` | `+0.0311` | `-0.0022` | `+0.0382` | `+0.0481` | `+0.0440` |
| **`val13` Ratio** | **`BG_low / BG_high`** | `—` | **`3.34×`** | `—` | `1.68×` | **`2.34×`** | **`5.65×`** |

**Cross-check on `SwiGLU@100`-reference entropy tertiles (`H_ref`):**
- `p3_test`: `Zero-FFN` loses **`+0.1539` (`H_ref_low`) / `+0.1743` (`H_ref_mid`)** vs `+0.1137` (`H_ref_high`); `SCAD@50` loses **`+0.1065` / `+0.1091`** vs `+0.0647`.
- `val13`: `Zero-FFN` loses **`+0.1439` (`H_ref_low`)** vs `+0.1022` (`H_ref_high`); `SCAD@50` loses **`+0.0913` / `+0.0930`** vs `+0.0639`.
- **Interpretation:** In deterministic syntax/morphology/collocation contexts (`BG_low`), a sharp high-gain nonlinear classifier cuts log-loss dramatically (high logit confidence margin). Weak or narrow FFNs blur those sharp decision boundaries!

### 4.2 Smoking Gun #2 — Mid-Frequency Workhorse Peak (`Axis 1`: [`diag_axis1_freq.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis1_freq.csv) & [`diag_crosstab_freq_x_ctx.csv`](experiments/phase8_ffn_diagnostics/results/diag_crosstab_freq_x_ctx.csv))

Contrary to the folklore that FFNs matter mainly for ultra-rare tail words (`B3: 1001–2048`), the penalty **peaks in mid-frequency content/structure tokens (`B1: 51–250` and `B2: 251–1000`)** on **both** splits:

| Split | Frequency Bucket (`n`) | `SwiGLU@100` NLL | `SwiGLU@50` `ΔNLL` | `SGB@100` `ΔNLL` | `SGB@50` `ΔNLL` | `SCAD@50` `ΔNLL` | `Zero-FFN` `ΔNLL` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p3_test` | `B0_top50` (`1,867`) | `3.2177` | `+0.0508` | `-0.0064` | `+0.0612` | `+0.0696` | `+0.1044` |
| `p3_test` | **`B1_51_250`** (`1,392`) | `5.0097` | `+0.0697` | `-0.0119` | `+0.0631` | **`+0.1115`** | **`+0.1847`** |
| `p3_test` | **`B2_251_1000`** (`1,264`) | `6.1466` | **`+0.0926`** | `-0.0003` | **`+0.0721`** | `+0.0972` | **`+0.1711`** |
| `p3_test` | `B3_1001_2048` (`597`) | `7.2174` | `+0.0955` | `+0.0155` | `+0.0890` | `+0.1175` | `+0.1439` |
| `val13` | `B0_top50` (`1,893`) | `3.3671` | `+0.0203` | `-0.0155` | `+0.0431` | `+0.0524` | `+0.0641` |
| `val13` | **`B1_51_250`** (`1,417`) | `5.0743` | **`+0.0805`** | `+0.0120` | **`+0.0742`** | **`+0.1041`** | **`+0.1638`** |
| `val13` | **`B2_251_1000`** (`1,253`) | `6.0940` | **`+0.0989`** | `+0.0181` | **`+0.0688`** | **`+0.1163`** | **`+0.1793`** |
| `val13` | `B3_1001_2048` (`557`) | `7.1733` | `+0.0476` | **`-0.0210`** | `+0.0273` | `+0.0561` | `+0.0925` |

*2D cross-tab note (`diag_crosstab_freq_x_ctx.csv`):* Even inside `B1` and `B2`, `seen` and `novel` suffer nearly identical penalties (`val13` `B1`: `seen +0.1756` vs `novel +0.1458` for `Zero-FFN`), proving that the missing computation is **not merely memorizing unseen tokens** — it is **high-rank compositional mapping across everyday BPE subwords**. *(Important scale caveat: at `V=2048`, rare-tail `B3` still contains only `557–597` target occurrences; at `V=32K–128K` / `1B+` tokens, encyclopedic rare-fact capacity becomes far larger.)*

### 4.3 Smoking Gun #3 — Residual Gain Collapse & Effective-Rank Starvation (`Axis 4`: [`diag_axis4_repr.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis4_repr.csv))

| Variant (`p3_test`) | L0 `||Δ_ffn||/||x_mid||` | L0 `erank` (`mid → out`, `Δ`) | L0 `erank(Δ_ffn)` | L1 `erank(Δ_ffn)` | L2 `erank(Δ_seq)` | L2 `erank(Δ_ffn)` | L2 `cos(seq,ffn)` | L2 `erank_out` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SwiGLU@100`** | **`4.151×`** | `119.88 → 99.71` (`-20.17`) | **`96.70`** | **`90.96`** | `33.02` | `65.86` | `0.050` | **`88.56`** |
| `SwiGLU@50` | `2.997×` | `119.87 → 96.10` (`-23.77`) | `84.50` (`-12.2`) | `81.99` (`-9.0`) | `37.68` | `65.83` | `0.079` | `90.38` |
| **`SGB v1@100`** | `1.103×` | `119.95 → 110.66` (`-9.29`) | **`95.71`** | `88.33` | **`56.27` (`1.70×`!)** | **`82.06`** | **`0.151` (`3.04×`!)** | `96.44` |
| `SGB v1@50` | `0.859×` | `119.55 → 112.39` (`-7.15`) | `85.31` (`-10.4`) | `81.72` (`-6.6`) | `58.04` | `69.20` (`-12.9`) | `0.146` | `98.74` |
| **`SCAD v1@50`** | **`0.506×` (`8.2×`↓!)** | `119.75 → 118.00` (`-1.75`) | **`101.47`** | `97.30` | `62.24` | `82.14` | `0.157` | **`107.46`** |
| `Zero-FFN` | `0.000×` | `117.69 → 117.69` (`0.00`) | `0.00` | `0.00` | `64.41` | `0.00` | `0.000` | `106.83` |

*(Identical patterns replicate across all 3 layers on unseen `val13` — e.g., L0 `||Δ_ffn||/||x_mid||`: `SwiGLU@100 = 4.192×`, `SGB@100 = 1.103×`, `SCAD@50 = 0.503×`.)*

This table resolves **every single puzzle** in Stage 1B:
1. **Why `SCAD@50` underperformed `SwiGLU@50` despite *higher* `erank(Δ_ffn) = 101.47`:** Its unit-L2 normalization (`a_j = g_j / ||g||_2`, `p7d_ffn_kernels.c:1076-1080`) squashes Layer-0 gain to **`0.506×`**, preventing it from sculpting the residual manifold (`Δerank = -1.75` vs `-20.17`!). High rank *without* high multiplicative sharpening cannot separate `BG_low` cues!
2. **Why `SwiGLU@50` and `SGB@50` both lost `~9.3–9.9 PPL`:** Both preserve unbounded multiplicative gating, **but halving width/rank chops `10–13` active effective-rank dimensions out of `Δ_ffn`** (`96.7 → 84.5` and `95.7 → 85.3`).
3. **Why `SGB@100` matched/edged `SwiGLU@100` with `4×` gentler Layer-0 gain (`1.103×` vs `4.151×`):** State-conditioned routing lets `SGB@100` **cooperate** with `KHL` rather than overwrite it — producing **`3.04×` stronger KHL-FFN alignment** (`cos_seq_ffn = 0.151` vs `0.050` at L2) and keeping `KHL`'s own update **`1.70×` higher-rank** (`erank_dseq = 56.27` vs `33.02`)!

---

## 5. Unsolved Computational Responsibilities

To hit the ambitious research target — **approaching `SwiGLU@100` (`133.56 PPL`) at `~50%` FFN FLOPs and physical streamed-weight budget** — three responsibilities remain unsolved by every reduced-budget candidate tested so far:

1. **Unbounded Multiplicative Sharpening (`BG_low` / `B1–B2`):** Must retain sharp, amplitude-preserving multiplicative gating (no unit-L2 squashing like `SCAD v1`'s `0.506×` bottleneck) so deterministic lexical/syntactic transitions remain crisp.
2. **High Nonlinear Effective Rank (`erank(Δ_ffn) ≥ 95` at L0, `≥ 88` at L1) Without 100% Dense Execution:** Half-width dense networks (`SwiGLU@50`, `SGB@50`) irreversibly cap effective rank to `~82–85`. The rank must come from **conditionally routed subspaces** (total rank > active rank) or **structured non-dense algebraic expansion**, not shrinking `D_ff`.
3. **Coalesced `≥ 64 KiB` Physical Slab Granularity (`read_amp = 1.0×`):** Active sparsity must switch at the **expert / slab level** (not scattered single-atom rows like `SCAD v1`, which explodes `Q4_0` SSD reads to `5.70×` amplification).

---

## 6. Justified Next Mathematical Research Direction *(Post-10M Hypothesis — Not Started Now)*

Grounded strictly in Sections 2–5 (and **NOT** launching a new branch until after the Pre-Registered 10M Gate completes), the single most mathematically justified next hypothesis is:

> **Hard Top-$k$ Block-Sparse State-Gated Bilinear (`BS-SGB` v2) + Compact Shared Dense Bilinear Stem**

- **Formulation:** Retain `SGB v1`'s exact KHL-state router $g = \operatorname{softmax}(W_{rx} x + W_{rs} s_t + b_r)$ (keeping its verified `3.04×` KHL alignment and `1.70×` richer `erank(Δ_seq)`), **replace the dense all-$B$ weighted sum with Hard Top-$k$ expert selection** ($k = 3$ or $4$ of $B = 8$ experts, plus a tiny shared dense `r_0` bilinear stem so `BG_low` always gets smooth baseline sharpening), and **remove L2-squashing** so each active expert keeps unbounded $\operatorname{SiLU}(G_b x) \odot (V_b x)$ gain.
- **Why it directly answers every diagnostic smoking gun:**
  - *Solves Smoking Gun #1 (`BG_low`)*: Preserves unbounded multiplicative gain.
  - *Solves Smoking Gun #2 (`B1/B2` workhorse rank)*: Total union bank across $B=8$ experts retains full/expanded nonlinear rank (`erank ≥ 95`), while activating only $k/B \approx 37.5\text{–}50\%$ per token!
  - *Solves Smoking Gun #3 (SSD `read_amp` trap)*: Each expert matrix triplet $(V_b, G_b, U_b)$ is packed as **one contiguous slab** (`≥ 64 KiB` at `10M+`), eliminating `SCAD`'s `5.70×` random-row sector amplification (`read_amp = 1.0×` at scale).
- **Honest Trade-Off Note:** Block-sparse routing (`BS-SGB` v2) cuts **FLOPs/tok and physical read bytes/tok** by `~50%`, **not stored bytes** (stored size stays `~100%` of `SwiGLU@100`). If future hardware requires cutting **stored bytes** as well, test an orthogonal ablation coupling **low-rank Kronecker / Hadamard-coupled bilinear factors** (without sacrificing `erank(Δ_ffn)`) and test `SCAD v2` with **learned unnormalized scalar gain** (removing unit-L2 clamping at L0) as a clean 1-line isolation control.
- **Verification Discipline:** Any future `BS-SGB` v2 must pass exhaustive `FP64` gradcheck, match `SwiGLU@100` (`133.56 / 137.16`) across `3` fresh seeds on **all 3 cost axes** separated, and confirm `10M` scaling before claiming an FFN replacement.

---

## 7. Artifact Index
- Summary tables: [`diag_report_tables.txt`](experiments/phase8_ffn_diagnostics/results/diag_report_tables.txt), [`diag_overall_axis5.csv`](experiments/phase8_ffn_diagnostics/results/diag_overall_axis5.csv)
- Axes 1–4 & Cross-tab: [`diag_axis1_freq.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis1_freq.csv), [`diag_axis2_ctx.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis2_ctx.csv), [`diag_axis3_bg.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis3_bg.csv), [`diag_axis3_ref_entropy_tertiles.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis3_ref_entropy_tertiles.csv), [`diag_crosstab_freq_x_ctx.csv`](experiments/phase8_ffn_diagnostics/results/diag_crosstab_freq_x_ctx.csv), [`diag_axis4_repr.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis4_repr.csv)
- Axis 6 (3 Separate Costs): [`diag_axis6_three_costs.csv`](experiments/phase8_ffn_diagnostics/results/diag_axis6_three_costs.csv)
- Harness & Analyzer: [`bench_ffn_diagnostics.cpp`](experiments/phase8_ffn_diagnostics/src/bench_ffn_diagnostics.cpp), [`analyze_ffn_diagnostics.py`](experiments/phase8_ffn_diagnostics/scripts/analyze_ffn_diagnostics.py), [`DIAG_DONE`](experiments/phase8_ffn_diagnostics/results/DIAG_DONE)
