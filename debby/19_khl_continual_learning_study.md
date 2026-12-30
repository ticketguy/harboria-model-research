# Doc 19 — KHL Continual Learning & Knowledge Preservation Study (`Phase 8 CL`, `v1.0 Final`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **COMPLETE (`CL_DONE`):** `CL-1` (`24/24` runs, 3 seeds, `naive` vs `replay10`) and `CL-2` (`12/12` runs, 3 seeds, multi-capability transfer), executed via 4-way parallel `OMP_NUM_THREADS=1` pool ([`run_cl.sh`](experiments/phase8_continual_learning/scripts/run_cl.sh)).  
> **Relationship to Earlier Work:** Directly executes the research directive in [`15_continual_learning_and_knowledge_preservation.md`](15_continual_learning_and_knowledge_preservation.md) and resolves Gap `G14` in [Doc 15](15_full_stack_khl_architecture_map_and_gap_analysis.md), using the Stage 1B native FFN winner `f2_state_gated_bilinear` ([Doc 16](16_khl_native_nonlinear_computation_report.md)).  
> **Discipline:** Separates *within-sequence working memory* (`S_t, P_t`) from *across-stage parametric retention* (`W_q, W_k, W_v, W_o, FFN, W_head`), tags `[Demonstrated]` vs `[Exploratory]`, and flags honest methodological/LR caveats.

---

## Executive Summary (Plain English)

Does KHL's fixed-size recurrent memory protect a model from **catastrophic forgetting** when trained sequentially on brand-new domains (`Stage A → Stage B → Stage C`)? `Phase 8 CL` tested this directly — no hand-waving, 3 seeds per condition, comparing `khl_v3_base`, `rope_base`, `b2_swiglu`, and `b2_native` (`f2_state_gated_bilinear`):

1. **`[Demonstrated]` Honest Core Verdict — Episodic State (`S_t, P_t`) Does NOT Eliminate Parametric Forgetting:** When trained sequentially on 3 real book domains (`CL-1`) with **0% replay (`naive`)**, `khl_v3_base` forgot **`+35.63 ± 3.56 PPL`** on Domain A (`66.44 → 102.07`), comparable to `rope_base` (`+29.07 ± 5.80`, `73.17 → 102.24`). Within-sequence working memory (`S_t, P_t`) solves *in-context* retention and overwrites, **not** gradient drift in shared weights (`W_head`, projections, FFN).
2. **`[Demonstrated]` `khl_v3_base` Still Finished #1 on Overall Quality Across All 3 Domains (`3/3` Seeds):**
   - Under `naive`: `khl_v3_base` achieved the best 3-domain average end PPL (**`103.91 ± 0.94`** vs `rope_base` `108.18 ± 1.41`, **`-4.27 ± 1.10 PPL`**, `3/3` wins).
   - Under `replay10` (just `10%` experience replay): `khl_v3_base` widened its lead to **`93.63 ± 0.82`** vs `rope_base` `98.88 ± 0.30` (**`-5.25 ± 0.76 PPL`**, `3/3` wins), cutting Domain A forgetting by **`76%`** (`+35.63 → +8.57 PPL`).
3. **`[Demonstrated]` Most Forgetting Is Masking, Not Permanent Erasure:** Just **15 fine-tuning steps** on Domain A (`A_rec15`) recovered **`78.9%`** of Domain A's loss for `khl_v3_base` (`102.07 → 73.83` naive; `75.01 → 68.37` replay10) and **`89.9%`** for `rope_base` (`102.24 → 76.43`), confirming that shared-head / distribution-shift masking accounts for most apparent forgetting.
4. **`[Demonstrated]` Honest Interpretation of `B2`'s "Positive BWT":** Under `replay10`, `b2_swiglu` (`BWT = +5.24`) and `b2_native` (`BWT = +7.17`) actually *improved* on Domain A after Stages B & C — **not** because `B2` is immune to forgetting, but because `B2` started under-converged on Stage A (`89.94 / 90.42` vs `khl_v3_base` `66.44`, per [Doc 17](17_khl_native_block_proposals_and_experiments.md) §3.4), so additional English exposure + `10%` replay finished training it (`MeanEnd = 102.10 / 101.88`, still behind `khl_v3_base` `93.63`). Inside `B2`, `f2` (`b2_native`) edged `SwiGLU` (`b2_swiglu`) slightly under `replay10` (`MeanEnd 101.88` vs `102.10`, `A@C 81.73` vs `83.04`).
5. **`[Exploratory]` `CL-2` Multi-Capability Transfer — Honest Step-Budget & LR Caveats:** Stage A (`1,200` steps @`B=4`) was too short for associative KV lock-in (`3.3–11.7%` vs `3.1%` chance), so zero-weight in-context transfer (`C_afterA_ic`) stayed near chance (`2.3–3.7%`). However, after Stage B book LM (`~53.1–54.1 PPL`), all KHL variants showed strong **forward transfer** into Stage C (`b2_native`: **`36.77 ± 14.72%`** up to `50.94%`, `khl_v3_base`: `28.44%`, `b2_swiglu`: `21.35%` vs `rope_base` `11.87%` — with explicit caveat that `CL-2`'s `2.0e-3` LR likely handicapped RoPE's induction head). Switching disjointly from LM (`tokens 0..63`) to KV (`tokens 64..258`) with `0%` replay caused massive `W_head` logit drift on Stage B across all models (`3.7K–33K PPL`, with `b2_native` degrading `5–9×` less than others).

---

## 1. Taxonomy & Experimental Protocol (Per Deliverable 1 & 2 of CL Directive)

To avoid collapsing distinct failure modes into a single "forgetting" number, we separate six mechanisms:
- **Episodic Working-Memory Interference:** Within-sequence collisions inside fixed `(S_t, P_t)` (measured in Phases 7B/7C/8B via `N=64, C3b, C4b`, *not* sequential weight forgetting).
- **Parametric Catastrophic Forgetting:** Performance drop on earlier distributions after gradient updates on later stages (`forget_A = A_afterC − A_afterA`, `BWT = -(forget_A + forget_B)/2`).
- **Representational Masking vs. Weight Erasure:** Distinguished by a **15-step fast recovery probe (`A_rec15`)** — rapid recovery (`>75%`) proves underlying representations survived and were mainly masked by output-head / late-layer shift.
- **Disjoint Output-Head Drift:** Severe perplexity spikes when consecutive stages train on non-overlapping vocabulary subsets (`CL-2` Stage B → C with `0%` replay).
- **Forward Transfer & Under-Convergence Artifact:** Positive gain on later stages from shared linguistic/structural features (`CL-2` Stage C > Stage A) vs apparent positive BWT when a slower-converging architecture (`B2`) was under-trained in Stage A.

### 1.1 Benchmarks & Strict Vault Isolation
- **`CL-1` (`src/bench_cl1_books.cpp`, `1M`, `V=2,048`, `D=128, H=8, L=3`):** Three disjoint real Project Gutenberg domains ([`cl_domain_manifest.json`](experiments/phase8_continual_learning/results/cl_domain_manifest.json); sealed vault `PG 164, 1232, 1260, 2554, 2680` strictly excluded; 85/15 train/test per book):
  - **Domain A (Philosophy, Economics & Science):** `PG 1497, 3300, 1228` (`1.28M` train / `226K` test toks).
  - **Domain B (Gothic, Sci-Fi & Adventure):** `PG 345, 84, 36, 2701, 1661` (`973K` train / `172K` test toks).
  - **Domain C (Social & Historical Realism):** `PG 2600, 1342, 98, 1184` (`2.04M` train / `361K` test toks).
  - **Schedule:** `350` steps/stage (`B=4, L=128`, cosine LR `3.0e-3`, `wd=1e-3`, clip `1.0`; AdamW moments reset cleanly between stages), evaluated on `64` held-out windows per domain after each stage, plus `15`-step recovery on Domain A (`lr=1.5e-3`). Protocols: `naive` (`0%` replay) vs `replay10` (`10%` probability per batch item sampled uniformly from prior stage train buffers; exact same total step/compute budget!).
- **`CL-2` (`src/bench_cl2_skills.cpp`, `126K`, `V=260, D=64, H=4, L=2`):** Sequential multi-capability transfer with `0%` replay: Stage A = Group 1 Associative KV+Update (`1,200` steps, keys `0..63`, vals `0..31`) → Stage B = Book LM (`600` steps, tokens `0..63`) → Stage C = Disjoint Group 2 KV+Update (`1,000` steps, keys `64..127`, vals `32..63`), cosine LR `2.0e-3`, `wd=1e-4`, plus zero-weight-update in-context check `C_afterA_ic` and `15`-step recovery `A_rec15`.

---

## 2. `[Demonstrated]` Experiment `CL-1` Results — 1M Sequential 3-Domain Books (`24/24` Rows, 3 Seeds)

Source: [`results/cl1_books_sequential.csv`](experiments/phase8_continual_learning/results/cl1_books_sequential.csv) (`mean ± SD` over seeds `1, 2, 3`). Lower PPL is better; `forget_A = A@C − A@A` (lower = less forgetting); `BWT` more positive = better retention.

### 2.1 `naive` Protocol (`0%` Experience Replay)

| Variant | FFN | Params | Time (`s`, 1T) | `A@A` | `B@B` | `C@C` | `A@C` | `B@C` | **`MeanEnd` (A,B,C)** | `forget_A` | `forget_B` | `BWT` | `A_rec15` (`rec%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`khl_v3_base`** | `swiglu` | `1,080,891` | `522.4 ± 13.2` | **`66.44 ± 0.65`** | **`110.31 ± 0.48`** | **`88.11 ± 0.98`** | **`102.07 ± 2.92`** | **`121.56 ± 0.69`** | **`103.91 ± 0.94`** | `+35.63 ± 3.56` | `+11.25 ± 1.12` | `-23.44 ± 2.14` | **`73.83 ± 1.57`** (`78.9%`) |
| `rope_base` | `swiglu` | `1,083,264` | `443.1 ± 14.4` | `73.17 ± 2.55` | `117.40 ± 1.08` | `94.31 ± 0.31` | `102.24 ± 3.31` | `128.00 ± 0.77` | `108.18 ± 1.41` | `+29.07 ± 5.80` | `+10.60 ± 1.84` | `-19.84 ± 3.73` | `76.43 ± 1.04` (`89.9%`) |
| `b2_swiglu` | `swiglu` | `1,084,731` | `523.0 ± 10.8` | `89.94 ± 1.60` | `125.82 ± 1.87` | `96.35 ± 0.89` | `107.22 ± 7.11` | `130.80 ± 1.43` | `111.46 ± 2.05` | `+17.28 ± 7.01` | `+4.98 ± 2.87` | `-11.13 ± 4.52` | `81.75 ± 1.35` (`153.6%`*) |
| `b2_native` | `f2@100` | `1,088,403` | `538.4 ± 10.2` | `90.42 ± 2.03` | `127.94 ± 0.24` | `96.87 ± 1.78` | `109.17 ± 4.08` | `130.87 ± 2.48` | `112.30 ± 2.42` | `+18.75 ± 3.74` | `+2.92 ± 2.59` | `-10.84 ± 2.95` | `82.30 ± 5.19` (`141.4%`*) |

### 2.2 `replay10` Protocol (`10%` Experience Replay, Matched Total Step Budget)

| Variant | FFN | Params | Time (`s`, 1T) | `A@A` | `B@B` | `C@C` | `A@C` | `B@C` | **`MeanEnd` (A,B,C)** | `forget_A` | `forget_B` | `BWT` | `A_rec15` (`rec%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`khl_v3_base`** | `swiglu` | `1,080,891` | `512.1 ± 16.8` | **`66.44 ± 0.65`** | **`112.86 ± 1.14`** | **`89.83 ± 0.83`** | **`75.01 ± 3.27`** | **`116.05 ± 1.05`** | **`93.63 ± 0.82`** | `+8.57 ± 3.60` | `+3.18 ± 0.14` | `-5.88 ± 1.86` | **`68.37 ± 1.12`** (`79.2%`) |
| `rope_base` | `swiglu` | `1,083,264` | `447.1 ± 7.8` | `73.17 ± 2.55` | `120.27 ± 1.24` | `96.02 ± 1.14` | `77.39 ± 0.77` | `123.23 ± 0.42` | `98.88 ± 0.30` | `+4.22 ± 3.02` | `+2.96 ± 1.05` | `-3.59 ± 2.02` | `71.13 ± 0.54` (`199.2%`*) |
| `b2_native` | `f2@100` | `1,088,403` | `528.8 ± 20.3` | `90.42 ± 2.03` | `131.44 ± 0.87` | `98.11 ± 0.84` | `81.73 ± 2.50` | `125.78 ± 0.90` | `101.88 ± 0.68` | `-8.69 ± 2.05` | `-5.65 ± 1.70` | `+7.17 ± 0.94` | `75.75 ± 1.95` (`0.0%`*) |
| `b2_swiglu` | `swiglu` | `1,084,731` | `510.4 ± 14.4` | `89.94 ± 1.60` | `129.40 ± 1.91` | `97.44 ± 0.95` | `83.04 ± 0.61` | `125.81 ± 1.74` | `102.10 ± 0.69` | `-6.90 ± 1.65` | `-3.58 ± 2.43` | `+5.24 ± 1.81` | `76.10 ± 1.23` (`0.0%`*) |

*(\*`rec_pct > 100%` occurs when 15 recovery steps push `A_rec15` *below* the original `A@A` due to accumulated general-English transfer; `rec_pct = 0.0%` when `forget_A <= 0` because no forgetting occurred relative to the under-converged `A@A` baseline.)*

### 2.3 Key Same-Seed Paired Findings (`CL-1`)
- **`khl_v3_base − rope_base` (exact paired delta, 3 seeds):**
  - `naive`: `A@A` **`-6.73 ± 2.67`**, `B@B` **`-7.09 ± 0.65`**, `C@C` **`-6.20 ± 0.68`**, `B@C` **`-6.44 ± 0.11`**, **`MeanEnd` `-4.27 ± 1.10 PPL` (`3/3` wins)**, `A_rec15` **`-2.60 ± 1.03`**. Yet `forget_A` was `+6.56 ± 6.63` larger (`BWT -3.60`), showing `khl_v3_base` acquires each domain deeper and therefore has more specialized headroom to lose under `0%` replay.
  - `replay10`: `A@C` **`-2.38 ± 2.64`**, `B@C` **`-7.18 ± 0.63`**, `C@C` **`-6.20 ± 0.31`**, **`MeanEnd` `-5.25 ± 0.76 PPL` (`3/3` wins)**, `A_rec15` **`-2.76 ± 1.66`**.
- **Effect of `10%` replay (cost = `~1.7–2.9 PPL` on new-stage `B@B/C@C` acquisition):** Cuts `forget_A` by **`-27.06 PPL` (`-76%`)** on `khl_v3_base` and **`-24.85 PPL` (`-85%`)** on `rope_base`, improving 3-domain `MeanEnd` by **`-10.28 PPL`** (`khl_v3_base`) and **`-9.30 PPL`** (`rope_base`) at **zero extra training steps**.
- **FFN effect (`b2_native` `f2` vs `b2_swiglu`):** `f2` did **not** introduce additional forgetting pathways — under `replay10`, `b2_native` beat `b2_swiglu` slightly on `A@C` (`81.73` vs `83.04`), `MeanEnd` (`101.88` vs `102.10`), and `BWT` (`+7.17` vs `+5.24`), and tied under `naive` (`BWT -10.84` vs `-11.13`).

---

## 3. `[Exploratory]` Experiment `CL-2` Results — 126K Multi-Capability Transfer (`12/12` Rows, 3 Seeds)

Source: [`results/cl2_skills_sequential.csv`](experiments/phase8_continual_learning/results/cl2_skills_sequential.csv) (`mean ± SD` over seeds `1, 2, 3`, `0%` replay).

| Variant | FFN | Params | `A@A` (%) | `C_ic` (0-upd %) | `B@B` (PPL) | `A@B` (%) | `A@C` (%) | `B@C` (PPL, drift) | **`C@C` (%)** | `A_rec15` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`b2_native`** | `f2@100` | `128,766` | **`11.67 ± 0.65`** | `2.29 ± 0.47` | `54.04 ± 0.08` | `6.67 ± 0.48` | `6.77 ± 1.10` | **`3,723 ± 2,733`** | **`36.77 ± 14.72`** | **`10.11 ± 1.54`** |
| `khl_v3_base` | `swiglu` | `126,254` | `3.33 ± 2.55` | `3.65 ± 0.65` | **`53.14 ± 0.40`** | `1.98 ± 0.65` | `2.29 ± 0.47` | `29,835 ± 11,578` | `28.44 ± 12.93` | `4.90 ± 1.57` |
| `b2_swiglu` | `swiglu` | `127,534` | `8.65 ± 3.21` | `3.33 ± 0.18` | `53.53 ± 0.21` | `3.02 ± 0.95` | `4.06 ± 1.62` | `33,009 ± 15,988` | `21.35 ± 20.83` | `4.27 ± 3.91` |
| `rope_base`* | `swiglu` | `126,532` | `10.31 ± 0.94` | `3.54 ± 1.26` | `54.06 ± 0.57` | `4.27 ± 0.65` | `8.23 ± 4.26` | `17,562 ± 12,173` | `11.87 ± 0.54` | `9.27 ± 1.54` |

*(\*Fairness caveat: `CL-2` used uniform `lr = 2.0e-3` across all architectures; Phase 4 [`phase4_needle_rope_lr_probe.log`](results/phase4_needle_rope_lr_probe.log) demonstrated that `RoPE` associative induction heads destabilize above `1.0e-3`, so `rope_base`'s flat `11.87%` Stage C score must NOT be claimed as an architectural defeat without re-tuning RoPE at `≤1.0e-3`.)*

### Honest Diagnostic Takeaways from `CL-2`
1. **Stage A under-budgeted (`1,200` steps @`B=4` vs `3,000` @`B=8` in Phase 8B):** No architecture achieved associative lock-in in Stage A (`3.3–11.7%`), preventing a valid test of zero-weight-update in-context acquisition (`C_afterA_ic ≈ 3.1%` chance). Future `CL-2` replications must train Stage A to a pre-registered competence threshold (`≥80%` on Group 1) before advancing to Stage B.
2. **Real forward transfer from language modeling to associative recall in KHL (`Stage C >> Stage A`):** After `600` steps of Stage B book LM, all 3 KHL variants jumped sharply in just `1,000` steps of Stage C (`b2_native` `11.7% → 36.8%`, Seed 1 hitting `50.94%`; `khl_v3_base` `3.3% → 28.4%`, Seed 3 hitting `38.12%`).
3. **Disjoint vocabulary shift destroys unprotected `W_head`:** Because Stage C targets never include Stage B book tokens (`0..63`), unregularized gradient steps push book logits sharply negative (`B@C = 3.7K–33.0K PPL`). Notably, **`b2_native` (`f2_state_gated_bilinear`) suffered `5–9×` less Stage B perplexity collapse (`3,723` vs `17.6K–33.0K`)** and retained higher `A_rec15` (`10.11%`) than `khl_v3_base` (`4.90%`) and `b2_swiglu` (`4.27%`).

---

## 4. Concrete Continual-Learning Recommendations (Evidence-Backed Only)
1. **Do NOT claim KHL's `(S_t, P_t)` state makes weights immune to catastrophic forgetting.** Keep the distinction crystal-clear: `(S_t, P_t)` gives `O(1)` *in-context working memory*; long-term *parametric* continual learning still requires **`~10%` experience replay** (which cut forgetting `76%` in `CL-1` at matched step cost).
2. **Protect `W_head` under disjoint task/modality shifts:** Never run pure `0%`-replay fine-tuning on disjoint vocab subsets (`CL-2` `B@C` blow-up); always mix a small anchor-language replay stream (`5–10%`) or freeze/regularize unused rows of `W_head`.
3. **For the upcoming `10M` Integrated Gate & Doc 20:** `khl_v3_base` won `CL-1` `3/3` seeds under both `naive` and `replay10`, and `f2_state_gated_bilinear` showed no extra forgetting liability (even slightly improving `CL-1 replay10` and `CL-2` forward transfer/retention inside `B2`). Both feed directly into the pre-registered Integrated Gate once Phase 8N Norm Reconstruction finishes.
