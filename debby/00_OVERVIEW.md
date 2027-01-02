# Plain-English Overview: What Debby’s Research Is Doing

**Author:** Debby · **Updated:** 2026-12-30

---

## 1. The Problem With Today’s AI (Transformers)

Almost every modern AI model uses the same 2017 design called a **Transformer**.

Think of a Transformer like a person who **never takes organized notes**. Instead, they spread every single page of the conversation out across a giant desk and re-read the entire desk from start to finish before saying every single new word.

* **It gets slower and heavier over time:** The longer the conversation gets, the bigger the desk gets. On an ordinary home computer (CPU), each new word takes longer and longer to produce.
* **It struggles with step-by-step tracking:** Because it only looks back at old pages rather than maintaining a live, structured "working scratchpad" in its head, it easily loses track of repeated state changes (like following a fast shell game where cups keep getting swapped around).

---

## 2. Our Goal

We are building a **new kind of AI brain from scratch**—without using the Transformer "attention" mechanism at all—designed to be:

1. **Constant speed on ordinary CPUs:** Whether a conversation is 50 words long or 50,000 words long, each new word takes the same tiny fraction of a millisecond.
2. **Sharp at remembering and updating facts:** If you tell it `"the red key is in the vault"`, distract it with lots of unrelated text, and later say `"actually, the red key moved to the kitchen"`, it cleanly replaces the old answer without mixing up `"red key"`, `"red coin"`, or `"blue key"`.
3. **Strong at step-by-step tracking:** It can follow long chains of swaps, moves, and updates far beyond the lengths it practiced on during training.
4. **Built from bare-metal math:** Written from scratch in pure C and C++ with zero black-box AI frameworks, and every single learning rule double-checked mathematically.

---

## 3. What We Tested in Phase 1

Rather than guessing, we surveyed real mathematics and physics (swapping rules, signal-filtering memory, wave/heat/fluid motion, and energy/entropy balance) and built **four completely different zero-attention AI brains** from scratch, plus **one standard Transformer** as a fair measuring stick.

We put all five through **three tough exams**:

* **Exam 1 — The Shell Game:** Track 5 items being swapped back and forth. Train on 12 swaps, then test on up to 128 swaps.
* **Exam 2 — The Look-Alike Memory Test:** Remember and update overlapping names (`red key`, `red coin`, `blue key`, `blue coin`) buried under 5× more distracting filler than seen during training.
* **Exam 3 — Reading Stories & CPU Speed Test:** Read mini-stories, answer factual questions at the end, and time how fast each brain runs on a normal CPU as text gets 4× longer.

---

## 4. What We Found (Honest Scorecard)

| Brain Design | Plain-English Idea | Shell Game | Look-Alike Memory | CPU Speed (4× Longer Text) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Standard Transformer** *(measuring stick)* | Re-reads every past word | Failed (random guess) | Weak on old facts (`2.3%`) | **79% slower** | Slows down as text grows; fails shell game |
| **Laplace Brain** | Multi-speed fading memory | Failed (random guess) | Failed (`6.9%`) | **Constant speed** | Fast, but can't swap or store sharp facts |
| **Householder-Delta Brain** | Built from swapping math | **Won (`94.4%` short / `74.0%` long)** | Inconsistent (`49%–75%`) | **Constant speed** | Only brain that solved swaps, but similar names interfere |
| **Kalman-Laplace Brain** | Built from signal-filtering math | Failed (random guess) | **Crushed it (`99.1%–99.9%`)** | **Constant speed** | Eliminated name mix-ups completely, but can't do swaps |
| **Physics Flow Brain** | Heat, fluid flow & energy slots | Failed (random guess) | Failed (`6.8%–8.3%`) | Constant speed (unstable on stories) | Honestly ruled out as a main backbone |

### Three Key Takeaways
1. **Constant-speed CPU execution is real:** Every new zero-attention brain stayed flat in speed as text grew 4× longer, while the standard Transformer slowed down by 79%.
2. **Each winning math solved a different half of intelligence:** Swapping math (`Householder-Delta`) solved step-by-step state tracking; signal-filtering math (`Kalman-Laplace`) solved confusion-free fact memory and updates (`99.9%`).
3. **We caught a training trap in Exam 3:** When trained briefly on full stories where 93% of words were filler, *every* brain spent its effort learning filler grammar instead of fact retrieval.

---

## 5. Phase 2 Breakthrough — Our Unified Zero-Attention Brain (`KHL-v2`)

In Phase 2, we merged the two Phase 1 winners into **`KHL-v2`**—including a crucial fix so that whenever items swap places, the memory's "confidence map" ($P$) swaps right along with them ($H P H^T$), plus a selective forgetting dial for natural language.

We also audited our Transformer measuring stick (confirming `RoPE-Transformer` scores **100%** on 3-swap games so we know the code is bug-free) and ran a brand-new **Real Natural English** test (100,000 training characters, 24,000 completely unseen test characters):

* **Real Natural English (`3×` longer unseen text):** **`KHL-v2`** finished **1st overall (`2.238` bits/char)**—beating the same-sized modern `RoPE-Transformer` (`2.728`) and even beating a **4-layer `RoPE-Transformer` with 56% more parameters (`2.530`)**, while running **3.5× faster on CPU at 512 characters** (`37.0` vs. `129.3 µs/char`).
* **Look-Alike Memory (`5×` distractions):** **`KHL-v2`** finished **1st overall (`99.6% / 99.8%` short, `96.4% / 100.0%` under 5× distractions)**, and jumped from `70.5%` to **`92.0%`** on updates made *after* 6 live swaps.
* **Shell Game:** With a neutral swap-gate start, 2 of 3 `KHL-v2` seeds hit **`100%` at 12 swaps, `99%` at 32 swaps, and `75%–83%` at 64 swaps** (average `82% / 73% / 59%`).

Full plain-English breakdown (including honest remaining weaknesses): **[03_phase2_layman_report.md](03_phase2_layman_report.md)**.

---

## 6. Phase 3 — Real Books (19 MB), Scaling Up (`350K → 4M`) & Live `100M` CPU Test

To move beyond tiny snippets, we upgraded our C11 engine to multi-core `float32` AVX-512, trained a `2,048`-word-piece BPE tokenizer on **19.0 MB of full Project Gutenberg books** (13 train books, 4 completely separate unseen test books), and tested **`KHL-v3`** head-to-head against modern **`RoPE-Transformer`**:

* **Real Books Scaling Ladder (`350K → 1.26M → 3.97M` params):** **`KHL-v3` beat `RoPE-Transformer` at every single size** on 4× longer unseen book chapters (`170.7 vs 208.1`, `150.8 vs 208.9`, and **`175.4 vs 228.3`** perplexity)—improving on longer chapters where `RoPE` got worse.
* **Live `100M`-Parameter Real-System CPU Test (`99.6M` `KHL-v3` vs. `91.6M` `RoPE-Transformer` on 4 CPU cores):**
  * Live `100M` full training step passed cleanly (`6.65s`, loss dropped with zero NaNs).
  * Working memory at `4,096` tokens: **`2.32 MB`** for `KHL-v3` vs. **`288.00 MB`** for `RoPE-Transformer` (**124× less memory**, constant forever!).
  * Live speed at `4,096` tokens: **`19.1` tokens/sec** (`52.4 ms/tok`, flat) for `99.6M KHL-v3` vs. **`8.6` tokens/sec** (`116.7 ms/tok`, 2.55× slower) for `91.6M RoPE-Transformer`.
* **Long Needle-in-a-Real-Book (`9,600` chapters, up to `1,024` tokens):** `KHL-v3` slightly edged out `RoPE-Transformer` at `256`–`512` tokens (`12.5% vs 10.6%`) and `8`–`12` needles, but **both models stayed low (`9%–15%`) when trained cold without pre-training on English first**—identifying pre-train → needle fine-tuning as our next experiment.

Full plain-English report: **[04_phase3_real_books_and_scale_report.md](04_phase3_real_books_and_scale_report.md)**.

---

## 7. Phase 4 — Separating Design from Speed, Calibrated Memory & Full Audit Gate

Before modifying `KHL-v3` or training a real 100M model, we ran the strictest verification suite in the project (preserving `KHL-v3`'s exact math untouched) to answer an independent audit and separate architectural merit from CPU speed:

* **1M-Tier Head-to-Head (`~1.08M` matched params, 3 seeds, equally optimized `RoPE-Transformer`):** After optimizing `RoPE-Transformer` with precomputed lookup tables and cache-friendly AVX-512 attention, `RoPE` actually trained **16%–23% faster** than `KHL-v3` at length 128. Even so, **`KHL-v3` passed our pre-registered pass mark (`3/3` seeds) in BOTH regimes**:
  * **Same Data (`204,800` book words):** `KHL-v3` **`135.61`** vs `RoPE` `150.69` vs `Householder-Delta` `154.54` (proving the Kalman + Laplace block earns its place!).
  * **Same CPU Time (`45.0s`):** Even while reading 19% fewer words, `KHL-v3` still won `3/3` seeds (`158.85` vs `161.40` RoPE).
  * **Honest Context Check (Exact Same 5,120 Target Words at `1×` vs `4×`):** `RoPE` degraded by **`+31.4` PPL**, while `KHL-v3` stayed completely flat (`Δ = +0.00 ± 0.01`)—no collapse, and honestly no extra gain yet from tokens 129–512 ago at this training length.
* **Calibrated Passcode-Needle Ladders (`3` seeds each, fair task-tuned `lr = 1.0e-3`):**
  * *Short-gap training (`~16` tokens):* All three solved 4 passcodes + 2 updates to **`100%`** at `~264K` tokens; at `32×` (`512` tokens) `RoPE` dropped to `25.4%` while `KHL-v3` held `93.5%` (`99.6%` overwrites).
  * *Mixed-distance training up to `512` tokens → tested to `2K`:* **`RoPE` fully recovered to `100.0%` at `@512` ID** and led on high-density `12–16` passcodes inside `@512` ID (`97.6% / 94.6%` vs `KHL-v3`'s `79.6% / 64.8%`). **Beyond training (`@1K` & `@2K`), `RoPE` collapsed again (`71.7% / 36.3%`) while `KHL-v3` held `99.8% / 99.7%` (`100.0%` on overwrites)**—proving `KHL-v3` handles much longer text than it was trained on.
* **All 6 Independent Audit Checks Passed:** 100% of KHL-v3's 1,634 parameters verified in double precision (`12/12 PASS`, `MaxRelErr ≤ 6.1e-7`); 16,384 straight steps in `float32` with `0` NaNs and machine-epsilon symmetry (`7.45e-8`); fixed `O(1)` total 100M decoder memory (`2.390 MB` at both 4K & 16K vs `1,152 MB` for RoPE); **16,384-token real-prefix CPU decode (`15.10s` for KHL-v3 vs `73.25s` for RoPE — `9.7×` faster at 16K)**; and full SHA-256 corpus manifest (`results/corpus_manifest.json`).

Full plain-English report: **[05_phase4_rigorous_audit_and_h2h_report.md](05_phase4_rigorous_audit_and_h2h_report.md)**.

---

## 8. Phase 5 — Untapped Math & Physics Shootout & Breaking the 16-Fact Wall (`KHL-v4`)

To fix `KHL-v3`'s high-density drop at `12–16` simultaneous passcodes (`79.6% / 64.8%` vs `RoPE`'s `97.6% / 94.6%` at `@512` ID), we built and 100%-FP64-verified **three completely different zero-attention math/physics designs** from scratch (`~105K` matched params on Needle, `~1.08M` on 1M real books):

1. **Sets & Combinatorics (`Comb-Set-Delta`, 6-of-64 sparse subsets):** Jumped to `87.3%` at `16p @512` and `85.8%` at `16p @1K` OOD (strong runner-up), though weaker on real books (`154.36`).
2. **Bochner Laplace Distance (`Spectral-Laplace`, Cauchy $L_1$ + Gaussian $L_2$ wave lifting, `M=64`):** **Clear Stage 1 winner!** Shattered the 16-fact wall at **`96.6%` at `16p @512` ID** (edging out `RoPE`'s `96.1%`!) and **`93.0%` at `16p @1K` OOD** where `RoPE` crashed to `48.0%`, while already beating `RoPE` on 1M real books (`150.12` vs `151.41`).
3. **Statistical Physics (`Thermo-Metric-Slot`, Helmholtz free-energy / Boltzmann slots):** **Honestly falsified (`20.5% @512`, `11.9%` at `16p`)** due to vanishing gradients through nested softmaxes over 512 recurrent steps.

**Stage 2 Integration (`KHL-v4 (Spec-Lap)` — Bochner Spectral-Laplace `M=48` + $O(M)$ Diagonal Kalman + 1D Laplace Bank, 3 seeds):**
* **Shattered `KHL-v3`'s capacity wall:** `12p / 16p @512 ID` jumped from `79.6% / 64.8%` to **`96.5% / 88.0%`** (peaking at **`98.8% / 96.1%`** on Seed 2), while holding **`92.8% / 85.0%`** at `@1K` OOD (Seed 2: **`97.0%`** vs `RoPE`'s `48.0%`) and **`100.0%` on overwritten facts up to `2K`** across all 3 seeds.
* **1M Real Books (3 seeds):** Cut perplexity by `7.0` points over standalone `Spectral-Laplace` (`150.12 → 143.09`) and **beat `RoPE-Transformer` on 3/3 seeds Same-Data** (`143.09` vs `150.61` @1x; `143.07` vs `183.20` @4x, with strictly negative `Delta(4-1)` on 3/3 seeds).
* **Exact honest trade-off discovered:** `KHL-v3` still leads on dense prose (`135.69` Same-Data, `158.57` Same-Time) because its dense `16×16` off-diagonal $H P_t H^\top$ covariance captures correlated English words better than `KHL-v4`'s diagonal $p_t$ (`143.09` Same-Data, `176.51` Same-Time). This points directly to **Phase 6 (`KHL-Hybrid`)**: splitting heads inside the same layer (50% dense $H P_t H^\top$ prose heads + 50% `Spectral-Laplace M=64` exact-fact heads).

Full plain-English report: **[06_phase5_spectral_khlv4_report.md](06_phase5_spectral_khlv4_report.md)**.

---

## 9. Phase 6A — 50/50 Split-Head `KHL-Hybrid`, `Gated DeltaNet` (`d=16` & `d=32`), and Sealed Milestone Vault

To test whether splitting heads 50/50 keeps `KHL-v3`'s real-book power while adding `Spectral-Laplace`'s 16-fact capacity—and to benchmark openly against our closest published relative, **`Gated DeltaNet`**—we ran 8-way FP64-verified head-to-heads with pre-registered pass marks and locked a **Sealed Milestone Test Vault** (`3.56 MB`, 5 brand-new unseen books with zero author overlap, reserved strictly for `10M`/`100M` milestones):

* **`KHL` vs. `Gated DeltaNet` (`d=16` and `d=32`):** On 1M real books Same-Data, **`KHL-v3` (`135.69`) beat `Gated-DeltaNet (d=16)` (`155.01`) by `19.3` points**, and **`KHL-Hybrid (50/50)` (`140.34`) beat it by `14.7` points** (and beat `RoPE-Transformer` `150.61` by `10.3` points on 3/3 seeds). On Seed 1 vs. Seed 1, doubling `Gated-DeltaNet` to `d=32` improved Same-Data (`153.71 → 145.35`), Same-Time (`173.43 → 155.67`), and `16p @512` (`63.0% → 77.7%`), yet `KHL-v3` (`136.06`) and `KHL-Hybrid` (`142.36`) still beat it per token and `Spectral-Laplace` (`96.6% / 93.0%`) beat `GDN-d32` by `+18 pts` on 16 passcodes.
* **Honest Pass/Miss on 50/50 Split Heads:** `KHL-Hybrid (50/50)` **passed** against `RoPE` and `GDN-d16` on 1M Books Same-Data (`140.34`) and `16p @1K` OOD (`79.2%` mean, Seed 1 **`93.0%`** vs `RoPE 48.0%`), but **missed** our `≤ 2.5` PPL prose pass mark vs `KHL-v3` (`+4.65` PPL), missed Same-Time `@1x` (`170.54` vs `RoPE 162.29`), and missed `≥ 85%` on `16p @512` (`81.0%` mean: Seed 1 `94.4%`, Seed 2 `82.3%`, Seed 3 `66.2%`).

Full plain-English report: **[07_phase6a_hybrid_and_deltanet_report.md](07_phase6a_hybrid_and_deltanet_report.md)**.

---

## 10. Phase 6B-2 — The Missing `d = 32` Control (`KHL-v3 d=32` & `Gated DeltaNet d=32`, 3 Seeds)

Before adding an extra Spectral-Laplace branch to `KHL-v3`, we tested the clean single-variable control first: **exact untouched `KHL-v3` with head state doubled to `d = 32`** (and ran 3 full seeds of `Gated-DeltaNet d=32` too), tracking speed and persistent sequence-state memory while keeping our Sealed Milestone Vault locked:

* **1M Real Books — Same Data (`204.8K` tokens, 3 seeds):** **`KHL-v3 (d=32)` (`1.080M` params, `99.0 KB` fixed state, `3,150 tok/s`) set a new all-time best of `133.25` @1x / `133.25` @4x**—beating `KHL-v3 (d=16)` (`135.69`, `51.0 KB` state) on all 3/3 seeds, beating 3-seed `Gated-DeltaNet (d=32)` (`141.83`, `49.5 KB` state) by `8.58` PPL, and beating `RoPE-Transformer` (`150.61 / 183.20`, `768.0 KB` KV cache @512) by **`17.36` PPL @1x** (`49.95` PPL @4x).
* **1M Real Books — Same Time (`45.0s` CPU, 3 seeds):** Running 3 seeds of `Gated-DeltaNet (d=32)` resolved its 1-seed outlier (`161.72` 3-seed mean)—confirming **`KHL-v3 (d=16)` (`158.57`) is still #1 overall on 3-seed Same-Time**, while `GDN-d32` (`161.72`), `RoPE` (`162.29` @1x / `193.70` @4x), and `KHL-v3 (d=32)` (`162.54` @1x / `162.55` @4x) sit in a virtual tie at `1×` (and all KHL/GDN models beat `RoPE` by `~31–35` PPL at `4×`).
* **Passcodes (`3` seeds, `33.0 KB` fixed state vs `RoPE` `1,024 KB` @2K, `9,752 tok/s`):** `KHL-v3 (d=32)` held **`100.0%` at `@1K` and `99.7%` at `@2K`** (`100.0%` overwrites across 3/3 seeds) and jumped cleanly and consistently on `12p / 16p` to **`88.9% / 73.8%` at `@512` ID** (`+9.3 / +9.0` pts over `d=16`, tight `< 2%` variance) and **`86.7% / 74.8%` at `@1K` OOD** (`+16.6` pts over `d=16`, `+26.8` pts over `RoPE 48.0%`).
* **Clear Scientific Answer:** `d = 32` gives our best-ever real-book model (`133.25`) and eliminates seed instability, but `16`-passcode recall still stops at `73.8% @512` / `74.8% @1K` (vs `RoPE` `94.6%` and `Spectral-Laplace` `96.6%`). Note that our linear-rank explanation ($H \times d = D$) remains a **hypothesis**—training on only `2–4` passcodes could also hold linear-key models back.

Full plain-English report: **[08_phase6b2_khlv3_d32_control_report.md](08_phase6b2_khlv3_d32_control_report.md)**.

---

## 11. Phase 6B-1 — Additive Spectral-Laplace (`KHL-v3+SpecAdd`) & Frozen `10M` Decision

We ran the final pre-10M architecture gate: bolting a parallel additive `Spectral-Laplace (M = 64)` branch onto **100% untouched `KHL-v3 (d = 16)`** (all heads intact, `100%` FP64 gradcheck `2,354/2,354`, matched params, 3 seeds) against four strict pre-registered pass marks:

* **Passcodes (`49.0 KB` fixed state, `12,047 tok/s`):** Cured the 50/50 hybrid's seed variance and lifted `12p / 16p @512 ID` to **`94.9% / 87.6%`** (`90.0%, 85.6%, 87.2%`) and `16p @1K OOD` to **`83.9%`** (vs `RoPE 48.0%`), with `100.0% @1K` and `100.0%` overwrites—but missed the pre-registered `≥ 90.0%` (`16p @512`) and `≥ 99.0%` (`4p @2K`, scored `97.0%`) pass marks.
* **1M Real Books (`147.0 KB` fixed state, `2,463–2,969 tok/s`):** Beat `KHL-Hybrid`, `Gated-DeltaNet (d=32)`, and `RoPE` on 3/3 seeds Same-Data (`139.84`), but the extra branch's parameter & compute tax missed `≤ 135.69` Same-Data (`+4.15` PPL) and `≤ 158.57` Same-Time (`174.05`, `+15.48` PPL).
* **Frozen `10M` Architecture Decision:** Under our pre-registered rule, we **freeze plain `KHL-v3 (d = 16)`** (`#1` on Same-Time CPU `158.57`, `135.69` Same-Data, `51.0 KB` fixed state, `99.8% @1K / 99.7% @2K`) for the **`10M` scale run**, record high simultaneous passcode load (`12–16` passcodes) as a known limit, and keep the **Sealed Milestone Test Vault** locked until `10M` evaluation.

Full plain-English verdict report: **[09_phase6b1_specadd_verdict_report.md](09_phase6b1_specadd_verdict_report.md)**.

## 12. Phase 7A — Verifying Our Own Limits (Passcode Curriculum & Staggered Decay)

With **no architecture change**, we re-trained `KHL-v3 (d = 16)` and RoPE on a denser passcode curriculum (2–8 → 2–12 instead of 2–4), 3 seeds each:

* **The 16-passcode "wall" was mostly the training curriculum:** KHL went from `64.8%` to **`93.9%`** at `16p @512` (all seeds > 90%) and `92.3%` at `16p @1K`, with `100%` at every distance up to 2K.
* **Fair comparison with RoPE on the same curriculum:** RoPE leads in-window at `99.5%` (a gap of about 5.6 points) but drops beyond its training length (`55.8%` at `16p @1K`, `37.7%` at 2K distance), while using `2,048 KB` against KHL's `17 KB`.
* **Staggered decay init (`b_g3` 1.5→6.0, zero params):** books `135.13` vs `135.69` same-data. The same-session same-time gain (`143.20` vs `146.42`) is CPU-speed noise. It is harmless, so we keep it as the default init.
* **Frozen 10M recipe:** `KHL-v3 (d = 16)` + staggered decay init + dense curriculum + training length 128.

Full report: **[10_phase7a_curriculum_and_decay_report.md](10_phase7a_curriculum_and_decay_report.md)**.

---

## 13. Phase 7B — KHL-v3 Memory Capacity, Saturation & Interference Characterisation

Preserving our frozen 10M recipe untouched, we built a dedicated `128`-key × `64`-value held-out capacity suite (`25%` unseen `(key, val)` combinations from the shared vocabulary, exact streaming equivalence self-test, 3 seeds) to characterise untouched `17 KB` `KHL-v3 (d=16)`'s associative memory boundary, interference behavior, and distance resilience (distinct from general-purpose language modelling):

* **Demonstrated Reliable Capacity (`Exp A`):** Untouched `17 KB` `KHL-v3` reliably holds **`32` simultaneous unseen fact combinations (`98.1%` at `1K`, `100.0%` at `4–16`, `99.65%` at `24`)**—double the old 16-fact ceiling. Measurable degradation starts at `48` (`88.2%`), saturation plateaus at `64` (`74.5%`, `~47.4` effective facts), and exact recall crosses `<50%` failure at `96` (`48.6%`) with **smooth gradual crowding (never sudden collapse)**.
* **Curriculum Density & Duration (`Exp B`):** At matched step `5,200` (`L=512`), denser curriculum (`high_cap`) jumped `N=64` from **`16.5%` → `57.0%`** ($N_{\text{eff}}$ `9.7 → 36.1`, **`3.72×`**) before ever seeing `N > 48`; extending to step `7,600` lifted peak effective facts from `14.9` to `47.4` (`3.18×`) alongside higher state-matrix rank usage (`erank(S) 5.07 → 8.35`) and halved write-on-write interference (`1.37 → 0.78`).
* **Distance Resilience to `8,192` Tokens (`Exp D`):** While `RoPE` leads inside its `512`-token window (`99.6%` at `N=64` in `512 KB`), vanilla `RoPE` (without YaRN/NTK scaling) drops to chance (`0.3%–1.6%`) at `4K–8K` (`8,192 KB`, `1,704 µs/q`). `KHL-v3` stays flat at **`17 KB` (`482×` smaller)** and **`~130 µs/q` (`13.1×` faster)**, holding **`99.9%` at `16` facts and `95.6%` at `32` facts at `4K`**, and **`95.6%` at `16` facts (`100.0%` on 4-fact overwrites) at `8K`**, with flat write-order retention (`98.1%` oldest vs `98.1%` newest, `Exp C`).
* **Root Cause, Exploratory Screens (`n=1`) & 3-Seed `low_tau` Discovery (`n=3`):** Writing succeeds (`93.0%` immediately at `N=64`); the bottleneck is **write-on-write matrix crowding** inside `16×16` state matrices. Single-seed screens (`n=1`) strongly favor width/head area (`d32_H4 66 KB`: `98.4% @N=48, 91.3% @N=64`) over depth (`L=4`: `55.3%`). Most importantly, a **3-seed-verified zero-parameter Householder init (`b_g4 = -2.0`, `arch_low_tau`, `17 KB`)** jumped `N=64` at step `5,200` by **`+21.0 pp`** (`55.4% → 76.4%`, `tau: 0.548 → 0.102`, filler drift `14.6×` lower)—pending $S_5$ swap and real-book validation before any change to the frozen 10M recipe.

Full plain-English + technical report (with 6 publication figures): **[11_khlv3_capacity_saturation_report.md](11_khlv3_capacity_saturation_report.md)**.

---

## 14. Phases 7C–8 — Full-Stack Reconstruction (`Docs 12–26`)

After mapping all 12 jobs inside a modern AI foundation model ([Doc 15](15_full_stack_khl_architecture_map_and_gap_analysis.md)), we retired bare numbered experiment labels in favor of mathematics-first names ([Doc 24](24_research_naming_convention_and_taxonomy.md)) and tested every single piece honestly on fresh seeds:

* **Wrap Fix & `split_tau` (`Phase 7C`, [Doc 12](12_phase7c_low_tau_validation_report.md)):** Fixed a cross-head shift leak (`+1.63 pp` @1K OOD `3/3`) and proved splitting heads (`H=4 split_2_2`) keeps `3/3` shell-game tracking while boosting overwrites `+13.3 pp`.
* **FFN Replacement Shootout & Diagnostics (`Phase 7D` + `Doc 25`, [Doc 16](16_khl_native_nonlinear_computation_report.md), [Doc 25](25_ffn_responsibility_diagnostic_and_next_math_direction.md)):** Screened `11` Debby mechanisms plus Sloane's external `Givens-CRF` anchor. Full **`SGB v1@100`** (`133.01` vs `133.56` `SwiGLU@100`) edged `SwiGLU` on Books quality at `+1.2%` stored bytes / `+1.4%` FLOPs. **Honest diagnostic finding:** neither half-width `SGB@50` (`142.89`) nor `SCAD@50` (`146.60`) replaces `SwiGLU@100` yet — low-entropy deterministic transitions (`BG_low`) lose `5.65×–5.88×` more than high-entropy tokens, `SCAD@50` suffers `0.506×` amplitude starvation plus `5.70×` `Q4_0` SSD amplification, and Stage 0 zero-FFN ST stays marked `[Exploratory / n=1]`.
* **Custom Normalization Breakthrough (`Phase 8N`, [Doc 23](23_custom_normalization_reconstruction_report.md)):** **`RSLN v1`** (`g·x / (softplus(c) + mean|x|)`, zero `sqrt`, zero `tanh`, **`−98.4%` norm params**) beat `RMSNorm` on **`3/3` seeds** across `p3` (`−3.64 PPL`), unseen `val13` (`−5.34 PPL`), and `BPB` (`−0.0111`).
* **Optimizer, Memory Blocks & Continual Learning ([Docs 17–19](17_khl_native_block_proposals_and_experiments.md)):** **`Geo-AdamW v1` (`P4`)** won `3/3` at zero cost; **`DQ-KHL`** (`b1_unified_noffn`) set a `126K` memory record (`98.38% N32`, `88.75% C4b`); **`Phase 8 CL`** ([Doc 19](19_khl_continual_learning_study.md)) proved episodic memory does *not* stop parametric forgetting (`+35.63` vs RoPE `+29.07`), yet `KHL-v3` won `3/3` `MeanEnd` (`93.63` vs `98.88` with `10%` replay, `−76%` forgetting).
* **Custom AVX-512 CPU Kernels & Real `O_DIRECT` SSD Streaming ([Doc 26](26_custom_simd_kernel_and_ssd_streaming_benchmark.md)):** Hand-written C11 AVX-512 reached **`9,337.1 tok/s`** at `1M` and **`1,652.9` dense / `2,211.4 tok/s` sieve** at `10M` (`4T, L=512`), `8.25×–8.91×` faster training GEMMs (`240 GFLOP/s`), and real `O_DIRECT` `1,411.6 MB/s` at `QD=16` (`1 MiB` slabs) while proving `512 B` random reads suffer **`8.0×` sector amplification** and `100B–1T` streaming remains a bandwidth-physics **design hypothesis**.

---

## 15. Final Pre-Registered `10M` Candidate Gate & Go/No-Go Package ([Doc 20](20_khl_native_foundation_model_spec_and_roadmap.md))

Before scaling to `10M`, we locked a strict **5/5 binary pass mark** ([`PREREGISTERED_GATE_PROTOCOL.md`](experiments/phase8_10m_gate/PREREGISTERED_GATE_PROTOCOL.md)) on **fresh untouched seeds `7, 8, 9` (`701, 802, 903` for `S5`)**, with `FP64` gradcheck `TOTAL FAILED: 0` and **no unverified surprise routing or `50%` FFN claim**:

| Model | `p3_1x` SD | `val13_1x` SD | `45s` ST (`4T`) | PC `N32 / N64 / C3b` | `S5 L=12 / L=32` | Norm Params (`1M` → `10M C11`) | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Frozen KHL-v3`** *(Protected Control)* | `131.98` | `135.79` | `161.43` | `66.67 / 29.06 / 32.36%` | `97.92 / 71.54%` | `896` → `5,440` | Protected Anchor |
| **`khl_v3_rsln_p4_swiglu`** *(Winner ★)* | **`129.44`** (`−2.54`, `3/3`) | **`134.24`** (`−1.55`, `2/3`) | **`152.44`** (**`−8.99`!**) | **`83.29 / 44.27 / 42.51%`** | **`99.96 / 94.46%`** | **`14` → `34` (`−99.38%`)** | **`PASS (5/5)`** |
| `khl_v3_rsln_p4_sgb100` *(Cand B)* | `128.89` (`−3.09`, `3/3`) | `132.71` (`−3.08`, `3/3`) | `165.65` (`+4.22`, **FAIL**) | `79.08 / 39.95 / 38.74%` | `99.96 / 97.75%` | `14` → `34` (`−99.38%`) | `MISS (4/5)` |

**RoPE Fairness Fix & Wiring Complete:** [colab_harboria_debby_fair_10m.py](experiments/phase8_10m/colab_harboria_debby_fair_10m.py) and [`.ipynb`](experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb) now wire `khl_v3_rsln_p4` alongside protected `khl_v3_s` and `rope_99m` (`--models gate10m --lr_sweep`, default `--rope_lr 5e-4`). Complete Go/No-Go checklist, runtime estimates, and post-`10M` Ruby roadmap: **[20_khl_native_foundation_model_spec_and_roadmap.md](20_khl_native_foundation_model_spec_and_roadmap.md)**.

* **Chunked Parallel-Thinking FFNs & Two-Stage Sieve Shootout ([Doc 27](27_chunked_coordinated_ffn_and_sieve_report.md), `60/60` runs, `FP64` gradcheck `24,668/24,668` PASS):** Tested **Design 1** (`d1_chunk_coord`, sparse contiguous chunks + Cross-Coordinator, `46.8%` active), **Design 1-Sieve** (`1-bit` coarse-to-fine chunk routing), and **Design 2** (`d2_compact_coord`, `50.1%` stored & active 2-stage butterfly chunks + `FWHT` Cross-Coordinator) head-to-head on the `khl_v3_rsln_p4` trunk. **Design 2** delivered our strongest half-budget FFN breakthrough (`−3.13 / −3.45 PPL` vs `SwiGLU@50` on `3/3` Books SD seeds, `+4.2–4.6 pp` Passcode/`C3b`, and an **all-time Harboria record on `S5 H=4`: `100.00% / 99.63% / 87.83 ± 2.78%`** vs `49.63%` for `SwiGLU@100`), while `1-bit` chunk sieving boosted Passcode `N32` (`83.16%`) and `2-bit` LM-Head Sieving hit **`100.00%` Top-1 match** (`+0.64–1.08 PPL`, `KL ≤ 0.014`, `−81%` to `−87%` FP32 head bandwidth).
* **`HBC v1` (Hadamard Butterfly Coordinator), Root-Cause Diagnosis, `Q2-Sieve v1` & `HBC-Slab v1` ([Doc 28](28_parallel_d2_and_merged_kestrel_ffn_report.md), `48/48` runs, `FP64` gradcheck `20,968/20,968` PASS):** Fixed `HBC`'s `4T` threading (1 core per slice-chunk, fused OpenMP, L1-blocked inner GEMMs), added a live **KHL State-Conditioned Cross-Coordinator**, and wired timed **`Q2-Sieve v1`**. **`HBC v1 (50%)`** (`d2_v2_par50`) jumped to **`3,745 tok/s` (`+9.7%` faster than `SwiGLU@100` on `4T`)**, **BEAT full `100%` SwiGLU on `45s 4T` Same-Time Books (`146.74` vs `147.39` `p3`; `151.05` vs `155.90` `val13`, `−4.85 PPL`!)**, shattered our all-time **`S5 L=64` record (`92.34 ± 1.66%` vs `49.63%`)**, achieved `#1` lowest Passcode `C3b` drop (`−0.69 pp`), and hit **`4.39×` real CPU speedup** with `Q2-Sieve v1` (`100.00%` Top-1). Automated diagnostics proved the `+2.27` unseen `val13` fixed-step gap is strictly parametric collocation/novelty capacity (`BG_low`/`novel`) + `L2` isotropic `FWHT` readout alignment (`L2_cos 0.280` vs `0.369`, closed to `+0.86 PPL` by `HBC v1 (75%)`), while **`HBC-Slab v1`** (`d12_merged_sieve`, `1.000×` `256 KiB` wafer alignment, `90%–95%` `S5` on `2/3` seeds) is our Storage-Native MoE sibling designed to stream through Lila's **`Kestrel`** runtime.

---

## 16. Scale-Up Packages Ready to Run (`10M` → `100M` → `Ruby-Inception-300M`)

All three tiers are mathematically verified (`--verify` PASS + live CPU training/inference smoke PASS) and packaged as self-contained Colab GPU notebooks + Python scripts:

1. **`10M` Fair 26-Model Colab Suite ([`colab_harboria_debby_fair_10m.ipynb`](experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb)):** Now wires **`ruby_v1_hbc`** (`7.62M`, Dense `HBC v1` 50% FFN) AND **`ruby_v1_hbc_slab`** (`9.73M`, MoE `HBC-Slab v1` w/ `2-Bit` Router Sieve + Switch Balance) directly alongside `rope_99m` and `Combo A` (`khl_v3_rsln_p4`) under `--models ruby10m --lr_sweep` (`--verify` `26/26` PASS).
2. **Real `100M` Colab Head-to-Head Suite ([`colab_ruby_100m_h2h.ipynb`](experiments/phase9_100m_and_ruby300m/colab_ruby_100m_h2h.ipynb)):** Full `D=768, H=24, d=32, L=12, V=16,384` GPU shootout pitting `rope_100m` (`103.06M`, `1,152 MB` KV @16K) vs `combo_a_100m` (`103.94M`) vs **`ruby_v1_hbc`** (`82.49M`) vs **`ruby_v1_hbc_slab`** (`107.80M` stored / `~81.9M` active) — all Ruby/KHL models locked at **`2.32 MB` fixed `O(1)` state** (`496×` smaller than RoPE @16K) with `C=64` exact checkpointing and `Q2-Sieve v1` audit (`--verify` `4/4` PASS).
3. **`Ruby-Inception-300M` From-Scratch Package ([`experiments/ruby_inception_300m/`](experiments/ruby_inception_300m/)):** Harboria Labs' first standalone **300M-parameter** zero-Transformer foundation model (`D=1024` pure power-of-2 native `FWHT`, `H=32, d=32, L=24, V=32,768`, **`299,993,210` dense params** or `428.77M` stored / `294.29M` active `300m_slab`, **`98` `RSLN v1` norm params**, **`6.19 MB` fixed `O(1)` state forever**, FineWeb-Edu streaming + resumable checkpoints + `O(1)` `Q2-Sieve v1` generator + one-click Colab A100/L4 notebook).
4. **Ruby Time-Sieve v1 (`RTS-1`) Parallel Multi-Token Decode ([Doc 29](29_ruby_time_sieve_parallel_decode_report.md), [`experiments/phase9_time_sieve/`](experiments/phase9_time_sieve/)):** **100.00% lossless** 2-stage temporal sieve (Stage-1 RAM draft → single parallel exact verify + zero-rollback `O(1)` `KHL-v3` state commit, `max_state_err <= 8.49e-07` Python / `1.79e-07` C11 AVX-512). Across real Gutenberg books (8 shards), **`T1D_hybrid_w1`** hits **`2.581 tok/pass`** → **`310.3 tok/s` (`2.30×`) on `100M` 4-core AVX-512 RAM** (`-61.3%` RAM traffic) and **`147.8 tok/s` (`3.20×`) on `64 KiB` / `79.9 tok/s` (`2.59×` Beam-2) on `256 KiB` real `O_DIRECT` SSD streaming**; **`cold_dropout=0.15`** lifts zero-extra-param **`T1A_hot_core`** self-speculation to **`3.909 ± 0.129 tok/pass` (`72.7%` accept!)** while *improving* unseen OOD PPL (`158.00 → 156.87`).
