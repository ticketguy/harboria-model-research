# Phase 6B-1 Report (Plain English First): Additive Spectral-Laplace (`KHL-v3+SpecAdd`) & Frozen `10M` Architecture Decision

**Author:** Debby (`debby`)  
**Date:** 2026-12-26  
**Codebase:** [`experiments/phase5_capacity/`](experiments/phase5_capacity/) · **Sealed Vault:** [`experiments/milestone_vault/`](experiments/milestone_vault/) *(LOCKED — unrun, reserved strictly for `10M` / `100M`)*  
**Raw Logs:** [`phase6b1_gradcheck_fp64.log`](results/phase6b1_gradcheck_fp64.log) · [`phase6b1_books_specadd_same_data.log`](results/phase6b1_books_specadd_same_data.log) · [`phase6b1_books_specadd_same_time.log`](results/phase6b1_books_specadd_same_time.log) · [`phase6b1_needle_specadd_3seeds.log`](results/phase6b1_needle_specadd_3seeds.log)

---

## Part 1: Plain-English Summary

### 1. What We Tested & The Pre-Registered Decision Rule

In Phase 6A, splitting `KHL-v3`'s heads 50/50 with `Spectral-Laplace` gave up book quality and caused unstable seed swings (`66%–94%` at 16 passcodes). In Phase 6B-2, keeping `KHL-v3` intact and doubling its head box to `d = 32` set a new Same-Data book record (`133.25`), but lost on Same-Time CPU (`162.54` vs `158.57`) and only raised 16-passcode recall to `73.8%` (vs `RoPE-Transformer`'s `94.6%`).

So for **Phase 6B-1 (`KHL-v3+SpecAdd`)**, we tested the cleanest possible additive design:
* Keep **100% of `KHL-v3 (d = 16)` completely untouched** (all `H` heads with dense $H P_t H^\top$ updates + the full 1D Laplace bank).
* Bolt a **parallel additive `Spectral-Laplace (M = 64)` branch** onto every head with a learned mixing dial `sp_mix[h]` (`out = ok_v3 + sp_mix * o_spectral`), sharing `(q, k, v)` and matching total parameters cleanly (`~1.081M` on Books, `~105.3K` on Passcodes) across **3 seeds**.
* Verify **100% of parameters in double precision (`FP64`)** first (`2,354 / 2,354` passed, `MaxRelErr = 3.43e-07`).

**Pre-Registered Pass Marks & Freeze Rule (written before running):**

| # | Pre-Registered Pass Mark (3-Seed Mean) | Target | `KHL-v3+SpecAdd` Result | Verdict |
| :-: | :--- | :---: | :---: | :---: |
| **1** | **16 Passcodes at `@512` ID** | **`≥ 90.0%`** | `87.6%` *(Seeds: `90.0, 85.6, 87.2%`)* | **MISS** (`-2.4` pts) |
| **2** | **4 Passcodes at `@2K` OOD** | **`≥ 99.0%`** | `97.0%` *(Seeds: `97.0, 98.0, 96.0%`; `100%` @1K & upd)* | **MISS** (`-2.0` pts) |
| **3** | **1M Books — Same Data (`204.8K` toks)** | **`≤ 135.69`** | `139.84` *(Seeds: `137.13, 140.63, 141.75`)* | **MISS** (`+4.15` PPL) |
| **4** | **1M Books — Same Time (`45.0s` CPU)** | **`≤ 158.57`** | `174.05` *(Seeds: `173.23, 176.85, 172.06`)* | **MISS** (`+15.48` PPL) |

> **Final Decision Under Pre-Registered Rule:** Because `KHL-v3+SpecAdd` missed the pre-registered pass marks (`0 / 4`), we **do NOT ship `KHL-v3+SpecAdd`**. We **freeze plain `KHL-v3 (d = 16)` as our `10M`-parameter candidate architecture** and record high simultaneous passcode load (`12–16` passcodes inside a single window after `2–4`-passcode training) as a documented, known limit.

---

### 2. Full 3-Seed Head-to-Head Tables (Books, Passcodes, Speed & State Memory)

#### A. 1M Real Project Gutenberg Books (`~1.08M` Matched Params, 3 Seeds Each)

| Model | Params | Persistent State Memory | CPU Speed (`Tok/s`) | **Same-Data (`204.8K` toks)** `@1x / @4x` | **Same-Time (`45.0s` CPU)** `@1x / @4x` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RoPE-Transformer`** *(baseline)* | `1,083,264` | `192.0 KB` @128 / **`768.0 KB` @512** *(grows!)* | `4,128` | `150.61 / 183.20` (`+32.59`) | `162.29 / 193.70` (`+31.40`) |
| **`Gated-DeltaNet (d=16)`** *(lit.)* | `1,082,163` | **`25.5 KB`** *(fixed forever)* | `4,103` | `155.01 / 154.95` (`-0.05`) | `167.64 / 167.64` (`-0.00`) |
| **`Gated-DeltaNet (d=32)`** *(lit.)* | `1,082,523` | **`49.5 KB`** *(fixed forever)* | `3,915` | `141.83 / 141.86` (`+0.03`) | `161.72 / 161.73` (`+0.00`) |
| **`KHL-v3 (d=16)` *(FROZEN FOR 10M)*** | **`1,080,891`** | **`51.0 KB`** *(fixed — **15× smaller than RoPE @512**)* | **`3,348`** | **`135.69 / 135.70`** (`+0.01`) | **`158.57 / 158.67` (#1 OVERALL)** |
| **`KHL-v3 (d=32)`** *(6B-2 control)* | `1,080,447` | `99.0 KB` *(fixed forever)* | `3,150` | **`133.25 / 133.25`** (`+0.00`) | `162.54 / 162.55` (`+0.01`) |
| **`KHL-Hybrid (50/50)`** *(6A)* | `1,082,019` | `75.0 KB` *(fixed forever)* | `3,189` | `140.34 / 140.31` (`-0.02`) | `170.54 / 170.55` (`+0.01`) |
| **`KHL-v3+SpecAdd`** *(6B-1)* | `1,080,603` | `147.0 KB` *(fixed — 5.2× smaller than RoPE @512)* | `2,463` *(2,969 ST)* | `139.84 / 139.84` (`-0.00`) | `174.05 / 174.05` (`+0.00`) |

#### B. Passcode-Needle Capacity Wall (`~105.5K` Matched Params, Mixed Training up to `512` → Tested to `2K`)

| Model | Persistent State (`@2K`) | CPU Speed (`Tok/s`) | `4p` `@512` ID | `4p` `@1K / @2K` OOD (`Upd @2K`) | **`Cap@512 ID` `[8p / 12p / 16p]`** | **`Cap@1K OOD` `[8p / 12p / 16p]`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RoPE-Transformer`** | `1,024.0 KB` *(grows!)* | `19,455` | `100.0%` | `71.7% / 36.3%` (`22%`) | **`99.4% / 97.6% / 94.6%`** (3-sd) | `58.0% / 57.7% / 48.0%` (S1) |
| **`Gated-DeltaNet (d=16)`** | `8.5 KB` *(fixed)* | `21,988` | `100.0%` | `100.0% / 98.0%` (`100%`) | `96.2% / 78.3% / 63.0%` (S1) | `95.0% / 79.0% / 63.8%` (S1) |
| **`Gated-DeltaNet (d=32)`** | `16.5 KB` *(fixed)* | `18,196` | `99.5%` | `100.0% / 99.0%` (`100%`) | `98.8% / 88.8% / 77.7%` (S1) | `97.5% / 88.7% / 75.8%` (S1) |
| **`KHL-v3 (d=16)` *(FROZEN)*** | **`17.0 KB`** *(fixed — **60× smaller than RoPE**)* | `14,338` | `99.9%` | **`99.8% / 99.7%`** (`100%`) | `96.1% / 79.6% / 64.8%` (3-sd) | `87.5% / 77.0% / 58.2%` (S1) |
| **`KHL-v3 (d=32)`** *(6B-2)* | `33.0 KB` *(fixed)* | `9,752` | `99.7%` | `100.0% / 99.7%` (`100%`) | `98.6% / 88.9% / 73.8%` (3-sd) | `95.8% / 86.7% / 74.8%` (3-sd) |
| **`KHL-Hybrid (50/50)`** *(6A)* | `25.0 KB` *(fixed)* | `13,858` | `100.0%` | `100.0% / 99.0%` (`100%`) | `98.7% / 89.2% / 81.0%` *(66–94%)* | `94.0% / 86.7% / 79.2%` (3-sd) |
| **`KHL-v3+SpecAdd`** *(6B-1)* | `49.0 KB` *(fixed — 21× smaller than RoPE)* | `12,047` | **`100.0%`** | `100.0% / 97.0%` (`100.0%`) | **`99.4% / 94.9% / 87.6%`** *(85.6–90.0%)* | **`98.2% / 91.1% / 83.9%`** *(82.8–86.2%)* |
| *(Ref: `Spectral-Laplace M=64`)* | `32.5 KB` *(fixed)* | `12,817` | `100.0%` | `100.0% / 99.0%` (`100%`) | `100.0% / 97.7% / 96.6%` (S1) | `99.5% / 97.3% / 93.0%` (S1) |

---

### 3. Plain-English Explanation: What We Learned

1. **What `KHL-v3+SpecAdd` *did* prove:**
   * Keeping all `KHL-v3` heads intact and adding the parallel Spectral-Laplace branch **completely cured the `50/50` hybrid's wild seed instability** (`85.6%–90.0%` across 3 seeds instead of `66.2%–94.4%`).
   * It raised 16-passcode recall by **`+22.8` points over `KHL-v3 (d=16)`** (`64.8% → 87.6%` at `@512` ID, and `58.2% → 83.9%` at `@1K` OOD — beating `RoPE` by `+35.9` points at `@1K`!) and by **`+13.8` points over `KHL-v3 (d=32)`** (`73.8% → 87.6%`), while running **23.5% faster** than `KHL-v3 (d=32)` on the Needle task (`12,047` vs `9,752 tok/s`).
   * Even on 1M real books Same-Data (`139.84`), it still beat `KHL-Hybrid` (`140.34`), `Gated-DeltaNet d=32` (`141.83`), `KHL-v4` (`143.09`), and `RoPE-Transformer` (`150.61` @1x / `183.20` @4x) on **3/3 seeds**.

2. **Why it still missed our strict bar — and why plain `KHL-v3 (d = 16)` wins the freeze:**
   * **Parameter & compute tax:** Running *two* full recurrent memory engines inside every single head (`16×16` dense $H P H^\top$ **plus** `16×64` Spectral-Laplace) nearly **tripled** persistent state memory (`51.0 KB → 147.0 KB`), reduced real-book CPU speed (`3,348 → 2,463–2,969 tok/s`), and forced parameter-matching to trim the SwiGLU MLP (`D_ff: 256 → 239`). That cost `+4.15` PPL Same-Data (`139.84` vs `135.69`) and `+15.48` PPL Same-Time (`174.05` vs `158.57`).
   * **Slight `@2K` softening (`97.0%` vs `99.7%`):** Adding an extra un-orthogonalized Delta branch caused a small `2.7`-point dip at `4×` beyond training length (`@2K`), though `@1K` and `@2K` overwrites stayed at `100.0%`.

3. **Recorded Known Limit (and Explicit Hypothesis Note):**
   * Plain **`KHL-v3 (d = 16)`** is our strongest overall CPU foundation candidate: **#1 on Same-Time real books (`158.57`)**, **`14.9` PPL ahead of `RoPE` and `19.3` PPL ahead of `Gated-DeltaNet (d=16)` on Same-Data (`135.69`)**, **`15×–60×` smaller fixed state memory than `RoPE`**, and **`99.8% @1K / 99.7% @2K` (`100%` overwrites)** long-range generalization.
   * **Known Limit:** Under heavy simultaneous fact load (`12–16` passcodes inside a single `512`-token window, when trained only on `2–4` passcodes), plain `KHL-v3 (d = 16)` drops to `79.6% / 64.8%` (vs `RoPE`'s `97.6% / 94.6%`).
   * **Important Scientific Caveat:** Our earlier linear-key rank explanation ($H \times d = D$) for why `KHL-v3 (d = 32)` plateaued at `73.8%` remains a **hypothesis**, not a proven theorem—training only on `2–4` passcodes per episode could also be holding linear-key models back on `12–16` passcodes.

4. **Ready for the `10M`-Parameter Milestone:**
   * Architecture frozen: **plain `KHL-v3 (d = 16)`** (exact Phase 3/4 mathematics, untouched).
   * Sealed Milestone Test Vault (`3.56 MB`, 5 zero-overlap unseen books, SHA-256 `4585ae55dd7be9a18e1763dee9809017abdc18a9cfe3141bfab3652bb760fa76`) remains **100% LOCKED AND UNRUN**, ready to serve as an uncontaminated final exam at the `10M` scale run!

---

## Part 2: Technical Appendix

### A. Exhaustive 100%-Parameter FP64 Gradient Verification
Source: [`results/phase6b1_gradcheck_fp64.log`](results/phase6b1_gradcheck_fp64.log) (`central finite differences`, $\varepsilon = 10^{-6}$, `atol=1e-8`, `rtol=1e-6`, `10/10` architectures pass):
* `KHL-v3+SpecAdd` (`V=12, D=8, D_ff=12, H=2, 2L, L=12`): `2,354 / 2,354` parameters checked → `MaxRelErr = 3.43e-07`, `MaxAbsErr = 7.13e-10` → **PASS**.

### B. Complete Per-Seed Raw Tables (`KHL-v3+SpecAdd`)

#### 1. 1M Books Same-Data (`204,800` Tokens, `1,080,603` Params, `D_ff=239`, `147.0 KB` State)
Source: [`results/phase6b1_books_specadd_same_data.log`](results/phase6b1_books_specadd_same_data.log)

| Seed | Steps | Tokens | Time | Tok/s | `SameTgt@1x` | `SameTgt@4x` | `Delta(4-1)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 400 | 204,800 | 82.6s | 2,481 | `137.13` | `137.14` | `+0.00` |
| 2 | 400 | 204,800 | 87.7s | 2,336 | `140.63` | `140.62` | `-0.02` |
| 3 | 400 | 204,800 | 79.6s | 2,572 | `141.75` | `141.76` | `+0.01` |
| **Mean** | **400** | **204,800** | **83.3s** | **2,463** | **`139.84`** | **`139.84`** | **`-0.00`** |

#### 2. 1M Books Same-Time (`45.0s` CPU, `1,080,603` Params, `D_ff=239`, `147.0 KB` State)
Source: [`results/phase6b1_books_specadd_same_time.log`](results/phase6b1_books_specadd_same_time.log)

| Seed | Steps | Tokens | Time | Tok/s | `SameTgt@1x` | `SameTgt@4x` | `Delta(4-1)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 252 | 129,024 | 45.0s | 2,866 | `173.23` | `173.22` | `-0.02` |
| 2 | 268 | 137,216 | 45.0s | 3,049 | `176.85` | `176.85` | `+0.00` |
| 3 | 264 | 135,168 | 45.2s | 2,993 | `172.06` | `172.08` | `+0.01` |
| **Mean** | **261** | **133,803** | **45.1s** | **2,969** | **`174.05`** | **`174.05`** | **`+0.00`** |

#### 3. Passcode-Needle Capacity Wall (`105,262` Params, `D_ff=113`, `49.0 KB` Fixed State)
Source: [`results/phase6b1_needle_specadd_3seeds.log`](results/phase6b1_needle_specadd_3seeds.log)

| Seed | Time | Tok/s | `Dist [16/64/256/512 \| 1K/2K]` | `Upd @1K / @2K` | `Cap@512 ID [2/4/8/12/16]` | `Cap@1K OOD [2/4/8/12/16]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 197.2s | 12,077 | `100.0/100.0/100.0/100.0 \| 100.0/97.0%` | `100.0 / 100.0%` | `100.0 / 100.0 / 99.1 / 95.6 / 90.0%` | `100.0 / 100.0 / 100.0 / 95.3 / 86.2%` |
| 2 | 197.4s | 12,023 | `100.0/100.0/100.0/100.0 \| 100.0/98.0%` | `100.0 / 100.0%` | `100.0 / 100.0 / 100.0 / 94.0 / 85.6%` | `100.0 / 100.0 / 98.0 / 86.7 / 82.8%` |
| 3 | 197.8s | 12,041 | `100.0/100.0/100.0/100.0 \| 100.0/96.0%` | `100.0 / 100.0%` | `100.0 / 100.0 / 99.1 / 95.0 / 87.2%` | `100.0 / 100.0 / 96.5 / 91.3 / 82.8%` |
| **Mean** | **197.5s** | **12,047** | **`100.0/100.0/100.0/100.0 \| 100.0/97.0%`** | **`100.0 / 100.0%`** | **`100.0 / 100.0 / 99.4 / 94.9 / 87.6%`** | **`100.0 / 100.0 / 98.2 / 91.1 / 83.9%`** |
