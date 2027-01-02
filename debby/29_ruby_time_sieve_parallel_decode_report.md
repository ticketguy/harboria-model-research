# Doc 29 — Ruby Time-Sieve v1 (`RTS-1`): Lossless Parallel Multi-Token Decode & `O_DIRECT` SSD Streaming

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2027-01-02  
> **Experiment Directory:** [`debby/experiments/phase9_time_sieve/`](experiments/phase9_time_sieve/)  
> **Scope:** Tests whether a 2-stage "Time-Sieve" (cheap Stage-1 mathematical draft → **single parallel exact verification pass**) lets Ruby break out of slow 1-token-at-a-time decoding on **both RAM-resident CPUs and `O_DIRECT` SSD-streamed storage** — while guaranteeing **100.00% exact lossless output** and **zero-rollback `O(1)` `KHL-v3` state updates**.  
> **Verification Status:** **8/8 real-book training shards** complete (`ruby_hbc_ts` `n=3`, `ruby_hbc_slab_ts` `n=3`, `ruby_hbc_slab_cd15` `n=2`), **100.00% exact token match** across every seed/prompt/strategy, **C11 AVX-512 parity `max_diff <= 1.79e-07`**, and **real `O_DIRECT` 256 MiB SSD streaming** completed and unlinked cleanly.

---

## 1. Plain-English Summary (Executive Verdict)

1. **Why 1-by-1 decode is slow:** Every language model has to wait for word #50 before predicting word #51, which forces the CPU/SSD to drag millions or billions of weights out of memory just to multiply **one** token vector.
2. **Our Time-Sieve fix (same 2-stage philosophy as Lila's LM-head Sieve, applied across *time*):**
   - **Stage 1 (Cheap RAM Draft):** Propose the next `K = 4` tokens (or a small tree of `W = 2` / `W = 4` candidate continuations) without touching Cold SSD slabs.
   - **Stage 2 (Exact Parallel Verify):** Feed `[verified_token, d1, d2, d3, d4]` (all `5` tokens — or `10`/`20` for beam trees!) into Ruby in **one parallel chunk pass**. Every matching prefix word is accepted immediately, and Ruby's tiny fixed `O(1)` `(S_t, P_t, c_ema, z)` state snapshot commits at the winning position with **zero rollback recomputation**.
3. **Headline verified wins:**
   - **100.00% lossless everywhere:** Every strategy on every seed (`42, 43, 44`), prompt regime (`indomain`, unseen `ood`, `repetitive`), and model produced the **exact same tokens** as `B=1` serial decode (`max_state_err <= 8.49e-07` in Python, `<= 1.79e-07` in C11 AVX-512).
   - **Best RAM & balanced winner — `T1D_hybrid_w1` (`N-gram + Hadamard-Gated Stepper + Q2-Sieve`, `W=1, K=4`):**
     - `ruby_hbc_slab_ts` (3 seeds, `2,304` tokens): **`2.581 ± 0.606` tokens/pass** (`-61.3%` active weight reads/tok).
     - **Real 4-Core AVX-512 `100M` RAM decode:** `B=5` costs **`7.29 ms`** vs `B=1` **`7.41 ms`** (verifying 5 tokens in parallel is literally free because 100M decode is memory-bandwidth bound!) → **`310.3 tok/s` (`2.30×` real wall-clock speedup!)**, RAM traffic **`189.0 → 73.2 MB/tok`**.
     - **Real 4-Core AVX-512 `10M` RAM decode:** **`566.2 tok/s` (`1.42×`)** (and `T1E_hybrid_beam2` **`600.0 tok/s`, `1.51×`**; `T0_ngram` **`634.2 tok/s`, `1.59×`**).
     - **Real `O_DIRECT` SSD streaming (`32L × 2 active slabs`):** **`64 KiB` slabs:** `46.2 → 147.8 tok/s` (**`3.20×` sync** / **`2.44×` async**); **`256 KiB` Kestrel wafers:** `30.9 → 74.4 tok/s` (**`2.41×`** `B=5`) and **`79.9 tok/s` (`2.59×`)** at `B=10` Beam-2!
   - **Biggest surprise discovery — `cold_dropout=0.15` (`ruby_hbc_slab_cd15`, 2 seeds):**
     - Dropping Cold Slabs on just `15%` of training steps barely changed base quality (`valPPL` `136.46 → 137.21`, `+0.75`; **unseen `oodPPL` actually improved `158.00 → 156.87`, `-1.13`!**).
     - Zero-extra-parameter **`T1A_hot_core` self-speculation** (drafting `K=4` using **only the RAM-resident Hot Core**, `0` extra draft params, `0` Cold SSD reads!) jumped from **`2.879 ± 0.649`** (`47.0%` accept) to **`3.909 ± 0.129` tokens/pass (`72.7%` accept!)** — nearly `4` out of `5` maximum tokens per Cold-Slab pass, cutting theoretical cold reads by **`-74.4%`**!
4. **Honest trade-offs:**
   - `T1A_hot_core` is **too heavy for RAM-resident 10M/100M compute** (`7.37 ms` / `19.63 ms` draft latency → `0.67×–0.79×`), because drafting runs 4 sequential hot-core passes. It is specifically built for **100B–1T SSD-bound streaming** where one cold miss pass takes far longer than a RAM hot-core draft.
   - `T1F_hybrid_beam4` (`W=4, B=20`) burns **`7.2×` FLOPs/tok** at `100M` (`713` vs `99 MFLOP/tok`) to gain only `+0.21` tok/pass over `W=1` (`2.790` vs `2.581`). Stick to **`W=1` (`T1D`)** on RAM CPUs and **`W=2` (`T1E`)** on large `256 KiB` SSD wafers.

---

## 2. Ruby Time-Sieve v1 (`RTS-1`) Mathematical Specification

All models share the fixed **v2 Ruby-v1** core math (`V=2,048` Gutenberg BPE, `D=128, H=8, d=16, L=3`, weight-tied embeddings, `Geo-AdamW v1` `3×` LR / `0.0` WD on geometric/norm/coordinator scalars):
- **`RSLN v1`:** $y = g \cdot x / (\operatorname{mean}(|x|) + \operatorname{softplus}(c) + 10^{-6})$, initialized `g=0.85, c=-6.0` (`rsln_std = 0.92`).
- **`KHL-v3` (within-head wrap) + `Laplace-1D`:** Exact FP32 SPD-safe forgetting-factor Kalman update $P_{\text{pred}} = \gamma P + (1-\gamma) I$, $k_P = P_{\text{pred}} k$, $g_K = k_P / (\tau + k^\top k_P)$, plus `+1e-6` inside every `sqrt()` state summary norm (which eliminated a step-25 `sqrt(0)` NaN gradient found by `detect_anomaly`!). FFT fast paths run during training (`state=None, return_all_states=False`); exact chunk snapshots `(S_t, P_t, c_ema, z_re, z_im)` run during decode/verify (`chunk == serial max_diff = 4.77e-07`).
- **`HBC v1` (`ruby_hbc_ts`):** `669,201` base params (`G=4, r_group=60`, cached Kronecker `ortho_hadamard`, KHL state coordinator, `std=0.02` + depth-scaled `hbc_res`).
- **`HBC-Slab v1` (`ruby_hbc_slab_ts` & `cd15`):** `829,548` stored / `663,660` active base params (`hot_r_group=32`, `M=8` Cold Slabs `Top-2`, `r_chunk=24`, 2-bit coarse-to-fine router sieve + `0.01` Switch load-balancing loss).
- **`Q2-Sieve v1` (`top_k=64` on `V=2,048`):** Symmetric 2-bit coarse shortlist → exact FP32 rerank (`-89.84%` head BW; **`100.0%` Top-1 match** on validation hidden states across all 8 shards).
- **Stage-1 Detached Drafters (`0` gradient into base weights, `h.detach()`, `emb.detach()`, AND `lm_head.weight.detach()`!):**
  - **`T0_ngram`:** Suffix n-gram lookup (`2..4`-gram, Lila's current baseline).
  - **`T1A_hot_core`:** `HBC-Slab` Hot-Core-only sequential draft (`use_cold_slabs=False`, **`0` extra params**, **`0` cold reads**).
  - **`T1B_mtp_parallel` (`98,312` params):** Blind Medusa-style `K=4` Hadamard-gated residual blocks predicting `[d1..d4]` in parallel from `h_last`.
  - **`T1C_mtp_stepper` (`98,316` params):** Ruby EAGLE-style token-conditioned latent stepper: $u_k = \operatorname{RSLN}(Q_H(z_{k-1} + \alpha_k e(\text{tok}_k)))$, $z_k = z_{k-1} + W_{d,k}(\operatorname{SiLU}(W_{g,k} u_k) \odot W_{u,k} u_k)$ predicting `[d1..d4]` via shared `lm_head` (or `Q2-Sieve` in `T1C_mtp_stepper_q2`).
  - **`T1D_hybrid_w1` / `T1E_hybrid_beam2` / `T1F_hybrid_beam4`:** Tier 0 N-gram priority lane + Tier 1C Stepper (`Q2-Sieve` head) across `W=1, 2, 4` distinct draft lanes verified in **one batched `[W, 1 + K]` pass**.
  - **`T1G_hot_plus_ngram`:** Tier 0 N-gram priority lane + Tier 1A Hot-Core fallback (`0` extra params).

---

## 3. Part A — Real Gutenberg Books Quality & Lossless Acceptance Results

Training: `500` steps (`B=16, T=32`, `256,000` real tokens/run, `lr=4e-3`, cosine decay + `10%` warmup) on `debby/experiments/phase3_scale/data/train_tokens.bin` (`5.63M` tokens), evaluated on held-out `test_tokens.bin` (`24` windows, `T=128`) and unseen OOD `milestone_vault_books.txt` (`12` windows, `T=128`). Decode suite: `12` real prompts × `64` generated tokens (`6` in-domain + `4` unseen OOD + `2` repetitive 3× copy prompts = `768` tokens/seed; `2,304` tokens/strategy for 3-seed models, `1,536` for 2-seed `cd15`).

### 3.1 Base Model Quality & Zero-Interference Training (`ts_train_quality.csv`)

| Model | Seeds | Stored / Active Base Params | Mean `valPPL` (`test_tokens`) | Mean Unseen `oodPPL` (`milestone_vault`) | `Q2-Sieve` Top-1 (`-89.8%` BW) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ruby_hbc_ts` (`HBC v1`) | 3 (`42–44`) | `669,201 / 669,201` | `140.32` (`143.60 / 139.38 / 137.97`) | `159.89` (`163.86 / 160.88 / 154.93`) | **`100.0%`** |
| `ruby_hbc_slab_ts` (`HBC-Slab v1`) | 3 (`42–44`) | `829,548 / 663,660` | **`136.46`** (`134.03 / 138.89 / 136.47`) | `158.00` (`159.87 / 157.31 / 156.83`) | **`100.0%`** |
| `ruby_hbc_slab_cd15` (`cold_drop=0.15`) | 2 (`42–43`) | `829,548 / 663,660` | `137.21` (`135.37 / 139.05`) | **`156.87`** (`157.10 / 156.63`) | **`100.0%`** |

### 3.2 Exact Lossless Multi-Token Acceptance (`ts_decode_acceptance.csv`, **100.00% Exact Match**)

| Model & Strategy | `indomain` `E[tok]` | Unseen `ood` `E[tok]` | `repetitive` `E[tok]` | **`ALL` `E[tok/pass]` (± SD)** | Accept % | `ng_hit` % | Max `KHL` State Err | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ruby_hbc_ts` (`n=3`, `2,304` tok)** | | | | | | | | |
| `T0_ngram` | `1.972` | `2.010` | `2.221` | `2.018 ± 0.243` | `51.9%` | `46%` | `4.77e-07` | **100.00%** |
| `T1B_mtp_parallel` | `1.781` | `1.771` | `1.929` | `1.794 ± 0.134` | `19.8%` | `0%` | `2.38e-07` | **100.00%** |
| `T1C_mtp_stepper` | `1.818` | `1.810` | `1.987` | `1.835 ± 0.157` | `20.9%` | `0%` | `2.38e-07` | **100.00%** |
| `T1C_mtp_stepper_q2` | `1.818` | `1.810` | `1.987` | `1.835 ± 0.157` | `20.9%` | `0%` | `2.38e-07` | **100.00%** |
| `T1D_hybrid_w1` | `2.392` | `2.368` | `2.668` | **`2.422 ± 0.234`** | `35.5%` | `49%` | `2.38e-07` | **100.00%** |
| `T1E_hybrid_beam2` (`W=2`) | `2.604` | `2.551` | `2.817` | **`2.615 ± 0.237`** | `40.4%` | `51%` | `3.58e-07` | **100.00%** |
| `T1F_hybrid_beam4` (`W=4`) | `2.787` | `2.729` | `2.925` | **`2.780 ± 0.276`** | `44.5%` | `54%` | `3.58e-07` | **100.00%** |
| **`ruby_hbc_slab_ts` (`n=3`, `2,304` tok)** | | | | | | | | |
| `T0_ngram` | `2.161` | `2.252` | `2.020` | `2.155 ± 0.485` | `55.8%` | `46%` | `3.58e-07` | **100.00%** |
| `T1A_hot_core` *(0 extra params)* | `2.747` | `3.172` | `2.893` | **`2.879 ± 0.649`** | `47.0%` | `0%` | `3.58e-07` | **100.00%** |
| `T1B_mtp_parallel` | `1.852` | `2.093` | `1.971` | `1.908 ± 0.413` | `22.7%` | `0%` | `3.58e-07` | **100.00%** |
| `T1C_mtp_stepper` | `1.896` | `2.201` | `1.994` | `1.963 ± 0.448` | `24.1%` | `0%` | `3.58e-07` | **100.00%** |
| `T1C_mtp_stepper_q2` | `1.896` | `2.201` | `1.994` | `1.963 ± 0.448` | `24.1%` | `0%` | `3.58e-07` | **100.00%** |
| `T1D_hybrid_w1` | `2.572` | `2.742` | `2.405` | **`2.581 ± 0.606`** | `39.5%` | `52%` | `3.58e-07` | **100.00%** |
| `T1E_hybrid_beam2` (`W=2`) | `2.763` | `2.844` | `2.514` | **`2.730 ± 0.623`** | `43.3%` | `55%` | `4.77e-07` | **100.00%** |
| `T1F_hybrid_beam4` (`W=4`) | `2.842` | `2.889` | `2.530` | **`2.790 ± 0.646`** | `44.8%` | `56%` | `4.77e-07` | **100.00%** |
| `T1G_hot_plus_ngram` *(0 extra params)* | `3.200` | `3.426` | `3.118` | **`3.249 ± 0.611`** | `56.2%` | `59%` | `3.58e-07` | **100.00%** |
| **`ruby_hbc_slab_cd15` (`n=2`, `1,536` tok)** | | | | | | | | |
| `T0_ngram` | `2.286` | `2.118` | `2.077` | `2.160 ± 0.234` | `62.8%` | `43%` | `5.96e-07` | **100.00%** |
| **`T1A_hot_core` *(0 extra params)*** | **`3.983`** | **`3.981`** | **`3.675`** | **`3.909 ± 0.129`** | **`72.7%`** | `0%` | `8.49e-07` | **100.00%** |
| `T1B_mtp_parallel` | `2.126` | `2.183` | `2.245` | `2.117 ± 0.347` | `27.9%` | `0%` | `8.49e-07` | **100.00%** |
| `T1C_mtp_stepper` | `2.233` | `2.301` | `2.224` | `2.206 ± 0.467` | `30.2%` | `0%` | `8.49e-07` | **100.00%** |
| `T1C_mtp_stepper_q2` | `2.233` | `2.301` | `2.224` | `2.206 ± 0.467` | `30.2%` | `0%` | `8.49e-07` | **100.00%** |
| `T1D_hybrid_w1` | `2.794` | `2.602` | `2.578` | `2.658 ± 0.354` | `41.4%` | `48%` | `8.49e-07` | **100.00%** |
| `T1E_hybrid_beam2` (`W=2`) | `3.016` | `2.816` | `2.629` | `2.843 ± 0.308` | `46.1%` | `51%` | `7.45e-07` | **100.00%** |
| `T1F_hybrid_beam4` (`W=4`) | `3.088` | `2.881` | `2.690` | `2.909 ± 0.322` | `47.7%` | `53%` | `7.45e-07` | **100.00%** |
| `T1G_hot_plus_ngram` *(0 extra params)* | `3.715` | `3.791` | `3.675` | `3.721 ± 0.220` | `68.0%` | `58%` | `8.49e-07` | **100.00%** |

**Key empirical observations:**
- **Token-conditioned stepper beats blind parallel heads everywhere:** `T1C_mtp_stepper` beat `T1B_mtp_parallel` across every model and regime (`1.835` vs `1.794`, `1.963` vs `1.908`, `2.206` vs `2.117`), and adding `Q2-Sieve` (`T1C_mtp_stepper_q2`) gave **identical** acceptance at `-89.8%` LM-head bandwidth.
- **Honest note on `T0_ngram` firing rate (`42–48%`):** Byte-level BPE (`V=2,048`) repeats common English function-word bigrams within a 64-token prompt, inflating standalone `T0_ngram` hit rate relative to `V=128K` open-domain chat; even so, `T1D_hybrid_w1` always added `+0.40` to `+0.50` tok/pass over `T0_ngram` alone.
- **Why `cd15` `T1A_hot_core` (`3.909`) actually beat `T1G_hot_plus_ngram` (`3.721`):** With `cold_dropout=0.15`, the Hot Core reached `72.7%` token-prediction agreement with the full model (variance shrank 5×: `±0.649 → ±0.129`!), so overriding it with a naive 2-gram lookup occasionally downgraded the draft!
- **Stochastic (`T=0.8`) Leviathan/Chen rejection-sampling check (`ruby_hbc_slab_ts`, `s=42`, `8` prompts × `64` tok):** `E[tok/pass] = 1.674`, mean acceptance probability `0.415`, `spec_mean_nll = 3.480` vs exact `B=1` `b1_mean_nll = 3.590` (exact target distribution preserved!).

---

## 4. Part B — Real C11 AVX-512 RAM & Real `O_DIRECT` SSD Streaming Benchmark

Driven directly by Part A's **true 3-seed `ruby_hbc_slab_ts` acceptance means** (`ng=2.155, hot=2.879, par=1.908, w1=2.581, w2=2.730, w4=2.790`).  
**C11 AVX-512 exact parity check:** Batched `B=5` vs Serial `B=1`: `out_max_diff = 4.47e-08`, `S_max_diff = 2.98e-08`, `P_max_diff = 1.79e-07` (**PASS**).

### 4.1 Real 4-Core AVX-512 RAM-Resident Decode (`ts_avx512_ram_bench.csv`)

| Tier | Strategy | `B` | `E[tok]` | Verify `ms` | Draft `ms` | `ms/tok` | **`tok/s`** | **Speedup vs `B=1`** | RAM `MB/tok` | `MFLOP/tok` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10M` (`L=7, D=384`)** | `B1_serial` | 1 | `1.000` | `2.51` | `0.00` | `2.51` | `398.1` | `1.00×` | `27.6` | `14` |
| `10M` | `T0_ngram` | 5 | `2.155` | `3.39` | `0.01` | `1.58` | **`634.2`** | **`1.59×`** | `12.8` | `34` |
| `10M` | `T1A_hot_core` | 5 | `2.879` | `3.39` | `7.37` | `3.74` | `267.7` | `0.67×` | `9.6` | `41` |
| `10M` | `T1B_mtp_parallel` | 5 | `1.908` | `3.39` | `1.17` | `2.39` | `418.6` | `1.05×` | `14.4` | `39` |
| `10M` | `T1D_hybrid_w1` | 5 | `2.581` | `3.39` | `1.17` | `1.77` | `566.2` | **`1.42×`** | `10.7` | `29` |
| `10M` | `T1E_hybrid_beam2` | 10 | `2.730` | `3.38` | `1.17` | `1.67` | `600.0` | **`1.51×`** | `10.1` | `53` |
| `10M` | `T1F_hybrid_beam4` | 20 | `2.790` | `4.38` | `1.17` | `1.99` | `502.4` | `1.26×` | `9.9` | `104` |
| **`100M` (`L=12, D=768`)** | `B1_serial` | 1 | `1.000` | `7.41` | `0.00` | `7.41` | `134.9` | `1.00×` | `189.0` | `99` |
| `100M` | `T0_ngram` | 5 | `2.155` | `7.29` | `0.01` | `3.39` | `295.3` | `2.19×` | `87.7` | `230` |
| `100M` | `T1A_hot_core` | 5 | `2.879` | `7.29` | `19.63` | `9.35` | `107.0` | `0.79×` | `65.6` | `280` |
| `100M` | `T1B_mtp_parallel` | 5 | `1.908` | `7.29` | `1.03` | `4.36` | `229.3` | `1.70×` | `99.1` | `264` |
| **`100M`** | **`T1D_hybrid_w1`** | **5** | **`2.581`** | **`7.29`** | **`1.03`** | **`3.22`** | **`310.3`** | **`2.30×`** | **`73.2`** | **`195`** |
| `100M` | `T1E_hybrid_beam2` | 10 | `2.730` | `11.10` | `1.03` | `4.44` | `225.2` | `1.67×` | `69.2` | `366` |
| `100M` | `T1F_hybrid_beam4` | 20 | `2.790` | `19.31` | `1.03` | `7.29` | `137.2` | `1.02×` | `67.7` | `713` |

### 4.2 Real Cold-Slab `O_DIRECT` SSD Streaming (`256 MiB`, `32L × 2` active slabs, `ts_ssd_stream_bench.csv`)

| Slab Size (`pass MB`) | Mode | `B` | `E[tok]` | `pass ms` | `ms/tok` | **`tok/s`** | **Speedup vs `B1_sync`** | **SSD `MB/tok`** | `GB/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 KiB` (`4.0 MiB`) | `B1_sync_block` | 1 | `1.000` | `21.65` | `21.65` | `46.2` | `1.00×` | `4.00` | `0.18` |
| `64 KiB` (`4.0 MiB`) | `B1_async_prefetch` | 1 | `1.000` | `20.62` | `20.62` | `48.5` | `1.05×` | `4.00` | `0.19` |
| `64 KiB` (`4.0 MiB`) | **`B5_sync_block`** | **5** | **`2.581`** | **`17.46`** | **`6.77`** | **`147.8`** | **`3.20×`** | **`1.55`** | `0.22` |
| `64 KiB` (`4.0 MiB`) | `B5_async_kestrel` | 5 | `2.581` | `22.89` | `8.87` | `112.8` | `2.44×` | `1.55` | `0.17` |
| `64 KiB` (`4.0 MiB`) | `B10_async_beam2` | 10 | `2.730` | `22.28` | `8.16` | `122.5` | `2.65×` | `1.47` | `0.18` |
| `64 KiB` (`4.0 MiB`) | `B20_async_beam4` | 20 | `2.790` | `23.39` | `8.38` | `119.3` | `2.58×` | `1.43` | `0.17` |
| `256 KiB` (`16.0 MiB`) | `B1_sync_block` | 1 | `1.000` | `32.39` | `32.39` | `30.9` | `1.00×` | `16.00` | `0.48` |
| `256 KiB` (`16.0 MiB`) | `B1_async_prefetch` | 1 | `1.000` | `34.39` | `34.39` | `29.1` | `0.94×` | `16.00` | `0.45` |
| `256 KiB` (`16.0 MiB`) | `B5_sync_block` | 5 | `2.581` | `36.18` | `14.02` | `71.3` | `2.31×` | `6.20` | `0.43` |
| `256 KiB` (`16.0 MiB`) | `B5_async_kestrel` | 5 | `2.581` | `34.70` | `13.45` | `74.4` | `2.41×` | `6.20` | `0.45` |
| **`256 KiB` (`16.0 MiB`)** | **`B10_async_beam2`** | **10** | **`2.730`** | **`34.16`** | **`12.51`** | **`79.9`** | **`2.59×`** | **`5.86`** | `0.46` |
| `256 KiB` (`16.0 MiB`) | `B20_async_beam4` | 20 | `2.790` | `36.72` | `13.16` | `76.0` | `2.46×` | `5.73` | `0.43` |

*(Honest systems note: On small `64 KiB` slabs in this VM, `pthread_cond_wait` wake-up jitter slightly offset async double-buffering; on larger `256 KiB` Kestrel wafers, async beat sync cleanly. Switching to `io_uring` / spin-polling `QD=16` removes condvar overhead.)*

---

## 5. Complete 3-Separate-Cost-Axes Scorecard (`ts_cost_axes.csv`)

Measured `ruby_hbc_slab_ts` `E[tok/pass]` projected analytically to `Q4_K` (`0.55 B/param`) deployment scales (shared 1.0× base cold reads — if `W>1` beam lanes select different slabs, cold bytes can increase up to `1.3–1.8×`):

| Scale | Strategy | `E[tok]` | Stored Size (`MB`) | Compute (`MFLOP/tok`) | Physical RAM (`MB/tok`) | Cold SSD (`MB/tok`) | Cold BW Cut |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1M` (FP32 measured)** | `B1_serial` | `1.000` | `3.164` | `1.33` | `2.321` | `0.211` | `0.0%` |
| `1M` (FP32 measured) | `T1D_hybrid_w1` | `2.581` | `3.540` | `2.88` | `1.045` | `0.082` | **`-61.3%`** |
| `1M` (FP32 measured) | `T1A_hot_core` | `2.879` | `3.164` | `4.00` | `0.806` | `0.073` | **`-65.3%`** |
| **`100M` (`Q4_K` est.)** | `B1_serial` | `1.000` | `56.54` | `215.6` | `44.37` | `12.17` | `0.0%` |
| `100M` (`Q4_K` est.) | `T1D_hybrid_w1` | `2.581` | `57.17` | `421.4` | `17.44` | `4.72` | **`-61.3%`** |
| `100M` (`Q4_K` est.) | `T1F_hybrid_beam4` | `2.790` | `57.17` | `1548.8` | `16.13` | `4.36` | `-64.2%` |
| **`300M` (`Q4_K` Slab est.)** | `B1_serial` | `1.000` | `224.90` | `588.6` | `123.86` | `30.50` | `0.0%` |
| `300M` (`Q4_K` Slab est.) | `T1D_hybrid_w1` | `2.581` | `226.16` | `1147.8` | `48.49` | `11.82` | **`-61.3%`** |
| `300M` (`Q4_K` Slab est.) | `T1A_hot_core` *(cd15 note)* | `2.879` *(3.909 w/ cd15)* | **`224.90`** | `1678.4` | `43.02` | `10.59` *(7.80 w/ cd15)* | **`-65.3%` (`-74.4%` cd15)** |

---

## 6. Blueprint for `ticketguy/Lila` (`asi_arch.c` + Kestrel `asi_planner.c`) & CUDA Backend

Once Ruby passes the `10M`/`100M` Colab training runs, **Ruby Time-Sieve v1** slots directly into Lila's existing speculative verifier pattern (`paper/ASI_DECODE_DATAFLOW.md`):

1. **Reuse `spec_mode=1, spec_keep_state=1` zero-rollback pattern:** Just like `qwen35_forward_chunk_ex` keeps `DeltaNet`/`KV` rollback-free across `B=1+k`, Ruby's `KHL-v3` state is a tiny fixed buffer (`357 KB` @10M, `2.32 MB` @100M, `6.19 MB` @300M), so keeping `all_states[w, j]` in scratch lets `asi_arch.c` commit the winning prefix in one `memcpy`.
2. **CPU Kernel (`engine/asi/asi_kernels.c` + Kestrel):**
   - Route `B = 5` (`T1D_hybrid_w1`) through **BLIS register-tiled GEMM** (same weights loaded once for 5 vectors) and **`Chunk-WY`** (`asi_deltanet_chunkwy16_l1` analogue for `KHL-v3`).
   - Run **Tier 1C Stepper** with Lila's existing `lila_lhc_forward_pool` (`Q2-Sieve` Walsh-Hadamard sketch → Top-K rerank) — proven **100.0% Top-1 match, 0 acceptance loss**.
   - On **100B–1T `O_DIRECT` SSD**, train `HBC-Slab` with **`cold_dropout=0.15`** and enable **`T1A_hot_core` (`3.91 tok/pass`, 0 extra params)** behind `QD=16` `io_uring`/spin-polling prefetch.
3. **CUDA GPU Kernel (New Backend for Ruby in Lila):**
   - Fuse **Tier 1C Stepper** into a single small CUDA Graph launch (`<100 µs` on A100/L4) + **batched Tensor-Core `B=5` verify** using the same Triton `KHL-v3`, `RSLN`, `EMA`, `Laplace-1D`, and zero-loop `bmm` `HBC-Slab` kernels already wired in our `10M`/`100M` Colab notebooks.

## 7. Reproducing & Artifacts
- Code: [`train_and_eval_time_sieve.py`](experiments/phase9_time_sieve/train_and_eval_time_sieve.py), [`src/bench_time_sieve_ssd.c`](experiments/phase9_time_sieve/src/bench_time_sieve_ssd.c), [`run_time_sieve.sh`](experiments/phase9_time_sieve/run_time_sieve.sh), [`Makefile`](experiments/phase9_time_sieve/Makefile).
- Results: [`ts_train_quality.csv`](experiments/phase9_time_sieve/results/ts_train_quality.csv), [`ts_decode_acceptance.csv`](experiments/phase9_time_sieve/results/ts_decode_acceptance.csv), [`ts_cost_axes.csv`](experiments/phase9_time_sieve/results/ts_cost_axes.csv), [`ts_summary.json`](experiments/phase9_time_sieve/results/ts_summary.json), [`ts_avx512_ram_bench.csv`](experiments/phase9_time_sieve/results/ts_avx512_ram_bench.csv), [`ts_ssd_stream_bench.csv`](experiments/phase9_time_sieve/results/ts_ssd_stream_bench.csv).
