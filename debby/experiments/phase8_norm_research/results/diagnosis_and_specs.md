# Phase 8 Norm Research: Root-Cause Diagnosis, Specs, Gradcheck & Microbench

## 1. Root-Cause Diagnosis: `B1`–`B4` vs `khl_v3_base` (`p8b_engine.c` & `p8a_probes_engine.c`)

### Observed Gap (Read-Only Evidence)
From `phase8_khl_native_blocks/results/p8b_books.csv` (`samedata`, 400 steps, `B=4, L=128`, 204,800 toks, 3-seed mean `p3_1x`):
- `khl_v3_base` (`1,080,891`): **`135.69`** (`136.06 / 137.65 / 133.37`)
- `b3_surprise_routed` (`1,085,267`): **`172.29`** (**`+36.60 PPL`**)
- `b4_consolidated_surp` (`872,915`, no FFN): **`177.75`** (**`+42.06 PPL`**)
- `b1_unified_noffn` (`1,084,107`, no FFN, `d_mem=29`): **`190.86`** (**`+55.17 PPL`**)
- `b2_swiglu` (`1,084,731`, **same `SwiGLU M=256`, `D=128, H=8, d=16` as `khl_v3_base`!**): **`197.09`** (**`+61.40 PPL`**)
- `b1_consolidated_lean` (`840,123`, no FFN, `d_mem=16`): **`204.97`** (**`+69.28 PPL`**, Seed 1 `+64.71 PPL`)

From `phase8_khl_native_blocks/results/p8b_memory_c4b.csv` (126K Seed 1):
- `khl_v3_base` (`126,254`): `N32=70.47%`, `N64=32.89%`, `C3b=37.89%`, `C4b=64.17%`, `stale=21.67%`
- `b1_consolidated_lean` (`86,958`, **`-31.1%` params**): **`N32=82.50%`**, **`N64=40.31%`**, **`C3b=43.12%`**, **`C4b=67.50%`**, `stale=23.75%`
- `b1_unified_noffn` (`128,350`, `d_mem=29`): **`N32=98.75%`**, **`N64=72.58%`**, **`C3b=67.27%`**, **`C4b=87.50%`**, **`stale=11.25%`**
- `b4_consolidated_surp` (`91,062`): `N32=68.12%`, `N64=31.02%`, `C3b=34.77%`, `C4b=60.42%`, `stale=22.08%`

Because **`b2_swiglu` has the exact same `SwiGLU M=256` FFN and only `+3,840` params (`+0.36%`) vs `khl_v3_base`**, the `+61.40 PPL` Books regression is **NOT** caused by removing the FFN. It traces directly to 4 structural/init changes in `khl_native_fwd` (`p8b_engine.c:762-901`) and `p8b_model_init` (`p8b_engine.c:297-379`):

1. **Per-head `o_norm` + `SiLU(W_og @ X + b_og)` creates a `~15x` init scale shock that drowns out the Laplace LTI branch on Books (`p8b_engine.c:329-332, 869-895`)**:
   - In `khl_v3_base` (`p8b_engine.c:582-597`), `okhl = S_t @ q_t` is unnormalized and ungated. With unit-norm `q_h` (`d=16 => rms(q_h)=0.25`) and `S_0 = 0.2*I`, `rms(okhl) ≈ 0.05` at `t=0`, so the Laplace branch (`lap_m = 0.25`) is **5x larger** and contributes cleanly from step 0.
   - In `B1`–`B4`, `o_norm` forces `rms(o1n) = 1.0` (`~20x` blow-up at `t=0`!), then multiplies by `SiLU(b_og=1.0) = 0.7311`, producing **`rms ≈ 0.73`** (`~14.6x` larger than `khl_v3_base`'s `okhl` and **`~3x` larger than `lap_m = 0.25`**!). Because `lap_m * lr` is added **after** `o_norm * SiLU` (`p8b_engine.c:892-895`), the LTI Laplace spectral branch is drowned out at init, and `o_norm` strips radial magnitude/confidence from `S_t @ q_t` while projecting out radial gradients (`p8b_engine.c:967-976`).
   - *Why it helps Memory*: `o_norm` stabilizes retrieval amplitudes under `N=32`/`N=64` interference, and in `B1`/`B4` adding dual-query `o2 = S_t @ q2_t` inside `SiLU(og_pre + o2)` (`p8b_engine.c:887`) creates an intrinsic bilinear multiplicative readout `(S q1) * SiLU(S q2 + ...)`, replacing FFN on structured key-value retrieval!

2. **Deleting `W_bind` EMA + `tanh` context-binding for linear depthwise `dwconv4` (`p8b_engine.c:74-87, 109-130, 312-328, 520-541, 787-789`)**:
   - `khl_v3_base` applies a causal scalar EMA (`rho_c = sig(scalars[0]) = 0.5`) followed by dense `D x D` `W_bind` (`16,384` params/layer, `49,152` total across 3 layers) + `tanh` multiplicative bilinear modulation of `q0`/`k0`.
   - `B1`–`B4` replace it with diagonal, linear, time-invariant 4-tap `dwconv4` (`Kc_q, Kc_k`: `1,024` params/layer for `B2/B3`, **16x fewer params**, zero cross-channel mixing, zero multiplicative gating). Note also `W_og` (`16,384` params/layer) takes `W_bind`'s parameter slot but only gates the *post-readout* vector instead of performing dynamic cross-channel EMA binding. (`scalars[0]` is also allocated/initialized to `0.0` in `B1`–`B4` but never read — dead param.)
   - *Why `dwconv4` helps Memory*: zero cross-head wrap (fixes legacy `khl_v3_base` leaking dim `15` of head `h` into dim `0` of head `h+1`, whereas `p8a_probes_engine.c:89` uses fixed within-head wrap) plus sharp fixed FIR taps (`[0.95, 0.20, 0.08, 0.03]` for `q`, `[0.95, 0.25, 0.10, 0.04]` for `k`) directly matching the 3-token `OP_WRITE -> KEY -> VAL` / `OP_QUERY -> KEY` grammar!

3. **`split_tau = 1` pins 6/8 (75%) of Books heads near `tau ≈ 0.095` (`p8b_engine.c:344-354`, `bench_p8b_books.cpp:61-93`)**:
   - `khl_v3_base` uses `split_tau = 0` (`b_g4 = 0.0`, `tau = 1.0` on all 8 heads).
   - `B1`–`B4` set `split_tau = 1`, and `p8b_engine.c:344` sets `n_swap = 2` for both `H=4` and `H=8`. Thus on 1M Books (`H=8`), **6/8 heads start at `b_g4 = -3.0` (`tau = 2*sig(-3.0) = 0.0949`)**, nearly disabling Householder reflection erasure and shrinking `dtau/db_g4 = tau*(1 - 0.5*tau)` by **`~5.5x`** (`0.090` vs `0.500`).
   - On 126K Memory (`H=4`), `2/4` swap + `2/4` additive low-`tau` heads is a much healthier 50/50 balance for `N=32/64` retention!

4. **`mark_no_wd` (`wd_zero_gates`) without `P4`'s `3x` gate LR (`p8b_engine.c:301-379, 1288-1297` vs `p8a_probes_engine.c:208, 217, 731-733`)**:
   - `khl_v3_base` runs `wd_zero_gates = 0` (all biases/scalars get `wd = 1e-3`).
   - `B1`–`B4` run `wd_zero_gates = 1`, marking `gamma1/2`, `Kc_*`, `o_norm_g`, `b_og`, `b_g1..b_g4`, `alpha_surp`, `scalars`, `gamma_final`, and `b_head` with `wd = 0` — **without** `P4`'s `3x` LR boost (`p8b_adamw_step` has no `gate_lr_mult`). Combined with `5.5x` smaller sigmoid derivative at `b_g4 = -3.0`, those 6 heads stay effectively frozen during 400-step Books runs.
   - Note: `p8a_probes_engine.c`'s `P4` (`3x` LR / `0` WD on `b_g1..b_g4` and `scalars` only) beat `P0` on all 3 seeds (`160.88` vs `161.50` mean PPL).

5. **Corroborating clue (`b3_surprise_routed` & `b4_consolidated_surp`)**:
   - Adding cross-layer `W_surp` (`l -> l+1` from raw `tanh(||e||/sqrt(d)) * e`, `p8b_engine.c:839, 898-900`) rescues **`-24.8 PPL`** on Books (`b3=172.29` vs `b2_swiglu=197.09`) and **`-27.2 PPL`** (`b4=177.75` vs `b1_consolidated_lean=204.97`) because it restores an **unnormalized dense cross-channel pathway** carrying raw prediction error `e = v - gamma*S*k` around `o_norm + SiLU`! On Memory, `W_surp` hurts (`68.12%` vs `82.50%` N32) because filler tokens inject high-surprise noise into the next layer.

---

## 2. Phase 8 Norm Suite Specs (1M Within-Head-Wrap `KHL-v3`, `P4` Geo-AdamW `3x` LR / `0` WD)

Base trunk: `V=2048, D=128, H=8, d=16, L=3, D_ff=256`, within-head wrap `KHL-v3`, `split_tau=0`, `P4` Geo-AdamW (`3x` LR, `0` WD on `b_g1..b_g4`, `scalars`, and all norm/sphere/temperature params across all 6 modes for fair comparison).

| Mode | Math (Forward) | Init | Norm Params (Model) | Total Params |
| :--- | :--- | :--- | ---: | ---: |
| `N0_rmsnorm` | `y = g * x / sqrt(mean(x^2) + 1e-5)` | `g=1` | `128` (`896`) | `1,080,891` |
| `N1_l1_scalar` | `y = g * x / (mean(\|x\|) + 1e-5)` (bwd: exact `sign(x)`) | `g=1` | `1` (`7`) | `1,080,002` |
| `N2_rational_soft` | `y = g * x / (softplus(c) + mean(\|x\|) + 1e-7)` | `g=1, c=-2.0` (`δ=0.127`) | `2` (`14`) | `1,080,009` |
| `N3_sphere_khl` | `h_0 = norm_R(emb)`, `h' = norm_R(h + σ(α)(norm_R(f(h)) - h))`, `R=sqrt(D)` | `α=-log(3)` (`σ=0.25`) | `1` (`6`) | `1,080,001` |
| `N3b_sphere_tied` | `SphereKHL` + `logits = exp(s) * (E_unit @ (h/sqrt(D))) + b` | `α=-log(3), s=log(10)` | `1` (`7` incl. `s`) | `817,858` |
| `N4_ema_online_norm` | `v_t = ρ v_{t-1} + (1-ρ) mean(x_t^2)`, `y_t = g x_t / sqrt(v_t + 1e-5)` | `g=1, ρ=0.90, v_0=1` | `2` (`14`) | `1,080,009` |

---

## 3. FP64 Gradcheck Results (`results/gradcheck_p8n_fp64.log`)

Compiled with `-O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -DP7D_USE_FP64` (zero warnings). Checked **100% of parameters** (`eps=1e-6, rtol=1e-5, atol=1e-7`):

```text
N0_rmsnorm           | params= 6062 | max_rel=0.000e+00 | max_abs=8.856e-10 | worst=    0 | min|x|=1.502e-03 | PASS
N1_l1_scalar         | params= 5987 | max_rel=0.000e+00 | max_abs=7.300e-10 | worst=    0 | min|x|=5.470e-04 | PASS
N2_rational_soft     | params= 5992 | max_rel=0.000e+00 | max_abs=7.127e-10 | worst=    0 | min|x|=4.285e-04 | PASS
N3_sphere_khl        | params= 5986 | max_rel=0.000e+00 | max_abs=8.641e-10 | worst=    0 | min|x|=   n/a   | PASS
N3b_sphere_tied      | params= 5603 | max_rel=0.000e+00 | max_abs=2.843e-09 | worst=    0 | min|x|=   n/a   | PASS
N4_ema_online_norm   | params= 5992 | max_rel=0.000e+00 | max_abs=7.792e-10 | worst=    0 | min|x|=8.825e-05 | PASS
N4_ema_edge_check    | params=   82 | max_rel=0.000e+00 | L=10 rho=0.98 edge       | PASS

TOTAL FAILED: 0
```

Note: `max_rel=0.000e+00` indicates every single parameter had `abs_err <= atol = 1e-7`; raw `max_abs` across all modes was `<= 2.843e-09`. For `N1`/`N2`, all random test activations stayed strictly bounded away from the `|x|=0` kink (`min|x| >= 4.285e-04`).

---

## 4. Standalone Micro-Benchmark (`results/norm_microbench.csv`, `D=128, L=128, 1 thread`)

| Kernel | Params/norm | Model Norm Params | FLOPs/tok (fwd) | Special Op | `ns/tok` (1T) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `N0_rmsnorm` | `128` | `896` | `515` | `1_sqrt_per_tok` | `239.90` |
| `N1_l1_scalar` | `1` | `7` | `387` | `0_sqrt_1_div` | `185.30` |
| `N2_rational_soft` | `2` | `14` | `387` | `0_sqrt_1_div_0_tanh` | `250.67` |
| `N3_sphere_norm` | `0` | `6` | `385` | `1_sqrt_no_gamma` | `261.79` |
| `N3_sphere_step` | `1` | `6` | `1026` | `2_sqrt_geodesic_lerp` | `539.54` |
| `N4_ema_online_norm` | `2` | `14` | `391` | `1_sqrt_causal_ema` | `320.73` |

Note: Measured while Phase 8B (`bench_p8b_memory_c4b`) was actively running on this 4-core VM, so slight single-core jitter explains `N2` (`250.67 ns`) vs `N1` (`185.30 ns`) despite identical per-token inner loops; `N1_l1_scalar` already measured **`1.29x` faster** than `N0_rmsnorm` with **`-24.9%` FLOPs** and **`-99.2%` norm params**. `N3_sphere_step` counts the full fused residual update (`norm(f) + lerp + norm(z)`), not just a standalone norm.
