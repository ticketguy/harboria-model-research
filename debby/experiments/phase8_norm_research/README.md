# Phase 8 Norm Research & Block-Gap Diagnosis

Self-contained C11/C++20 ablation suite testing **norm alternatives and hyperspherical geometry** on 1M within-head-wrap `KHL-v3` (`V=2048, D=128, H=8, d=16, L=3, D_ff=256`) using `P4` Geo-AdamW (`3x` LR, `0` WD on `gate_mask` and norm/sphere/temperature scalars).

## Modes (`--mode`)

| Mode | Description | Params / norm | Total model params (1M) |
| :--- | :--- | ---: | ---: |
| `N0_rmsnorm` | Standard `RMSNorm`: `y = g * x / sqrt(mean(x^2) + 1e-5)` | `D` (`128`) | `1,080,891` |
| `N1_l1_scalar` | Zero-square, zero-`sqrt` 1-scalar L1-GeoNorm: `y = g * x / (mean(|x|) + 1e-5)` | `1` | `1,080,002` |
| `N2_rational_soft` | Zero-`sqrt`, zero-`tanh` Rational SoftSphere: `y = g * x / (softplus(c) + mean(|x|) + 1e-7)` | `2` | `1,080,009` |
| `N3_sphere_khl` | Norm-free hyperspherical geodesic residual (`SphereKHL`, radius `sqrt(D)`): `h' = norm(h + alpha * (norm(f(h)) - h))` | `1` (`logit_alpha`) | `1,080,001` |
| `N3b_sphere_tied` | `SphereKHL` + spherical cosine-temp tied head: `logits = exp(s) * (E_unit @ h_unit) + b` | `1` (`+1 s_temp`) | `817,858` |
| `N4_ema_online_norm` | Causal streaming EMA scalar RMS self-norm: `v_t = rho*v_{t-1} + (1-rho)*mean(x_t^2)`, `y_t = g*x_t/sqrt(v_t+1e-5)` | `2` (`g, logit_rho`) | `1,080,009` |

## Commands

```bash
make -j1
OMP_NUM_THREADS=1 ./build/gradcheck_p8n_fp64
OMP_NUM_THREADS=1 ./build/bench_p8n_norms --microbench
# Full ablation (run ONLY after Phase 8B completes):
./scripts/run_norm_ablation.sh
```

## Note on Recommended `W_bind` / Block-Gap Rescue Probes

See `results/diagnosis_and_specs.md` for the full read-only root-cause audit of `phase8_khl_native_blocks/src/p8b_engine.c` (`khl_v3_base` vs `B1`–`B4`). To isolate the `+61.4 PPL` Books gap between `khl_v3_base` and parameter-matched `b2_swiglu` (`1,080,891` vs `1,084,731` params), the recommended minimal follow-up probe matrix (separate from this norm suite) is:
1. `N0_rmsnorm_nowbind` / `b2_with_wbind`: restore dense `W_bind` EMA + `tanh` modulation alongside `dwconv4` (or keep `W_bind` in place of `W_og`).
2. `b2_onorm_prescale`: scale `o1n` by `1/sqrt(d)` (or normalize `lap_m * lr` jointly with `o1n`) and/or initialize `b_og` lower so `o_norm * SiLU(1.0)` does not amplify `S_0 @ q` by `~15x` and drown out the Laplace LTI branch at init.
3. `b2_nosplit_tau`: set `split_tau = 0` (`b_g4 = 0.0` on all 8 heads) or pair `split_tau = 1` with `P4` `3x` LR on gate biases (otherwise 6/8 heads stay pinned near `b_g4 = -3.0`, `tau = 0.095`).
4. Remove dead `scalars[0]` (`rho_c`) allocation in `khl_native_fwd`.
