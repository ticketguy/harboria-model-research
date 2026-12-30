# Phase 8 Integrated 10M Candidate Gate — Final Binary Verdict

Protocol locked prior to execution in [`PREREGISTERED_GATE_PROTOCOL.md`](../PREREGISTERED_GATE_PROTOCOL.md).

## 1. 3-Seed Summary (Fresh Untouched Seeds 7, 8, 9 / 701, 802, 903)

| Variant | Params (`Norm P`) | SD `p3_1x` | SD `val13_1x` | SD `Δ(4×-1×)` p3 / val13 | ST `p3_1x` (`45s`) | PC `N32 / N64 / C3b` | `S5 L=12` (`≥90%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_khl_v3` | `1,080,891` (`896`) | `131.98 ± 1.11` | `135.79 ± 3.76` | `0.013 / 0.048` | `161.43 ± 7.79` | `66.67 / 29.06 / 32.36%` | `97.92%` (`3/3`) |
| `khl_v3_rsln_p4_swiglu` | `1,080,009` (`14`) | `129.44 ± 2.39` | `134.24 ± 3.03` | `0.008 / 0.005` | `152.44 ± 3.63` | `83.29 / 44.27 / 42.51%` | `99.96%` (`3/3`) |
| `khl_v3_rsln_p4_sgb100` | `1,083,681` (`14`) | `128.89 ± 1.31` | `132.71 ± 2.22` | `0.011 / 0.019` | `165.65 ± 9.60` | `79.08 / 39.95 / 38.74%` | `99.96%` (`3/3`) |

## 2. Exact Binary Gate Checks (5/5 Required)

### `khl_v3_rsln_p4_swiglu` → **PASS (5/5)**
- Gate 1 (`val13_1x <= -1.0 PPL` & `>=2/3` wins): `-1.547 PPL`, `2/3` wins → `PASS`
- Gate 2 (`p3_1x SD <= -0.5` & `p3_1x ST <= +1.0`): SD `-2.543`, ST `-8.987` → `PASS`
- Gate 3 (`mean |Δ(4×-1×)| <= 0.25`): p3 `0.008`, val13 `0.005` → `PASS`
- Gate 4 (`Passcode/C3b >= -1.5 pp`): N32 `+16.62`, N64 `+15.21`, C3b `+10.15` pp → `PASS`
- Gate 5 (`S5 L=12 3/3 >= 90%`): `3/3` → `PASS`

### `khl_v3_rsln_p4_sgb100` → **MISS**
- Gate 1 (`val13_1x <= -1.0 PPL` & `>=2/3` wins): `-3.081 PPL`, `3/3` wins → `PASS`
- Gate 2 (`p3_1x SD <= -0.5` & `p3_1x ST <= +1.0`): SD `-3.090`, ST `+4.219` → `FAIL`
- Gate 3 (`mean |Δ(4×-1×)| <= 0.25`): p3 `0.011`, val13 `0.019` → `PASS`
- Gate 4 (`Passcode/C3b >= -1.5 pp`): N32 `+12.41`, N64 `+10.89`, C3b `+6.38` pp → `PASS`
- Gate 5 (`S5 L=12 3/3 >= 90%`): `3/3` → `PASS`

## 3. Binding Decision

**SELECTED 10M MODEL:** **`khl_v3_rsln_p4_swiglu`**

