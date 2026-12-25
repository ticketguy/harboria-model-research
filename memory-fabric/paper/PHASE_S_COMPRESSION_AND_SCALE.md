# Phase S · Slot Compression (`98.5 KB → 6.59 KB`) & 1M-Slot Scale (`Sieve` + `O_DIRECT`)

2026-12-05. **Track A + Experiment S2** shrinks each Memory Fabric slot from `98,512 B` (`float64`) down to **`6,592 B`** (`q4_0` + compacted metadata), adds hardware **`POPCNT` 1-bit & 2-bit `Sieve` key sketches** in RAM with top-`K` cold slot fetching from disk (`O_DIRECT`), and verifies both `NB-01..10` and a **fresh 100-fact + 1,000-distractor blind evaluation** (`seed = 98963974`) across `fp64`, `q8_0`, and `q4_0`.

---

## Plain-English Summary

- **14.94× Smaller Memory Slots (`98,512 B → 6,592 B`):**
  - Replaced `float64` `K`/`V` storage and `8,400 B` of bloated `float64` metadata with `q8_0` / `q4_0` block quantization (`memory_fabric_quant.{h,c}`) and compact metadata inside `memory_fabric_core.{h,c}`.
  - `1,000,000` slots now fit in **`6.592 GB`** on disk instead of `98.5 GB` (`~15×` smaller).
- **`NB-01..NB-10` Passed 100% Across `fp64`, `q8_0`, and `q4_0`:**
  - All three formats passed **`PHASE_B_NEURAL_READOUT_ALL_PASS`**: `5/5` + paraphrase `1/1`, `0.000` room leak, `0.000` cold reload diff, failure readout PASS, CSR 2-hop `"6432"`, and `NB-10` bridge check (`q4_0` ran `~2.86×` faster than `fp64`).
- **Fresh 100-Fact + 1,000-Distractor Blind Eval (`n = 100`, Untouched Corpus):**
  - `q4_0` (`6.59 KB/slot`) **matched `fp64` (`98.5 KB/slot`) on search (`62/100` top-1, `82/100` vs `81/100` top-5)** while searching **`6.7×` faster (`0.820 ms` vs `5.487 ms`)**.
  - On final generated answers, `fp64` scored **`52/100` (`52%`)**, `q4_0` scored **`48/100` (`48%`)**, and `q8_0` scored **`47/100` (`47%`)**.
- **1,000,000-Slot Scale (`6.592 GB` Bank, `0` Swaps, `0` Major Page Faults):**
  - Initial 1-bit sketch (`128 MB` RAM) at `K=64` ran in `73.4 ms` p50 (`128.2 MiB` Peak RSS), but only kept `16/24` exact top-1 (`15/21` planted).
  - **Experiment S2 (`-mpopcnt` + 2-bit `Sieve` key sketch, `256 MB` RAM):** `2bit_popcnt` jumped to **`21/24` exact top-1 (`20/21` planted = `95.2%`) at `K=32` (`114.4 ms` total)** and **`23/24` (`95.8%`) exact top-1 (`92` exact top-5 intersection) at `K=128` (`171.4 ms` total)**!

---

## 1. `NB-01..NB-10` Verification Across `fp64`, `q8_0`, and `q4_0` (`LILA_ASI_MODE=exact`)

| Format | `NB-01..10` Verdict | `NB-03` (`R3` + Para) | Room Leak (`NB-04`) | Cold Reload Diff (`NB-09`) | Wall Time (`m:ss`) | Peak RSS (`KiB`) |
|---|---|---:|---:|---:|---:|---:|
| **`fp64`** (`98,512 B/slot`) | **`ALL_PASS`** | `5/5` + `1/1` | `0.000` | `0.000` | `8:37.66` | `563,196` |
| **`q8_0`** | **`ALL_PASS`** | `5/5` + `1/1` | `0.000` | `0.000` | `3:35.77` | `563,032` |
| **`q4_0`** (`6,592 B/slot`) | **`ALL_PASS`** | `5/5` + `1/1` | `0.000` | `0.000` | **`3:00.94`** | `563,560` |

---

## 2. Fresh 100-Fact + 1,000-Distractor Blind Eval (`seed = 98963974`, `n = 100`, `LILA_ASI_MODE=fast`)

| Format | Slot Size | `top1` | `top5` | Blind Answers (`correct`) | Mean Search (`ms`) | Mean Answer (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| **`fp64`** | `98,512 B` | `62/100` | `81/100` | **`52/100`** (`52%`) | `5.487 ms` | `3,314.7 ms` |
| **`q8_0`** | `~12 KB` | `62/100` | `81/100` | `47/100` (`47%`) | `1.183 ms` | `3,449.7 ms` |
| **`q4_0`** | **`6,592 B`** | **`62/100`** | **`82/100`** | **`48/100`** (`48%`) | **`0.820 ms`** (`6.7×` faster) | `3,288.6 ms` |

---

## 3. Scale Benchmark (`10k`, `100k`, `1,000,000` Cold Slots, `6,592 B/slot`)

### 3A. Baseline 1-Bit Sketch (`--scale`, `128 B/slot` in RAM, `O_DIRECT` vs Buffered)

| Slots | File Size | 1-Bit Sketch | Peak RSS | Mode & `K` | Scan `p50` (`ms`) | Fetch+Rescore `p50` (`ms`) | Total `p50` / `p95` (`ms`) | Exact Top-1 (`n=24`) | Planted Top-1 (`n=21..24`) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `10,000` | `65.9 MB` | `1.28 MB` | `7.5 MiB` | `direct K=32` | `0.35` | `10.87` | `11.20 / 16.34` | `20/24` | `20/24` |
| `100,000` | `659.2 MB` | `12.8 MB` | `18.5 MiB` | `direct K=16` | `2.97` | `7.20` | `10.27 / 28.60` | `18/24` | `18/21` |
| `100,000` | `659.2 MB` | `12.8 MB` | `18.5 MiB` | `direct K=64` | `2.97` | `25.50` | `28.39 / 30.43` | `21/24` | `20/21` |
| `1,000,000` | `6.592 GB` | `128.0 MB` | `128.2 MiB` | `direct K=32` | `32.01` | `27.85` | `60.73 / 276.46` | `15/24` | `15/21` |
| `1,000,000` | `6.592 GB` | `128.0 MB` | `128.2 MiB` | `direct K=64` | `33.19` | `40.21` | `73.39 / 98.85` | `16/24` | `15/21` |
| `1,000,000` | `6.592 GB` | `128.0 MB` | `128.2 MiB` | `buffered K=64` | `40.37` | `54.16` | `108.52 / 388.59` | `16/24` | `15/21` |

### 3B. Experiment S2 (`--scale2`, `-mpopcnt` + 2-Bit `Sieve` Sketch, `1,000,000` Slots, `O_DIRECT`)

| Sketch | Sketch RAM | `K` | Exact Top-1 (`n=24`) | Planted Top-1 (`n=21`) | Exact Top-5 Intersection (`/120`) | Scan `p50` (`ms`) | Fetch+Rescore `p50` (`ms`) | Total `p50` / `p95` (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1bit_popcnt` | `128 MB` | `64` | `16/24` | `15/21` | `45` | `44.60` | `47.28` | `90.87 / 122.26` |
| `1bit_popcnt` | `128 MB` | `128` | `17/24` | `16/21` | `54` | `58.77` | `92.38` | `154.09 / 194.55` |
| `1bit_popcnt` | `128 MB` | `256` | `20/24` | `19/21` | `70` | `34.87` | `145.14` | `187.01 / 436.81` |
| **`2bit_popcnt`** | `256 MB` | **`32`** | **`21/24`** | **`20/21`** (`95.2%`) | `73` | `93.03` | **`20.53`** | **`114.37 / 172.65`** |
| **`2bit_popcnt`** | `256 MB` | `64` | `21/24` | `20/21` | `81` | `84.36` | `45.52` | `130.07 / 277.65` |
| **`2bit_popcnt`** | `256 MB` | **`128`** | **`23/24`** (`95.8%`) | **`20/21`** | **`92`** | `96.27` | `83.43` | **`171.36 / 265.79`** |
| **`2bit_popcnt`** | `256 MB` | `256` | `23/24` | `20/21` | `103` | `120.82` | `182.93` | `292.02 / 365.96` |

*(Zero major page faults and zero swaps across all S2 runs; Peak RSS `371.0 MiB` while holding both 1-bit and 2-bit sketches simultaneously.)*

---

## Artifacts
- Staging implementation: [`memory_fabric_quant.h`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_quant.h), [`memory_fabric_quant.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_quant.c), [`memory_fabric_core.h`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_core.h), [`memory_fabric_core.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_core.c), [`eval_phase_s_compress_scale.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_s_compress_scale.cpp).
