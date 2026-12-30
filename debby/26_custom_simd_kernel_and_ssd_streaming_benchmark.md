# Doc 26 — Custom AVX-512 C11 Kernels, Real `O_DIRECT` SSD Streaming & `100B–1T` Physics Envelope (`v1.0`)

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Status:** **MEASURED & VERIFIED** on idle 4-core Intel Xeon CPU (`2.00 GHz`, `avx512f/dq/cd/bw/vl`, `f16c`, `fma`, `15 GiB` RAM, no GPU, no RAPL).  
> **Important Scientific Distinction:** Everything in Sections 1–3 is **directly measured hardware evidence** (`avx512_kernel_bench.csv`, `ssd_slab_stream.csv`). The `100B–1T` storage-native scaling table in Section 4 is a **Bandwidth-Physics Design Envelope / Hypothesis**, **NOT** a trained or validated `100B–1T` language model.

---

## Executive Summary (Plain English)

Can `KHL-v3` run fast on an ordinary CPU **today**, and what does real physics actually allow if we eventually stream `100B–1T` parameters straight from NVMe storage?

We wrote, verified, and ran **two zero-dependency C11 benchmarks** on the idle 4-core Xeon VM:

1. **Custom AVX-512 `KHL-v3` + `RSLN` Kernels ([`khl_avx512_bench.c`](experiments/phase8_systems_kernel_ssd/src/khl_avx512_bench.c)):**
   - **Numerical Parity Verified:** `FP32` AVX-512 matched scalar references to **`5.22e-08`** (`KHL-v3` `(S_t, P_t)` step), **`8.94e-08`** (`GEMM` fwd), **`1.07e-06`** (`GEMM dW`), **`1.04e-07`–`3.28e-07`** (4-step end-to-end model logits).
   - **`1M` `KHL-v3` (`1.08M` p, `4T`, `L=512`) autoregressive decode:** `959.6 tok/s` (scalar) → **`5,138.0 tok/s`** (`AVX-512 FP32`, `5.35×`) → **`6,970.0 tok/s`** (`Q8`, `7.26×`) → **`9,337.1 tok/s`** (`Q4_0` + sieved head, **`10.01×`**)!
   - **`10M` `KHL-v3` (`16.26M` total p, `4T`, `L=512`) autoregressive decode:** `139.4 tok/s` (scalar) → **`574.8 tok/s`** (`AVX-512 FP32`, `4.12×`) → **`1,652.9 tok/s`** (`Q8`, **`11.86×`**) → **`2,211.4 tok/s`** (`Q8` + sieved head, **`11.60×`** vs scalar sieve)!
   - **`10M` Training `8×32` GEMM (`fwd + bwd`):** `21.99 GFLOP/s` (`p7d_gemm_nt`) → **`195.84 GFLOP/s` (`8.91×` speedup)**; `10M_proj_L128 4T`: **`240.23 GFLOP/s` (`8.25×`)**!
   - **Zero-`sqrt` `RSLN` (`N2`) AVX-512 micro-bench (`D=128`):** **`20.1 ns/tok`** (**`9.20×`** vs scalar `RMSNorm`, **`1.31×` faster** than AVX-512 `RMSNorm`).

2. **Real `O_DIRECT` Cold-Slab Storage Streaming ([`bench_ssd_slab_stream.c`](experiments/phase8_systems_kernel_ssd/src/bench_ssd_slab_stream.c)):**
   - **`O_DIRECT` succeeded natively** on `/tmp` (`256 MiB` aligned slab, cleaned up immediately after benchmark), completely bypassing the Linux page cache.
   - **Small random reads are crushed by latency & sector amplification:** `512 B` useful payload on a `4 KiB` sector incurs **`8.0×` read amplification** — delivering only **`0.87 MB/s` useful** at `QD=1` (`10.78 MB/s` at `QD=16`).
   - **Large contiguous slabs + high Queue Depth win dramatically:** moving from `4 KiB` (`7.0 MB/s`) to **`1 MiB` (`QD=1`: `685.6 MB/s`)** gives **`98×`** throughput, and **`QD=16` random `1 MiB` reaches `1,411.6 MB/s`** (`64 KiB` jumps from `70.4 MB/s` at `QD=1` to **`410.0 MB/s`** at `QD=8`, a **`5.8×`** QD gain).
   - **Honest Negative on 2-buffer single-layer async prefetch:** when compute takes only **`0.005–0.009 ms`** while VM disk `O_DIRECT` takes `45–85 ms` (`97.2–98.5%` I/O-bound), mutex/condvar handoff overhead drops single-layer overlap to `0.67×–0.90×`. Latency hiding requires **issuing multiple slabs concurrently (`QD=8–16`)** rather than prefetching just 1 layer ahead.

3. **Bottom-Line Truth About `"100s of tok/s on CPU regardless of parameter count"`:**
   - Physics sets a hard ceiling: $\text{tok/s}_{\max} = \text{Bandwidth} / \text{Physical Bytes Read per Token}$.
   - Even on a **`14 GB/s` Gen5 NVMe**, hitting **`100+ tok/s`** strictly requires reading **$\le 140\text{ MB/token}$** from SSD — meaning a **`1T` `Q4_0` model (`562.5 GB` stored)** must activate **$\le 0.025\%$ of its weights per token** in **$\ge 64\text{ KiB}$ contiguous slabs** (`read_amp = 1.0×`), while keeping `KHL`'s fixed `O(1)` recurrent state `(S_t, P_t)` and shared trunk RAM-resident. Dense streaming of `100B–1T` can never hit `100 tok/s` on CPU.

---

## 1. Testbed & Exact Numerical Accuracy Audit

- **CPU:** 4 vCPU Intel Xeon @ `2.00 GHz`, flags `avx2, fma, f16c, avx512f, avx512dq, avx512cd, avx512bw, avx512vl`, `15 GiB` RAM, **no GPU**, **no RAPL (`/sys/class/powercap` absent — energy claims remain analytical only)**.
- **Storage:** `/tmp` on `overlay` backed by virtualized `vda` (`100G ext4`, `ROTA=1` virtio flag). **`open(..., O_RDONLY | O_DIRECT)` succeeded** with `4096 B` alignment.
- **Compiler:** `gcc -std=c11 -O3 -march=native -mavx512f -mavx512dq -mfma -fopenmp -fno-math-errno -Wall -Wextra -Werror` (**0 warnings, 0 errors**).
- **Source & Raw CSVs:** [`khl_avx512_bench.c`](experiments/phase8_systems_kernel_ssd/src/khl_avx512_bench.c), [`bench_ssd_slab_stream.c`](experiments/phase8_systems_kernel_ssd/src/bench_ssd_slab_stream.c), [`avx512_kernel_bench.csv`](experiments/phase8_systems_kernel_ssd/results/avx512_kernel_bench.csv), [`ssd_slab_stream.csv`](experiments/phase8_systems_kernel_ssd/results/ssd_slab_stream.csv).

### 1.1 Kernel Numerical Accuracy (`max_abs` / `rel_l2` vs Scalar Reference)

| Kernel | Shape / Test | `max_abs` | `rel_l2` | Storage | Status |
| :--- | :--- | ---: | ---: | :--- | :---: |
| `GEMV FP32` AVX-512 vs `p7d` | `768 × 384` | `3.129e-07` | `3.817e-07` | `4.00 B/param` | **PASS** |
| `GEMV Q8` AVX-512 vs `p7d` | `768 × 384` (sym row-wise INT8) | `2.843e-03` | `5.012e-03` | `1.01 B/param` | Quantized |
| `GEMV Q4_0` AVX-512 vs `p7d` | `768 × 384` (blk-32 INT4 + FP16 scale) | `5.544e-02` | `8.521e-02` | `0.5625 B/param` | Quantized |
| `GEMM 8×32` fwd/bwd vs `p7d` | `128 × 384 × 384` | `Y=8.94e-08`, `dX=1.04e-07`, `dW=1.07e-06`, `db=1.91e-06` | `—` | `4.00 B/param` | **PASS** |
| `KHL-v3` fused `(S, P)` step | `d=16, L=512` | `O_step=5.22e-08`, `O_seq=5.22e-08`, `S=3.73e-08`, `P=1.19e-07` | `—` | `2.0 KB/head` | **PASS** |
| `RSLN` (`N2`) vs scalar | `D=128 / 384 / 1024` | `7.2e-07 / 1.4e-06 / 2.6e-06` | `9.5e-07 / 1.9e-06 / 3.1e-06` | `2 scalars/site` | **PASS** |
| End-to-End 4-Step Logits | `1M / 10M / 10M-ffn50` | `1.04e-07 / 2.98e-07 / 3.28e-07` | `—` | `FP32` | **PASS** |

---

## 2. Measured AVX-512 Kernel & End-to-End CPU Results

### 2.1 Register-Resident `(S_t, P_t)` KHL-v3 Micro-Benchmark (`d=16`, `1T`, `2.0 KB/head`)

| Implementation | `ns / head-step` | Speedup vs Scalar |
| :--- | ---: | ---: |
| Scalar exact (`p7d` / `p8n` style) | `968.4 ns` | `1.00×` |
| **AVX-512 single-token decode step** | **`271.9 ns`** | **`3.56×`** |
| **AVX-512 `L=512` sequence scan** | **`208.9 ns`** | **`4.64×`** |

### 2.2 Zero-`sqrt` `RSLN` (`N2`) vs `RMSNorm` (`N0`) (`1T`)

| Width `D` | `RMSNorm` Scalar | `RMSNorm` AVX-512 | `RSLN` Scalar | **`RSLN` AVX-512** | Speedup vs Scalar `RMSNorm` | Speedup vs AVX-512 `RMSNorm` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`128`** (`1M`) | `219.9 ns` | `26.5 ns` (`8.31×`) | `185.2 ns` | **`20.1 ns`** | **`9.20×`** | **`1.31×` faster** |
| **`384`** (`10M`) | `680.4 ns` | `120.7 ns` (`5.64×`) | `648.7 ns` | **`109.1 ns`** | **`5.95×`** | **`1.11×` faster** |
| `1024` (`~100M`) | `1,791.3 ns` | `388.4 ns` | `1,790.4 ns` | `396.4 ns` | `4.52×` | `0.98×` (RAM-bandwidth bound) |

*Note:* Removing `sqrt` and per-channel `γ ∈ R^D` delivers a clean **`1.31×`** AVX-512 win at `D=128` and **`1.11×`** at `D=384`, converging to parity (`0.98×`) at `D=1024` once L1/L2 memory loads dominate over scalar arithmetic.

### 2.3 Training `fwd + bwd` GEMM Speedup (`8×32` AVX-512 vs `p7d_gemm_nt`)

| Shape (`T × M × K`) | Threads | `p7d_gemm_nt` (`GFLOP/s`) | **`AVX-512 8×32` (`GFLOP/s`)** | Latency (`µs`) | **Speedup** |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `1M_proj_L128` (`128×128×128`) | `1T` / `4T` | `9.70` / `32.17` | **`78.35` / `91.24`** | `160.6` / `137.9` | **`8.08×` / `2.84×`** |
| `1M_ffn_L128` (`128×256×128`) | `1T` / `4T` | `9.28` / `20.43` | **`79.11` / `158.38`** | `318.1` / `158.9` | **`8.53×` / `7.75×`** |
| `1M_proj_B4L128` (`512×128×128`) | `1T` / `4T` | `9.42` / `34.26` | **`75.89` / `234.61`** | `663.2` / `214.5` | **`8.05×` / `6.85×`** |
| `10M_proj_L128` (`128×384×384`) | `1T` / `4T` | `10.18` / `29.13` | **`77.65` / `240.23`** | `1,458.5` / `471.4` | **`7.63×` / `8.25×`** |
| `10M_ffn_L128` (`128×768×384`) | `1T` / `4T` | `9.83` / `19.08` | **`51.21` / `138.16`** | `4,422.8` / `1,639.4` | **`5.21×` / `7.24×`** |
| `10M_proj_B4L128` (`512×384×384`) | `1T` / `4T` | `8.71` / `21.99` | **`46.14` / `195.84`** | `9,816.7` / `2,313.0` | **`5.30×` / `8.91×`** |

### 2.4 End-to-End Measured `L=512` Autoregressive CPU Decode (`tok/s` & `µs/tok`)

| Model (`Total / Block P`) | Head | Threads | Scalar `FP32` | `AVX-512 FP32` | `AVX-512 Q8` | `AVX-512 Q4_0` | Stage Split (`Seq / FFN / Head / Norm` at best) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`1M_khl_v3`** (`1.08M / 0.55M`) | Dense | `4T` | `959.6` (`1.00×`) | `5,138.0` (`5.35×`) | **`6,970.0` (`7.26×`)** | `5,948.1` (`6.20×`) | `54.5% / 35.6% / 9.2% / 0.7%` |
| **`1M_khl_v3`** (`1.08M / 0.55M`) | Sieve | `4T` | `932.4` (`1.00×`) | `8,001.8` (`8.58×`) | `9,249.4` (`9.92×`) | **`9,337.1` (`10.01×`)** | `57.7% / 37.3% / 4.5% / 0.6%` |
| **`10M_khl_v3`** (`16.26M / 9.96M`) | Dense | `1T` | `48.8` (`1.00×`) | `199.9` (`4.10×`) | **`576.4` (`11.82×`)** | `447.9` (`9.19×`) | `42.2% / 36.9% / 20.8% / 0.1%` |
| **`10M_khl_v3`** (`16.26M / 9.96M`) | Dense | `4T` | `139.4` (`1.00×`) | `574.8` (`4.12×`) | **`1,652.9` (`11.86×`)** | `974.5` (`6.99×`) | `48.6% / 36.0% / 15.2% / 0.2%` |
| **`10M_khl_v3`** (`16.26M / 9.96M`) | Sieve | `4T` | `190.6` (`1.00×`) | `951.2` (`4.99×`) | **`2,211.4` (`11.60×`)** | `1,560.8` (`8.19×`) | `55.7% / 42.1% / 1.7% / 0.4%` |
| **`10M_khl_v3_ffn50`** (`13.60M / 7.30M`) | Dense | `4T` | `152.7` (`1.00×`) | `637.5` (`4.18×`) | **`2,002.9` (`13.12×`)** | `1,680.5` (`11.01×`) | `58.7% / 24.9% / 16.0% / 0.4%` |
| **`10M_khl_v3_ffn50`** (`13.60M / 7.30M`) | Sieve | `4T` | `238.5` (`1.00×`) | `1,454.5` (`6.10×`) | **`1,899.7` (`7.96×`)** | `1,495.7` (`6.27×`) | `67.8% / 30.0% / 1.9% / 0.3%` |

*(Full 48-row table including `1T` dense & sieve runs is preserved in [`avx512_kernel_bench.csv`](experiments/phase8_systems_kernel_ssd/results/avx512_kernel_bench.csv). Notice why `Q8` beats `Q4_0` at `10M`: this VM lacks `AVX-512 VNNI`/bit-manipulation LUT instructions, so unpacking nibbles in `Q4_0` costs slightly more instructions when the `16.26M`-param `Q8` model (`~16.4 MB`) already fits comfortably inside L3/RAM! `Q4_0` overtakes `Q8` primarily when spilling out of L3/RAM to DRAM or NVMe.)*

**Crucial finding for training & inference on a normal PC:** `Norm` is already **`0.1%–0.7%`** of runtime. After vectorizing matmuls (`8×–13×`), **`Seq` (`49–68%`)** and **`FFN` (`25–42%`)** dominate completely, and **`sieve_head`** collapses `lm_head` from **`21%` down to `1.7%`** of `10M` decode time.

---

## 3. Real `O_DIRECT` Cold-Slab Storage Streaming Proof

Executed on a freshly written, `fsync()`-ed `256 MiB` deterministic weight slab via **`O_DIRECT`** (`4096 B`-aligned buffers, zero page cache hits; temp file unlinked and verified removed).

### 3.1 Sequential Cold-Slab (`O_DIRECT`) vs Warm Page Cache (RAM)

| Transfer Size | `O_DIRECT` Cold (`MB/s`) | `O_DIRECT` (`µs/read`) | Warm Page Cache (`MB/s`) | Warm (`µs/read`) | Cold-vs-Warm Gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `4 KiB` | `7.00 MB/s` | `558.22 µs` | `2,309.72 MB/s` | `1.69 µs` | **`330.0×`** |
| `16 KiB` | `21.44 MB/s` | `728.80 µs` | `—` | `—` | `—` |
| `64 KiB` | `74.11 MB/s` | `843.36 µs` | `6,595.95 MB/s` | `9.48 µs` | **`89.0×`** |
| `256 KiB` | `203.14 MB/s` | `1,230.68 µs` | `7,797.30 MB/s` | `32.06 µs` | **`38.4×`** |
| **`1 MiB`** | **`685.57 MB/s`** | `1,458.65 µs` | `7,301.35 MB/s` | `136.96 µs` | **`10.6×`** |

### 3.2 Random Sparse-Slab Reads, Sector Read Amplification & Queue Depth Scaling (`O_DIRECT`)

| Useful Payload | Physical Sector Read | **Read Amp** | `QD=1` Useful (`MB/s`) | `QD=4` Useful (`MB/s`) | `QD=8` Useful (`MB/s`) | **`QD=16` Useful (`MB/s`)** | `QD=16` Physical (`MB/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512 B` | `4,096 B` | **`8.0×`** | `0.87` | `3.03` | `6.37` | `10.78` | `86.24` |
| `1,024 B` | `4,096 B` | **`4.0×`** | `1.61` | `5.39` | `8.79` | `7.24` | `28.98` |
| `2,048 B` | `4,096 B` | **`2.0×`** | `3.34` | `11.80` | `18.76` | `21.81` | `43.62` |
| `4,096 B` | `4,096 B` | `1.0×` | `7.40` | `27.69` | `18.78` | `49.03` | `49.03` |
| `16 KiB` | `16 KiB` | `1.0×` | `21.15` | `64.32` | `116.30` | `89.56` | `89.56` |
| **`64 KiB`** | `64 KiB` | **`1.0×`** | `70.44` | `171.10` | **`409.98`** | `404.03` | `404.03` |
| **`256 KiB`** | `256 KiB` | **`1.0×`** | `199.16` | `380.07` | `378.35` | **`1,163.21`** | `1,163.21` |
| **`1 MiB`** | `1 MiB` | **`1.0×`** | `634.18` | `1,066.55` | `500.62` | **`1,411.63`** | `1,411.63` |

*(Direct architectural implication: if a sparse FFN like `SCAD` reads individual `512 B` FP32 rows or `72 B` `Q4_0` rows randomly off SSD, sector alignment creates **`8×–57×` physical read amplification**! Sparse experts stored on SSD **must** be packed into **`≥ 64 KiB` contiguous value-group slabs** so `read_amp = 1.0×` and `QD=8–16` saturates NVMe lanes.)*

### 3.3 Double-Buffered Async Prefetch Overlap (64 Synthetic Layers, Honest Negative)

| Slab Size | Passes | Serial (`ms`: I/O / Compute) | Async 2-Buffer (`ms`: Stall% / I/O Busy) | Overlap Speedup |
| ---: | :---: | ---: | ---: | ---: |
| `64 KiB` | `4` | `45.13 ms` (`45.12 / 0.007`) | `67.85 ms` (`97.2% / 56.91 ms`) | **`0.67×`** |
| `256 KiB` | `4` | `68.64 ms` (`68.63 / 0.008`) | `77.38 ms` (`97.7% / 67.99 ms`) | **`0.89×`** |
| `1 MiB` | `2` | `85.25 ms` (`85.24 / 0.009`) | `94.92 ms` (`98.5% / 86.59 ms`) | **`0.90×`** |

**Why it slowed down:** On this VM's `vda` block device, `O_DIRECT` I/O (`45–85 ms`) is **`~8,000×` longer** than AVX-512 compute (`0.007–0.009 ms`), leaving `97.2–98.5%` I/O stall; waking a second `pthread` per layer only adds mutex/condvar latency. Real hiding on SSD requires **`io_uring` / batched `QD=16` lookahead prefetch** across multiple predicted experts/layers at once (mirroring our `QD=16` **`1,411.6 MB/s`** result above).

*Cloud VM caveat:* Virtualized `vda` (`~550 µs` random 4K latency, `1.41 GB/s` `QD=16` peak) is **`5×–10×` slower** than local consumer Gen4/Gen5 NVMe (`7–14 GB/s`, `15–40 µs` latency).

---

## 4. Honest `100B–1T` Bandwidth Physics Ceiling Envelope *(Design Hypothesis Only)*

Formula: $\text{tok/s}_{\max} = \frac{\text{Sustained Bandwidth (GB/s)}}{\text{Physical Bytes Read per Token (GB)}}$ (SI decimal units; ignores compute overhead, OS jitter, and any read amplification $>1.0\times$).

| Model & Precision (`Stored Size`) | Active Fraction | Physical Read / Tok | VM `O_DIRECT` (`1.41 GB/s` meas.) | Gen4 NVMe (`7 GB/s`) | Gen5 NVMe (`14 GB/s`) | `4×` Gen5 RAID (`50 GB/s`) | 2-ch DDR5 RAM (`80 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`100B` `FP16`** (`200.0 GB`) | `100%` (dense) | `200,000 MB` | `0.0` | `0.0` | `0.1` | `0.2` | `0.4` |
| `100B` `FP16` (`200.0 GB`) | `1.0%` | `2,000 MB` | `0.7` | `3.5` | `7.0` | `25.0` | `40.0` |
| `100B` `FP16` (`200.0 GB`) | `0.1%` | `200 MB` | `7.1` | `35.0` | `70.0` | **`250.0`** | **`400.0`** |
| `100B` `FP16` (`200.0 GB`) | `0.02%` | `40 MB` | `35.3` | **`175.0`** | **`350.0`** | **`1,250.0`** | **`2,000.0`** |
| **`100B` `Q4_0`** (`56.2 GB`) | `100%` (dense) | `56,250 MB` | `0.0` | `0.1` | `0.2` | `0.9` | `1.4` |
| `100B` `Q4_0` (`56.2 GB`) | `1.0%` | `562.5 MB` | `2.5` | `12.4` | `24.9` | `88.9` | **`142.2`** |
| **`100B` `Q4_0`** (`56.2 GB`) | **`0.1%`** | **`56.25 MB`** | `25.1` | **`124.4`** | **`248.9`** | **`888.9`** | **`1,422.2`** |
| `100B` `Q4_0` (`56.2 GB`) | `0.02%` | `11.25 MB` | **`125.5`** | **`622.2`** | **`1,244.4`** | **`4,444.4`** | **`7,111.1`** |
| **`1T` `FP16`** (`2,000.0 GB`) | `100%` (dense) | `2,000,000 MB` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `1T` `FP16` (`2,000.0 GB`) | `0.1%` | `2,000 MB` | `0.7` | `3.5` | `7.0` | `25.0` | `40.0` |
| `1T` `FP16` (`2,000.0 GB`) | `0.02%` | `400 MB` | `3.5` | `17.5` | `35.0` | **`125.0`** | **`200.0`** |
| **`1T` `Q4_0`** (`562.5 GB`) | `100%` (dense) | `562,500 MB` | `0.0` | `0.0` | `0.0` | `0.1` | `0.1` |
| `1T` `Q4_0` (`562.5 GB`) | `1.0%` | `5,625 MB` | `0.3` | `1.2` | `2.5` | `8.9` | `14.2` |
| `1T` `Q4_0` (`562.5 GB`) | `0.1%` | `562.5 MB` | `2.5` | `12.4` | `24.9` | `88.9` | **`142.2`** |
| **`1T` `Q4_0`** (`562.5 GB`) | **`0.02%`** | **`112.5 MB`** | `12.6` | `62.2` | **`124.4`** | **`444.4`** | **`711.1`** |

**Design Rule for Lila + Ruby (linking [Doc 21](21_lila_asi_storage_native_codesign.md)):**
To reach **`100+ tok/s`** from NVMe at `100B–1T` scale, the architecture must satisfy **all four** physical laws simultaneously:
1. **RAM-resident hot trunk (`~1–4 GB`):** `KHL` `(S_t, P_t)` state (`O(1)` in context!), shared `Wq, Wk, Wv, Wo, W_bind`, gates, `RSLN` scalars, and factored product-key sub-codebooks stay pinned in DRAM/L3.
2. **Ultra-low active fraction from SSD:** $\le 0.1\%$ at `100B` (`Q4_0`, `56 MB/tok`) or $\le 0.02\%$ at `1T` (`Q4_0`, `112.5 MB/tok`) — **this is a design hypothesis**, NOT yet proven to preserve perplexity!
3. **Coalesced `≥ 64 KiB`–`256 KiB` slabs (`read_amp = 1.0×`)** issued via **`io_uring` at `QD ≥ 16`** (not individual `512 B` rows, which suffer `8×` sector amplification).
4. **Hot-slab LRU/LFU DRAM cache** exploiting natural language Zipf skew (so frequent linguistic concepts hit DDR5 `80 GB/s` instead of NVMe `7–14 GB/s`).

---

## 5. GPU CUDA / Triton Custom Kernel Blueprint (`10M → 1B`)

No GPU is attached to this VM, so the following is an **implementation blueprint** grounded directly in our verified C11 equations and [Doc 18](18_khl_fullstack_subsystems_probe_study.md) `P7` proofs:

1. **Fused Warp-Level `KHL-v3` `(S_t, P_t)` Scan (`d=16`, `2.0 KB/head`):**
   - One warp (`32` lanes) owns one head `h` across `C=64` token chunks: `S_t[16×16]` + `P_t[16×16]` = `512` `FP16`/`BF16` elements (`1.0 KB` in `FP16`, **`2.0 KB` in `FP32`**, fitting completely inside **16 registers per lane** or `2 KB` shared memory!).
   - Matrix-vector products (`P̃ k`, `S k`, `S_mid k`, `P_mid k`) execute via `__shfl_xor_sync` warp butterfly reductions with **zero global HBM traffic** inside the chunk!
   - **Verified precision safety (`Doc 18 P7`):** `FP16` `(S_t, P_t)` state remains SPD-safe (`min_eig = 0.22879`, `4.76e-4` err); keep scalar denominators `(1 + w α)` and `inv_norm` in `FP32` accumulation.
   - **Verified checkpointing (`Doc 18 P7`):** Save only chunk boundary `(S_{cC}, P_{cC})` every `C=64` tokens and recompute intra-chunk trajectories in backward → **`4.63×` VRAM reduction** with **`0.0%` numerical drift**.
2. **Fused `RSLN` (`N2`) Prologue/Epilogue:**
   - Because `RSLN` uses `0` `sqrt`, `0` `tanh`, and only `2` scalars `(g, c)` per norm site, fuse `sum(|x|)` warp reduction directly into the preceding residual add and fuse `g / (delta + mean|x|)` into the producer epilogue (`1` global memory pass removed per norm site).
3. **Why Frozen-`P` Chunkwise `WY` Is Excluded:**
   - Proven in [Doc 18](18_khl_fullstack_subsystems_probe_study.md) `P7`, freezing `P_t` across `C=64` creates **`21.5%–35.0%` error**. Exact sequential register-resident warp scans (or exact associative-scan formulation of full `(S, P)` without freezing `P`) are mandatory.

---

## 6. Explicit Limitations & Claim Boundaries
- **Measured today:** AVX-512 C11 `1M` and `10M` CPU decode (`1T/4T`, `FP32/Q8/Q4`), `8×32` GEMM `fwd+bwd`, `RSLN` vs `RMSNorm`, and `O_DIRECT` `256 MiB` slab streaming on this VM's `vda` block device.
- **Not yet measured:** Local NVMe Gen4/Gen5 `io_uring` prototype; `1B–1T` perplexity under `0.02%–0.1%` active sparsity; GPU CUDA/Triton kernel timings; physical energy (Joules/tok, requires hardware RAPL / `nvidia-smi`).
