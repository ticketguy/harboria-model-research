# Harboria Compute Core (Ruby-first)

This package introduces reusable execution primitives for Ruby HBC and HBC-Slab.
It deliberately leaves the model equations and the shared KHL recurrence unchanged.

## Current operations

- `grouped_hbc_stage`: combines the gate/up projections into one batched GEMM,
  followed by the existing SiLU product and down projection. Parameter tensors
  and the stage equation are unchanged.
- `ortho_hadamard`: optional CUDA C++ implementation of the exact
  `(I3 - 2/3 J3) ⊗ FWHT(2^k)` transform used at Ruby widths 384 and 768.
  The CUDA kernel uses a shared-memory butterfly, applies input-dtype rounding
  at each butterfly stage, and has an autograd backward using the transform's
  self-inverse property.

## Enable the native CUDA transform

From the repository root, with a CUDA-enabled PyTorch install and `nvcc`:

```bash
HARBORIA_NATIVE_CUDA=1 python your_ruby_experiment.py
```

The extension is JIT-compiled on first use. Set
`HARBORIA_CUDA_VERBOSE=1` to show the build output. If the extension cannot
build, it raises an error rather than silently switching to the reference path.

When the flag is unset, no compilation occurs and the existing PyTorch reference
path remains active.

## Verification

```bash
python -m pytest -q harboria_compute/tests
```

The native tests require a CUDA device and compile the extension on first use.
The grouped-stage tests can run on CPU or CUDA.

## T4 operator benchmark

After the parity tests pass, measure the native Hadamard and grouped HBC stage:

```bash
HARBORIA_NATIVE_CUDA=1 python -m harboria_compute.bench_ruby_ops --d 384
HARBORIA_NATIVE_CUDA=1 python -m harboria_compute.bench_ruby_ops --d 768
```

The benchmark reports operator-only forward and forward/backward timings. It
does not measure or predict end-to-end training throughput. Run it on the
actual target GPU and preserve the output with the experiment artifacts.

## Research gate

No speedup is claimed until the target Colab T4 runs the forward/backward parity
tests and end-to-end measurements. Benchmark the transform and complete HBC
forward/backward separately, then compare validation BPB after integration.
