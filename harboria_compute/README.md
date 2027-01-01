# Harboria Shared Compute Core

This package contains reusable CUDA/Triton execution paths used by the active
Harboria research lines. It keeps the model equations and parameter layouts in
the research runners; it provides alternate implementations of the same
operators plus reference fallbacks.

## Shared operations

| Operation | Implementation | Used by |
|---|---|---|
| Orthogonal Hadamard / OA-2 wave transform | CUDA C++ shared-memory butterfly, custom autograd backward | Ruby HBC/HBC-Slab and Sloane OA-2 |
| Grouped HBC projections | Fused Triton gate/up + SiLU product + down projection, custom backward | Ruby HBC 50% and HBC-Slab hot core |
| HBC-Slab cold experts | One Triton program per token/selected route; sparse dynamic expert dispatch and atomic-add weight-gradient accumulation | Ruby HBC-Slab |
| KHL-v3 coupled `(S,P)` recurrence | Shared FP32 Triton forward and checkpointed backward | Ruby's shared KHL mixer; existing KHL-v3 paths when selected |
| Causal EMA | Triton recurrence and explicit reverse-mode backward | KHL-derived mixers |
| Complex Laplace-1D bank | Triton damped-oscillator recurrence and explicit backward | KHL-derived mixers |
| Affine state scan | Triton forward/backward for `h[t] = a[t] * h[t-1] + b[t]` | Claire RF-LM register file and working register |

The 10M active suite includes RoPE, Sloane v0.4b (both No-B and +B), Ruby HBC
50%, Ruby HBC-Slab, and Claire RF-LM. Standalone Debby experiments are not
included in the active preset. The 100M model registry has a RoPE anchor,
Combo A, and the two Ruby variants; its default launch selects RoPE + Ruby.
There are currently no Sloane/Claire 100M model definitions or parameter-matched
ports, and this PR does not invent or imply that those models have been scaled.

## Enable the accelerated paths

The Colab setup cells enable the following flags after cloning this branch:

```bash
HARBORIA_NATIVE_CUDA=1
HARBORIA_TRITON_HBC=1
HARBORIA_TRITON_SLAB=1
HARBORIA_TRITON_RECURRENCES=1
```

The CUDA extension compiles on first Hadamard use and requires a CUDA-enabled
PyTorch installation plus `nvcc`. Triton kernels require a compatible Triton
install. Each wrapper retains a PyTorch reference fallback for CPU or when its
specific acceleration flag is disabled. Build/compile failures are surfaced;
they are not silently counted as successful acceleration.

To deliberately disable the shared KHL Triton recurrence, set
`HARBORIA_TRITON_KHL=0`. In the 10M runner, `--no_triton` also selects the
reference path.

## Verification

Run the available CPU/fallback and CUDA parity suites:

```bash
python -m pytest -q harboria_compute/tests
```

The CPU suite checks package imports, reference paths, grouped-HBC semantics,
KHL reference output, and Claire's affine recurrence. CUDA-only tests are
skipped without a GPU/Triton runtime. On a CUDA Colab runtime the suite also
checks forward and backward parity for the native Hadamard, grouped HBC,
sparse HBC-Slab dispatch, shared KHL, causal EMA, Laplace-1D, and affine scan.

The 10M notebook preflight then runs:
```bash
python colab_harboria_debby_fair_10m.py --verify_active
```

The 100M Ruby notebook preflight then runs:
```bash
python colab_ruby_100m_h2h.py --verify_ruby
```

A GitHub Actions workflow performs Python syntax checks, checks that the
Colab notebooks embed the same runner files as their standalone scripts, and
runs the CPU fallback suite. It does not replace the CUDA parity gate.

## Operator benchmarks

The existing Hadamard/grouped-HBC microbenchmark can be run on the target GPU:

```bash
HARBORIA_NATIVE_CUDA=1 HARBORIA_TRITON_HBC=1 python -m harboria_compute.bench_ruby_ops --d 384
HARBORIA_NATIVE_CUDA=1 HARBORIA_TRITON_HBC=1 python -m harboria_compute.bench_ruby_ops --d 768
```

These are operator timings, not end-to-end training throughput. A speedup is
not established until the CUDA parity suite passes and full-model T4 runs
record throughput, memory, wall-clock time, and validation BPB against the
reference path under matched conditions.
