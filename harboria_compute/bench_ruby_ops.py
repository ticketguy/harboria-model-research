"""Microbenchmarks for the reusable Ruby HBC compute primitives.

Run on a CUDA Colab runtime after cloning the Harboria repository:
    HARBORIA_NATIVE_CUDA=1 python -m harboria_compute.bench_ruby_ops --d 384
    HARBORIA_NATIVE_CUDA=1 python -m harboria_compute.bench_ruby_ops --d 768

Reports parity, forward latency, and forward+backward latency. No performance
claim is made by this script; results are specific to the actual GPU/runtime.
"""
from __future__ import annotations

import argparse
import math
import os
import statistics
import time

import torch
import torch.nn.functional as F

from .native import maybe_native_hadamard
from .torch_ops import grouped_hbc_stage


def ortho_hadamard_reference(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    if d not in (384, 768):
        raise ValueError(f"Expected Ruby width 384 or 768, got {d}")
    p = d // 3
    y = x.reshape(*x.shape[:-1], 3, p)
    h = y.reshape(-1, p)
    step = 1
    while step < p:
        h = h.view(-1, p // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.cat((a + b, a - b), dim=2).reshape(-1, p)
        step *= 2
    y = (h / math.sqrt(p)).reshape(*x.shape[:-1], 3, p)
    return (y - (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)).reshape_as(x)


def hbc_stage_reference(x, wg, wu, wd):
    gate = torch.einsum("ngd,grd->ngr", x, wg)
    up = torch.einsum("ngd,grd->ngr", x, wu)
    return torch.einsum("ngr,gdr->ngd", F.silu(gate) * up, wd)


def cuda_ms(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, choices=(384, 768), default=384)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this benchmark on the target Colab GPU.")
    device = torch.device("cuda")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support BF16.")

    torch.manual_seed(2027)
    print(f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} dtype={dtype}")
    print(f"shape=[{args.batch},{args.seq},{args.d}]")

    x = torch.randn(args.batch, args.seq, args.d, device=device, dtype=dtype)
    native = maybe_native_hadamard(x)
    if native is None:
        raise SystemExit("Native Hadamard is not enabled. Set HARBORIA_NATIVE_CUDA=1.")
    ref = ortho_hadamard_reference(x)
    max_diff = (native.float() - ref.float()).abs().max().item()
    inverse_diff = (maybe_native_hadamard(native).float() - x.float()).abs().max().item()
    print(f"hadamard parity max_abs={max_diff:.6g} inverse_max_abs={inverse_diff:.6g}")

    def fw_ref():
        return ortho_hadamard_reference(x)

    def fw_native():
        return maybe_native_hadamard(x)

    def bw_ref():
        z = x.detach().requires_grad_(True)
        ortho_hadamard_reference(z).float().square().mean().backward()

    def bw_native():
        z = x.detach().requires_grad_(True)
        maybe_native_hadamard(z).float().square().mean().backward()

    print(f"hadamard_ref_forward_ms={cuda_ms(fw_ref,args.warmup,args.repeats):.4f}")
    print(f"hadamard_native_forward_ms={cuda_ms(fw_native,args.warmup,args.repeats):.4f}")
    print(f"hadamard_ref_fwd_bwd_ms={cuda_ms(bw_ref,args.warmup,args.repeats):.4f}")
    print(f"hadamard_native_fwd_bwd_ms={cuda_ms(bw_native,args.warmup,args.repeats):.4f}")

    rank = args.rank or (160 if args.d == 384 else 368)
    n = args.batch * args.seq
    dg = args.d // args.groups
    xg = torch.randn(n, args.groups, dg, device=device, dtype=dtype)
    wg = torch.randn(args.groups, rank, dg, device=device, dtype=dtype)
    wu = torch.randn_like(wg)
    wd = torch.randn(args.groups, dg, rank, device=device, dtype=dtype)
    ref_stage = hbc_stage_reference(xg, wg, wu, wd)
    fast_stage = grouped_hbc_stage(xg, wg, wu, wd)
    stage_diff = (fast_stage.float() - ref_stage.float()).abs().max().item()
    print(f"grouped_hbc_stage parity max_abs={stage_diff:.6g}")

    def stage_ref():
        hbc_stage_reference(xg, wg, wu, wd)

    def stage_grouped():
        grouped_hbc_stage(xg, wg, wu, wd)

    def stage_ref_bw():
        xs = xg.detach().requires_grad_(True)
        gs = wg.detach().requires_grad_(True)
        us = wu.detach().requires_grad_(True)
        ds = wd.detach().requires_grad_(True)
        hbc_stage_reference(xs, gs, us, ds).float().square().mean().backward()

    def stage_grouped_bw():
        xs = xg.detach().requires_grad_(True)
        gs = wg.detach().requires_grad_(True)
        us = wu.detach().requires_grad_(True)
        ds = wd.detach().requires_grad_(True)
        grouped_hbc_stage(xs, gs, us, ds).float().square().mean().backward()

    print(f"hbc_einsum_forward_ms={cuda_ms(stage_ref,args.warmup,args.repeats):.4f}")
    print(f"hbc_grouped_forward_ms={cuda_ms(stage_grouped,args.warmup,args.repeats):.4f}")
    print(f"hbc_einsum_fwd_bwd_ms={cuda_ms(stage_ref_bw,args.warmup,args.repeats):.4f}")
    print(f"hbc_grouped_fwd_bwd_ms={cuda_ms(stage_grouped_bw,args.warmup,args.repeats):.4f}")
    print("Note: this is an operator microbenchmark, not end-to-end training throughput.")


if __name__ == "__main__":
    main()
