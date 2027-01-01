import math

import pytest
import torch
import torch.nn.functional as F

from harboria_compute import (
    affine_scan,
    grouped_hbc_stage,
    khl_v3_hph_scan,
    khl_v3_hph_scan_ref,
    maybe_causal_ema_prev,
    maybe_cold_slab_dispatch,
    maybe_laplace1d,
)


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU reference-path checks")
def test_package_import_and_cpu_fallbacks(monkeypatch):
    monkeypatch.setenv("HARBORIA_NATIVE_CUDA", "1")
    monkeypatch.setenv("HARBORIA_TRITON_HBC", "1")
    monkeypatch.setenv("HARBORIA_TRITON_SLAB", "1")
    monkeypatch.setenv("HARBORIA_TRITON_RECURRENCES", "1")

    # The dispatch gates must leave CPU tensors on the reference path.
    assert maybe_cold_slab_dispatch(
        torch.randn(2, 8), torch.randn(4, 3, 8), torch.randn(4, 3, 8),
        torch.randn(4, 8, 3), torch.tensor([[0, 1], [2, 3]])
    ) is None
    assert maybe_causal_ema_prev(torch.randn(2, 5, 8), torch.tensor(0.8)) is None
    assert maybe_laplace1d(torch.randn(2, 5, 8), torch.randn(4), torch.randn(4), torch.randn(4)) is None

    # HBC stage CPU fallback: verify its equation and differentiability.
    x = torch.randn(3, 2, 8, requires_grad=True)
    wg = torch.randn(2, 5, 8, requires_grad=True)
    wu = torch.randn(2, 5, 8, requires_grad=True)
    wd = torch.randn(2, 8, 5, requires_grad=True)
    actual = grouped_hbc_stage(x, wg, wu, wd)
    xg = x.transpose(0, 1).contiguous()
    expected = torch.bmm(
        F.silu(torch.bmm(xg, wg.transpose(1, 2)))
        * torch.bmm(xg, wu.transpose(1, 2)),
        wd.transpose(1, 2),
    ).transpose(0, 1).contiguous()
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in (x, wg, wu, wd))

    # Claire's general affine state scan CPU fallback.
    a = torch.rand(2, 7, 3, requires_grad=True) * 0.2 + 0.7
    b = torch.randn(2, 7, 3 * 4, requires_grad=True)
    initial = torch.randn(2, 12, requires_grad=True)
    scan = affine_scan(a, b, initial, repeat_a=4)
    state = initial
    rows = []
    aa = a.repeat_interleave(4, dim=-1)
    for t in range(7):
        state = aa[:, t] * state + b[:, t]
        rows.append(state)
    expected_scan = torch.stack(rows, dim=1)
    torch.testing.assert_close(scan, expected_scan)
    scan.square().mean().backward()
    assert b.grad is not None and initial.grad is not None

    # KHL CPU fallback equals its exported PyTorch reference.
    t, bh, d = 5, 2, 4
    q = torch.randn(t, bh, d, requires_grad=True)
    k = torch.randn(t, bh, d, requires_grad=True)
    v = torch.randn(t, bh, d, requires_grad=True)
    lam = torch.sigmoid(torch.randn(t, bh, 1))
    wg = torch.sigmoid(torch.randn(t, bh, 1))
    gam = torch.sigmoid(torch.randn(t, bh, 1))
    tau = torch.sigmoid(torch.randn(t, bh, 1))
    s0 = torch.full((bh,), 0.2)
    actual_khl = khl_v3_hph_scan(q, k, v, lam, wg, gam, tau, s0)
    expected_khl = khl_v3_hph_scan_ref(q, k, v, lam, wg, gam, tau, s0)
    torch.testing.assert_close(actual_khl, expected_khl)
    actual_khl.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in (q, k, v))


def test_affine_scan_rejects_invalid_shapes():
    a = torch.ones(1, 2, 3)
    b = torch.ones(1, 2, 8)
    initial = torch.ones(1, 8)
    with pytest.raises(ValueError):
        affine_scan(a, b, initial, repeat_a=2)
