import pytest
import torch
import torch.nn.functional as F

from harboria_compute.torch_ops import grouped_hbc_stage
from harboria_compute.triton_hbc import HAS_TRITON, maybe_cold_slab_dispatch


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Triton HBC kernels require a CUDA runtime",
)


def _hbc_reference(x, wg, wu, wd):
    xg = x.transpose(0, 1).contiguous()
    gate = torch.bmm(xg, wg.transpose(1, 2))
    up = torch.bmm(xg, wu.transpose(1, 2))
    hidden = F.silu(gate) * up
    return torch.bmm(hidden, wd.transpose(1, 2)).transpose(0, 1).contiguous()


def _cold_reference(x, wg, wu, wd, routes):
    n, k = routes.shape
    out = torch.empty(n, k, x.shape[-1], device=x.device, dtype=x.dtype)
    for i in range(n):
        for j in range(k):
            expert = int(routes[i, j].item())
            gate = F.linear(x[i:i + 1], wg[expert])
            up = F.linear(x[i:i + 1], wu[expert])
            out[i, j] = F.linear(F.silu(gate) * up, wd[expert])[0]
    return out


def _compare_gradients(actual, expected, inputs, tolerance=3e-4):
    probe = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * probe).sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad((expected * probe).sum(), inputs)
    for ga, ge in zip(actual_grads, expected_grads):
        torch.testing.assert_close(ga, ge, atol=tolerance, rtol=tolerance)


def test_fused_grouped_hbc_forward_backward(monkeypatch):
    monkeypatch.setenv("HARBORIA_TRITON_HBC", "1")
    torch.manual_seed(2027)
    device = "cuda"
    n, groups, d_group, rank = 19, 4, 64, 32
    x = torch.randn(n, groups, d_group, device=device, requires_grad=True)
    wg = torch.randn(groups, rank, d_group, device=device, requires_grad=True)
    wu = torch.randn(groups, rank, d_group, device=device, requires_grad=True)
    wd = torch.randn(groups, d_group, rank, device=device, requires_grad=True)

    actual = grouped_hbc_stage(x, wg, wu, wd)
    expected = _hbc_reference(x, wg, wu, wd)
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)
    _compare_gradients(actual, expected, (x, wg, wu, wd))


def test_sparse_cold_slab_dispatch_forward_backward(monkeypatch):
    monkeypatch.setenv("HARBORIA_TRITON_SLAB", "1")
    torch.manual_seed(2028)
    device = "cuda"
    n, experts, top_k, d, rank = 23, 8, 2, 64, 32
    x = torch.randn(n, d, device=device, requires_grad=True)
    wg = torch.randn(experts, rank, d, device=device, requires_grad=True)
    wu = torch.randn(experts, rank, d, device=device, requires_grad=True)
    wd = torch.randn(experts, d, rank, device=device, requires_grad=True)
    routes = torch.randint(0, experts, (n, top_k), device=device)

    actual = maybe_cold_slab_dispatch(x, wg, wu, wd, routes)
    assert actual is not None, "Triton cold dispatch did not activate"
    expected = _cold_reference(x, wg, wu, wd, routes)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    _compare_gradients(actual, expected, (x, wg, wu, wd), tolerance=1e-3)
