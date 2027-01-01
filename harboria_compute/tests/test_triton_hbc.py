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
    xg = x.float().transpose(0, 1).contiguous()
    gate = torch.bmm(xg, wg.float().transpose(1, 2))
    up = torch.bmm(xg, wu.float().transpose(1, 2))
    hidden = F.silu(gate) * up
    return torch.bmm(hidden, wd.float().transpose(1, 2)).transpose(0, 1).contiguous().to(x.dtype)


def _cold_reference(x, wg, wu, wd, routes):
    n, k = routes.shape
    out = torch.empty(n, k, x.shape[-1], device=x.device, dtype=torch.float32)
    for i in range(n):
        for j in range(k):
            expert = int(routes[i, j].item())
            xv = x[i:i + 1].float()
            gate = F.linear(xv, wg[expert].float())
            up = F.linear(xv, wu[expert].float())
            out[i, j] = F.linear(F.silu(gate) * up, wd[expert].float())[0]
    return out.to(x.dtype)


def _compare_gradients(actual, expected, inputs, tolerance=3e-4):
    probe = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual.float() * probe.float()).sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad((expected.float() * probe.float()).sum(), inputs)
    for ga, ge in zip(actual_grads, expected_grads):
        torch.testing.assert_close(ga, ge, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("d_group,rank", [(64, 32), (96, 80), (192, 184), (192, 368)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fused_grouped_hbc_forward_backward(monkeypatch, d_group, rank, dtype):
    monkeypatch.setenv("HARBORIA_TRITON_HBC", "1")
    torch.manual_seed(2027)
    n, groups = 5, 4
    x = torch.randn(n, groups, d_group, device="cuda", dtype=dtype, requires_grad=True)
    wg = torch.randn(groups, rank, d_group, device="cuda", dtype=dtype, requires_grad=True)
    wu = torch.randn(groups, rank, d_group, device="cuda", dtype=dtype, requires_grad=True)
    wd = torch.randn(groups, d_group, rank, device="cuda", dtype=dtype, requires_grad=True)

    actual = grouped_hbc_stage(x, wg, wu, wd)
    expected = _hbc_reference(x, wg, wu, wd)
    atol = 2e-2 if dtype == torch.float16 else 8e-4
    torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)
    _compare_gradients(actual, expected, (x, wg, wu, wd), tolerance=atol)


@pytest.mark.parametrize("d,rank", [(384, 64), (768, 160)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_cold_slab_dispatch_forward_backward(monkeypatch, d, rank, dtype):
    monkeypatch.setenv("HARBORIA_TRITON_SLAB", "1")
    torch.manual_seed(2028)
    n, experts, top_k = 4, 8, 2
    x = torch.randn(n, d, device="cuda", dtype=dtype, requires_grad=True)
    wg = torch.randn(experts, rank, d, device="cuda", dtype=dtype, requires_grad=True)
    wu = torch.randn(experts, rank, d, device="cuda", dtype=dtype, requires_grad=True)
    wd = torch.randn(experts, d, rank, device="cuda", dtype=dtype, requires_grad=True)
    routes = torch.randint(0, experts, (n, top_k), device="cuda")

    actual = maybe_cold_slab_dispatch(x, wg, wu, wd, routes)
    assert actual is not None, "Triton cold dispatch did not activate"
    expected = _cold_reference(x, wg, wu, wd, routes)
    atol = 3e-2 if dtype == torch.float16 else 1e-3
    torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)
    _compare_gradients(actual, expected, (x, wg, wu, wd), tolerance=atol)
