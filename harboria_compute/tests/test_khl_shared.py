import pytest
import torch

from harboria_compute.khl_triton import (
    HAS_TRITON,
    khl_v3_hph_scan,
    khl_v3_hph_scan_ref,
)


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Shared KHL Triton kernel requires a CUDA runtime",
)


@pytest.mark.parametrize("d", [8, 16, 32])
def test_shared_khl_v3_forward_and_backward(d):
    torch.manual_seed(2032 + d)
    t, bh = 37, 4
    q = torch.randn(t, bh, d, device="cuda", requires_grad=True)
    k = torch.randn(t, bh, d, device="cuda", requires_grad=True)
    v = torch.randn(t, bh, d, device="cuda", requires_grad=True)
    lam = torch.sigmoid(torch.randn(t, bh, 1, device="cuda")).requires_grad_()
    wg = torch.sigmoid(torch.randn(t, bh, 1, device="cuda")).requires_grad_()
    gam = torch.sigmoid(torch.randn(t, bh, 1, device="cuda")).requires_grad_()
    tau = (2.0 * torch.sigmoid(torch.randn(t, bh, 1, device="cuda"))).requires_grad_()
    s0 = torch.full((bh,), 0.2, device="cuda", requires_grad=True)

    actual, actual_state = khl_v3_hph_scan(q, k, v, lam, wg, gam, tau, s0, return_state=True)
    expected, expected_state = khl_v3_hph_scan_ref(q, k, v, lam, wg, gam, tau, s0, return_state=True)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual_state, expected_state, atol=2e-4, rtol=2e-4)

    probe_o = torch.randn_like(actual)
    probe_s = torch.randn_like(actual_state)
    params = (q, k, v, lam, wg, gam, tau, s0)
    actual_grads = torch.autograd.grad(
        (actual * probe_o).sum() + (actual_state * probe_s).sum(),
        params, retain_graph=True,
    )
    expected_grads = torch.autograd.grad(
        (expected * probe_o).sum() + (expected_state * probe_s).sum(),
        params,
    )
    for ga, ge in zip(actual_grads, expected_grads):
        torch.testing.assert_close(ga, ge, atol=1.5e-3, rtol=1.5e-3)
