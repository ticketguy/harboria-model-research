import pytest
import torch
import torch.nn.functional as F

from harboria_compute.triton_recurrences import (
    HAS_TRITON,
    affine_scan,
    maybe_causal_ema_prev,
    maybe_laplace1d,
)


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Triton recurrence kernels require a CUDA runtime",
)


def _affine_reference(a, b, initial, repeat_a):
    aa = a.repeat_interleave(repeat_a, dim=-1)
    state = initial
    rows = []
    for t in range(b.shape[1]):
        state = aa[:, t] * state + b[:, t]
        rows.append(state)
    return torch.stack(rows, dim=1)


def _ema_reference(x, rho):
    state = torch.zeros_like(x[:, 0])
    outputs = []
    for t in range(x.shape[1]):
        prev_x = torch.zeros_like(state) if t == 0 else x[:, t - 1]
        state = rho * state + (1.0 - rho) * prev_x
        outputs.append(state)
    return torch.stack(outputs, dim=1)


def _laplace_reference(x, a_raw, w, mix, clamp_decay=False):
    b, t, d = x.shape
    c = d // 2
    r_raw = torch.exp(-(F.softplus(a_raw) + 1e-4))
    r_decay = r_raw.clamp(min=1e-7) if clamp_decay else r_raw
    ar = r_decay * torch.cos(w)
    ai = r_decay * torch.sin(w)
    beta = 1.0 - r_raw
    hr = torch.zeros(b, c, device=x.device, dtype=torch.float32)
    hi = torch.zeros_like(hr)
    rows = []
    for step in range(t):
        xr = x[:, step, 0::2].float()
        xi = x[:, step, 1::2].float()
        nr = ar * hr - ai * hi + beta * xr
        ni = ai * hr + ar * hi + beta * xi
        hr, hi = nr, ni
        row = torch.stack((mix * hr, mix * hi), dim=-1).reshape(b, d)
        rows.append(row)
    return torch.stack(rows, dim=1).to(x.dtype)


def _assert_gradients(actual, expected, params, atol=4e-4, rtol=4e-4):
    probe = torch.randn_like(actual)
    ga = torch.autograd.grad((actual * probe).sum(), params, retain_graph=True)
    ge = torch.autograd.grad((expected * probe).sum(), params)
    for xa, xe in zip(ga, ge):
        torch.testing.assert_close(xa, xe, atol=atol, rtol=rtol)


@pytest.mark.parametrize("registers,repeat,width", [(5, 7, 35), (64, 96, 6144), (256, 1, 256)])
def test_affine_scan_forward_and_backward(monkeypatch, registers, repeat, width):
    monkeypatch.setenv("HARBORIA_TRITON_RECURRENCES", "1")
    torch.manual_seed(2029)
    batch, steps = 2, 13
    a = (0.8 + 0.1 * torch.rand(batch, steps, registers, device="cuda")).requires_grad_()
    b = torch.randn(batch, steps, width, device="cuda", requires_grad=True)
    initial = torch.randn(batch, width, device="cuda", requires_grad=True)
    actual = affine_scan(a, b, initial, repeat_a=repeat)
    expected = _affine_reference(a, b, initial, repeat_a=repeat)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    _assert_gradients(actual, expected, (a, b, initial), atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("d", [384, 768])
def test_causal_ema_forward_and_backward(monkeypatch, d):
    monkeypatch.setenv("HARBORIA_TRITON_RECURRENCES", "1")
    torch.manual_seed(2030)
    x = torch.randn(2, 37, d, device="cuda", requires_grad=True)
    rho = torch.tensor(0.83, device="cuda", requires_grad=True)
    actual = maybe_causal_ema_prev(x, rho)
    expected = _ema_reference(x, rho)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    _assert_gradients(actual, expected, (x, rho), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("d", [384, 768])
@pytest.mark.parametrize("clamp_decay", [False, True])
def test_laplace1d_forward_and_backward(monkeypatch, d, clamp_decay):
    monkeypatch.setenv("HARBORIA_TRITON_RECURRENCES", "1")
    torch.manual_seed(2031 + d + int(clamp_decay))
    c = d // 2
    x = torch.randn(2, 29, d, device="cuda", requires_grad=True)
    a_raw_value = torch.randn(c, device="cuda")
    if clamp_decay:
        # Force at least one pole below the 10M reference's 1e-7 floor.
        a_raw_value[0] = 30.0
    a_raw = a_raw_value.requires_grad_()
    w = torch.randn(c, device="cuda", requires_grad=True)
    mix = torch.randn(c, device="cuda", requires_grad=True)
    actual = maybe_laplace1d(x, a_raw, w, mix, clamp_decay=clamp_decay)
    expected = _laplace_reference(x, a_raw, w, mix, clamp_decay=clamp_decay)
    torch.testing.assert_close(actual, expected, atol=4e-5, rtol=4e-5)
    _assert_gradients(actual, expected, (x, a_raw, w, mix), atol=6e-4, rtol=6e-4)
