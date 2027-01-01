import math
import os

import pytest
import torch

from harboria_compute.native import _NativeOrthoHadamard


def reference(x):
    d = x.shape[-1]
    p = d // 3
    y = x.reshape(*x.shape[:-1], 3, p)
    h = y.reshape(-1, p)
    step = 1
    while step < p:
        h = h.view(-1, p // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=2).reshape(-1, p)
        step *= 2
    y = (h / math.sqrt(p)).reshape(*x.shape[:-1], 3, p)
    return (y - (2.0 / 3.0) * y.sum(dim=-2, keepdim=True)).reshape_as(x)


@pytest.mark.parametrize("d", [384, 768])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the native extension")
def test_native_hadamard_forward_inverse_and_gradient(d, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("device does not support BF16")
    torch.manual_seed(123)
    x = torch.randn(2, 5, d, device="cuda", dtype=dtype, requires_grad=True)
    actual = _NativeOrthoHadamard.apply(x)
    expected = reference(x)
    atol, rtol = (3e-5, 3e-5) if dtype == torch.float32 else (4e-3, 4e-3)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(_NativeOrthoHadamard.apply(actual), x, atol=atol, rtol=rtol)

    probe = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * probe).sum(), x)[0]
    expected_grad = reference(probe)
    torch.testing.assert_close(actual_grad, expected_grad, atol=atol, rtol=rtol)
