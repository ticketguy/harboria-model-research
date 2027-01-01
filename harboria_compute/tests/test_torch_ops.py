import pytest
import torch

from harboria_compute.torch_ops import grouped_hbc_stage


def _reference_stage(x, wg, wu, wd):
    gate = torch.einsum("ngd,grd->ngr", x, wg)
    up = torch.einsum("ngd,grd->ngr", x, wu)
    hidden = torch.nn.functional.silu(gate) * up
    return torch.einsum("ngr,gdr->ngd", hidden, wd)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_grouped_hbc_stage_matches_reference(dtype):
    torch.manual_seed(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == torch.float16 and device == "cpu":
        pytest.skip("FP16 grouped GEMM parity is tested on CUDA; CPU fallback is FP32")
    x = torch.randn(7, 4, 24, device=device, dtype=dtype, requires_grad=True)
    wg = torch.randn(4, 32, 24, device=device, dtype=dtype, requires_grad=True)
    wu = torch.randn(4, 32, 24, device=device, dtype=dtype, requires_grad=True)
    wd = torch.randn(4, 24, 32, device=device, dtype=dtype, requires_grad=True)

    actual = grouped_hbc_stage(x, wg, wu, wd)
    expected = _reference_stage(x, wg, wu, wd)
    atol, rtol = (2e-2, 2e-2) if dtype == torch.float16 else (2e-4, 2e-4)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    probe = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * probe).sum(), (x, wg, wu, wd), retain_graph=True)
    expected_grads = torch.autograd.grad((expected * probe).sum(), (x, wg, wu, wd))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=atol, rtol=rtol)
