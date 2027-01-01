#include <torch/extension.h>

torch::Tensor ortho_hadamard_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def(
        "ortho_hadamard",
        &ortho_hadamard_cuda,
        "Ruby orthogonal Hadamard transform (CUDA)"
    );
}
