#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <cstdint>

template <typename scalar_t>
__device__ __forceinline__ float round_to_input_type(float value) {
    return static_cast<float>(static_cast<scalar_t>(value));
}

template <typename scalar_t>
__global__ void ortho_hadamard_3x_power2_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t rows,
    int d,
    int p
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (row >= rows) {
        return;
    }

    extern __shared__ float shared[];
    float* src0 = shared;
    float* src1 = src0 + p;
    float* src2 = src1 + p;
    float* dst0 = src2 + p;
    float* dst1 = dst0 + p;
    float* dst2 = dst1 + p;

    const int64_t base = row * static_cast<int64_t>(d);
    src0[i] = static_cast<float>(input[base + i]);
    src1[i] = static_cast<float>(input[base + p + i]);
    src2[i] = static_cast<float>(input[base + 2 * p + i]);
    __syncthreads();

    // Exact FWHT butterfly ordering used by the PyTorch reference.
    // Round each stage back to the input dtype so FP16/BF16 runs preserve
    // the reference's intermediate precision rather than silently becoming
    // an all-FP32 transform.
    for (int step = 1; step < p; step <<= 1) {
        const int partner = i ^ step;
        const bool lower = (i & step) == 0;

        const float a0 = src0[i];
        const float b0 = src0[partner];
        const float a1 = src1[i];
        const float b1 = src1[partner];
        const float a2 = src2[i];
        const float b2 = src2[partner];

        dst0[i] = round_to_input_type<scalar_t>(lower ? (a0 + b0) : (b0 - a0));
        dst1[i] = round_to_input_type<scalar_t>(lower ? (a1 + b1) : (b1 - a1));
        dst2[i] = round_to_input_type<scalar_t>(lower ? (a2 + b2) : (b2 - a2));
        __syncthreads();

        float* tmp0 = src0; src0 = dst0; dst0 = tmp0;
        float* tmp1 = src1; src1 = dst1; dst1 = tmp1;
        float* tmp2 = src2; src2 = dst2; dst2 = tmp2;
    }

    const float inv_sqrt_p = rsqrtf(static_cast<float>(p));
    const float y0 = round_to_input_type<scalar_t>(src0[i] * inv_sqrt_p);
    const float y1 = round_to_input_type<scalar_t>(src1[i] * inv_sqrt_p);
    const float y2 = round_to_input_type<scalar_t>(src2[i] * inv_sqrt_p);

    // Apply (I_3 - 2/3 J_3) across the three transformed bands.
    // The reduction and scalar multiplication are rounded to the input dtype,
    // matching the reference operations for half and bfloat16 tensors.
    const float channel_sum = round_to_input_type<scalar_t>(y0 + y1 + y2);
    const float scaled_sum = round_to_input_type<scalar_t>((2.0f / 3.0f) * channel_sum);

    output[base + i] = static_cast<scalar_t>(round_to_input_type<scalar_t>(y0 - scaled_sum));
    output[base + p + i] = static_cast<scalar_t>(round_to_input_type<scalar_t>(y1 - scaled_sum));
    output[base + 2 * p + i] = static_cast<scalar_t>(round_to_input_type<scalar_t>(y2 - scaled_sum));
}

torch::Tensor ortho_hadamard_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "ortho_hadamard expects a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "ortho_hadamard expects a contiguous tensor");
    TORCH_CHECK(x.dim() >= 1, "ortho_hadamard expects at least one dimension");

    const int64_t d64 = x.size(-1);
    TORCH_CHECK(
        d64 == 384 || d64 == 768,
        "native Ruby Hadamard supports last dimension 384 or 768; got ",
        d64
    );
    TORCH_CHECK(
        x.scalar_type() == at::kFloat ||
        x.scalar_type() == at::kHalf ||
        x.scalar_type() == at::kBFloat16,
        "native Ruby Hadamard supports FP32, FP16, and BF16"
    );

    const int d = static_cast<int>(d64);
    const int p = d / 3;
    const int64_t rows = x.numel() / d64;
    auto output = torch::empty_like(x);
    if (rows == 0) {
        return output;
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    const size_t shared_bytes = static_cast<size_t>(6 * p) * sizeof(float);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf,
        at::kBFloat16,
        x.scalar_type(),
        "harboria_ortho_hadamard_cuda",
        [&] {
            ortho_hadamard_3x_power2_kernel<scalar_t>
                <<<static_cast<unsigned int>(rows), p, shared_bytes, stream>>>(
                    x.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    rows,
                    d,
                    p
                );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
