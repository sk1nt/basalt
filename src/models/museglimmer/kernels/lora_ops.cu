// LoRA helpers for museglimmer: plain __global__ launches, no PDL.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::models::museglimmer {
namespace {
__global__ void fp32_to_bf16_kernel(const float* src, uint16_t* dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}
__global__ void swiglu_kernel(const float* gate, const float* up, float* out_f32, uint16_t* out_bf16, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
        if (out_f32) out_f32[i] = v;
        if (out_bf16) out_bf16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}
}  // namespace

void lora_fp32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (int)std::min<int64_t>(1024, (n + threads - 1) / threads);
    fp32_to_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(src, dst, n);
}
void lora_swiglu_f32_bf16(const float* gate, const float* up, float* out_f32, uint16_t* out_bf16, int64_t n, void* stream) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (int)std::min<int64_t>(1024, (n + threads - 1) / threads);
    swiglu_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(gate, up, out_f32, out_bf16, n);
}
}  // namespace basalt::models::museglimmer
