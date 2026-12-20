#include "models/museglimmer/lora.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include <stdexcept>
namespace basalt::models::museglimmer {
namespace {
[[noreturn]] void fail(cublasStatus_t e) {
    throw std::runtime_error("museglimmer lora: cuBLAS status " + std::to_string((int)e));
}
void check(cublasStatus_t e) { if (e != CUBLAS_STATUS_SUCCESS) fail(e); }
}  // namespace
void apply_lora_mat(cublasHandle_t h, const GpuLoraMat& lm, const uint16_t* act_bf16, int rows, float* y_fp32, int64_t ld_y,
                    float* mid_f32, uint16_t* mid_bf16, void* blas_ws, size_t blas_ws_bytes, cudaStream_t st) {
    if (lm.rank <= 0 || rows <= 0 || !lm.a || !lm.b) return;
    const int K = (int)lm.in_dim, r = lm.rank, N = (int)lm.out_dim;
    check(cublasSetStream(h, st));
    if (blas_ws && blas_ws_bytes) check(cublasSetWorkspace(h, blas_ws, blas_ws_bytes));
    float alpha = lm.scale, beta0 = 0.f;
    check(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, r, rows, K, &alpha, lm.a, CUDA_R_16BF, K, act_bf16, CUDA_R_16BF, K, &beta0,
                       mid_f32, CUDA_R_32F, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    lora_fp32_to_bf16(mid_f32, mid_bf16, (int64_t)rows * r, st);
    float one = 1.f;
    check(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, r, &one, lm.b, CUDA_R_16BF, r, mid_bf16, CUDA_R_16BF, r, &one,
                       y_fp32, CUDA_R_32F, (int)ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
}  // namespace basalt::models::museglimmer
