#pragma once
#include "basalt/model/lora.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>
namespace basalt::models::museglimmer {
struct GpuLoraMat {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int rank = 0;
    int64_t in_dim = 0, out_dim = 0;
    float scale = 0.f;
};
struct GpuLoraLayer {
    GpuLoraMat mats[(size_t)model::LoraTarget::Count];
    bool has_attn = false, has_mlp_gu = false, has_mlp_down = false;
};
struct GpuLoraAdapter {
    std::string name;
    int max_rank = 0;
    bool has_mlp = false;
    std::vector<GpuLoraLayer> layers;
};
void apply_lora_mat(cublasHandle_t h, const GpuLoraMat& lm, const uint16_t* act_bf16, int rows, float* y_fp32, int64_t ld_y,
                    float* mid_f32, uint16_t* mid_bf16, void* blas_ws, size_t blas_ws_bytes, cudaStream_t st);
}  // namespace basalt::models::museglimmer
