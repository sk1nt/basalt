#include "models/museglimmer/lora.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace basalt::models::museglimmer;
static uint16_t f2b(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
static float b2f(uint16_t u) { return (float)__ushort_as_bfloat16(u); }
static bool check_cuda(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); return false; } return true; }
int main() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 77;
    // shapes
    const int rows = 4, K = 8, r = 3, N = 5;
    std::vector<float> act_h(rows * K), A_h(r * K), B_h(N * r);
    for (int i = 0; i < rows * K; ++i) act_h[i] = 0.1f * std::sin(i * 0.7f);
    for (int i = 0; i < r * K; ++i) A_h[i] = 0.05f * std::cos(i * 0.9f);
    for (int i = 0; i < N * r; ++i) B_h[i] = 0.1f * std::sin(i * 1.3f + 0.5f);
    std::vector<uint16_t> act_b(rows * K), A_b(r * K), B_b(N * r);
    for (size_t i = 0; i < act_b.size(); ++i) act_b[i] = f2b(act_h[i]);
    for (size_t i = 0; i < A_b.size(); ++i) A_b[i] = f2b(A_h[i]);
    for (size_t i = 0; i < B_b.size(); ++i) B_b[i] = f2b(B_h[i]);
    uint16_t *d_act, *d_A, *d_B; float *d_y, *d_mid; uint16_t *d_midb;
    const int64_t ld_y = N + 3; const int col_off = 2;
    if (!check_cuda(cudaMalloc(&d_act, act_b.size() * 2), "alloc")) return 1;
    if (!check_cuda(cudaMalloc(&d_A, A_b.size() * 2), "alloc")) return 1;
    if (!check_cuda(cudaMalloc(&d_B, B_b.size() * 2), "alloc")) return 1;
    if (!check_cuda(cudaMalloc(&d_y, rows * ld_y * 4), "alloc")) return 1;
    if (!check_cuda(cudaMalloc(&d_mid, rows * r * 4), "alloc")) return 1;
    if (!check_cuda(cudaMalloc(&d_midb, rows * r * 2), "alloc")) return 1;
    cudaMemcpy(d_act, act_b.data(), act_b.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, A_b.data(), A_b.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B_b.data(), B_b.size() * 2, cudaMemcpyHostToDevice);
    std::vector<float> y_h(rows * ld_y, 0.f);
    cudaMemcpy(d_y, y_h.data(), y_h.size() * 4, cudaMemcpyHostToDevice);
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return 1;
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    GpuLoraMat lm{d_A, d_B, r, K, N, 1.7f};
    apply_lora_mat(h, lm, d_act, rows, d_y + col_off, ld_y, d_mid, d_midb, nullptr, 0, nullptr);
    if (!check_cuda(cudaDeviceSynchronize(), "apply")) return 1;
    std::vector<float> y_out(rows * ld_y);
    cudaMemcpy(y_out.data(), d_y, y_out.size() * 4, cudaMemcpyDeviceToHost);
    double max_err = 0;
    for (int i = 0; i < rows; ++i) for (int n = 0; n < N; ++n) {
        double ref = 0;
        for (int k = 0; k < r; ++k) {
            double mid = 0;
            for (int j = 0; j < K; ++j) mid += (double)b2f(A_b[k * K + j]) * (double)b2f(act_b[i * K + j]);
            ref += (double)b2f(B_b[n * r + k]) * mid;
        }
        ref *= 1.7;
        max_err = std::max(max_err, std::abs(ref - (double)y_out[i * ld_y + col_off + n]));
        if (y_out[i * ld_y] != 0.f || y_out[i * ld_y + 1] != 0.f) { std::printf("FAIL column offset polluted\n"); return 1; }
    }
    std::printf("lora_mat max_err=%g\n", max_err);
    if (max_err > 2e-2) { std::printf("FAIL lora_mat parity\n"); return 1; }
    // multi-segment isolation: apply only rows 2..3 with a zeroed y region via second call on subset
    std::vector<float> y_before = y_out;
    apply_lora_mat(h, lm, d_act + 2 * K, 2, d_y + 2 * ld_y + col_off, ld_y, d_mid, d_midb, nullptr, 0, nullptr);
    if (!check_cuda(cudaDeviceSynchronize(), "apply2")) return 1;
    cudaMemcpy(y_out.data(), d_y, y_out.size() * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 2 * ld_y; ++i) if (y_out[i] != y_before[i]) { std::printf("FAIL segment isolation row %d\n", i); return 1; }
    // swiglu
    const int n = 64;
    std::vector<float> gate(n), up(n), ref(n);
    for (int i = 0; i < n; ++i) { gate[i] = 0.3f * std::sin(i); up[i] = 0.2f * std::cos(i * 0.5f); ref[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i]; }
    float *dg, *du, *dout; uint16_t *db;
    cudaMalloc(&dg, n * 4); cudaMalloc(&du, n * 4); cudaMalloc(&dout, n * 4); cudaMalloc(&db, n * 2);
    cudaMemcpy(dg, gate.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, up.data(), n * 4, cudaMemcpyHostToDevice);
    lora_swiglu_f32_bf16(dg, du, dout, db, n, nullptr);
    if (!check_cuda(cudaDeviceSynchronize(), "swiglu")) return 1;
    std::vector<float> out(n); std::vector<uint16_t> ob(n);
    cudaMemcpy(out.data(), dout, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ob.data(), db, n * 2, cudaMemcpyDeviceToHost);
    double e2 = 0;
    for (int i = 0; i < n; ++i) {
        e2 = std::max(e2, std::abs((double)out[i] - (double)ref[i]));
        e2 = std::max(e2, std::abs((double)b2f(ob[i]) - (double)ref[i]));
    }
    std::printf("swiglu max_err=%g\n", e2);
    if (e2 > 2e-2) { std::printf("FAIL swiglu parity\n"); return 1; }
    cublasDestroy(h);
    std::printf("PASS\n");
    return 0;
}
