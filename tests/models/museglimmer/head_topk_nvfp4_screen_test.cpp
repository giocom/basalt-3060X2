// Unit test for head_topk::nvfp4_screen_pack + run_screened_nvfp4 and nvfp4p::from_bf16
// Verifies single-shard and 2-shard NVFP4 screened top-16 scores against FP64 reference and bitwise shard parity.
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                               \
    do {                                                                                    \
        const cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                            \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace ht = basalt::kernels::head_topk;
namespace nvfp4p = basalt::kernels::nvfp4p;

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("head_topk_nvfp4_screen_test: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int K = ht::kHiddenMg;   // 6656
    constexpr int Vr0 = 1024, Vr1 = 1024, Vr = Vr0 + Vr1;
    constexpr int V = 2000;            // non-multiple of 64 to exercise tail masking
    constexpr int CMAX = 24;
    constexpr int stride = 2 + 2 * ht::kTop;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Generate BF16 weights and inject strong signal rows so top-16 are well separated
    std::vector<uint16_t> w_bf16((size_t) Vr * K);
    std::vector<uint16_t> x_bf16((size_t) CMAX * K);
    std::vector<float> xf((size_t) CMAX * K);
    for (int c = 0; c < CMAX; ++c) {
        for (int k = 0; k < K; ++k) {
            const __nv_bfloat16 b = __float2bfloat16(nd(rng) * 0.5f);
            x_bf16[(size_t) c * K + k] = *reinterpret_cast<const uint16_t*>(&b);
            xf[(size_t) c * K + k] = __bfloat162float(b);
        }
    }
    for (int r = 0; r < Vr; ++r) {
        for (int k = 0; k < K; ++k) {
            float v = nd(rng) * 0.25f;
            if (r < 32) v += 0.45f * xf[(size_t) (r % CMAX) * K + k];
            if (r >= Vr0 && r < Vr0 + 32) v += 0.48f * xf[(size_t) ((r - Vr0) % CMAX) * K + k];
            const __nv_bfloat16 b = __float2bfloat16(v);
            w_bf16[(size_t) r * K + k] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }

    uint16_t *dw_bf16 = nullptr, *dx = nullptr;
    uint8_t *d_full = nullptr, *d_h0 = nullptr, *d_h1 = nullptr;
    float *d_scale = nullptr;
    uint16_t *d_deq = nullptr;
    CK(cudaMalloc(&dw_bf16, w_bf16.size() * 2));
    CK(cudaMalloc(&dx, x_bf16.size() * 2));
    CK(cudaMalloc(&d_full, nvfp4p::bytes(Vr, K)));
    CK(cudaMalloc(&d_h0, nvfp4p::bytes(Vr0, K)));
    CK(cudaMalloc(&d_h1, nvfp4p::bytes(Vr1, K)));
    CK(cudaMalloc(&d_scale, 4));
    CK(cudaMalloc(&d_deq, w_bf16.size() * 2));
    CK(cudaMemcpy(dw_bf16, w_bf16.data(), w_bf16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice));

    // Quantize full matrix via nvfp4p::from_bf16, then slice into h0 + h1 shards (same global scale)
    nvfp4p::from_bf16(dw_bf16, Vr, K, d_full, d_scale, nullptr);
    const size_t codes_row_b = (size_t) K / 2;
    const size_t tile_row_b = (size_t) (K / 64) * 512u;
    const size_t full_sc_off = nvfp4p::scale_offset(Vr, K);
    CK(cudaMemcpy(d_h0, d_full, (size_t) Vr0 * codes_row_b, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(d_h0 + (size_t) Vr0 * codes_row_b, d_full + full_sc_off, (size_t) (Vr0 / 128) * tile_row_b, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(d_h1, d_full + (size_t) Vr0 * codes_row_b, (size_t) Vr1 * codes_row_b, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(d_h1 + (size_t) Vr1 * codes_row_b, d_full + full_sc_off + (size_t) (Vr0 / 128) * tile_row_b,
                  (size_t) (Vr1 / 128) * tile_row_b, cudaMemcpyDeviceToDevice));

    // Dequantize via nvfp4p::to_bf16 for exact FP64 reference
    nvfp4p::to_bf16(d_full, Vr, K, d_deq, nullptr);
    std::vector<uint16_t> h_deq(w_bf16.size());
    float h_scale = 1.0f;
    CK(cudaMemcpy(h_deq.data(), d_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_scale, d_scale, 4, cudaMemcpyDeviceToHost));

    void *scr_single = nullptr, *scr_tp = nullptr, *scratch = nullptr;
    float *out_single = nullptr, *out_tp = nullptr;
    const size_t sb = ht::nvfp4_screen_bytes(V, K);
    const size_t scb = ht::nvfp4_screen_scratch_bytes(V, CMAX, K);
    CK(cudaMalloc(&scr_single, sb));
    CK(cudaMalloc(&scr_tp, sb));
    CK(cudaMalloc(&scratch, scb));
    CK(cudaMalloc(&out_single, (size_t) CMAX * stride * 4));
    CK(cudaMalloc(&out_tp, (size_t) CMAX * stride * 4));

    ht::nvfp4_screen_pack(d_full, Vr, nullptr, 0, d_scale, V, K, scr_single, nullptr);
    ht::nvfp4_screen_pack(d_h0, Vr0, d_h1, Vr1, d_scale, V, K, scr_tp, nullptr);
    CK(cudaDeviceSynchronize());

    int fails = 0;
    double worst_err = 0.0;
    for (int cols : {1, 7, 15, 24}) {
        ht::run_screened_nvfp4(dx, cols, K, scr_single, d_full, Vr, nullptr, 0, d_scale, V, out_single, stride, scratch, nullptr);
        ht::run_screened_nvfp4(dx, cols, K, scr_tp, d_h0, Vr0, d_h1, Vr1, d_scale, V, out_tp, stride, scratch, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> os((size_t) cols * stride), ot((size_t) cols * stride);
        CK(cudaMemcpy(os.data(), out_single, os.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ot.data(), out_tp, ot.size() * 4, cudaMemcpyDeviceToHost));

        // 1. Single-shard vs 2-shard must be bit-identical
        if (std::memcmp(os.data(), ot.data(), os.size() * 4) != 0) {
            std::printf("FAIL: single vs 2-shard mismatch at cols=%d\n", cols);
            ++fails;
        }
        // 2. Check every top-16 score against exact FP64 dot product
        for (int c = 0; c < cols; ++c) {
            const float* row = os.data() + (size_t) c * stride;
            for (int j = 0; j < ht::kTop; ++j) {
                int32_t rid = -1;
                std::memcpy(&rid, &row[2 + 2 * j], 4);
                const float sc = row[3 + 2 * j];
                if (rid < 0 || rid >= V || (j > 0 && sc > row[1 + 2 * j])) {
                    std::printf("FAIL: invalid/unsorted entry cols=%d c=%d j=%d id=%d sc=%.5f\n", cols, c, j, rid, sc);
                    ++fails;
                    break;
                }
                double dot = 0.0;
                for (int k = 0; k < K; ++k) {
                    const uint32_t u = (uint32_t) h_deq[(size_t) rid * K + k] << 16;
                    float wv;
                    std::memcpy(&wv, &u, 4);
                    dot += (double) wv * (double) xf[(size_t) c * K + k];
                }
                dot *= (double) h_scale;
                const double rel = std::fabs(dot - (double) sc) / (std::fabs(dot) + 1e-3);
                worst_err = std::max(worst_err, rel);
                if (rel > 1e-3) {
                    std::printf("FAIL: score mismatch cols=%d c=%d id=%d got=%.6f ref=%.6f rel=%.3g\n",
                                cols, c, rid, sc, dot, rel);
                    ++fails;
                }
            }
        }
    }

    std::printf("head_topk_nvfp4_screen_test: %s (worst rel err %.3g, %d failures)\n",
                fails ? "FAIL" : "PASS", worst_err, fails);
    cudaFree(dw_bf16); cudaFree(dx); cudaFree(d_full); cudaFree(d_h0); cudaFree(d_h1);
    cudaFree(d_scale); cudaFree(d_deq); cudaFree(scr_single); cudaFree(scr_tp);
    cudaFree(scratch); cudaFree(out_single); cudaFree(out_tp);
    return fails ? 1 : 0;
}
