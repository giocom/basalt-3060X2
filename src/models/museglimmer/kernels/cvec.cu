// src/models/museglimmer/kernels/cvec.cu - FP32 residual-stream control vector kernel for Muse-Glimmer.
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

constexpr int kThreads = 512;
constexpr int kMaxK = 16;   // up to n_embd = 8192 in registers (Muse-Glimmer: 6656 = 13 regs/thread)

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float part[kThreads / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < (kThreads / 32) ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) part[0] = p;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(kThreads)
cvec_apply_kernel(float* __restrict__ x, const float* __restrict__ dir, const float* __restrict__ s_l,
                  const int* __restrict__ on, int mode, int layer, int width) {
    const float s = s_l[layer];
    if (*on == 0 || s == 0.0f) return;   // uniform across block: CUDA-graph-safe per-request toggle

    float* r = x + (int64_t) blockIdx.x * width;
    const float* v = dir + (int64_t) layer * width;
    const int tid = threadIdx.x;

    if (width <= kThreads * kMaxK) {
        float xv[kMaxK];
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
            const int d = tid + k * kThreads;
            if (d < width) {
                const float val = r[d];
                xv[k] = val;
                if (mode == 0) dot = fmaf(val, v[d], dot);
            }
        }
        const float coeff = (mode == 0) ? (block_reduce_sum(dot) * s) : 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
            const int d = tid + k * kThreads;
            if (d < width) {
                r[d] = (mode == 0) ? fmaf(-coeff, v[d], xv[k]) : (xv[k] + v[d]);
            }
        }
        return;
    }

    float coeff = 0.0f;
    if (mode == 0) {
        float dot = 0.0f;
        for (int d = tid; d < width; d += kThreads) dot = fmaf(r[d], v[d], dot);
        coeff = block_reduce_sum(dot) * s;
    }
    for (int d = tid; d < width; d += kThreads) {
        r[d] = (mode == 0) ? fmaf(-coeff, v[d], r[d]) : (r[d] + v[d]);
    }
}

}  // namespace

void cvec_apply_kernel_launch(float* x, const float* dir, const float* s, const int* on, int mode, int layer,
                              int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    cvec_apply_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(x, dir, s, on, mode, layer, width);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("museglimmer cvec_apply: kernel launch failed");
}

}  // namespace basalt::models::museglimmer
