// src/models/museglimmer/kernels/stq_prompt_i8.cu - sm_86 W8A8 INT8 IMMA prompt path for dense STQ-Trellis (PAIR1).
// Decodes each PAIR1 trellis weight strip ONCE to INT8 in the Hadamard domain (|w| <= 3.7754, zero outliers),
// quantizes Hadamard-rotated activations per-token to INT8, runs cublasGemmEx (CUDA_R_8I, CUBLAS_COMPUTE_32I,
// ~90 TOP/s per RTX 3060), and fuses dequant scale + output Hadamard-128 * svh (and SwiGLU for MLP).
#include "basalt/kernels/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::kernels::stq_detail {
namespace {

constexpr float kPair1MaxW = 3.7754f;              // hard codebook bound: 15464 / 4096 = 3.775390625
constexpr float kWInvScale = 127.0f / kPair1MaxW;  // multiply decoded FP16 weight by this -> [-127, +127]
constexpr float kWScale = kPair1MaxW / 127.0f;     // multiply INT32 GEMM output by (a_sc[t] * kWScale)

void ck_i8(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer stq_i8 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int8_t f32_to_i8_rn(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return (int8_t) q;
}

__device__ __forceinline__ uint16_t pack2_i8(float a, float b) {
    return (uint16_t) ((uint8_t) f32_to_i8_rn(a)) | ((uint16_t) ((uint8_t) f32_to_i8_rn(b)) << 8);
}

__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d) {
    return (uint32_t) (uint8_t) f32_to_i8_rn(a) |
           ((uint32_t) (uint8_t) f32_to_i8_rn(b) << 8) |
           ((uint32_t) (uint8_t) f32_to_i8_rn(c) << 16) |
           ((uint32_t) (uint8_t) f32_to_i8_rn(d) << 24);
}

// ---- Stage 1a: FWHT128(x * suh) + per-token INT8 quantize (supports arbitrary K up to 32768) ------------------------
// 1 block per token (512 threads = 4 groups of 128 threads). Stores FWHT output in `h_tmp` ([M][K] fp16) or registers?
// For K <= 8192 (all E=6656 and TP=2 K=9984 with 1024 threads): holds all floats in registers -> 1 pass, 0 DRAM spills!

constexpr int kInThreads = 1024;  // 8 groups of 128 threads -> 1024 elems/iter
constexpr int kInMaxHeld = 20;    // up to 20 * 1024 = 20480 >= 19968!

__global__ void __launch_bounds__(kInThreads) stq_i8_in_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps,
    const uint16_t* suh0, const uint16_t* suh1,
    int8_t* a_i8, float* a_sc, int K, int M) {
    __shared__ float part[kInThreads / 32];
    __shared__ float s_inv_rms;
    __shared__ float s_amax;
    __shared__ float sm[8][kHad];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;

    float xv[kInMaxHeld];
    float ss = 0.0f;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128);
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    float inv_rms = 1.0f;
    if (norm_w) {
        float wsum = ss;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
        if ((tid & 31) == 0) part[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < kInThreads / 32; ++i) s += part[i];
            s_inv_rms = 1.0f / sqrtf(s / (float) K + eps);
        }
        __syncthreads();
        inv_rms = s_inv_rms;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) xv[j] = xv[j] * inv_rms * norm_w[(size_t) blk * kHad + (size_t) i128];
        }
    }

    const int n_mat = suh1 ? 2 : 1;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = (m == 0) ? suh0 : suh1;
        float hv[kInMaxHeld];
        float amax = 0.0f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const float sv = live ? __half2float(__ushort_as_half(suh[(size_t) blk * kHad + (size_t) i128])) : 0.0f;
            const float vh = fwht128(live ? (xv[j] * sv) : 0.0f, sm[grp], i128);
            hv[j] = vh;
            if (live) amax = fmaxf(amax, fabsf(vh));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if ((tid & 31) == 0) part[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int i = 0; i < kInThreads / 32; ++i) mx = fmaxf(mx, part[i]);
            s_amax = mx;
            a_sc[(size_t) m * (size_t) M + (size_t) t] = mx * (1.0f / 127.0f);
        }
        __syncthreads();
        const float inv = s_amax > 0.0f ? (127.0f / s_amax) : 0.0f;
        int8_t* dst_row = a_i8 + ((size_t) m * (size_t) M + (size_t) t) * (size_t) K;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) dst_row[(size_t) blk * kHad + (size_t) i128] = f32_to_i8_rn(hv[j] * inv);
        }
        __syncthreads();
    }
}

// Quantizes FP16 [M][K] Hadamard-rotated activations (e.g. from SwiGLU strip output) to per-token INT8 [M][K] + a_sc[M].
__global__ void __launch_bounds__(kInThreads) stq_i8_quant_f16_kernel(
    const __half* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ a_sc, int K) {
    __shared__ float part[kInThreads / 32];
    __shared__ float s_amax;
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const __half* row = src + (size_t) t * (size_t) K;
    float amax = 0.0f;
    for (int i = tid * 4; i < K; i += kInThreads * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + i);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) part[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        for (int i = 0; i < kInThreads / 32; ++i) mx = fmaxf(mx, part[i]);
        s_amax = mx;
        a_sc[t] = mx * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = s_amax > 0.0f ? (127.0f / s_amax) : 0.0f;
    int8_t* drow = dst + (size_t) t * (size_t) K;
    for (int i = tid * 4; i < K; i += kInThreads * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + i);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        *reinterpret_cast<uint32_t*>(drow + i) = pack4_i8(a.x * inv, a.y * inv, b.x * inv, b.y * inv);
    }
}

// ---- Stage 2: PAIR1 -> INT8 strip dequantization (exact constant scale kWScale, 1 streaming pass!) ------------------

struct DqI8Args {
    const uint32_t* w0;
    int8_t* dst;
    int K, row0, strip_rows, n;
    uint32_t mult, mask0, mask1, cw_mask;
};

template<int N>
struct StaticI8Policy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DqI8Args&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqI8Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.cw_mask, af);
    }
};

template<int KIND>
struct DynI8Policy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DqI8Args& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqI8Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, a.cw_mask, af);
    }
};

__device__ __forceinline__ void store_row_i8(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                                             int8_t* dst32, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    *reinterpret_cast<uint16_t*>(dst32 + 2 * tig) = pack2_i8(f0.x * kWInvScale, f0.y * kWInvScale);
    *reinterpret_cast<uint16_t*>(dst32 + 8 + 2 * tig) = pack2_i8(f1.x * kWInvScale, f1.y * kWInvScale);
    *reinterpret_cast<uint16_t*>(dst32 + 16 + 2 * tig) = pack2_i8(f2.x * kWInvScale, f2.y * kWInvScale);
    *reinterpret_cast<uint16_t*>(dst32 + 24 + 2 * tig) = pack2_i8(f3.x * kWInvScale, f3.y * kWInvScale);
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_i8_kernel(DqI8Args a) {
    alignas(16) __shared__ int8_t smem_w[4][16][32];  // 2 KiB
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_local = (int) blockIdx.x;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = a.w0 + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

        store_row_i8(af0[0], af0[2], af1[0], af1[2], smem_w[warp][gid], tig);
        store_row_i8(af0[1], af0[3], af1[1], af1[3], smem_w[warp][gid + 8], tig);
        __syncthreads();

        // Coalesced 16B stores: 128 threads write 16 rows x 128 bytes (4 warps x 32 bytes)
        const int r = tx >> 3, seg = tx & 7;
        const int dst_row = 32 * pb_local + 16 * bd + r;
        const int src_w = seg >> 1, src_s = seg & 1;
        *reinterpret_cast<uint4*>(a.dst + (size_t) dst_row * (size_t) a.K + (size_t) blockIdx.y * 128 + seg * 16) =
            *reinterpret_cast<const uint4*>(smem_w[src_w][r] + src_s * 16);
        __syncthreads();
    }
}

void launch_dequant_i8(const StqDenseMat& m, int row0, int strip_rows, int8_t* dst, cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    DqI8Args a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m.trellis);
    a.dst = dst;
    a.K = (int) m.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.cw_mask = pair_cw_mask(m.window);
    const dim3 grd((unsigned) (strip_rows / 32), (unsigned) (m.K / 128));
    switch (m.rate_n) {
        case 40: stq_dequant_pair1_i8_kernel<StaticI8Policy<40>><<<grd, 128, 0, st>>>(a); break;
        case 48: stq_dequant_pair1_i8_kernel<StaticI8Policy<48>><<<grd, 128, 0, st>>>(a); break;
        case 56: stq_dequant_pair1_i8_kernel<StaticI8Policy<56>><<<grd, 128, 0, st>>>(a); break;
        case 64: stq_dequant_pair1_i8_kernel<StaticI8Policy<64>><<<grd, 128, 0, st>>>(a); break;
        default:
            if (m.rate_n <= 42) stq_dequant_pair1_i8_kernel<DynI8Policy<1>><<<grd, 128, 0, st>>>(a);
            else stq_dequant_pair1_i8_kernel<DynI8Policy<2>><<<grd, 128, 0, st>>>(a);
            break;
    }
    ck_i8("dequant_i8");
}

// ---- Stage 3a: INT32 GEMM output -> dequant scale -> FWHT128 * svh -> FP32 y[t, row0 + r] --------------------------

__global__ void __launch_bounds__(kHad) stq_i8_out_kernel(
    const int32_t* __restrict__ c_i32, const float* __restrict__ a_sc,
    const uint16_t* __restrict__ svh, float* __restrict__ y,
    int64_t ld_y, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int r_loc = b * kHad + i128;
    const int r_glb = row0 + r_loc;
    const float sc = a_sc[t] * kWScale;
    const float u = (float) c_i32[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * sc;
    const float h = fwht128(u, sm, i128);
    y[(size_t) t * (size_t) ld_y + (size_t) r_glb] = h * __half2float(__ushort_as_half(svh[r_glb]));
}

__global__ void __launch_bounds__(kHad) stq_i8_out_silu_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ a_sc,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y,
    int64_t ld_y,
    int r0,
    int strip_rows) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_loc = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r_glb = r0 + r_loc;
    const int i128 = (int) threadIdx.x;
    const float u = (float) c_i32[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * (a_sc[t] * kWScale);
    const float g = fwht128(u, sm, i128) * __half2float(__ushort_as_half(svh[r_glb]));
    y[(size_t) t * (size_t) ld_y + (size_t) r_glb] = g / (1.0f + __expf(-g));
}

__global__ void __launch_bounds__(kHad) stq_i8_up_mul_f16_kernel(
    const int32_t* __restrict__ c_up,
    const float* __restrict__ a_sc_u,
    const uint16_t* __restrict__ svh_u,
    const float* __restrict__ silu_g,
    const uint16_t* __restrict__ down_suh,
    __half* __restrict__ down_f16,
    int r0,
    int strip_rows,
    int F) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_loc = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r_glb = r0 + r_loc;
    const int i128 = (int) threadIdx.x;
    const float uu = (float) c_up[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * (a_sc_u[t] * kWScale);
    const float u = fwht128(uu, sm, i128) * __half2float(__ushort_as_half(svh_u[r_glb]));
    const float val = silu_g[(size_t) t * (size_t) F + (size_t) r_glb] * u;
    const float sv = __half2float(__ushort_as_half(down_suh[r_glb]));
    const float vh = fwht128(val * sv, sm, i128);
    down_f16[(size_t) t * (size_t) F + (size_t) r_glb] = __float2half_rn(vh);
}

// ---- Stage 3b: Fused gate+up INT32 -> FWHT128 * svh -> SiLU(g)*u -> (* down.suh -> FWHT128 -> FP16 hi_down) --------

__global__ void __launch_bounds__(kHad) stq_i8_swiglu_strip_kernel(
    const int32_t* __restrict__ cg, const int32_t* __restrict__ cu,
    const float* __restrict__ a_sc_g, const float* __restrict__ a_sc_u,
    const uint16_t* __restrict__ svh_g, const uint16_t* __restrict__ svh_u,
    int f0, int strip_rows, int F,
    float* __restrict__ y_f32, uint16_t* __restrict__ act_h,
    const uint16_t* __restrict__ down_suh, __half* __restrict__ down_f16) {
    __shared__ float sm_g[kHad];
    __shared__ float sm_u[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int r_loc = b * kHad + i128;
    const int r_glb = f0 + r_loc;
    const float ug = (float) cg[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * (a_sc_g[t] * kWScale);
    const float uu = (float) cu[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * (a_sc_u[t] * kWScale);
    const float g = fwht128(ug, sm_g, i128) * __half2float(__ushort_as_half(svh_g[r_glb]));
    const float u = fwht128(uu, sm_u, i128) * __half2float(__ushort_as_half(svh_u[r_glb]));
    const float val = (g / (1.0f + __expf(-g))) * u;
    if (y_f32) y_f32[(size_t) t * (size_t) F + (size_t) r_glb] = val;
    if (act_h) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        act_h[(size_t) t * (size_t) F + (size_t) r_glb] = *reinterpret_cast<const uint16_t*>(&bf);
    }
    if (down_f16) {
        const float sv = __half2float(__ushort_as_half(down_suh[r_glb]));
        const float vh = fwht128(val * sv, sm_g, i128);
        down_f16[(size_t) t * (size_t) F + (size_t) r_glb] = __float2half_rn(vh);
    }
}

// ---- Per-device cuBLAS INT8 scratch context -------------------------------------------------------------------------

struct StqI8BlasCtx {
    std::mutex mu;
    cublasHandle_t h = nullptr;
    void* blas_ws = nullptr;
    int8_t* w_buf = nullptr;
    int8_t* a_buf = nullptr;
    float* a_sc = nullptr;
    int32_t* c_buf = nullptr;
    size_t w_cap = 0;   // bytes
    size_t a_cap = 0;   // bytes
    size_t c_cap = 0;   // int32 elements
    const uint8_t* cached_trellis = nullptr;
    int cached_r0 = -1;
    int cached_sr = -1;
    bool cached_is_f16 = false;
    bool failed = false;

    bool init() {
        if (failed) return false;
        if (h) return true;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { failed = true; return false; }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
        constexpr size_t kWs = 4u << 20;
        if (cudaMalloc(&blas_ws, kWs) == cudaSuccess) {
            cublasSetWorkspace(h, blas_ws, kWs);
        } else {
            cudaGetLastError();
            blas_ws = nullptr;
        }
        // 32 MiB W_i8 + 42 MiB A_i8 (covers 2048 x 19968 or 2 x 2048 x 6656) + 32 MiB C_i32 (2 x 2048 x 2048 i32)
        // Fallback half size if VRAM is tight.
        // 68 MiB W_i8 holds any whole TP=2 matrix (gate/up/down = 63.4 MiB) for 1x dequant across Half A/B;
        // 42 MiB A_i8 covers 2048x19968; 11M int32 (44 MiB) C_i32 covers 1024x9984 in 1 GEMM!
        // 132 MiB W holds any whole TP=2 matrix in FP16 (9984x6656x2 = 126.7 MiB) OR INT8 (63.4 MiB) -> 1x dequant!
        // 42 MiB A covers 2048x9984 FP16 (39 MiB) or 2048x19968 INT8 (39 MiB); 11M u32 (44 MiB) C covers 1024x9984 FP32/INT32.
        const size_t tries[4][3] = {
            {132u << 20, 42u << 20, 11u << 20},
            { 68u << 20, 42u << 20, 11u << 20},
            { 32u << 20, 42u << 20,  8u << 20},
            { 16u << 20, 22u << 20,  4u << 20},
        };
        for (int t = 0; t < 4; ++t) {
            if (cudaMalloc(&w_buf, tries[t][0]) == cudaSuccess &&
                cudaMalloc(&a_buf, tries[t][1]) == cudaSuccess &&
                cudaMalloc(&a_sc, 8192 * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&c_buf, tries[t][2] * sizeof(int32_t)) == cudaSuccess) {
                w_cap = tries[t][0];
                a_cap = tries[t][1];
                c_cap = tries[t][2];
                return true;
            }
            cudaGetLastError();
            if (w_buf) { cudaFree(w_buf); w_buf = nullptr; }
            if (a_buf) { cudaFree(a_buf); a_buf = nullptr; }
            if (a_sc)  { cudaFree(a_sc);  a_sc  = nullptr; }
            if (c_buf) { cudaFree(c_buf); c_buf = nullptr; }
        }
        failed = true;
        return false;
    }
};

StqI8BlasCtx g_i8_ctx[64];

StqI8BlasCtx* get_ctx() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return nullptr;
    auto& ctx = g_i8_ctx[dev];
    if (!ctx.init()) return nullptr;
    return &ctx;
}

}  // namespace

void stq_prompt_i8_prepare_device() {
    (void) get_ctx();
}

bool stq_prompt_i8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch&, cudaStream_t st) {
    if (M < 32 || m.K > kInThreads * kInMaxHeld || (m.K % 128) != 0 || (m.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) m.K > ctx->a_cap) return false;

    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) m.K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({m.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    stq_i8_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, x_bf16, nullptr, 0.f, m.suh, nullptr,
                                                           ctx->a_buf, ctx->a_sc, (int) m.K, M);
    ck_i8("in");

    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    for (int r0 = 0; r0 < (int) m.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) m.rows - r0);
        if (ctx->cached_is_f16 || ctx->cached_trellis != m.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
            launch_dequant_i8(m, r0, sr, ctx->w_buf, st);
            ctx->cached_trellis = m.trellis;
            ctx->cached_r0 = r0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        const cublasStatus_t rc = cublasGemmEx(
            ctx->h, CUBLAS_OP_T, CUBLAS_OP_N,
            sr, M, (int) m.K,
            &one_i,
            ctx->w_buf, CUDA_R_8I, (int) m.K,
            ctx->a_buf, CUDA_R_8I, (int) m.K,
            &zero_i,
            ctx->c_buf, CUDA_R_32I, sr,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd_o((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_out_kernel<<<grd_o, kHad, 0, st>>>(ctx->c_buf, ctx->a_sc, m.svh, y, ld_y, r0, sr);
        ck_i8("out");
    }
    return true;
}

bool stq_prompt_i8_swiglu_common(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                                 const float* norm_w, float eps, int M,
                                 float* y_f32, uint16_t* act_h,
                                 const uint16_t* down_suh, __half* down_f16,
                                 StqI8BlasCtx* ctx, cudaStream_t st) {
    const int K = (int) gate.K;
    const int F = (int) gate.rows;
    if ((size_t) 2 * (size_t) M * (size_t) K > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / ((size_t) 2 * (size_t) M))) & ~127ll;
    const int strip_cap = (int) std::min({(int64_t) F, max_sr_w, max_sr_c, (int64_t) 2048});
    if (strip_cap < 128) return false;

    stq_i8_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, x_bf16, norm_w, eps, gate.suh, up.suh,
                                                           ctx->a_buf, ctx->a_sc, K, M);
    ck_i8("in_gu");

    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    const int8_t* a_g = ctx->a_buf;
    const int8_t* a_u = ctx->a_buf + (size_t) M * (size_t) K;
    const float* sc_g = ctx->a_sc;
    const float* sc_u = ctx->a_sc + M;

    for (int f0 = 0; f0 < F; f0 += strip_cap) {
        const int sr = std::min(strip_cap, F - f0);
        int32_t* cg = ctx->c_buf;
        int32_t* cu = ctx->c_buf + (size_t) M * (size_t) sr;

        if (ctx->cached_is_f16 || ctx->cached_trellis != gate.trellis || ctx->cached_r0 != f0 || ctx->cached_sr != sr) {
            launch_dequant_i8(gate, f0, sr, ctx->w_buf, st);
            ctx->cached_trellis = gate.trellis;
            ctx->cached_r0 = f0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, K,
                         &one_i, ctx->w_buf, CUDA_R_8I, K, a_g, CUDA_R_8I, K,
                         &zero_i, cg, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

        if (ctx->cached_is_f16 || ctx->cached_trellis != up.trellis || ctx->cached_r0 != f0 || ctx->cached_sr != sr) {
            launch_dequant_i8(up, f0, sr, ctx->w_buf, st);
            ctx->cached_trellis = up.trellis;
            ctx->cached_r0 = f0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, K,
                         &one_i, ctx->w_buf, CUDA_R_8I, K, a_u, CUDA_R_8I, K,
                         &zero_i, cu, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

        const dim3 grd_s((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_swiglu_strip_kernel<<<grd_s, kHad, 0, st>>>(
            cg, cu, sc_g, sc_u, gate.svh, up.svh, f0, sr, F, y_f32, act_h, down_suh, down_f16);
        ck_i8("swiglu_strip");
    }
    return true;
}

bool stq_prompt_i8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                          float* y_f32, uint16_t* act_h, int M, const StqPromptScratch&, cudaStream_t st) {
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || (gate.K % 128) != 0 || (gate.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return stq_prompt_i8_swiglu_common(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, ctx, st);
}

bool stq_prompt_i8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                       const void* x, bool x_bf16, const float* norm_w, float eps,
                       float* y, int64_t ld_y, int M, const StqPromptScratch& sc, cudaStream_t st) {
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || down.K > kInThreads * kInMaxHeld ||
        (gate.K % 128) != 0 || (down.K % 128) != 0 || (down.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) down.K > ctx->a_cap) return false;

    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    if (!stq_prompt_i8_swiglu_common(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr,
                                     down.suh, hi_down, ctx, st)) return false;

    // Quantize FP16 Hadamard-rotated down activations [M][F] -> INT8 [M][F] + per-token a_sc[M]
    stq_i8_quant_f16_kernel<<<(unsigned) M, kInThreads, 0, st>>>(hi_down, ctx->a_buf, ctx->a_sc, (int) down.K);
    ck_i8("quant_down");

    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) down.K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({down.rows, max_sr_w, max_sr_c, (int64_t) 4096});
    if (strip_cap < 128) return false;

    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    for (int r0 = 0; r0 < (int) down.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) down.rows - r0);
        if (ctx->cached_is_f16 || ctx->cached_trellis != down.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
            launch_dequant_i8(down, r0, sr, ctx->w_buf, st);
            ctx->cached_trellis = down.trellis;
            ctx->cached_r0 = r0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) down.K,
                         &one_i, ctx->w_buf, CUDA_R_8I, (int) down.K,
                         ctx->a_buf, CUDA_R_8I, (int) down.K,
                         &zero_i, ctx->c_buf, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd_o((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_out_kernel<<<grd_o, kHad, 0, st>>>(ctx->c_buf, ctx->a_sc, down.svh, y, ld_y, r0, sr);
        ck_i8("out_down");
    }
    return true;
}

}  // namespace basalt::kernels::stq_detail

namespace basalt::kernels {

bool stq_prompt_i8_gate_silu(const StqDenseMat& gate, const float* x, const float* norm_w, float eps,
                             float* y_silu, int M, void* stream) {
    using namespace stq_detail;
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || (gate.K % 128) != 0 || (gate.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) gate.K > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) gate.K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({gate.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    stq_i8_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, false, norm_w, eps, gate.suh, nullptr,
                                                           ctx->a_buf, ctx->a_sc, (int) gate.K, M);
    ck_i8("in_gate");
    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    for (int r0 = 0; r0 < (int) gate.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) gate.rows - r0);
        if (ctx->cached_is_f16 || ctx->cached_trellis != gate.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
            launch_dequant_i8(gate, r0, sr, ctx->w_buf, st);
            ctx->cached_trellis = gate.trellis;
            ctx->cached_r0 = r0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) gate.K,
                         &one_i, ctx->w_buf, CUDA_R_8I, (int) gate.K,
                         ctx->a_buf, CUDA_R_8I, (int) gate.K,
                         &zero_i, ctx->c_buf, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_out_silu_kernel<<<grd, kHad, 0, st>>>(ctx->c_buf, ctx->a_sc, gate.svh, y_silu, gate.rows, r0, sr);
        ck_i8("out_silu");
    }
    return true;
}

bool stq_prompt_i8_up_mul_down_in(const StqDenseMat& up, const float* x, const float* norm_w, float eps,
                                  const float* silu_g, const uint16_t* down_suh,
                                  int8_t* down_i8, float* down_sc, int M, const StqPromptScratch& sc, void* stream) {
    using namespace stq_detail;
    if (M < 32 || up.K > kInThreads * kInMaxHeld || up.rows > kInThreads * kInMaxHeld ||
        (up.K % 128) != 0 || (up.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) up.K > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) up.K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({up.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    stq_i8_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, false, norm_w, eps, up.suh, nullptr,
                                                           ctx->a_buf, ctx->a_sc, (int) up.K, M);
    ck_i8("in_up");
    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    for (int r0 = 0; r0 < (int) up.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) up.rows - r0);
        if (ctx->cached_is_f16 || ctx->cached_trellis != up.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
            launch_dequant_i8(up, r0, sr, ctx->w_buf, st);
            ctx->cached_trellis = up.trellis;
            ctx->cached_r0 = r0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) up.K,
                         &one_i, ctx->w_buf, CUDA_R_8I, (int) up.K,
                         ctx->a_buf, CUDA_R_8I, (int) up.K,
                         &zero_i, ctx->c_buf, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_up_mul_f16_kernel<<<grd, kHad, 0, st>>>(ctx->c_buf, ctx->a_sc, up.svh, silu_g, down_suh,
                                                       hi_down, r0, sr, (int) up.rows);
        ck_i8("up_mul");
    }
    stq_i8_quant_f16_kernel<<<(unsigned) M, kInThreads, 0, st>>>(hi_down, down_i8, down_sc, (int) up.rows);
    ck_i8("quant_down_ext");
    return true;
}

bool stq_prompt_i8_gemm_prequant(const StqDenseMat& m, const int8_t* a_i8, const float* a_sc,
                                 float* y, int64_t ld_y, int M, void* stream) {
    using namespace stq_detail;
    if (M < 32 || (m.K % 128) != 0 || (m.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / (size_t) m.K)) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({m.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cublasSetStream(ctx->h, st);
    const int32_t one_i = 1, zero_i = 0;
    for (int r0 = 0; r0 < (int) m.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) m.rows - r0);
        if (ctx->cached_is_f16 || ctx->cached_trellis != m.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
            launch_dequant_i8(m, r0, sr, ctx->w_buf, st);
            ctx->cached_trellis = m.trellis;
            ctx->cached_r0 = r0;
            ctx->cached_sr = sr; ctx->cached_is_f16 = false;
        }
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) m.K,
                         &one_i, ctx->w_buf, CUDA_R_8I, (int) m.K,
                         a_i8, CUDA_R_8I, (int) m.K,
                         &zero_i, ctx->c_buf, CUDA_R_32I, sr,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_i8_out_kernel<<<grd, kHad, 0, st>>>(ctx->c_buf, a_sc, m.svh, y, ld_y, r0, sr);
        ck_i8("out_preq");
    }
    return true;
}

}  // namespace basalt::kernels


// =====================================================================================================================
// Lossless sm_86 PAIR1 -> FP16 + cuBLAS FP16->FP32 (CUBLAS_COMPUTE_32F, ~44 TFLOP/s per RTX 3060, 0 INT8 quant error!)
// =====================================================================================================================

namespace basalt::kernels::stq_detail {
namespace {

struct DqF16Args {
    const uint32_t* w0;
    __half* dst;
    int K, row0, strip_rows, n;
    uint32_t mult, mask0, mask1, cw_mask;
};

template<int N>
struct StaticF16Policy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DqF16Args&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqF16Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.cw_mask, af);
    }
};

template<int KIND>
struct DynF16Policy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DqF16Args& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqF16Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, a.cw_mask, af);
    }
};

__device__ __forceinline__ void store_row_f16(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                                              uint32_t* dst16, int tig) {
    dst16[tig]      = h0;
    dst16[4 + tig]  = h1;
    dst16[8 + tig]  = h2;
    dst16[12 + tig] = h3;
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_f16_kernel(DqF16Args a) {
    alignas(16) __shared__ uint32_t smem_w[4][16][16];  // 4 KiB: 4 warps x 16 rows x 32 halfs (16 uint32)
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_local = (int) blockIdx.x;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = a.w0 + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

        store_row_f16(af0[0], af0[2], af1[0], af1[2], smem_w[warp][gid], tig);
        store_row_f16(af0[1], af0[3], af1[1], af1[3], smem_w[warp][gid + 8], tig);
        __syncthreads();

        // Coalesced 16B stores: 128 threads x 2 passes = 16 rows x 256 bytes (128 halfs)
        const int r = tx >> 3, seg = tx & 7;
        const int dst_row = 32 * pb_local + 16 * bd + r;
        __half* drow = a.dst + (size_t) dst_row * (size_t) a.K + (size_t) blockIdx.y * 128;
        *reinterpret_cast<uint4*>(drow + seg * 8) =
            *reinterpret_cast<const uint4*>(&smem_w[seg >> 2][r][(seg & 3) * 4]);
        *reinterpret_cast<uint4*>(drow + 64 + seg * 8) =
            *reinterpret_cast<const uint4*>(&smem_w[2 + (seg >> 2)][r][(seg & 3) * 4]);
        __syncthreads();
    }
}

void launch_dequant_f16(const StqDenseMat& m, int row0, int strip_rows, __half* dst, cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    DqF16Args a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m.trellis);
    a.dst = dst;
    a.K = (int) m.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.cw_mask = pair_cw_mask(m.window);
    const dim3 grd((unsigned) (strip_rows / 32), (unsigned) (m.K / 128));
    switch (m.rate_n) {
        case 40: stq_dequant_pair1_f16_kernel<StaticF16Policy<40>><<<grd, 128, 0, st>>>(a); break;
        case 48: stq_dequant_pair1_f16_kernel<StaticF16Policy<48>><<<grd, 128, 0, st>>>(a); break;
        case 56: stq_dequant_pair1_f16_kernel<StaticF16Policy<56>><<<grd, 128, 0, st>>>(a); break;
        case 64: stq_dequant_pair1_f16_kernel<StaticF16Policy<64>><<<grd, 128, 0, st>>>(a); break;
        default:
            if (m.rate_n <= 42) stq_dequant_pair1_f16_kernel<DynF16Policy<1>><<<grd, 128, 0, st>>>(a);
            else stq_dequant_pair1_f16_kernel<DynF16Policy<2>><<<grd, 128, 0, st>>>(a);
            break;
    }
    ck_i8("dequant_f16");
}

__global__ void __launch_bounds__(kInThreads) stq_f16b_in_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps,
    const uint16_t* suh0, const uint16_t* suh1,
    __half* a_f16, float* a_sc, int K, int M) {
    __shared__ float part[kInThreads / 32];
    __shared__ float s_inv_rms;
    __shared__ float s_scale;
    __shared__ float sm[8][kHad];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;

    float xv[kInMaxHeld];
    float ss = 0.0f;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128);
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    if (norm_w) {
        float wsum = ss;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
        if ((tid & 31) == 0) part[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < kInThreads / 32; ++i) s += part[i];
            s_inv_rms = 1.0f / sqrtf(s / (float) K + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) xv[j] = xv[j] * inv_rms * norm_w[(size_t) blk * kHad + (size_t) i128];
        }
    }

    const int n_mat = suh1 ? 2 : 1;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = (m == 0) ? suh0 : suh1;
        float hv[kInMaxHeld];
        float amax = 0.0f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const float sv = live ? __half2float(__ushort_as_half(suh[(size_t) blk * kHad + (size_t) i128])) : 0.0f;
            const float vh = fwht128(live ? (xv[j] * sv) : 0.0f, sm[grp], i128);
            hv[j] = vh;
            if (live) amax = fmaxf(amax, fabsf(vh));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if ((tid & 31) == 0) part[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int i = 0; i < kInThreads / 32; ++i) mx = fmaxf(mx, part[i]);
            const float sc = (mx > 1024.0f) ? (mx * (1.0f / 1024.0f)) : 1.0f;
            s_scale = sc;
            a_sc[(size_t) m * (size_t) M + (size_t) t] = sc;
        }
        __syncthreads();
        const float inv = 1.0f / s_scale;
        __half* dst_row = a_f16 + ((size_t) m * (size_t) M + (size_t) t) * (size_t) K;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) dst_row[(size_t) blk * kHad + (size_t) i128] = __float2half_rn(hv[j] * inv);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kHad) stq_f16b_out_kernel(
    const float* __restrict__ c_f32, const float* __restrict__ a_sc,
    const uint16_t* __restrict__ svh, float* __restrict__ y,
    int64_t ld_y, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int r_loc = b * kHad + i128;
    const int r_glb = row0 + r_loc;
    const float u = c_f32[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * a_sc[t];
    const float h = fwht128(u, sm, i128);
    y[(size_t) t * (size_t) ld_y + (size_t) r_glb] = h * __half2float(__ushort_as_half(svh[r_glb]));
}

__global__ void __launch_bounds__(kHad) stq_f16b_out_silu_kernel(
    const float* __restrict__ c_f32, const float* __restrict__ a_sc,
    const uint16_t* __restrict__ svh, float* __restrict__ y,
    int64_t ld_y, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int r_loc = b * kHad + i128;
    const int r_glb = row0 + r_loc;
    const float u = c_f32[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * a_sc[t];
    const float g = fwht128(u, sm, i128) * __half2float(__ushort_as_half(svh[r_glb]));
    y[(size_t) t * (size_t) ld_y + (size_t) r_glb] = g / (1.0f + __expf(-g));
}

__global__ void __launch_bounds__(kHad) stq_f16b_swiglu_strip_kernel(
    const float* __restrict__ cg, const float* __restrict__ cu,
    const float* __restrict__ a_sc_g, const float* __restrict__ a_sc_u,
    const uint16_t* __restrict__ svh_g, const uint16_t* __restrict__ svh_u,
    int f0, int strip_rows, int F,
    float* __restrict__ y_f32, uint16_t* __restrict__ act_h,
    const uint16_t* __restrict__ down_suh, __half* __restrict__ down_f16, float* __restrict__ down_sc) {
    __shared__ float sm_g[kHad];
    __shared__ float sm_u[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int r_loc = b * kHad + i128;
    const int r_glb = f0 + r_loc;
    const float ug = cg[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * a_sc_g[t];
    const float uu = cu[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * a_sc_u[t];
    const float g = fwht128(ug, sm_g, i128) * __half2float(__ushort_as_half(svh_g[r_glb]));
    const float u = fwht128(uu, sm_u, i128) * __half2float(__ushort_as_half(svh_u[r_glb]));
    const float val = (g / (1.0f + __expf(-g))) * u;
    if (y_f32) y_f32[(size_t) t * (size_t) F + (size_t) r_glb] = val;
    if (act_h) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        act_h[(size_t) t * (size_t) F + (size_t) r_glb] = *reinterpret_cast<const uint16_t*>(&bf);
    }
    if (down_f16) {
        const float sv = __half2float(__ushort_as_half(down_suh[r_glb]));
        const float vh = fwht128(val * sv, sm_g, i128);
        const float vc = fminf(fmaxf(vh, -65000.0f), 65000.0f);
        down_f16[(size_t) t * (size_t) F + (size_t) r_glb] = __float2half_rn(vc);
        if (f0 == 0 && b == 0 && i128 == 0 && down_sc) down_sc[t] = 1.0f;
    }
}

__global__ void __launch_bounds__(kHad) stq_f16b_up_mul_f16_kernel(
    const float* __restrict__ c_up, const float* __restrict__ a_sc_u,
    const uint16_t* __restrict__ svh_u, const float* __restrict__ silu_g,
    const uint16_t* __restrict__ down_suh, __half* __restrict__ down_f16, float* __restrict__ down_sc,
    int r0, int strip_rows, int F) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_loc = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r_glb = r0 + r_loc;
    const int i128 = (int) threadIdx.x;
    const float uu = c_up[(size_t) t * (size_t) strip_rows + (size_t) r_loc] * a_sc_u[t];
    const float u = fwht128(uu, sm, i128) * __half2float(__ushort_as_half(svh_u[r_glb]));
    const float val = silu_g[(size_t) t * (size_t) F + (size_t) r_glb] * u;
    const float sv = __half2float(__ushort_as_half(down_suh[r_glb]));
    const float vh = fwht128(val * sv, sm, i128);
    const float vc = fminf(fmaxf(vh, -65000.0f), 65000.0f);
    down_f16[(size_t) t * (size_t) F + (size_t) r_glb] = __float2half_rn(vc);
    if (r0 == 0 && blockIdx.x == 0 && i128 == 0 && down_sc) down_sc[t] = 1.0f;
}

bool ensure_w_f16(StqI8BlasCtx* ctx, const StqDenseMat& m, int r0, int sr, cudaStream_t st) {
    if (!ctx->cached_is_f16 || ctx->cached_trellis != m.trellis || ctx->cached_r0 != r0 || ctx->cached_sr != sr) {
        launch_dequant_f16(m, r0, sr, reinterpret_cast<__half*>(ctx->w_buf), st);
        ctx->cached_trellis = m.trellis;
        ctx->cached_r0 = r0;
        ctx->cached_sr = sr;
        ctx->cached_is_f16 = true;
    }
    return true;
}

}  // namespace

bool stq_prompt_f16b_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                          const StqPromptScratch&, cudaStream_t st) {
    if (M < 32 || m.K > kInThreads * kInMaxHeld || (m.K % 128) != 0 || (m.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) m.K * sizeof(__half) > ctx->a_cap) return false;

    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) m.K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({m.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    __half* a_f16 = reinterpret_cast<__half*>(ctx->a_buf);
    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);

    stq_f16b_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, x_bf16, nullptr, 0.f, m.suh, nullptr,
                                                            a_f16, ctx->a_sc, (int) m.K, M);
    ck_i8("f16b_in");

    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    for (int r0 = 0; r0 < (int) m.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) m.rows - r0);
        ensure_w_f16(ctx, m, r0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) m.K,
                         &one_f, w_f16, CUDA_R_16F, (int) m.K, a_f16, CUDA_R_16F, (int) m.K,
                         &zero_f, c_f32, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_out_kernel<<<grd, kHad, 0, st>>>(c_f32, ctx->a_sc, m.svh, y, ld_y, r0, sr);
        ck_i8("f16b_out");
    }
    return true;
}

bool stq_prompt_f16b_swiglu_common(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                                   const float* norm_w, float eps, int M,
                                   float* y_f32, uint16_t* act_h,
                                   const uint16_t* down_suh, __half* down_f16, float* down_sc,
                                   StqI8BlasCtx* ctx, cudaStream_t st) {
    const int K = (int) gate.K, F = (int) gate.rows;
    if ((size_t) 2 * (size_t) M * (size_t) K * sizeof(__half) > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / ((size_t) 2 * (size_t) M))) & ~127ll;
    const int strip_cap = (int) std::min({(int64_t) F, max_sr_w, max_sr_c, (int64_t) 4096});
    if (strip_cap < 128) return false;

    __half* a_f16 = reinterpret_cast<__half*>(ctx->a_buf);
    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);

    stq_f16b_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, x_bf16, norm_w, eps, gate.suh, up.suh,
                                                            a_f16, ctx->a_sc, K, M);
    ck_i8("f16b_in_gu");

    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    const __half* a_g = a_f16;
    const __half* a_u = a_f16 + (size_t) M * (size_t) K;
    const float* sc_g = ctx->a_sc;
    const float* sc_u = ctx->a_sc + M;

    for (int f0 = 0; f0 < F; f0 += strip_cap) {
        const int sr = std::min(strip_cap, F - f0);
        float* cg = c_f32;
        float* cu = c_f32 + (size_t) M * (size_t) sr;

        ensure_w_f16(ctx, gate, f0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, K,
                         &one_f, w_f16, CUDA_R_16F, K, a_g, CUDA_R_16F, K,
                         &zero_f, cg, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

        ensure_w_f16(ctx, up, f0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, K,
                         &one_f, w_f16, CUDA_R_16F, K, a_u, CUDA_R_16F, K,
                         &zero_f, cu, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_swiglu_strip_kernel<<<grd, kHad, 0, st>>>(
            cg, cu, sc_g, sc_u, gate.svh, up.svh, f0, sr, F, y_f32, act_h, down_suh, down_f16, down_sc);
        ck_i8("f16b_swiglu");
    }
    return true;
}

bool stq_prompt_f16b_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            float* y_f32, uint16_t* act_h, int M, const StqPromptScratch&, cudaStream_t st) {
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || (gate.K % 128) != 0 || (gate.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return stq_prompt_f16b_swiglu_common(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, ctx, st);
}

bool stq_prompt_f16b_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                         const void* x, bool x_bf16, const float* norm_w, float eps,
                         float* y, int64_t ld_y, int M, const StqPromptScratch& sc, cudaStream_t st) {
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || down.K > kInThreads * kInMaxHeld ||
        (gate.K % 128) != 0 || (down.K % 128) != 0 || (down.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);

    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    if (!stq_prompt_f16b_swiglu_common(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr,
                                       down.suh, hi_down, ctx->a_sc, ctx, st)) return false;

    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) down.K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({down.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);
    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    for (int r0 = 0; r0 < (int) down.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) down.rows - r0);
        ensure_w_f16(ctx, down, r0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) down.K,
                         &one_f, w_f16, CUDA_R_16F, (int) down.K, hi_down, CUDA_R_16F, (int) down.K,
                         &zero_f, c_f32, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_out_kernel<<<grd, kHad, 0, st>>>(c_f32, ctx->a_sc, down.svh, y, ld_y, r0, sr);
        ck_i8("f16b_out_down");
    }
    return true;
}

}  // namespace basalt::kernels::stq_detail

namespace basalt::kernels {

bool stq_prompt_f16b_gate_silu(const StqDenseMat& gate, const float* x, const float* norm_w, float eps,
                               float* y_silu, int M, void* stream) {
    using namespace stq_detail;
    if (M < 32 || gate.K > kInThreads * kInMaxHeld || (gate.K % 128) != 0 || (gate.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) gate.K * sizeof(__half) > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) gate.K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({gate.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* a_f16 = reinterpret_cast<__half*>(ctx->a_buf);
    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);

    stq_f16b_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, false, norm_w, eps, gate.suh, nullptr,
                                                            a_f16, ctx->a_sc, (int) gate.K, M);
    ck_i8("f16b_in_gate");
    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    for (int r0 = 0; r0 < (int) gate.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) gate.rows - r0);
        ensure_w_f16(ctx, gate, r0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) gate.K,
                         &one_f, w_f16, CUDA_R_16F, (int) gate.K, a_f16, CUDA_R_16F, (int) gate.K,
                         &zero_f, c_f32, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_out_silu_kernel<<<grd, kHad, 0, st>>>(c_f32, ctx->a_sc, gate.svh, y_silu, gate.rows, r0, sr);
        ck_i8("f16b_out_silu");
    }
    return true;
}

bool stq_prompt_f16b_up_mul_down_in(const StqDenseMat& up, const float* x, const float* norm_w, float eps,
                                    const float* silu_g, const uint16_t* down_suh,
                                    uint16_t* down_f16, float* down_sc, int M, void* stream) {
    using namespace stq_detail;
    if (M < 32 || up.K > kInThreads * kInMaxHeld || up.rows > kInThreads * kInMaxHeld ||
        (up.K % 128) != 0 || (up.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((size_t) M * (size_t) up.K * sizeof(__half) > ctx->a_cap) return false;
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) up.K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({up.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* a_f16 = reinterpret_cast<__half*>(ctx->a_buf);
    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);

    stq_f16b_in_kernel<<<(unsigned) M, kInThreads, 0, st>>>(x, false, norm_w, eps, up.suh, nullptr,
                                                            a_f16, ctx->a_sc, (int) up.K, M);
    ck_i8("f16b_in_up");
    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    for (int r0 = 0; r0 < (int) up.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) up.rows - r0);
        ensure_w_f16(ctx, up, r0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) up.K,
                         &one_f, w_f16, CUDA_R_16F, (int) up.K, a_f16, CUDA_R_16F, (int) up.K,
                         &zero_f, c_f32, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_up_mul_f16_kernel<<<grd, kHad, 0, st>>>(
            c_f32, ctx->a_sc, up.svh, silu_g, down_suh, reinterpret_cast<__half*>(down_f16), down_sc,
            r0, sr, (int) up.rows);
        ck_i8("f16b_up_mul");
    }
    return true;
}

bool stq_prompt_f16b_gemm_prepped(const StqDenseMat& m, const uint16_t* a_f16, const float* a_sc,
                                  float* y, int64_t ld_y, int M, void* stream) {
    using namespace stq_detail;
    if (M < 32 || (m.K % 128) != 0 || (m.rows % 128) != 0) return false;
    StqI8BlasCtx* ctx = get_ctx();
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    const int64_t max_sr_w = ((int64_t) (ctx->w_cap / ((size_t) m.K * sizeof(__half)))) & ~127ll;
    const int64_t max_sr_c = ((int64_t) (ctx->c_cap / (size_t) M)) & ~127ll;
    const int strip_cap = (int) std::min({m.rows, max_sr_w, max_sr_c, (int64_t) 16384});
    if (strip_cap < 128) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* w_f16 = reinterpret_cast<__half*>(ctx->w_buf);
    float* c_f32 = reinterpret_cast<float*>(ctx->c_buf);
    cublasSetStream(ctx->h, st);
    const float one_f = 1.0f, zero_f = 0.0f;
    for (int r0 = 0; r0 < (int) m.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, (int) m.rows - r0);
        ensure_w_f16(ctx, m, r0, sr, st);
        if (cublasGemmEx(ctx->h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) m.K,
                         &one_f, w_f16, CUDA_R_16F, (int) m.K,
                         reinterpret_cast<const __half*>(a_f16), CUDA_R_16F, (int) m.K,
                         &zero_f, c_f32, CUDA_R_32F, sr,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        const dim3 grd((unsigned) (sr / kHad), (unsigned) M);
        stq_f16b_out_kernel<<<grd, kHad, 0, st>>>(c_f32, a_sc, m.svh, y, ld_y, r0, sr);
        ck_i8("f16b_out_preq");
    }
    return true;
}

}  // namespace basalt::kernels
