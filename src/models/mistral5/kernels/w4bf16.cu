#include <cuda_fp8.h>
// src/models/mistral5/kernels/w4bf16.cu - MXFP4 x BF16 Tensor Core grouped GEMM for Ampere/Ada (sm_86/sm_89) prefill,
// with coalesced MXFP4 staging, register-direct E2M1->BF16 MMA unpack, fused capped squared-ReLU -> BF16 epilogue,
// and coalesced FP32 scatter for the down pass.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kBM = 128;      // weight rows per CTA (4096 / 128 = 32, 768 / 128 = 6)
constexpr int kBN = 64;       // tokens per CTA
constexpr int kBK = 64;       // K per stage = 2 MXFP4 blocks (34 B/row, 2-byte aligned)
constexpr int kNS = 2;        // double-buffered stages
constexpr int kThreads = 256; // 8 warps: 4 (M) x 2 (N)
constexpr int kMxfp4Block = 17;
constexpr int kA4StageRow = 2 * kMxfp4Block; // 34 B (17 uint16_t) per row per stage
constexpr int kA4Stride = 36;                // 4-byte padded stride in SMEM (18 uint16_t)

void check_w4(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 w4bf16 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void cp_async16_pred(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ float ue8m0_f32(uint8_t e) {
    return e == 0u ? 0.0f : __uint_as_float((uint32_t) e << 23);
}

// Four 4-bit E2M1 codes (low nibbles of bytes 0..3) -> two uint32_t holding four BF16 values.
__device__ __forceinline__ void e2m1x4_to_bf16x2(uint32_t x, uint32_t& pair0, uint32_t& pair1) {
    const uint32_t m = x & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) | ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    const uint32_t his = __byte_perm(0x3F3F3F00u, 0x40404040u, sel) | ((x & 0x08080808u) << 4);
    const uint32_t los = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    pair0 = __byte_perm(los, his, 0x5140u);
    pair1 = __byte_perm(los, his, 0x7362u);
}

__device__ __forceinline__ float relu2_cap(float x, float cap) {
    const float v = cap > 0.0f ? fmaxf(cap * tanhf(x / cap), 0.0f) : fmaxf(x, 0.0f);
    return v * v;
}

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t s[1024];
    const int t = threadIdx.x;
    int32_t v = 0;
    if (t < n) {
        const int32_t cnt = bounds[t + 1] - bounds[t];
        v = (cnt + kBN - 1) / kBN;
    }
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const int32_t add = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += add;
        __syncthreads();
    }
    if (t == 0) blk_off[0] = 0;
    if (t < n) blk_off[t + 1] = s[t];
}

struct alignas(16) W4Smem {
    union {
        struct {
            uint8_t a4[kNS][kBM][kA4Stride]; //  9216 B (128 rows x 36 B x 2 stages)
            uint16_t b[kNS][kBN][kBK];       // 16384 B (64 tokens x 64 BF16 x 2 stages, XOR-swizzled)
        } main;
        // Reused during epilogue after K-loop finishes (total main = 25600 B):
        uint16_t ep_bf16[kBN][kBM + 8];      // 17408 B (64 tokens x 136 BF16)
        float ep_f32[kBN / 2][kBM + 4];      // 16896 B (32 tokens x 132 F32)
    } u;
    int32_t tok[kBN]; // 256 B
};

template <bool GATHER, bool FUSED_RELU2_BF16, bool SCATTER, bool COLMAJOR = false>
__global__ void __launch_bounds__(kThreads, 2) w4bf16_gemm_kernel(W4Bf16Args a) {
    const int tb = (int) blockIdx.y;
    const int total_blks = a.blk_off[a.n];
    if (tb >= total_blks) return;

    int lo = 0, hi = a.n;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= tb) lo = mid;
        else hi = mid;
    }
    const int e = lo;
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w_ptrs[e]);
    if (w_base == nullptr) return;

    const int first = a.bounds[e];
    const int cnt = a.bounds[e + 1] - first;
    const int brow0 = (tb - a.blk_off[e]) * kBN;
    const int nrows = min(kBN, cnt - brow0);
    if (nrows <= 0) return;

    const int row_base = (int) blockIdx.x * kBM;
    const int n_k = a.w_cols / kBK;              // 768/64 = 12, 4096/64 = 64
    const size_t row_bytes = (size_t) (a.w_cols / 32) * kMxfp4Block;

    __shared__ W4Smem sm;
    const int tid = (int) threadIdx.x;
    if (tid < kBN) {
        sm.tok[tid] = (tid < nrows) ? (GATHER ? a.ids[first + brow0 + tid] : (first + brow0 + tid)) : -1;
    }
    __syncthreads();

    // B cp.async mapping: 64 rows x 8 chunks (8 BF16 = 16 B each) = 512 chunks -> 2 per thread
    const int br0 = tid >> 3, bc = tid & 7; // rows 0..31 (and +32)
    const int br1 = br0 + 32;
    const int b_tok0 = sm.tok[br0];
    const int b_tok1 = sm.tok[br1];
    const int b_sw0 = (bc ^ (br0 & 7)) << 3;
    const int b_sw1 = (bc ^ (br1 & 7)) << 3;

    auto issue_b = [&](int st, int kt) {
        const int k0 = kt * kBK + (bc << 3);
        const uint16_t* s0 = (b_tok0 >= 0) ? (a.x_bf16 + (size_t) b_tok0 * a.w_cols + k0) : a.x_bf16;
        const uint16_t* s1 = (b_tok1 >= 0) ? (a.x_bf16 + (size_t) b_tok1 * a.w_cols + k0) : a.x_bf16;
        cp_async16_pred(&sm.u.main.b[st][br0][b_sw0], s0, b_tok0 >= 0);
        cp_async16_pred(&sm.u.main.b[st][br1][b_sw1], s1, b_tok1 >= 0);
        cp_commit();
    };

    // Coalesced A4 load: row-major reads 128 rows x 17 halfwords; col-major (sparse_down) reads
    // 32-column-major groups [cg][scales[w_rows] | cols[32][w_rows/2]] with 32-row coalesced warp loads.
    const uint8_t* w_tile = w_base + (size_t) row_base * row_bytes;
    const size_t cm_group_bytes = (size_t) a.w_rows * (size_t) kMxfp4Block;
    const size_t cm_col_stride = (size_t) (a.w_rows >> 1);
    auto load_a4 = [&](int st, int kt) {
        if constexpr (COLMAJOR) {
            const int kb = tid >> 7;       // 0 or 1 (2 x 32-col groups per 64-K stage)
            const int r_local = tid & 127; // 0..127 rows
            const int row = row_base + r_local;
            const int cg = kt * 2 + kb;
            const uint8_t* g_ptr = w_base + (size_t) cg * cm_group_bytes;
            const uint8_t* cols = g_ptr + (size_t) a.w_rows;
            const int ch = row >> 6;
            const int k = row & 31;
            const int shift = ((row >> 5) & 1) << 2;
            const size_t row_off = (size_t) ch * 32u + (size_t) k;
            uint8_t* dst = &sm.u.main.a4[st][r_local][kb * kMxfp4Block];
            dst[0] = __ldg(g_ptr + row);
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint8_t vlo = __ldg(cols + (size_t) m * cm_col_stride + row_off);
                const uint8_t vhi = __ldg(cols + (size_t) (m + 16) * cm_col_stride + row_off);
                dst[1 + m] = (uint8_t) (((vlo >> shift) & 0x0Fu) | (((vhi >> shift) & 0x0Fu) << 4));
            }
        } else {
            const size_t k_off = (size_t) kt * kA4StageRow;
            uint16_t* dst_base = reinterpret_cast<uint16_t*>(&sm.u.main.a4[st][0][0]);
#pragma unroll
            for (int idx = tid; idx < kBM * 17; idx += kThreads) {
                const int r = idx / 17;
                const int c = idx - r * 17;
                const uint16_t* src = reinterpret_cast<const uint16_t*>(w_tile + (size_t) r * row_bytes + k_off);
                dst_base[r * 18 + c] = __ldg(src + c);
            }
        }
    };

    // Prime stage 0
    issue_b(0, 0);
    load_a4(0, 0);
    cp_wait<0>();
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1; // wm in 0..3 (32 rows), wn in 0..1 (32 tokens)
    const int g = lane >> 2, t = lane & 3;

    float acc[2][4][4] = {};

    for (int kt = 0; kt < n_k; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_k) {
            issue_b(nxt, kt + 1);
        }

        // Two 32-K MXFP4 blocks per stage (kb = 0, 1)
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            // Load B fragments for both k-halves (ks=0: +0..15, ks=1: +16..31) and 4 N-tiles
            uint32_t bf[2][4][2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int b_chk = kb * 4 + ks * 2 + ((lane >> 3) & 1);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int tr = wn * 32 + ni * 8 + (lane & 7);
                    const int sw = (b_chk ^ (tr & 7)) << 3;
                    ldsm_x2(bf[ks][ni][0], bf[ks][ni][1], &sm.u.main.b[cur][tr][sw]);
                }
            }

            // Compute 2 M-tiles directly unpacking A from s_a4 in registers (zero s_a BF16 SMEM!)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm * 32 + mi * 16 + g;
                const int r1 = r0 + 8;
                const uint8_t* p0 = &sm.u.main.a4[cur][r0][kb * kMxfp4Block];
                const uint8_t* p1 = &sm.u.main.a4[cur][r1][kb * kMxfp4Block];
                const float sc0 = ue8m0_f32(p0[0]);
                const float sc1 = ue8m0_f32(p1[0]);

                // 4 bytes per row: elements (2t, 2t+1) and (2t+8, 2t+9) in low nibbles, +16 in high nibbles
                const uint32_t q0 = (uint32_t) p0[1 + 2 * t] | ((uint32_t) p0[2 + 2 * t] << 8) |
                                    ((uint32_t) p0[9 + 2 * t] << 16) | ((uint32_t) p0[10 + 2 * t] << 24);
                const uint32_t q1 = (uint32_t) p1[1 + 2 * t] | ((uint32_t) p1[2 + 2 * t] << 8) |
                                    ((uint32_t) p1[9 + 2 * t] << 16) | ((uint32_t) p1[10 + 2 * t] << 24);
                uint32_t a0[4], a1[4];
                e2m1x4_to_bf16x2(q0 & 0x0F0F0F0Fu, a0[0], a0[2]);
                e2m1x4_to_bf16x2(q1 & 0x0F0F0F0Fu, a0[1], a0[3]);
                e2m1x4_to_bf16x2((q0 >> 4) & 0x0F0F0F0Fu, a1[0], a1[2]);
                e2m1x4_to_bf16x2((q1 >> 4) & 0x0F0F0F0Fu, a1[1], a1[3]);

#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_bf16(tmp, a0, bf[0][ni][0], bf[0][ni][1]);
                    mma_bf16(tmp, a1, bf[1][ni][0], bf[1][ni][1]);
                    acc[mi][ni][0] += tmp[0] * sc0;
                    acc[mi][ni][1] += tmp[1] * sc0;
                    acc[mi][ni][2] += tmp[2] * sc1;
                    acc[mi][ni][3] += tmp[3] * sc1;
                }
            }
        }

        if (kt + 1 < n_k) {
            load_a4(nxt, kt + 1);
            cp_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    if constexpr (FUSED_RELU2_BF16) {
        const float cap = a.clamp;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn * 32 + ni * 8 + 2 * t;
                const int c1 = c0 + 1;
                sm.u.ep_bf16[c0][r0] = __bfloat16_as_ushort(__float2bfloat16_rn(relu2_cap(acc[mi][ni][0], cap)));
                sm.u.ep_bf16[c1][r0] = __bfloat16_as_ushort(__float2bfloat16_rn(relu2_cap(acc[mi][ni][1], cap)));
                sm.u.ep_bf16[c0][r1] = __bfloat16_as_ushort(__float2bfloat16_rn(relu2_cap(acc[mi][ni][2], cap)));
                sm.u.ep_bf16[c1][r1] = __bfloat16_as_ushort(__float2bfloat16_rn(relu2_cap(acc[mi][ni][3], cap)));
            }
        }
        __syncthreads();
        for (int i = tid; i < nrows * (kBM / 8); i += kThreads) {
            const int tr = i >> 4, tc = i & 15;
            const int out_row = first + brow0 + tr;
            *reinterpret_cast<uint4*>(a.dst_bf16 + (size_t) out_row * a.ld_dst + row_base + tc * 8) =
                *reinterpret_cast<const uint4*>(&sm.u.ep_bf16[tr][tc * 8]);
        }
    } else {
        for (int half = 0; half < 2; ++half) {
            const int t_start = half * (kBN / 2);
            const int t_cnt = min(kBN / 2, nrows - t_start);
            if (t_cnt <= 0) break;
            if (wn == half) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = wm * 32 + mi * 16 + g;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c0 = ni * 8 + 2 * t;
                        const int c1 = c0 + 1;
                        sm.u.ep_f32[c0][r0] = acc[mi][ni][0];
                        sm.u.ep_f32[c1][r0] = acc[mi][ni][1];
                        sm.u.ep_f32[c0][r1] = acc[mi][ni][2];
                        sm.u.ep_f32[c1][r1] = acc[mi][ni][3];
                    }
                }
            }
            __syncthreads();
            for (int i = tid; i < t_cnt * (kBM / 4); i += kThreads) {
                const int tr = i >> 5, tc = i & 31;
                const int idx = first + brow0 + t_start + tr;
                const int out_row = SCATTER ? a.dst_ids[idx] : idx;
                *reinterpret_cast<float4*>(a.dst_f32 + (size_t) out_row * a.ld_dst + row_base + tc * 4) =
                    *reinterpret_cast<const float4*>(&sm.u.ep_f32[tr][tc * 4]);
            }
            if (half == 0) __syncthreads();
        }
    }
}

}  // namespace

int w4bf16_max_blocks(int64_t total_rows, int n) {
    if (total_rows <= 0 || n <= 0) return 0;
    return (int) std::min<int64_t>(total_rows, total_rows / kBN + n);
}

void w4bf16_plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0) return;
    if (n > 1024) throw std::runtime_error("mistral5 w4bf16_plan_blocks: n > 1024");
    plan_blocks_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    check_w4("plan_blocks");
}

void w4bf16_gemm(const W4Bf16Args& a, void* stream) {
    if (a.blocks <= 0 || a.n <= 0 || a.w_rows <= 0 || a.w_cols <= 0) return;
    if (a.w_rows % kBM != 0 || a.w_cols % kBK != 0)
        throw std::runtime_error("mistral5 w4bf16_gemm: unaligned shape");
    const dim3 grid((unsigned) (a.w_rows / kBM), (unsigned) a.blocks);
    const cudaStream_t st = (cudaStream_t) stream;
    if (a.dst_bf16 != nullptr) {
        if (a.ids != nullptr) w4bf16_gemm_kernel<true, true, false, false><<<grid, kThreads, 0, st>>>(a);
        else                  w4bf16_gemm_kernel<false, true, false, false><<<grid, kThreads, 0, st>>>(a);
    } else if (a.colmajor_w) {
        if (a.dst_ids != nullptr) w4bf16_gemm_kernel<false, false, true, true><<<grid, kThreads, 0, st>>>(a);
        else                      w4bf16_gemm_kernel<false, false, false, true><<<grid, kThreads, 0, st>>>(a);
    } else {
        if (a.dst_ids != nullptr) w4bf16_gemm_kernel<false, false, true, false><<<grid, kThreads, 0, st>>>(a);
        else                      w4bf16_gemm_kernel<false, false, false, false><<<grid, kThreads, 0, st>>>(a);
    }
    check_w4("gemm");
}


namespace {
__global__ void mxfp8_to_bf16_k(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t total_blocks) {
    const int64_t blk = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* bp = src + blk * 132;
    const uint8_t e = bp[lane >> 3];
    const float sc = (e == 0u || e == 0xffu) ? 0.0f : __uint_as_float((uint32_t) e << 23);
    const uint8_t* qp = bp + 4 + lane * 4;
    const uint32_t w = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&b0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(dst + blk * 128 + lane * 4) = out_v;
}

__global__ void mxfp8_planes_to_bf16_k(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                       uint16_t* __restrict__ dst, int64_t total_blocks32) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = idx >> 3;   // 8 threads per 32-value block (4 values each)
    if (blk >= total_blocks32) return;
    const int lane = (int) (idx & 7);
    const uint8_t e = scales[blk];
    const float sc = (e == 0u || e == 0xffu) ? 0.0f : __uint_as_float((uint32_t) e << 23);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(codes + blk * 32 + lane * 4);
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&b0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(dst + blk * 32 + lane * 4) = out_v;
}

__global__ void relu2_to_bf16_k(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
    const __nv_bfloat16 b = __float2bfloat16_rn(v * v);
    y[i] = *reinterpret_cast<const uint16_t*>(&b);
}
}  // namespace

void mxfp8_to_bf16(const uint8_t* src, uint16_t* dst, int64_t rows, int64_t K, void* stream) {
    const int64_t total_blocks = rows * (K >> 7);
    if (total_blocks <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    const int grid = (int) ((total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
    mxfp8_to_bf16_k<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(src, dst, total_blocks);
}

void mxfp8_planes_to_bf16(const void* planes, uint16_t* dst, int64_t rows, int64_t K, void* stream) {
    const int64_t total_blocks32 = (rows * K) >> 5;
    if (total_blocks32 <= 0) return;
    const auto* base = static_cast<const uint8_t*>(planes);
    const size_t sc_off = ((size_t) rows * (size_t) K + 15) & ~(size_t) 15;
    const int64_t threads = total_blocks32 * 8;
    const int grid = (int) ((threads + 255) / 256);
    mxfp8_planes_to_bf16_k<<<grid, 256, 0, (cudaStream_t) stream>>>(base, base + sc_off, dst, total_blocks32);
}

void relu2_to_bf16(const float* x, uint16_t* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    const int grid = (int) ((n + 255) / 256);
    relu2_to_bf16_k<<<grid, 256, 0, (cudaStream_t) stream>>>(x, y, n, cap);
}

}  // namespace basalt::models::mistral5
