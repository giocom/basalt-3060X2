// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4RowStride = 80;                         // 16B-aligned staging including up to 12B before a row
constexpr int kB4Stage = kBR * kB4RowStride;             // holds [4 KS][128 rows][16 B] codes + 512 B scales (8704 B)
static_assert(kB4Stage >= 8704);
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 45824 B

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

__device__ __forceinline__ void e4m3x4_to_f16x2_pair(unsigned w, unsigned& lo, unsigned& hi) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w >> 16), __NV_E4M3);
    lo = (unsigned) h0.x | ((unsigned) h0.y << 16);
    hi = (unsigned) h1.x | ((unsigned) h1.y << 16);
}
__device__ __forceinline__ unsigned e2m1_code_to_f16bits(unsigned c) {
    static constexpr uint16_t kLut[8] = {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600};
    return (unsigned) kLut[c & 7u] | ((c & 8u) << 12);
}
__device__ __forceinline__ void e2m1_shiftedx4_to_f16x2_pair(unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned h0 = e2m1_code_to_f16bits((w >> 2) & 0xFu);
    const unsigned h1 = e2m1_code_to_f16bits((w >> 10) & 0xFu);
    const unsigned h2 = e2m1_code_to_f16bits((w >> 18) & 0xFu);
    const unsigned h3 = e2m1_code_to_f16bits((w >> 26) & 0xFu);
    lo = h0 | (h1 << 16);
    hi = h2 | (h3 << 16);
}
__device__ __forceinline__ float ue8m0_scale_f32(unsigned byte) {
    return byte == 0u ? 0.0f : __uint_as_float(byte << 23);
}
// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4) {
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned sfa0_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 0);
    const unsigned sfa1_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 1);
    const float sa0 = ue8m0_scale_f32((sfa0_w >> (8 * KS)) & 0xFFu);
    const float sa1 = ue8m0_scale_f32((sfa1_w >> (8 * KS)) & 0xFFu);
    float sb0, sb1;
    if constexpr (BF4) {
        sb0 = ue8m0_scale_f32(__shfl_sync(0xffffffffu, sfb, (tig << 3) | KS) & 0xFFu);
        sb1 = ue8m0_scale_f32(__shfl_sync(0xffffffffu, sfb, (tig << 3) | 4 | KS) & 0xFFu);
    } else {
        const unsigned sfb0_w = __shfl_sync(0xffffffffu, sfb, (tig << 3));
        const unsigned sfb1_w = __shfl_sync(0xffffffffu, sfb, (tig << 3) | 4);
        sb0 = ue8m0_scale_f32((sfb0_w >> (8 * KS)) & 0xFFu);
        sb1 = ue8m0_scale_f32((sfb1_w >> (8 * KS)) & 0xFFu);
    }
    unsigned a0l, a0h, a1l, a1h, b0l, b0h;
    e4m3x4_to_f16x2_pair(a[0], a0l, a0h);
    e4m3x4_to_f16x2_pair(a[1], a1l, a1h);
    if constexpr (BF4) e2m1_shiftedx4_to_f16x2_pair(b0, b0l, b0h);
    else e4m3x4_to_f16x2_pair(b0, b0l, b0h);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                 : "r"(a0l), "r"(a1l), "r"(a0h), "r"(a1h), "r"(b0l), "r"(b0h));
    unsigned a2l, a2h, a3l, a3h, b1l, b1h;
    e4m3x4_to_f16x2_pair(a[2], a2l, a2h);
    e4m3x4_to_f16x2_pair(a[3], a3l, a3h);
    if constexpr (BF4) e2m1_shiftedx4_to_f16x2_pair(b1, b1l, b1h);
    else e4m3x4_to_f16x2_pair(b1, b1l, b1h);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                 : "r"(a2l), "r"(a3l), "r"(a2h), "r"(a3h), "r"(b1l), "r"(b1h));
    c[0] += t0 * (sa0 * sb0);
    c[1] += t1 * (sa0 * sb1);
    c[2] += t2 * (sa1 * sb0);
    c[3] += t3 * (sa1 * sb1);
#endif
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off,
                                   int block_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + block_tokens - 1) / block_tokens;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    float inv;
    const uint8_t sb = block_scale(amax, inv);

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids, *dst_tok;
    const float* dst_weights;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

// Column-major MXFP4 weights (Product::colmajor_w4): group cg of 32 columns is at cg * (w_rows * 17) - the w_rows
// rows' UE8M0 scales, then its 32 columns of w_rows / 2 bytes, byte ch * 32 + k of a column holding row ch * 64 + k's
// E2M1 code (low nibble) and row ch * 64 + 32 + k's (high). A stage's scales land via cp.async at bs + 8192 in the
// same [4 warp_n][4 KS][32 rows] layout as Sectors; its codes come through registers (a thread loads 16 bytes of the
// tile's 64 in columns m and m + 16 of one group) and cm_store writes them via a 2-step XOR butterfly transpose into a
// bank-conflict-free swizzled [4 KS][128 rows][16 B] tile, so the products match the row-major layout bit for bit.
struct CmRegs {
    uint4 a, b;
};
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w_src, int64_t w_rows, int kt, int rb) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * kB4Block, cstride = (size_t) w_rows / 2;
    const uint8_t* col = w_src + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + (size_t) rb * 64 + part * 16;
    r.a = ld_cg_u4(col + (size_t) m * cstride);
    r.b = ld_cg_u4(col + (size_t) (m + 16) * cstride);
}
// 2-step XOR butterfly 4x4 byte transpose across 4 lanes at stride 4 (m2 = 0..3 -> row ((m2 & 1) << 1) | (m2 >> 1)).
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, uint32_t sel1, uint32_t sel2) {
    const uint32_t a = __byte_perm(v, __shfl_xor_sync(0xffffffffu, v, 4), sel1);
    return __byte_perm(a, __shfl_xor_sync(0xffffffffu, a, 8), sel2);
}
// Bank-conflict-free swizzle for [4 KS][128 rows][16 B] code tile: XORs row bit 2 with bit 4 and col word bit 1 with row bit 6.
__device__ __forceinline__ int cm_row_off(int row, int col_w) {
    const int sw_row = row ^ (((row >> 4) & 1) << 2);
    const int sw_col = col_w ^ (((row >> 6) & 1) << 1);
    return (sw_row << 4) | (sw_col << 2);
}
// Every thread of the block takes part (warp shuffles), live warp or not.
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs) {
    const int t = threadIdx.x;
    const int gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3, part = t & 3;
    const int out_m2 = ((m2 & 1) << 1) | (m2 >> 1);
    const int row0 = (part >> 1) * 64 + (part & 1) * 16 + out_m2;
    const uint32_t sel1 = (m2 & 1) ? 0x3726u : 0x5140u;
    const uint32_t sel2 = (m2 & 2) ? 0x3276u : 0x5410u;
    uint8_t* gbs = bs + gi * 2048;
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        // a row's byte: column m's code low, column m + 16's high; four adjacent columns transposed into one word
        const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
        const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
        *reinterpret_cast<uint32_t*>(gbs + cm_row_off(row0 + 4 * w, mg)) = cm_xpose4(lo, sel1, sel2);
        *reinterpret_cast<uint32_t*>(gbs + cm_row_off(row0 + 32 + 4 * w, mg)) = cm_xpose4(hi, sel1, sel2);
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half, int64_t w_rows_all) {
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    uint8_t* as = smem + stage * AStage;
    uint8_t* bs = smem + NS * AStage + stage * BStage;
    const int n_rows = ntiles * Tile;
    static_assert((W4 ? kBT4 : kBT) * 8 % kThreads == 0);
#pragma unroll
    for (int j = 0; j < (W4 ? kBT4 : kBT) * 8 / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= n_rows * 8) break;
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + ACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (CM) {
        static_assert(W4 && !SWIGLU && kThreads == 256 && kBR == 128 && kBK == 128 && kB4Stage >= 8704);
        if (threadIdx.x < 32) {
            const int t = threadIdx.x;
            const int ks = (t >> 1) & 3;
            const int row_off = (t >> 3) * 32 + (t & 1) * 16;
            const size_t gbytes = (size_t) w_rows_all * kB4Block;
            cp_async16(bs + 8192 + 16 * t, w_src + (size_t) (kt * 4 + ks) * gbytes + (size_t) rb * kBR + row_off);
        }
        return;   // the codes come through registers (cm_load / cm_store)
    }
    if constexpr (Sectors) {
        static_assert(W4 && !SWIGLU && !GATHER && !CM);
        static_assert(kThreads == 256 && kBR == 128 && kBK == 128 && kB4Stage >= 8704);
        // Two 64-row tiles, four blocks each. Split the 64-byte source
        // lines into 32-row warp tiles. Lay out the two halves of each
        // quartet 128 bytes apart, keeping one word per bank and lane.
#pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) {
            const int tile = i >> 8, ks = (i >> 6) & 3;
            const uint8_t* src = w_src + (2 * rb + tile) * 139264 + (ks & 1) * 69632;
            const int b = 2 * kt + (ks >> 1);
            const int offset = tile * 4096 + (i & 2) * 1024 + 512 * ks
                             + (i & 32) * 4 + (i & 16) * 16 + (i & 12) * 8 + (i & 1) * 16;
            // Consecutive 16-byte stores alternate between two 32-row tiles.
            // Swap 64-byte halves for the second tile to cover all 32 banks.
            cp_async16(bs + (offset ^ ((i & 2) * 32)), src + 4096 + 1024 * b + 16 * (i & 63));
        }
        if (threadIdx.x < 32) {
            const int i = threadIdx.x, tile = i >> 3, ks = (i >> 1) & 3;
            const uint8_t* src = w_src + (2 * rb + (tile >> 1)) * 139264 + (ks & 1) * 69632;
            cp_async16(bs + 8192 + 16 * i, src + 64 * (2 * kt + (ks >> 1)) + 32 * (tile & 1) + 16 * (i & 1));
        }
        return;
    }
    // A 68- or 132-byte slice starts 0, 4, 8 or 12 bytes into a 16-byte segment.
    // Both ends of the whole matrix are aligned, so all segments stay inside it.
    constexpr int stride = W4 ? kB4RowStride : kBRowStride;
    constexpr int copies = stride / 16;
    for (int i = threadIdx.x; i < kBR * copies; i += kThreads) {
        const int row = i / copies, part = i - row * copies;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes +
                             (size_t) kt * (W4 ? kB4Row : kBlockBytes);
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * stride + part * 16, src_al + part * 16);
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false>
__global__ __launch_bounds__(kThreads, W4 ? 2 : 1) void gemm_kernel(const GemmArgs a) {
    static_assert(!CM || (W4 && !SWIGLU), "column-major weights: MXFP4, the plain product");
    constexpr int BT = W4 ? kBT4 : kBT;
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int BlockTiles = W4 ? kBlockTilesW4 : kBlockTiles;
    constexpr int MT = Tile / 16;
    static_assert(!W4 || (MT >= 1 && MT <= 3), "W4 LiveMT dispatch covers 1..3 16-token steps per tile");
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[BT];

    // Tasks are one 1D grid in expert-major order, row tile outer and token block inner: each row tile's
    // weight slice stays hot in L2 across an expert's token blocks.
    const int rt = a.row_tiles;
    const int key = (int) blockIdx.x;
    if (key >= a.blk_off[a.n] * rt) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] * rt <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int nb = a.blk_off[j + 1] - a.blk_off[j];
    const int local = key - a.blk_off[j] * rt;
    const int rb = local / nb;
    const int tp = local - rb * nb;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * BT;
    if (first >= cnt) return;
    const int ntiles = min(BlockTiles, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * Tile)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;


    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mt_live[mt] = true;
        if constexpr (W4) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;
    }
    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (CM || Sectors) ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    static_assert(NS == 2);
    float acc[MT][4][4] = {};
    const int64_t w_rows_all = (int64_t) a.row_tiles * kBR;
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, W4, CM, Sectors>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first,
                                                        a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half,
                                                        w_rows_all);
        cp_commit();
    }
    // Column-major weights: stage 0's codes into its tile now; stage kt + 1's loads are in flight across stage kt's MMAs
    // and written into the other tile after them (its last reads were before this stage's barrier, the next after the next).
    [[maybe_unused]] CmRegs cm;
    if constexpr (CM) {
        cm_load(cm, w_src, w_rows_all, 0, rb);
        cm_store(cm, smem + NS * AStage);
    }

    for (int kt = 0; kt < nkt; ++kt) {
        // The same barrier covers the copies into this stage and the last reads from the other one.
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            load_stage<GATHER, SWIGLU, W4, CM, Sectors>((kt + 1) % NS, kt + 1, smem, tok_s, ntiles, brow0, cnt, first,
                                                        a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half,
                                                        w_rows_all);
            cp_commit();
            if constexpr (CM) cm_load(cm, w_src, w_rows_all, kt + 1, rb);
        }

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * Tile + mt * 16 + sfa_row];

                unsigned sfb[4], sfb_mask[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    const int pad = (CM || Sectors) ? 0 : (int) ((b_base_mod16[r] + kt * (W4 ? kB4Row : kBlockBytes)) & 15u);
                    [[maybe_unused]] const uint8_t* p = bs + sr * (W4 ? kB4RowStride : kBRowStride) + pad;
                    if constexpr (Sectors) {
                        const uint8_t* scales = bs + 8192 + warp_n * 128 + (sr & 31);
                        bp[r] = bs + warp_n * 2048 + 32 * (tig ^ ((warp_n & 1) * 2)) + 4 * group;
                        const unsigned v = scales[32 * tig];
                        sfb[r] = v == 255u ? 0u : v;
                        sfb_mask[r] = v == 255u ? 0u : 0x3C3C3C3Cu;
                    } else if constexpr (CM) {   // swizzled [4 KS][128 rows][16 B] codes + Sectors-layout scales at bs + 8192
                        const uint8_t* scales = bs + 8192 + warp_n * 128 + (sr & 31);
                        bp[r] = bs + cm_row_off(sr, tig);
                        const unsigned v = scales[32 * tig];
                        sfb[r] = v == 255u ? 0u : v;
                        sfb_mask[r] = v == 255u ? 0u : 0x3C3C3C3Cu;
                    } else if constexpr (W4) {   // one raw block's scale per lane
                        bp[r] = p;
                        const unsigned v = p[tig * kB4Block];
                        sfb[r] = v == 255u ? 0u : v;
                        sfb_mask[r] = v == 255u ? 0u : 0x3C3C3C3Cu;
                    } else {
                        bp[r] = p + 4;
                        const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                        const unsigned ok = ~__vcmpeq4(v, 0xffffffffu);
                        sfb[r] = v & ok;
                        sfb_mask[r] = ok;
                    }
                }

                auto step = [&]<int KS>() {
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa(warp_m * Tile + mt * 16 + a_row, KS * 32 + a_col)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned b0, b1;
                        if constexpr (Sectors) {
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + 512 * KS);
                            const int perm = r & 1 ? 0x7632 : 0x5410;
                            const uint32_t x = __byte_perm(w[0], w[32], perm);
                            const uint32_t y = __byte_perm(w[64], w[96], perm);
                            const unsigned shift = r < 2 ? 0 : 4;
                            const unsigned mask = __shfl_sync(0xffffffffu, sfb_mask[r], (int) ((threadIdx.x & 28u) | (unsigned) KS));
                            b0 = ((x >> shift) << 2) & mask;
                            b1 = ((y >> shift) << 2) & mask;
                        } else if constexpr (CM) {   // bytes 4t..4t+3 of block KS's pairs, swizzled per KS plane
                            const uint32_t x = *reinterpret_cast<const uint32_t*>(bp[r] + KS * 2048);
                            const unsigned mask = __shfl_sync(0xffffffffu, sfb_mask[r], (int) ((threadIdx.x & 28u) | (unsigned) KS));
                            b0 = (x << 2) & mask;
                            b1 = (x >> 2) & mask;
                        } else if constexpr (W4) {   // bytes 4t..4t+3 of block KS's pairs (from a 4-byte-aligned row: funnel two words)
                            constexpr int kOff = (KS * kB4Block + 1) & 3;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                            const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                            const unsigned mask = __shfl_sync(0xffffffffu, sfb_mask[r], (int) ((threadIdx.x & 28u) | (unsigned) KS));
                            b0 = (x << 2) & mask;   // E2M1 codes where the MMA reads them: bits 5..2
                            b1 = (x >> 2) & mask;
                        } else {
                            const uint8_t* q = bp[r] + KS * 32;
                            const unsigned mask = (unsigned) ((int) (sfb_mask[r] << (24 - 8 * KS)) >> 31);
                            b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig) & mask;
                            b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig) & mask;
                        }
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_mxfp8<KS, W4>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                    }
#else
                    if constexpr (W4) {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            constexpr int kOff = (KS * kB4Block + 1) & 3;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                            const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                            const unsigned b0 = (x & 0x0F0F0F0Fu) << 2;
                            const unsigned b1 = (x >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                            for (int mt = 0; mt < LiveMT; ++mt)
                                mma_mxfp8<KS, true>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                        }
                    } else {
                        float sa0[LiveMT], sa1[LiveMT];
                        unsigned a0l[LiveMT], a0h[LiveMT], a1l[LiveMT], a1h[LiveMT];
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt) {
                            const unsigned sfa0_w = __shfl_sync(0xffffffffu, sfa[mt], (group << 2) | 0);
                            const unsigned sfa1_w = __shfl_sync(0xffffffffu, sfa[mt], (group << 2) | 1);
                            sa0[mt] = ue8m0_scale_f32((sfa0_w >> (8 * KS)) & 0xFFu);
                            sa1[mt] = ue8m0_scale_f32((sfa1_w >> (8 * KS)) & 0xFFu);
                            e4m3x4_to_f16x2_pair(af[mt][0], a0l[mt], a0h[mt]);
                            e4m3x4_to_f16x2_pair(af[mt][1], a1l[mt], a1h[mt]);
                        }
                        float t[LiveMT][4][4];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* q = bp[r] + KS * 32;
                            const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                            unsigned b0l, b0h;
                            e4m3x4_to_f16x2_pair(b0, b0l, b0h);
#pragma unroll
                            for (int mt = 0; mt < LiveMT; ++mt) {
                                t[mt][r][0] = 0.0f; t[mt][r][1] = 0.0f; t[mt][r][2] = 0.0f; t[mt][r][3] = 0.0f;
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                             : "+f"(t[mt][r][0]), "+f"(t[mt][r][1]), "+f"(t[mt][r][2]), "+f"(t[mt][r][3])
                                             : "r"(a0l[mt]), "r"(a1l[mt]), "r"(a0h[mt]), "r"(a1h[mt]), "r"(b0l), "r"(b0h));
                            }
                        }
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt) {
                            e4m3x4_to_f16x2_pair(af[mt][2], a0l[mt], a0h[mt]);
                            e4m3x4_to_f16x2_pair(af[mt][3], a1l[mt], a1h[mt]);
                        }
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* q = bp[r] + KS * 32;
                            const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
                            unsigned b1l, b1h;
                            e4m3x4_to_f16x2_pair(b1, b1l, b1h);
                            const unsigned sfb0_w = __shfl_sync(0xffffffffu, sfb[r], (tig << 3));
                            const unsigned sfb1_w = __shfl_sync(0xffffffffu, sfb[r], (tig << 3) | 4);
                            const float sb0 = ue8m0_scale_f32((sfb0_w >> (8 * KS)) & 0xFFu);
                            const float sb1 = ue8m0_scale_f32((sfb1_w >> (8 * KS)) & 0xFFu);
#pragma unroll
                            for (int mt = 0; mt < LiveMT; ++mt) {
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                             : "+f"(t[mt][r][0]), "+f"(t[mt][r][1]), "+f"(t[mt][r][2]), "+f"(t[mt][r][3])
                                             : "r"(a0l[mt]), "r"(a1l[mt]), "r"(a0h[mt]), "r"(a1h[mt]), "r"(b1l), "r"(b1h));
                                acc[mt][r][0] += t[mt][r][0] * (sa0[mt] * sb0);
                                acc[mt][r][1] += t[mt][r][1] * (sa0[mt] * sb1);
                                acc[mt][r][2] += t[mt][r][2] * (sa1[mt] * sb0);
                                acc[mt][r][3] += t[mt][r][3] * (sa1[mt] * sb1);
                            }
                        }
                    }
#endif
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            if constexpr (W4) {
                if constexpr (MT == 1) compute.template operator()<1>();
                else if constexpr (MT == 2) {
                    if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                } else {
                    if (mt_live[2]) compute.template operator()<MT>();
                    else if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                }
            } else {
                compute.template operator()<MT>();
            }
        }
        if constexpr (CM) {
            if (kt + 1 < nkt) cm_store(cm, smem + NS * AStage + ((kt + 1) % NS) * BStage);
        }
    }

    if (!live) return;

    const int base_m = warp_m * Tile + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes transposed across the 4-lane group into one
        // coalesced 8B (uint2) store per lane (matching mx8_dense's RELU2 epilogue bit for bit).
        const float cap = a.relu2_cap;
        const bool cap16 = (cap == 16.0f);
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
        const bool aligned8 = (reinterpret_cast<uintptr_t>(a.mx_codes) & 7u) == 0u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float x = acc[mt][r][2 * h + e];
                        const float c = fmaxf(cap * fast_tanh(cap16 ? (x * 0.0625f) : (x / cap)), 0.0f);
                        const float sq = c * c;
                        v[2 * r + e] = sq;
                        amax = fmaxf(amax, sq);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float inv;
                const uint8_t sb = block_scale(amax, inv);
                unsigned pp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    pp[r] = (unsigned) (uint16_t) __nv_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                // Transpose 4 lanes x 4 uint16_t pairs -> 1 coalesced 8B (uint2) store per lane (32B sector).
                const unsigned odd_q = (unsigned) (tig & 1);
                const unsigned y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                const unsigned r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                const unsigned y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                const unsigned r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                const bool hi_q = (tig & 2) != 0;
                const unsigned got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                const uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                if (!row_live) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* blk_ptr = a.mx_codes + out_row * F + rb * kBR + warp_n * 32;
                if (aligned8) {
                    *reinterpret_cast<uint2*>(blk_ptr + tig * 8) = packed;
                } else {
                    uint8_t* row = blk_ptr + 2 * tig;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        row[r * 8] = (uint8_t) (pp[r] & 0xffu);
                        row[r * 8 + 1] = (uint8_t) ((pp[r] >> 8) & 0xffu);
                    }
                }
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else if (a.dst_weights) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t tok = (int64_t) a.dst_tok[brow0 + lr];
                const int64_t wi = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const float wt = a.dst_weights[wi];
                float* dst_r = a.dst + tok * a.ld_dst;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    atomicAdd(dst_r + col + 0, acc[mt][r][2 * h] * wt);
                    atomicAdd(dst_r + col + 1, acc[mt][r][2 * h + 1] * wt);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

static void plan_blocks_for(const int32_t* bounds, int n, int32_t* blk_off, void* stream, const char* name,
                            int block_tokens) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: %s n=%d", name, n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, block_tokens);
    ck(name);
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks", kBT);
}

void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks_w4", kBT4);
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}


namespace {

__device__ __forceinline__ uint32_t e4m3_to_f16_safe_u16(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t v = b & 0x7Fu;
    const uint32_t norm = (v << 7) + 0x2000u;
    const uint32_t sub = (__byte_perm(0x1E1C1800u, 0x23222120u, v & 7u) & 0xFFu) << 8;
    return (v == 0x7Fu) ? 0u : (s | ((v < 8u) ? sub : norm));
}

__device__ __forceinline__ __nv_bfloat162 e4m3x2_scale_to_bf162(uint16_t pair, float sc) {
    const uint32_t h_bits = e4m3_to_f16_safe_u16(pair & 0xffu) | (e4m3_to_f16_safe_u16(pair >> 8) << 16);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h_bits));
    return __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
}

__global__ void f32_grouped_to_bf16_kernel(const float* __restrict__ src, int64_t rows, int64_t cols, int64_t ld_src,
                                           int g0, int ng, __nv_bfloat16* __restrict__ dst) {
    // Coalesced linear read of [rows][ng * cols] slice starting at column g0 * cols, writing group-major [ng][rows][cols].
    const int64_t r = (int64_t) blockIdx.y;
    const int64_t total4 = ((int64_t) ng * cols) >> 2;
    const int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || idx4 >= total4) return;
    const int64_t col_off = idx4 << 2;
    const int64_t g = col_off / cols;
    const int64_t c = col_off - g * cols;
    const float4 v = *reinterpret_cast<const float4*>(src + r * ld_src + (int64_t) g0 * cols + col_off);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out_w;
    out_w.x = *reinterpret_cast<const unsigned*>(&b01);
    out_w.y = *reinterpret_cast<const unsigned*>(&b23);
    *reinterpret_cast<uint2*>(dst + (g * rows + r) * cols + c) = out_w;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, int64_t rows, int64_t cols, int64_t ld_src,
                                   __nv_bfloat16* __restrict__ dst) {
    const int64_t r = (int64_t) blockIdx.y;
    const int64_t col4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (r >= rows || col4 >= cols) return;
    const float4 v = *reinterpret_cast<const float4*>(src + r * ld_src + col4);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out_w;
    out_w.x = *reinterpret_cast<const unsigned*>(&b01);
    out_w.y = *reinterpret_cast<const unsigned*>(&b23);
    *reinterpret_cast<uint2*>(dst + r * cols + col4) = out_w;
}

__global__ void swiglu_clamped_to_bf16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                              int64_t rows, int64_t cols, float limit,
                                              __nv_bfloat16* __restrict__ dst) {
    const int64_t r = (int64_t) blockIdx.y;
    const int64_t col4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (r >= rows || col4 >= cols) return;
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? cols : 2 * cols) + col4);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * cols + col4)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * cols + cols + col4);
    auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(h(gv.x, uv.x), h(gv.y, uv.y));
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(h(gv.z, uv.z), h(gv.w, uv.w));
    uint2 out_w;
    out_w.x = *reinterpret_cast<const unsigned*>(&b01);
    out_w.y = *reinterpret_cast<const unsigned*>(&b23);
    *reinterpret_cast<uint2*>(dst + r * cols + col4) = out_w;
}

__device__ __forceinline__ float ue8m0_valid_scale_f32(uint8_t u) {
    return (u == 0u || u == 255u) ? 0.0f : __uint_as_float((unsigned) u << 23);
}

// Dequantizes [N_cur x w_cols] block_mxfp8 weight rows starting at row n0 into BF16 [N_cur x w_cols].
// Each block_mxfp8 holds 4 UE8M0 scales + 128 E4M3 codes (132 bytes). E4M3 * UE8M0 fits losslessly in BF16.
__global__ void dequant_mxfp8_w_bf16_kernel(const uint8_t* __restrict__ w_src, int64_t n0, int64_t N_cur,
                                            int64_t w_cols, __nv_bfloat16* __restrict__ dst) {
    const int64_t row = (int64_t) blockIdx.y;
    const int64_t g = (int64_t) blockIdx.x * (blockDim.x >> 5) + (int64_t) (threadIdx.x >> 5);
    const int64_t gpr = w_cols >> 7;
    if (row >= N_cur || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const size_t row_bytes = (size_t) gpr * kBlockBytes;
    const uint8_t* blk = w_src + (size_t) (n0 + row) * row_bytes + (size_t) g * kBlockBytes;
    const uint8_t u = blk[lane >> 3];
    const float sc = ue8m0_valid_scale_f32(u);
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(blk + 4 + (lane << 2));
    const __nv_bfloat162 b01 = e4m3x2_scale_to_bf162((uint16_t) (packed & 0xffffu), sc);
    const __nv_bfloat162 b23 = e4m3x2_scale_to_bf162((uint16_t) (packed >> 16), sc);
    uint2 out_w;
    out_w.x = *reinterpret_cast<const unsigned*>(&b01);
    out_w.y = *reinterpret_cast<const unsigned*>(&b23);
    *reinterpret_cast<uint2*>(dst + row * w_cols + (g << 7) + (lane << 2)) = out_w;
}

// Dequantizes [M_cur x w_cols] MXFP8 activation planes (rows [b0 + m0, b0 + m0 + M_cur), optionally via ids) to BF16.
__global__ void dequant_mxfp8_a_bf16_kernel(const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
                                            const int32_t* __restrict__ ids, int64_t row_base, int64_t M_cur,
                                            int64_t w_cols, __nv_bfloat16* __restrict__ dst) {
    const int64_t m = (int64_t) blockIdx.y;
    const int64_t g = (int64_t) blockIdx.x * (blockDim.x >> 5) + (int64_t) (threadIdx.x >> 5);
    const int64_t gpr = w_cols >> 7;
    if (m >= M_cur || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int64_t src_row = ids ? (int64_t) ids[row_base + m] : (row_base + m);
    const uint8_t u = a_scales[src_row * (w_cols >> 5) + (g << 2) + (lane >> 3)];
    const float sc = ue8m0_valid_scale_f32(u);
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(a_codes + src_row * w_cols + (g << 7) + (lane << 2));
    const __nv_bfloat162 b01 = e4m3x2_scale_to_bf162((uint16_t) (packed & 0xffffu), sc);
    const __nv_bfloat162 b23 = e4m3x2_scale_to_bf162((uint16_t) (packed >> 16), sc);
    uint2 out_w;
    out_w.x = *reinterpret_cast<const unsigned*>(&b01);
    out_w.y = *reinterpret_cast<const unsigned*>(&b23);
    *reinterpret_cast<uint2*>(dst + m * w_cols + (g << 7) + (lane << 2)) = out_w;
}

// Scatters [M_cur x N_cur] FP32 rows from C_tmp to dst[dst_ids[row_base + m] * ld_dst + n0].
__global__ void scatter_f32_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ dst_ids,
                                        int64_t row_base, int64_t M_cur, int64_t N_cur, int64_t n0,
                                        float* __restrict__ dst, int64_t ld_dst) {
    const int64_t m = (int64_t) blockIdx.y;
    const int64_t col4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (m >= M_cur || col4 >= N_cur) return;
    const int64_t drow = (int64_t) dst_ids[row_base + m];
    *reinterpret_cast<float4*>(dst + drow * ld_dst + n0 + col4) =
        *reinterpret_cast<const float4*>(src + m * N_cur + col4);
}

struct Sm86Mxfp8BlasCtx {
    std::mutex mu;
    cublasHandle_t h = nullptr;
    void* blas_ws = nullptr;
    __nv_bfloat16* w_buf = nullptr;
    __nv_bfloat16* a_buf = nullptr;
    float* c_buf = nullptr;
    size_t w_cap_elems = 0;
    size_t a_cap_elems = 0;
    size_t c_cap_elems = 0;
    bool failed = false;

    bool init() {
        if (failed) return false;
        if (h) return true;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            failed = true;
            return false;
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
        constexpr size_t kWs = 4u << 20;
        if (cudaMalloc(&blas_ws, kWs) == cudaSuccess) {
            cublasSetWorkspace(h, blas_ws, kWs);
        } else {
            cudaGetLastError();
            blas_ws = nullptr;
        }
        // Try 32 MiB W + 32 MiB A + 16 MiB C = 80 MiB (fits 4x wo_a groups for StridedBatched); fall back if tight.
        const size_t tries[3][3] = {
            {16u << 20, 16u << 20, 4u << 20},
            {8u << 20, 6u << 20, 2u << 20},
            {4u << 20, 3u << 20, 1u << 20},
        };
        for (int t = 0; t < 3; ++t) {
            if (cudaMalloc(&w_buf, tries[t][0] * sizeof(__nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&a_buf, tries[t][1] * sizeof(__nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&c_buf, tries[t][2] * sizeof(float)) == cudaSuccess) {
                w_cap_elems = tries[t][0];
                a_cap_elems = tries[t][1];
                c_cap_elems = tries[t][2];
                return true;
            }
            cudaGetLastError();
            if (w_buf) { cudaFree(w_buf); w_buf = nullptr; }
            if (a_buf) { cudaFree(a_buf); a_buf = nullptr; }
            if (c_buf) { cudaFree(c_buf); c_buf = nullptr; }
        }
        failed = true;
        return false;
    }
};

Sm86Mxfp8BlasCtx g_sm86_blas[64];

bool sm86_mxfp8_cublas_enabled(int dev) {
    static const bool env_on = []() {
        const char* e = std::getenv("BASALT_MXFP8_CUBLAS");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!env_on || dev < 0 || dev >= 64) return false;
    static std::atomic<int> cc_cache[64];
    int cc = cc_cache[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) cc = maj;
        else cc = 10;
        cc_cache[dev].store(cc, std::memory_order_release);
    }
    return cc < 10;
}

bool try_run_sm86_cublas(const Product& p, int dev, cudaStream_t s) {
    if (!sm86_mxfp8_cublas_enabled(dev)) return false;
    if (p.w_mxfp4 || p.swiglu || p.relu2_act || p.dst_weights || p.dst_f16 || !p.dst || p.n > 32) return false;
    if ((p.w_rows & 3) != 0) return false;

    auto& ctx = g_sm86_blas[dev];
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.init()) return false;

    int32_t h_bounds[33];
    unsigned long long h_blobs[32];
    if (cudaMemcpyAsync(h_bounds, p.bounds, (size_t) (p.n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, s) !=
        cudaSuccess) return false;
    if (p.blobs) {
        if (cudaMemcpyAsync(h_blobs, p.blobs, (size_t) p.n * sizeof(unsigned long long), cudaMemcpyDeviceToHost, s) !=
            cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;

    const int64_t K = p.w_cols;
    const int64_t N_all = p.w_rows;
    const uint8_t* a_codes = static_cast<const uint8_t*>(p.act);
    const uint8_t* a_scales = a_codes + scale_off(p.act_rows, K);
    const int64_t gpr = K >> 7;
    const int deq_threads = gpr <= 32 ? (int) (gpr * 32) : 256;
    const unsigned deq_bx = (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8);

    const int64_t max_N_w = std::max<int64_t>(4, ((int64_t) (ctx.w_cap_elems / (size_t) K)) & ~3ll);
    const int64_t max_M_a = std::max<int64_t>(1, (int64_t) (ctx.a_cap_elems / (size_t) K));
    if (max_N_w < 4 || max_M_a < 1) return false;

    cublasSetStream(ctx.h, s);
    const float one = 1.0f, zero = 0.0f;

    for (int e = 0; e < p.n; ++e) {
        const int64_t b0 = h_bounds[e];
        const int64_t cnt = h_bounds[e + 1] - b0;
        if (cnt <= 0) continue;
        const uint8_t* w_src = (p.blobs ? reinterpret_cast<const uint8_t*>((uintptr_t) h_blobs[e])
                                        : (p.base + (size_t) e * p.stride)) + p.w_off;

        const int64_t M_step = std::min(cnt, max_M_a);
        const bool n_outer = (cnt > M_step) && (N_all > max_N_w || (p.dst_ids != nullptr));
        if (n_outer) {
            // Dequantize each weight strip ONCE across all M slices instead of repeating per M slice.
            int64_t N_step = std::min(N_all, max_N_w);
            if (p.dst_ids) {
                const int64_t max_N_c = ((int64_t) (ctx.c_cap_elems / (size_t) M_step)) & ~3ll;
                if (max_N_c >= 64) N_step = std::min(N_step, max_N_c);
            }
            for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
                const int64_t N_cur = std::min(N_step, N_all - n0);
                const dim3 grid_w(deq_bx, (unsigned) N_cur);
                dequant_mxfp8_w_bf16_kernel<<<grid_w, deq_threads, 0, s>>>(
                    w_src, n0, N_cur, K, ctx.w_buf);
                int64_t m_inc = M_step;
                if (p.dst_ids) {
                    const int64_t max_M_c = std::max<int64_t>(1, (int64_t) (ctx.c_cap_elems / (size_t) N_cur));
                    m_inc = std::min(m_inc, max_M_c);
                }
                for (int64_t m0 = 0; m0 < cnt; m0 += m_inc) {
                    const int64_t M_cur = std::min(m_inc, cnt - m0);
                    const dim3 grid_a(deq_bx, (unsigned) M_cur);
                    dequant_mxfp8_a_bf16_kernel<<<grid_a, deq_threads, 0, s>>>(
                        a_codes, a_scales, p.ids, b0 + m0, M_cur, K, ctx.a_buf);
                    float* y_ptr = p.dst_ids ? ctx.c_buf : (p.dst + (b0 + m0) * p.ld_dst + n0);
                    const int ldy = p.dst_ids ? (int) N_cur : (int) p.ld_dst;
                    const cublasStatus_t st = cublasGemmEx(
                        ctx.h, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) N_cur, (int) M_cur, (int) K,
                        &one,
                        ctx.w_buf, CUDA_R_16BF, (int) K,
                        ctx.a_buf, CUDA_R_16BF, (int) K,
                        &zero,
                        y_ptr, CUDA_R_32F, ldy,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        basalt::log::error("basalt", "prefill mxfp8: sm86 cublasGemmEx failed (%d)", (int) st);
                        std::exit(1);
                    }
                    if (p.dst_ids) {
                        const int64_t n4 = N_cur >> 2;
                        const dim3 grid_s((unsigned) ((n4 + 255) / 256), (unsigned) M_cur);
                        scatter_f32_rows_kernel<<<grid_s, 256, 0, s>>>(
                            ctx.c_buf, p.dst_ids, b0 + m0, M_cur, N_cur, n0, p.dst, p.ld_dst);
                    }
                }
            }
        } else {
            for (int64_t m0 = 0; m0 < cnt; m0 += M_step) {
                const int64_t M_cur = std::min(M_step, cnt - m0);
                const dim3 grid_a(deq_bx, (unsigned) M_cur);
                dequant_mxfp8_a_bf16_kernel<<<grid_a, deq_threads, 0, s>>>(
                    a_codes, a_scales, p.ids, b0 + m0, M_cur, K, ctx.a_buf);

                int64_t N_step = std::min(N_all, max_N_w);
                if (p.dst_ids) {
                    const int64_t max_N_c = ((int64_t) (ctx.c_cap_elems / (size_t) M_cur)) & ~3ll;
                    if (max_N_c < 4) return false;
                    N_step = std::min(N_step, max_N_c);
                }
                for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
                    const int64_t N_cur = std::min(N_step, N_all - n0);
                    const dim3 grid_w(deq_bx, (unsigned) N_cur);
                    dequant_mxfp8_w_bf16_kernel<<<grid_w, deq_threads, 0, s>>>(
                        w_src, n0, N_cur, K, ctx.w_buf);

                    float* y_ptr = p.dst_ids ? ctx.c_buf : (p.dst + (b0 + m0) * p.ld_dst + n0);
                    const int ldy = p.dst_ids ? (int) N_cur : (int) p.ld_dst;
                    const cublasStatus_t st = cublasGemmEx(
                        ctx.h, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) N_cur, (int) M_cur, (int) K,
                        &one,
                        ctx.w_buf, CUDA_R_16BF, (int) K,
                        ctx.a_buf, CUDA_R_16BF, (int) K,
                        &zero,
                        y_ptr, CUDA_R_32F, ldy,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        basalt::log::error("basalt", "prefill mxfp8: sm86 cublasGemmEx failed (%d)", (int) st);
                        std::exit(1);
                    }
                    if (p.dst_ids) {
                        const int64_t n4 = N_cur >> 2;
                        const dim3 grid_s((unsigned) ((n4 + 255) / 256), (unsigned) M_cur);
                        scatter_f32_rows_kernel<<<grid_s, 256, 0, s>>>(
                            ctx.c_buf, p.dst_ids, b0 + m0, M_cur, N_cur, n0, p.dst, p.ld_dst);
                    }
                }
            }
        }
    }
    ck("sm86_cublas");
    return true;
}

}  // namespace

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.down_sectors && (p.colmajor_w4 || !p.w_mxfp4 || p.swiglu || p.ids || p.relu2_act ||
                           p.w_rows != 768 || p.w_cols != 4096)) {
        basalt::log::error("basalt", "prefill mxfp8: bad resident MXFP4 down product");
        std::exit(1);
    }
    if (p.w_rows <= 0 || p.w_cols <= 0 || p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    int dev = 0;
    cudaGetDevice(&dev);
    if (try_run_sm86_cublas(p, dev, (cudaStream_t) stream)) return;
    static std::atomic<bool> raised[64];
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        if (cudaFuncSetAttribute(gemm_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst_tok = p.dst_tok;
    a.dst_weights = p.dst_weights;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.row_tiles = (int) (p.w_rows / kBR);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.dst_weights && (!p.dst_tok || p.swiglu || p.relu2_act || p.dst_f16 || !p.dst)) {
        basalt::log::error("basalt", "prefill mxfp8: weighted scatter-add takes plain FP32 dst + dst_tok");
        std::exit(1);
    }
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + scale_off(p.relu2_rows, p.w_rows);
        a.relu2_cap = p.relu2_cap;
    }
    const dim3 grid((unsigned) (p.blocks * (int64_t) a.row_tiles));
    cudaStream_t s = (cudaStream_t) stream;
    if (p.colmajor_w4 && !p.w_mxfp4) {
        basalt::log::error("basalt", "prefill mxfp8: column-major weights take MXFP4 blocks");
        std::exit(1);
    }
    if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        // The column-major and sector layouts load weights 16 bytes at a time.
        if ((p.colmajor_w4 || p.down_sectors) &&
            (p.w_off % 16 != 0 || (!p.blobs && (p.stride % 16 != 0 || reinterpret_cast<uintptr_t>(p.base) % 16 != 0)))) {
            basalt::log::error("basalt", "prefill mxfp8: packed MXFP4 weights take 16-byte aligned matrices");
            std::exit(1);
        }
        if (p.down_sectors) {
            gemm_kernel<false, false, true, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.colmajor_w4) {
            if (p.ids) gemm_kernel<true, false, true, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
            else       gemm_kernel<false, false, true, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.ids) {
            gemm_kernel<true, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        } else {
            gemm_kernel<false, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        }
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}


bool dense_f32_sm86(const uint8_t* w_mxfp8, int64_t w_rows, int64_t w_cols, const float* x_f32, int64_t rows,
                    int64_t ld_x, float* dst, int64_t ld_dst, void* stream) {
    if (rows <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!sm86_mxfp8_cublas_enabled(dev)) return false;
    if ((w_rows & 3) != 0 || (w_cols & 127) != 0 || (ld_x & 3) != 0) return false;

    auto& ctx = g_sm86_blas[dev];
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.init()) return false;

    const int64_t K = w_cols;
    const int64_t N_all = w_rows;
    const int64_t gpr = K >> 7;
    const int deq_threads = gpr <= 32 ? (int) (gpr * 32) : 256;
    const unsigned deq_bx = (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8);
    const unsigned cast_bx = (unsigned) (((K >> 2) + 255) / 256);

    const int64_t max_N_w = std::max<int64_t>(4, ((int64_t) (ctx.w_cap_elems / (size_t) K)) & ~3ll);
    const int64_t max_M_a = std::max<int64_t>(1, (int64_t) (ctx.a_cap_elems / (size_t) K));
    if (max_N_w < 4 || max_M_a < 1) return false;

    const cudaStream_t s = (cudaStream_t) stream;
    cublasSetStream(ctx.h, s);
    const float one = 1.0f, zero = 0.0f;

    const int64_t M_step = std::min(rows, max_M_a);
    const int64_t N_step = std::min(N_all, max_N_w);
    if (rows > M_step && N_all > N_step) {
        for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
            const int64_t N_cur = std::min(N_step, N_all - n0);
            dequant_mxfp8_w_bf16_kernel<<<dim3(deq_bx, (unsigned) N_cur), deq_threads, 0, s>>>(
                w_mxfp8, n0, N_cur, K, ctx.w_buf);
            for (int64_t m0 = 0; m0 < rows; m0 += M_step) {
                const int64_t M_cur = std::min(M_step, rows - m0);
                f32_to_bf16_kernel<<<dim3(cast_bx, (unsigned) M_cur), 256, 0, s>>>(
                    x_f32 + m0 * ld_x, M_cur, K, ld_x, ctx.a_buf);
                const cublasStatus_t st = cublasGemmEx(
                    ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N_cur, (int) M_cur, (int) K, &one,
                    ctx.w_buf, CUDA_R_16BF, (int) K, ctx.a_buf, CUDA_R_16BF, (int) K, &zero,
                    dst + m0 * ld_dst + n0, CUDA_R_32F, (int) ld_dst,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    basalt::log::error("basalt", "prefill mxfp8: sm86 dense cublasGemmEx failed (%d)", (int) st);
                    std::exit(1);
                }
            }
        }
    } else {
        for (int64_t m0 = 0; m0 < rows; m0 += M_step) {
            const int64_t M_cur = std::min(M_step, rows - m0);
            f32_to_bf16_kernel<<<dim3(cast_bx, (unsigned) M_cur), 256, 0, s>>>(
                x_f32 + m0 * ld_x, M_cur, K, ld_x, ctx.a_buf);
            for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
                const int64_t N_cur = std::min(N_step, N_all - n0);
                dequant_mxfp8_w_bf16_kernel<<<dim3(deq_bx, (unsigned) N_cur), deq_threads, 0, s>>>(
                    w_mxfp8, n0, N_cur, K, ctx.w_buf);
                const cublasStatus_t st = cublasGemmEx(
                    ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N_cur, (int) M_cur, (int) K, &one,
                    ctx.w_buf, CUDA_R_16BF, (int) K, ctx.a_buf, CUDA_R_16BF, (int) K, &zero,
                    dst + m0 * ld_dst + n0, CUDA_R_32F, (int) ld_dst,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    basalt::log::error("basalt", "prefill mxfp8: sm86 dense cublasGemmEx failed (%d)", (int) st);
                    std::exit(1);
                }
            }
        }
    }
    ck("dense_f32_sm86");
    return true;
}

bool dense_pair_f32_sm86(const uint8_t* w1, int64_t w1_rows, float* dst1, int64_t ld1,
                         const uint8_t* w2, int64_t w2_rows, float* dst2, int64_t ld2,
                         int64_t w_cols, const float* x_f32, int64_t rows, int64_t ld_x, void* stream) {
    if (rows <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!sm86_mxfp8_cublas_enabled(dev)) return false;
    if ((w1_rows & 3) != 0 || (w2_rows & 3) != 0 || (w_cols & 127) != 0 || (ld_x & 3) != 0) return false;

    auto& ctx = g_sm86_blas[dev];
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.init()) return false;

    const int64_t K = w_cols;
    const int64_t gpr = K >> 7;
    const int deq_threads = gpr <= 32 ? (int) (gpr * 32) : 256;
    const unsigned deq_bx = (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8);
    const unsigned cast_bx = (unsigned) (((K >> 2) + 255) / 256);
    const int64_t max_N_w = std::max<int64_t>(4, ((int64_t) (ctx.w_cap_elems / (size_t) K)) & ~3ll);
    const int64_t max_M_a = std::max<int64_t>(1, (int64_t) (ctx.a_cap_elems / (size_t) K));
    if (max_N_w < 4 || max_M_a < 1) return false;

    const cudaStream_t s = (cudaStream_t) stream;
    cublasSetStream(ctx.h, s);
    const float one = 1.0f, zero = 0.0f;
    const int64_t M_step = std::min(rows, max_M_a);

    auto run_one_m = [&](const uint8_t* w_src, int64_t N_all, float* dst, int64_t ld_dst, int64_t m0, int64_t M_cur) {
        const int64_t N_step = std::min(N_all, max_N_w);
        for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
            const int64_t N_cur = std::min(N_step, N_all - n0);
            dequant_mxfp8_w_bf16_kernel<<<dim3(deq_bx, (unsigned) N_cur), deq_threads, 0, s>>>(
                w_src, n0, N_cur, K, ctx.w_buf);
            const cublasStatus_t st = cublasGemmEx(
                ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N_cur, (int) M_cur, (int) K, &one,
                ctx.w_buf, CUDA_R_16BF, (int) K, ctx.a_buf, CUDA_R_16BF, (int) K, &zero,
                dst + m0 * ld_dst + n0, CUDA_R_32F, (int) ld_dst,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "prefill mxfp8: sm86 dense_pair cublasGemmEx failed (%d)", (int) st);
                std::exit(1);
            }
        }
    };

    for (int64_t m0 = 0; m0 < rows; m0 += M_step) {
        const int64_t M_cur = std::min(M_step, rows - m0);
        f32_to_bf16_kernel<<<dim3(cast_bx, (unsigned) M_cur), 256, 0, s>>>(
            x_f32 + m0 * ld_x, M_cur, K, ld_x, ctx.a_buf);
        run_one_m(w1, w1_rows, dst1, ld1, m0, M_cur);
        run_one_m(w2, w2_rows, dst2, ld2, m0, M_cur);
    }
    ck("dense_pair_f32_sm86");
    return true;
}

bool grouped_strided_f32_sm86(const uint8_t* w_base, size_t w_stride, int n_groups, int64_t w_rows, int64_t w_cols,
                              const float* x_f32, int64_t rows, float* dst, int64_t ld_dst, void* stream) {
    if (rows <= 0 || n_groups <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!sm86_mxfp8_cublas_enabled(dev)) return false;
    if ((w_rows & 3) != 0 || (w_cols & 127) != 0) return false;

    auto& ctx = g_sm86_blas[dev];
    std::unique_lock<std::mutex> lk(ctx.mu);
    if (!ctx.init()) return false;

    const int64_t K = w_cols;
    const int64_t N = w_rows;
    const int64_t ld_x = (int64_t) n_groups * K;
    const size_t w_elems_per_g = (size_t) N * (size_t) K;
    const size_t a_elems_per_g = (size_t) rows * (size_t) K;
    const int batch_g = (int) std::min<size_t>({(size_t) n_groups,
                                                w_elems_per_g ? (ctx.w_cap_elems / w_elems_per_g) : 0u,
                                                a_elems_per_g ? (ctx.a_cap_elems / a_elems_per_g) : 0u});
    if (batch_g >= 2) {
        const int64_t gpr = K >> 7;
        const int deq_threads = gpr <= 32 ? (int) (gpr * 32) : 256;
        const unsigned deq_bx = (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8);
        const cudaStream_t s = (cudaStream_t) stream;
        cublasSetStream(ctx.h, s);
        const float one = 1.0f, zero = 0.0f;

        for (int g0 = 0; g0 < n_groups; g0 += batch_g) {
            const int ng = std::min(batch_g, n_groups - g0);
            const unsigned bx = (unsigned) ((((int64_t) ng * K >> 2) + 255) / 256);
            f32_grouped_to_bf16_kernel<<<dim3(bx, (unsigned) rows), 256, 0, s>>>(
                x_f32, rows, K, ld_x, g0, ng, ctx.a_buf);
            for (int i = 0; i < ng; ++i) {
                dequant_mxfp8_w_bf16_kernel<<<dim3(deq_bx, (unsigned) N), deq_threads, 0, s>>>(
                    w_base + (size_t) (g0 + i) * w_stride, 0, N, K, ctx.w_buf + (size_t) i * w_elems_per_g);
            }
            const cublasStatus_t st = cublasGemmStridedBatchedEx(
                ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) rows, (int) K, &one,
                ctx.w_buf, CUDA_R_16BF, (int) K, (long long) w_elems_per_g,
                ctx.a_buf, CUDA_R_16BF, (int) K, (long long) a_elems_per_g, &zero,
                dst + (size_t) g0 * (size_t) N, CUDA_R_32F, (int) ld_dst, (long long) N, ng,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "prefill mxfp8: sm86 batched cublasGemmEx failed (%d)", (int) st);
                std::exit(1);
            }
        }
        ck("grouped_strided_f32_sm86");
        return true;
    }
    lk.unlock();
    for (int g = 0; g < n_groups; ++g) {
        if (!dense_f32_sm86(w_base + (size_t) g * w_stride, w_rows, w_cols, x_f32 + (size_t) g * w_cols, rows, ld_x,
                            dst + (size_t) g * w_rows, ld_dst, stream))
            return false;
    }
    return true;
}

bool swiglu_clamped_dense_f32_sm86(const uint8_t* w_mxfp8, int64_t w_rows, int64_t w_cols, const float* gate,
                                   const float* up, float limit, int64_t rows, float* dst, int64_t ld_dst,
                                   void* stream) {
    if (rows <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!sm86_mxfp8_cublas_enabled(dev)) return false;
    if ((w_rows & 3) != 0 || (w_cols & 127) != 0 || !(limit > 0.0f)) return false;

    auto& ctx = g_sm86_blas[dev];
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.init()) return false;

    const int64_t K = w_cols;
    const int64_t N_all = w_rows;
    const int64_t gpr = K >> 7;
    const int deq_threads = gpr <= 32 ? (int) (gpr * 32) : 256;
    const unsigned deq_bx = (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8);
    const unsigned cast_bx = (unsigned) (((K >> 2) + 255) / 256);

    const int64_t max_N_w = std::max<int64_t>(4, ((int64_t) (ctx.w_cap_elems / (size_t) K)) & ~3ll);
    const int64_t max_M_a = std::max<int64_t>(1, (int64_t) (ctx.a_cap_elems / (size_t) K));
    if (max_N_w < 4 || max_M_a < 1) return false;

    const cudaStream_t s = (cudaStream_t) stream;
    cublasSetStream(ctx.h, s);
    const float one = 1.0f, zero = 0.0f;

    const int64_t M_step = std::min(rows, max_M_a);
    const int64_t N_step = std::min(N_all, max_N_w);
    for (int64_t m0 = 0; m0 < rows; m0 += M_step) {
        const int64_t M_cur = std::min(M_step, rows - m0);
        const float* g_ptr = gate + m0 * (up ? K : 2 * K);
        const float* u_ptr = up ? (up + m0 * K) : nullptr;
        swiglu_clamped_to_bf16_kernel<<<dim3(cast_bx, (unsigned) M_cur), 256, 0, s>>>(
            g_ptr, u_ptr, M_cur, K, limit, ctx.a_buf);
        for (int64_t n0 = 0; n0 < N_all; n0 += N_step) {
            const int64_t N_cur = std::min(N_step, N_all - n0);
            dequant_mxfp8_w_bf16_kernel<<<dim3(deq_bx, (unsigned) N_cur), deq_threads, 0, s>>>(
                w_mxfp8, n0, N_cur, K, ctx.w_buf);
            const cublasStatus_t st = cublasGemmEx(
                ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N_cur, (int) M_cur, (int) K, &one,
                ctx.w_buf, CUDA_R_16BF, (int) K, ctx.a_buf, CUDA_R_16BF, (int) K, &zero,
                dst + m0 * ld_dst + n0, CUDA_R_32F, (int) ld_dst,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "prefill mxfp8: sm86 swiglu cublasGemmEx failed (%d)", (int) st);
                std::exit(1);
            }
        }
    }
    ck("swiglu_clamped_dense_f32_sm86");
    return true;
}

}  // namespace basalt::prefill::mxfp8
