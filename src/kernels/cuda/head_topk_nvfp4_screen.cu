// src/kernels/cuda/head_topk_nvfp4_screen.cu - 2-bit Lloyd-Max tensor-core draft head screen + exact NVFP4 rescore
// for Muse-Glimmer (n_embd = 6656, single-GPU or TP=2 over P2P).
//
// Stage 0 (load-time, once): pack NVFP4 output rows (h0 local, h1 over P2P when TP=2) into optimal Gaussian
//   2-bit Lloyd-Max codes {-107, -32, +32, +107} (cos = 0.9410) in interleaved m16n8k32.s8.s8 A-fragment order
//   (~320.6 MiB) + per-row dequant scales (~0.77 MiB) on GPU 0.
// Stage 1: quantize BF16 draft activations [columns][6656] into per-128-chunk INT8 (qx, x_scale).
// Stage 2: stream the 2-bit copy once on INT8 tensor cores (m16n8k32.s8.s8) with 1-instruction __byte_perm LUT
//   unpack, 0-bank-conflict SMEM (kChunkStride = 144 B), chunk-major uint4 coalesced loads + prefetch.
// Stage 3: 1-pass dynamic-range 256-bin histogram top-K selection (default topk = 64, override via
//   BASALT_NVFP4_SCREEN_TOPK), exact LDG.128/LDG.32 NVFP4 rescore (local h0 or peer P2P h1), and exact top-16
//   output in row_logprobs layout.
//
// 100% single-stream on GPU 0 -> CUDA Graph capture-safe even in TP=2 mode.
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kChunk = 128;
constexpr int kChunkStride = 144;               // 36 words (4 mod 32) -> 0-conflict SMEM banking
constexpr int kChunksMg = kHiddenMg / kChunk;   // 52
constexpr int kSuperTop = 4;                    // top-4 per 64-row block
constexpr int kMaxChunkCols = 32;
constexpr int kMaxTopCand = 512;
constexpr int kDefaultTopCand = 64;             // 2-bit cos=0.941 -> top-64 captures >99.9% of top-16
constexpr uint32_t kLut2S8 = 0x6B20E095u;       // int8 {-107, -32, +32, +107} (Gaussian Lloyd-Max * 70.86)
constexpr float kLut2Gain = 70.86f;
constexpr float kLut2Thresh = 0.9816f;

constexpr size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "head_topk nvfp4 screen: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int configured_top_cand() {
    static const int val = [] {
        const char* env = std::getenv("BASALT_NVFP4_SCREEN_TOPK");
        if (!env || !env[0]) return kDefaultTopCand;
        const int v = std::atoi(env);
        return std::max(32, std::min(kMaxTopCand, v));
    }();
    return val;
}

__device__ __forceinline__ float e2m1_mag_f32(unsigned code) {
    const unsigned mag2 = __byte_perm(0x03020100u, 0x0C080604u, code & 7u) & 0xFFu;
    return (float) mag2 * 0.5f;
}

__device__ __forceinline__ float e2m1_signed_f32(unsigned code) {
    const float mag = e2m1_mag_f32(code);
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t sb) {
    return __uint_as_float(e4m3_to_bf16_bits((unsigned) sb) << 16);
}

__device__ __forceinline__ uint32_t quant2_code(float w, float inv_rms) {
    const float z = w * inv_rms;
    return (z >= 0.0f) ? ((z >= kLut2Thresh) ? 3u : 2u) : ((z <= -kLut2Thresh) ? 0u : 1u);
}

// Stage 0 (load-time): one warp per 16-row tile computes exact per-row RMS (pass 1) and packs optimal 2-bit
// Lloyd-Max codes in interleaved m16n8k32.s8.s8 A-fragment order into chunk-major uint4 [kChunksMg][tiles_n][32].
__global__ void __launch_bounds__(32) nvfp4_screen_pack_kernel(
    const uint8_t* __restrict__ h0_w, int64_t vr0,
    const uint8_t* __restrict__ h1_w, int64_t vr1,
    const float* __restrict__ h_scale, int64_t n_vocab,
    int tiles_n, uint4* __restrict__ bits_out, float* __restrict__ row_scl_out) {
    const int tn = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int64_t r_lo = (int64_t) tn * 16 + group;
    const int64_t r_hi = r_lo + 8;

    auto resolve = [&](int64_t r, const uint8_t*& w_ptr, int64_t& lr, int64_t& nr) -> bool {
        if (r >= n_vocab) { w_ptr = nullptr; lr = 0; nr = 0; return false; }
        if (r < vr0) { w_ptr = h0_w; lr = r; nr = vr0; return true; }
        if (h1_w && r < vr0 + vr1) { w_ptr = h1_w; lr = r - vr0; nr = vr1; return true; }
        w_ptr = nullptr; lr = 0; nr = 0; return false;
    };

    const uint8_t *w_lo = nullptr, *w_hi = nullptr;
    int64_t lr_lo = 0, nr_lo = 0, lr_hi = 0, nr_hi = 0;
    const bool ok_lo = resolve(r_lo, w_lo, lr_lo, nr_lo);
    const bool ok_hi = resolve(r_hi, w_hi, lr_hi, nr_hi);

    const uint8_t* c_lo = ok_lo ? (w_lo + (size_t) lr_lo * (kHiddenMg / 2)) : nullptr;
    const uint8_t* s_lo = ok_lo ? (w_lo + nvfp4p::scale_offset(nr_lo, kHiddenMg)) : nullptr;
    const uint8_t* c_hi = ok_hi ? (w_hi + (size_t) lr_hi * (kHiddenMg / 2)) : nullptr;
    const uint8_t* s_hi = ok_hi ? (w_hi + nvfp4p::scale_offset(nr_hi, kHiddenMg)) : nullptr;

    auto load4 = [](const uint8_t* c_row, const uint8_t* s_base, int64_t lr, int64_t nr, int g, int t4,
                    float (&v)[4]) {
        if (!c_row) { v[0] = v[1] = v[2] = v[3] = 0.0f; return; }
        const int k0 = g * 16 + t4 * 4;
        const uint16_t b01 = __ldg(reinterpret_cast<const uint16_t*>(c_row + (k0 >> 1)));
        const uint8_t sb = __ldg(s_base + nvfp4p::scale_index(lr, g, kHiddenMg));
        const float sc = ue4m3_to_f32(sb);
        v[0] = e2m1_signed_f32(b01 & 0xFu) * sc;
        v[1] = e2m1_signed_f32((b01 >> 4) & 0xFu) * sc;
        v[2] = e2m1_signed_f32((b01 >> 8) & 0xFu) * sc;
        v[3] = e2m1_signed_f32((b01 >> 12) & 0xFu) * sc;
    };

    // Pass 1: exact per-row RMS
    float ss_lo = 0.0f, ss_hi = 0.0f;
    for (int g = 0; g < kHiddenMg / 16; ++g) {
        float v[4];
        if (c_lo) {
            load4(c_lo, s_lo, lr_lo, nr_lo, g, t, v);
            ss_lo += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }
        if (c_hi) {
            load4(c_hi, s_hi, lr_hi, nr_hi, g, t, v);
            ss_hi += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }
    }
    ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 1);
    ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 2);
    ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 1);
    ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 2);
    const float rms_lo = sqrtf(ss_lo * (1.0f / (float) kHiddenMg) + 1e-12f);
    const float rms_hi = sqrtf(ss_hi * (1.0f / (float) kHiddenMg) + 1e-12f);
    const float inv_lo = ok_lo ? (1.0f / rms_lo) : 0.0f;
    const float inv_hi = ok_hi ? (1.0f / rms_hi) : 0.0f;

    if (t == 0) {
        const float gs = h_scale ? *h_scale : 1.0f;
        const float mult = gs * (1.0f / kLut2Gain);
        row_scl_out[r_lo] = ok_lo ? (rms_lo * mult) : 0.0f;
        row_scl_out[r_hi] = ok_hi ? (rms_hi * mult) : 0.0f;
    }

    // Pass 2: pack 4 consecutive k32 tiles (128 elements) per chunk into one uint4 per lane
    auto pack_pair = [&](int g0, int g1) -> uint32_t {
        float vlo0[4], vhi0[4], vlo1[4], vhi1[4];
        load4(c_lo, s_lo, lr_lo, nr_lo, g0, t, vlo0);
        load4(c_hi, s_hi, lr_hi, nr_hi, g0, t, vhi0);
        load4(c_lo, s_lo, lr_lo, nr_lo, g1, t, vlo1);
        load4(c_hi, s_hi, lr_hi, nr_hi, g1, t, vhi1);
        uint32_t word = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            word |= (quant2_code(vlo0[i], inv_lo) << (4 * i))
                 |  (quant2_code(vhi0[i], inv_hi) << (4 * i + 2))
                 |  (quant2_code(vlo1[i], inv_lo) << (16 + 4 * i))
                 |  (quant2_code(vhi1[i], inv_hi) << (18 + 4 * i));
        }
        return word;
    };

    for (int ch = 0; ch < kChunksMg; ++ch) {
        const int g_base = ch * 8;   // 8 groups of 16 = 128 elements
        const uint32_t w0 = pack_pair(g_base + 0, g_base + 1);
        const uint32_t w1 = pack_pair(g_base + 2, g_base + 3);
        const uint32_t w2 = pack_pair(g_base + 4, g_base + 5);
        const uint32_t w3 = pack_pair(g_base + 6, g_base + 7);
        bits_out[((size_t) ch * (size_t) tiles_n + (size_t) tn) * 32 + lane] = make_uint4(w0, w1, w2, w3);
    }
}

// Stage 1: quantize BF16 x[c0 + c][ch * 128 + tid] -> chunk-major INT8 qx[ch][c][128] + x_scale.
// Grid: dim3(kChunksMg, nc), Block: 128 threads.
__global__ void __launch_bounds__(128) nvfp4_screen_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, int c0, int nc,
    int8_t* __restrict__ qx, float* __restrict__ x_scale) {
    const int ch = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    pdl_launch_dependents();

    const float v = __bfloat162float(x[(size_t) (c0 + c) * kHiddenMg + ch * kChunk + tid]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sm[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float sc = sm[0] / 127.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    qx[((size_t) ch * nc + c) * kChunk + tid] = (int8_t) q;
    if (tid == 0) x_scale[(size_t) ch * nc + c] = sc;
}

template <int kGroups>
__device__ __forceinline__ void mma_chunk_2b(
    const uint4& w, const int8_t (&s_qx)[8 * kGroups][kChunkStride], int r, int t, int (&d)[kGroups][4]) {
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint32_t word = ws[kt];
        const uint32_t a0 = __byte_perm(kLut2S8, 0u,  word        & 0x3333u);
        const uint32_t a1 = __byte_perm(kLut2S8, 0u, (word >> 2)  & 0x3333u);
        const uint32_t a2 = __byte_perm(kLut2S8, 0u, (word >> 16) & 0x3333u);
        const uint32_t a3 = __byte_perm(kLut2S8, 0u, (word >> 18) & 0x3333u);
#pragma unroll
        for (int cg = 0; cg < kGroups; ++cg) {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(s_qx[cg * 8 + r] + kt * 32);
            const uint32_t bw0 = qp[t];
            const uint32_t bw1 = qp[4 + t];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(d[cg][0]), "+r"(d[cg][1]), "+r"(d[cg][2]), "+r"(d[cg][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bw0), "r"(bw1));
        }
    }
}

// Stage 2: 2-bit Lloyd-Max tensor-core screen.
template <int kGroups, int kRTiles>
__global__ void __launch_bounds__(128, (kGroups <= 2 ? 3 : 2)) nvfp4_screen_score_kernel(
    const uint4* __restrict__ bits, const float* __restrict__ row_scl,
    const int8_t* __restrict__ qx, const float* __restrict__ x_scale,
    int nc, int n_vocab, int tiles_n, int n_blk64, float2* __restrict__ cand) {
    constexpr int kCols = 8 * kGroups;
    constexpr int kCtaTiles = 4 * kRTiles;
    constexpr int kCtaBlk64 = kCtaTiles / 4;
    __shared__ __align__(16) int8_t s_qx[2][kCols][kChunkStride];
    __shared__ float s_xs[2][kCols];
    __shared__ float s_ep[4][64];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, t = lane & 3;
    const float ninf = __int_as_float(0xff800000);
    const int n_cta_steps = (n_blk64 + kCtaBlk64 - 1) / kCtaBlk64;

    auto load_chunk = [&](int ch, int buf) {
        // 128 bytes per col = 8 uint4s per col
        for (int i = tid; i < kCols * 8; i += 128) {
            const int c = i >> 3, o = i & 7;
            reinterpret_cast<uint4*>(s_qx[buf][c])[o] =
                (c < nc) ? __ldg(reinterpret_cast<const uint4*>(qx + ((size_t) ch * nc + c) * kChunk) + o)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kCols) s_xs[buf][tid] = (tid < nc) ? __ldg(x_scale + (size_t) ch * nc + tid) : 0.0f;
    };

    pdl_wait();
    for (int step = (int) blockIdx.x; step < n_cta_steps; step += (int) gridDim.x) {
        const int tn0 = step * kCtaTiles + warp * kRTiles;
        float acc[kRTiles][kGroups][4];
#pragma unroll
        for (int rt = 0; rt < kRTiles; ++rt)
#pragma unroll
            for (int cg = 0; cg < kGroups; ++cg) {
                acc[rt][cg][0] = 0.0f; acc[rt][cg][1] = 0.0f; acc[rt][cg][2] = 0.0f; acc[rt][cg][3] = 0.0f;
            }

        load_chunk(0, 0);
        __syncthreads();

        for (int ch = 0; ch < kChunksMg; ++ch) {
            const int buf = ch & 1;
            const int nbuf = buf ^ 1;
            const uint4* ch_bits = bits + (size_t) ch * (size_t) tiles_n * 32 + lane;
            uint4 w_cur = (tn0 < tiles_n) ? __ldcs(ch_bits + (size_t) tn0 * 32) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int rt = 0; rt < kRTiles; ++rt) {
                const int tn = tn0 + rt;
                const int tn_nxt = tn + 1;
                uint4 w_nxt = (rt + 1 < kRTiles && tn_nxt < tiles_n)
                    ? __ldcs(ch_bits + (size_t) tn_nxt * 32)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (tn < tiles_n) {
                    int d[kGroups][4];
#pragma unroll
                    for (int cg = 0; cg < kGroups; ++cg) {
                        d[cg][0] = 0; d[cg][1] = 0; d[cg][2] = 0; d[cg][3] = 0;
                    }
                    mma_chunk_2b<kGroups>(w_cur, s_qx[buf], r, t, d);
#pragma unroll
                    for (int cg = 0; cg < kGroups; ++cg) {
                        const int c0 = cg * 8 + 2 * t, c1 = c0 + 1;
                        const float xs0 = s_xs[buf][c0], xs1 = s_xs[buf][c1];
                        acc[rt][cg][0] = fmaf(xs0, (float) d[cg][0], acc[rt][cg][0]);
                        acc[rt][cg][1] = fmaf(xs1, (float) d[cg][1], acc[rt][cg][1]);
                        acc[rt][cg][2] = fmaf(xs0, (float) d[cg][2], acc[rt][cg][2]);
                        acc[rt][cg][3] = fmaf(xs1, (float) d[cg][3], acc[rt][cg][3]);
                    }
                }
                w_cur = w_nxt;
            }
            if (ch + 1 < kChunksMg) load_chunk(ch + 1, nbuf);
            __syncthreads();
        }

        float m_lo[kRTiles], m_hi[kRTiles];
#pragma unroll
        for (int rt = 0; rt < kRTiles; ++rt) {
            const int tn = tn0 + rt;
            m_lo[rt] = (tn < tiles_n) ? __ldg(row_scl + (size_t) tn * 16 + r) : 0.0f;
            m_hi[rt] = (tn < tiles_n) ? __ldg(row_scl + (size_t) tn * 16 + r + 8) : 0.0f;
        }

        if constexpr (kRTiles == 4) {
            const int blk64 = step * 4 + warp;
            if (blk64 < n_blk64) {
                const int base_row = blk64 * 64;
#pragma unroll
                for (int cg = 0; cg < kGroups; ++cg) {
                    for (int sub_c = 0; sub_c < 8; ++sub_c) {
                        const int c = cg * 8 + sub_c;
                        if (c >= nc) break;
                        const bool my_c0 = (2 * t == sub_c);
                        const bool my_c1 = (2 * t + 1 == sub_c);
                        if (my_c0 || my_c1) {
#pragma unroll
                            for (int rt = 0; rt < 4; ++rt) {
                                const float v0 = (my_c0 ? acc[rt][cg][0] : acc[rt][cg][1]) * m_lo[rt];
                                const float v1 = (my_c0 ? acc[rt][cg][2] : acc[rt][cg][3]) * m_hi[rt];
                                s_ep[warp][rt * 16 + r] = v0;
                                s_ep[warp][rt * 16 + r + 8] = v1;
                            }
                        }
                        __syncwarp();
                        float v0 = (base_row + lane < n_vocab) ? s_ep[warp][lane] : ninf;
                        float v1 = (base_row + lane + 32 < n_vocab) ? s_ep[warp][lane + 32] : ninf;
                        float2* out = cand + ((size_t) c * n_blk64 + blk64) * kSuperTop;
#pragma unroll
                        for (int k = 0; k < kSuperTop; ++k) {
                            const bool pick1 = (v1 > v0);
                            float bv = pick1 ? v1 : v0;
                            int bi = pick1 ? (lane + 32) : lane;
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
                                const int pi = __shfl_xor_sync(0xffffffffu, bi, o);
                                if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
                            }
                            if (lane == 0) out[k] = make_float2(bv, __int_as_float(base_row + bi));
                            if (bi == lane) v0 = ninf;
                            if (bi == lane + 32) v1 = ninf;
                        }
                        __syncwarp();
                    }
                }
            }
        } else {
            const int pair = warp >> 1, half_w = warp & 1;
            const int blk64 = step * 2 + pair;
#pragma unroll
            for (int cg = 0; cg < kGroups; ++cg) {
                for (int sub_c = 0; sub_c < 8; ++sub_c) {
                    const int c = cg * 8 + sub_c;
                    if (c >= nc) break;
                    const bool my_c0 = (2 * t == sub_c);
                    const bool my_c1 = (2 * t + 1 == sub_c);
                    if (my_c0 || my_c1) {
#pragma unroll
                        for (int rt = 0; rt < 2; ++rt) {
                            const float v0 = (my_c0 ? acc[rt][cg][0] : acc[rt][cg][1]) * m_lo[rt];
                            const float v1 = (my_c0 ? acc[rt][cg][2] : acc[rt][cg][3]) * m_hi[rt];
                            s_ep[pair][half_w * 32 + rt * 16 + r] = v0;
                            s_ep[pair][half_w * 32 + rt * 16 + r + 8] = v1;
                        }
                    }
                    __syncthreads();
                    if (half_w == 0 && blk64 < n_blk64) {
                        const int base_row = blk64 * 64;
                        float v0 = (base_row + lane < n_vocab) ? s_ep[pair][lane] : ninf;
                        float v1 = (base_row + lane + 32 < n_vocab) ? s_ep[pair][lane + 32] : ninf;
                        float2* out = cand + ((size_t) c * n_blk64 + blk64) * kSuperTop;
#pragma unroll
                        for (int k = 0; k < kSuperTop; ++k) {
                            const bool pick1 = (v1 > v0);
                            float bv = pick1 ? v1 : v0;
                            int bi = pick1 ? (lane + 32) : lane;
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
                                const int pi = __shfl_xor_sync(0xffffffffu, bi, o);
                                if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
                            }
                            if (lane == 0) out[k] = make_float2(bv, __int_as_float(base_row + bi));
                            if (bi == lane) v0 = ninf;
                            if (bi == lane + 32) v1 = ninf;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
}

struct ExactShared {
    float wmax[16];
    float wmin[16];
    int wid[16];
    int list[kMaxTopCand];
    int32_t id[kMaxTopCand];
    float ex[kMaxTopCand];
    int cnt;
    int hist[256];
    int cut_bin;
    int cut_rem;
};

__device__ __forceinline__ float dot_nvfp4_row_f32(
    const uint8_t* __restrict__ w_ptr, int64_t lr, int64_t nr, const float* __restrict__ sx, int lane) {
    const uint8_t* codes_row = w_ptr + (size_t) lr * (kHiddenMg / 2);
    const uint8_t* scales_base = w_ptr + nvfp4p::scale_offset(nr, kHiddenMg);
    constexpr int kBlk64 = kHiddenMg / 64;   // 104
    float acc = 0.0f;
#pragma unroll 1
    for (int b = lane; b < kBlk64; b += 32) {
        const uint4* cp = reinterpret_cast<const uint4*>(codes_row + (size_t) b * 32);
        const uint4 c0 = __ldg(cp);
        const uint4 c1 = __ldg(cp + 1);
        const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(
            scales_base + nvfp4p::scale_index(lr, (int64_t) b * 4, kHiddenMg)));
        const unsigned ws[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float4* xp = reinterpret_cast<const float4*>(sx + b * 64);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = ue4m3_to_f32((uint8_t) ((s4 >> (8 * g)) & 0xFFu));
            const unsigned w0 = ws[2 * g], w1 = ws[2 * g + 1];
            const float4 x0 = xp[4 * g + 0], x1 = xp[4 * g + 1], x2 = xp[4 * g + 2], x3 = xp[4 * g + 3];
            float gd = 0.0f;
            gd = fmaf(e2m1_signed_f32(w0 & 0xFu),        x0.x, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 4) & 0xFu), x0.y, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 8) & 0xFu), x0.z, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 12) & 0xFu),x0.w, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 16) & 0xFu),x1.x, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 20) & 0xFu),x1.y, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 24) & 0xFu),x1.z, gd);
            gd = fmaf(e2m1_signed_f32((w0 >> 28) & 0xFu),x1.w, gd);
            gd = fmaf(e2m1_signed_f32(w1 & 0xFu),        x2.x, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 4) & 0xFu), x2.y, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 8) & 0xFu), x2.z, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 12) & 0xFu),x2.w, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 16) & 0xFu),x3.x, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 20) & 0xFu),x3.y, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 24) & 0xFu),x3.z, gd);
            gd = fmaf(e2m1_signed_f32((w1 >> 28) & 0xFu),x3.w, gd);
            acc = fmaf(gd, sc, acc);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

__global__ void __launch_bounds__(512) nvfp4_screen_exact_kernel(
    const __nv_bfloat16* __restrict__ x, int c0,
    const uint8_t* __restrict__ h0_w, int64_t vr0,
    const uint8_t* __restrict__ h1_w, int64_t vr1,
    const float* __restrict__ h_scale, int n_blk64, int top_cand,
    const float2* __restrict__ cand_all, float* __restrict__ out_all, int stride) {
    __shared__ __align__(16) float sx[kHiddenMg];
    __shared__ ExactShared f;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_blk64 * kSuperTop;
    float* out = out_all + (int64_t) (c0 + col) * stride;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();
    if (tid == 0) f.cnt = 0;

    for (int i = tid; i < kHiddenMg / 4; i += 512) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t) (c0 + col) * kHiddenMg + i * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        sx[i * 4 + 0] = a.x; sx[i * 4 + 1] = a.y; sx[i * 4 + 2] = b.x; sx[i * 4 + 3] = b.y;
    }

    const int nc = n_blk64 * kSuperTop;
    const float pinf = __int_as_float(0x7f800000);
    float m = ninf, mn = pinf;
    for (int i = tid; i < nc; i += 512) {
        const float v = __ldg(&cand[i].x);
        if (v > ninf) { m = fmaxf(m, v); mn = fminf(mn, v); }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    }
    if (lane == 0) { f.wmax[warp] = m; f.wmin[warp] = mn; }
    if (tid < 256) f.hist[tid] = 0;
    __syncthreads();
    m = f.wmax[0]; mn = f.wmin[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) { m = fmaxf(m, f.wmax[i]); mn = fminf(mn, f.wmin[i]); }

    int n = 0;
    if (m > ninf) {
        const float span = fmaxf(m - mn, 1e-5f);
        const float inv_step = 254.0f / span;
        for (int i = tid; i < nc; i += 512) {
            const float v = __ldg(&cand[i].x);
            if (v > ninf) {
                const float d = m - v;
                if (d < span) {
                    const int bin = min(254, max(0, (int) (d * inv_step)));
                    atomicAdd(&f.hist[bin], 1);
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            int b[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[8 * lane + j]; sum += b[j]; }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int excl = incl - sum;
            if (excl < top_cand && incl >= top_cand) {
                int a = excl, j = 0;
                while (a + b[j] < top_cand) a += b[j++];
                f.cut_bin = 8 * lane + j;
                f.cut_rem = top_cand - a;
            } else if (lane == 31 && incl < top_cand) {
                f.cut_bin = 255;
                f.cut_rem = top_cand - incl;
            }
        }
        __syncthreads();
        const int cut_bin = f.cut_bin;
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldg(&cand[i]);
            if (c.x > ninf) {
                const float d = m - c.x;
                const int bin = (d < span) ? min(254, max(0, (int) (d * inv_step))) : 255;
                if (bin < cut_bin) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < top_cand) f.list[p] = __float_as_int(c.y);
                }
            }
        }
        __syncthreads();
        if (f.cnt < top_cand && cut_bin < 255) {
            // Deterministic 2nd-level 256-bin refinement inside cut_bin (~0.00037 logit resolution)
            const int need2 = top_cand - f.cnt;
            const float bin_lo = (float) cut_bin / inv_step;
            const float sub_inv = 255.0f * inv_step;
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < nc; i += 512) {
                const float v = __ldg(&cand[i].x);
                if (v > ninf) {
                    const float d = m - v;
                    const int bin = (d < span) ? min(254, max(0, (int) (d * inv_step))) : 255;
                    if (bin == cut_bin) {
                        const int sb = min(255, max(0, (int) ((d - bin_lo) * sub_inv)));
                        atomicAdd(&f.hist[sb], 1);
                    }
                }
            }
            __syncthreads();
            if (warp == 0) {
                int b[8], sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { b[j] = f.hist[8 * lane + j]; sum += b[j]; }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int excl = incl - sum;
                if (excl < need2 && incl >= need2) {
                    int a = excl, j = 0;
                    while (a + b[j] < need2) a += b[j++];
                    f.cut_rem = 8 * lane + j;
                } else if (lane == 31 && incl < need2) {
                    f.cut_rem = 255;
                }
            }
            __syncthreads();
            const int sub_cut = f.cut_rem;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldg(&cand[i]);
                if (c.x > ninf) {
                    const float d = m - c.x;
                    const int bin = (d < span) ? min(254, max(0, (int) (d * inv_step))) : 255;
                    if (bin == cut_bin) {
                        const int sb = min(255, max(0, (int) ((d - bin_lo) * sub_inv)));
                        if (sb <= sub_cut) {
                            const int p = atomicAdd(&f.cnt, 1);
                            if (p < kMaxTopCand) f.list[p] = __float_as_int(c.y);
                        }
                    }
                }
            }
            __syncthreads();
        }
        n = min(f.cnt, kMaxTopCand);
    }

    const float g_scale = h_scale ? *h_scale : 1.0f;
    if (n > 0) {
        for (int idx = warp; idx < n; idx += 16) {
            const int wr = f.list[idx];
            const bool in0 = (int64_t) wr < vr0;
            const uint8_t* w_ptr = in0 ? h0_w : h1_w;
            const int64_t lr = in0 ? (int64_t) wr : ((int64_t) wr - vr0);
            const int64_t nr = in0 ? vr0 : vr1;
            const float sc = w_ptr ? (dot_nvfp4_row_f32(w_ptr, lr, nr, sx, lane) * g_scale) : ninf;
            if (lane == 0) {
                f.ex[idx] = isfinite(sc) ? sc : ninf;
                f.id[idx] = wr;
            }
        }
    }
    __syncthreads();

    if (tid < 2) out[tid] = 0.0f;
    float my_v = (tid < n) ? f.ex[tid] : ninf;
    int my_id = (tid < n) ? f.id[tid] : 0x7fffffff;

    for (int k = 0; k < kTop; ++k) {
        float wv = my_v;
        int wi = my_id;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, wv, o);
            const int pi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
        }
        if (lane == 0) { f.wmax[warp] = wv; f.wid[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 16) ? f.wmax[lane] : ninf;
            int bi = (lane < 16) ? f.wid[lane] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
                const int pi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                f.wmax[0] = bv;
                f.wid[0] = bi;
                out[2 + 2 * k] = __int_as_float(bv > ninf ? bi : -1);
                out[3 + 2 * k] = bv;
            }
        }
        __syncthreads();
        if (tid < n && my_id == f.wid[0]) my_v = ninf;
    }
}

}  // namespace

size_t nvfp4_screen_bytes(int64_t rows, int hidden) {
    if (rows <= 0 || hidden != kHiddenMg) return 0;
    const size_t tiles_n = (size_t) ((rows + 15) / 16);
    const size_t bits_b = align256(tiles_n * kChunksMg * 32 * sizeof(uint4));
    const size_t scl_b = align256(tiles_n * 16 * sizeof(float));
    return bits_b + scl_b;
}

size_t nvfp4_screen_scratch_bytes(int64_t rows, int max_columns, int hidden) {
    if (rows <= 0 || max_columns <= 0 || hidden != kHiddenMg) return 0;
    const size_t nc = (size_t) std::min(max_columns, kMaxChunkCols);
    const size_t n_blk64 = (size_t) ((rows + 63) / 64);
    const size_t qx_b = align256(kChunksMg * nc * kChunk * sizeof(int8_t));
    const size_t xs_b = align256(kChunksMg * nc * sizeof(float));
    const size_t cand_b = align256(nc * n_blk64 * kSuperTop * sizeof(float2));
    return qx_b + xs_b + cand_b;
}

void nvfp4_screen_pack(const uint8_t* h0_w, int64_t vr0, const uint8_t* h1_w, int64_t vr1, const float* h_scale,
                       int64_t n_vocab, int hidden, void* screen, void* stream) {
    if (n_vocab <= 0 || hidden != kHiddenMg) return;
    const size_t tiles_n = (size_t) ((n_vocab + 15) / 16);
    const size_t bits_b = align256(tiles_n * kChunksMg * 32 * sizeof(uint4));
    auto* bits = static_cast<uint4*>(screen);
    auto* scl = reinterpret_cast<float*>(static_cast<uint8_t*>(screen) + bits_b);
    nvfp4_screen_pack_kernel<<<(unsigned) tiles_n, 32, 0, (cudaStream_t) stream>>>(
        h0_w, vr0, h1_w, vr1, h_scale, n_vocab, (int) tiles_n, bits, scl);
    check("pack");
}

void run_screened_nvfp4(const uint16_t* x, int columns, int hidden, const void* screen,
                        const uint8_t* h0_w, int64_t vr0, const uint8_t* h1_w, int64_t vr1,
                        const float* h_scale, int64_t n_vocab, float* out, int stride, void* scratch, void* stream) {
    if (columns <= 0 || n_vocab <= 0 || hidden != kHiddenMg) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles_n = (int) ((n_vocab + 15) / 16);
    const int n_blk64 = (int) ((n_vocab + 63) / 64);
    const size_t bits_b = align256((size_t) tiles_n * kChunksMg * 32 * sizeof(uint4));
    const auto* bits = static_cast<const uint4*>(screen);
    const auto* scl = reinterpret_cast<const float*>(static_cast<const uint8_t*>(screen) + bits_b);
    const auto* xbf = reinterpret_cast<const __nv_bfloat16*>(x);
    const int top_cand = configured_top_cand();

    for (int c0 = 0; c0 < columns; c0 += kMaxChunkCols) {
        const int nc = std::min(kMaxChunkCols, columns - c0);
        const size_t qx_b = align256((size_t) kChunksMg * (size_t) nc * kChunk * sizeof(int8_t));
        const size_t xs_b = align256((size_t) kChunksMg * (size_t) nc * sizeof(float));
        auto* base = static_cast<uint8_t*>(scratch);
        auto* qx = reinterpret_cast<int8_t*>(base);
        auto* xs = reinterpret_cast<float*>(base + qx_b);
        auto* cand = reinterpret_cast<float2*>(base + qx_b + xs_b);

        launch_pdl(nvfp4_screen_quant_bf16_kernel, dim3((unsigned) kChunksMg, (unsigned) nc), dim3(128), 0, s,
                   xbf, c0, nc, qx, xs);
        if (nc <= 8) {
            const int grid = (n_blk64 + 3) / 4;
            launch_pdl(nvfp4_screen_score_kernel<1, 4>, dim3((unsigned) grid), dim3(128), 0, s,
                       bits, scl, qx, xs, nc, (int) n_vocab, tiles_n, n_blk64, cand);
        } else if (nc <= 16) {
            const int grid = (n_blk64 + 3) / 4;
            launch_pdl(nvfp4_screen_score_kernel<2, 4>, dim3((unsigned) grid), dim3(128), 0, s,
                       bits, scl, qx, xs, nc, (int) n_vocab, tiles_n, n_blk64, cand);
        } else {
            const int grid = (n_blk64 + 1) / 2;
            launch_pdl(nvfp4_screen_score_kernel<4, 2>, dim3((unsigned) grid), dim3(128), 0, s,
                       bits, scl, qx, xs, nc, (int) n_vocab, tiles_n, n_blk64, cand);
        }
        launch_pdl(nvfp4_screen_exact_kernel, dim3((unsigned) nc), dim3(512), 0, s,
                   xbf, c0, h0_w, vr0, h1_w, vr1, h_scale, n_blk64, top_cand, cand, out, stride);
    }
    check("run_screened_nvfp4");
}

}  // namespace basalt::kernels::head_topk
