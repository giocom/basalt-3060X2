// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 128 or 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x BT tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp4_dense.hpp"

#include "basalt/kernels/silu.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mutex>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "basalt/log.hpp"

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;                  // tokens per packed scale tile and full block
constexpr int kBR = 128;                  // weight rows per block (SwiGLU: 64 gate rows and the same 64 up rows)
constexpr int kStages = 3;
constexpr int kConsumerWarps = 8;         // 4 token quarters x 2 row halves
constexpr int kProducerThreads = 128;     // one warpgroup, so setmaxnreg can move registers to the consumers
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kWarpRows = kBR / 2;
constexpr int kMmaRows = kWarpRows / 8;
constexpr int kK64 = 2;                   // 64-value MMA steps per stage (stage K = 128)
constexpr int kScaleSlots = (kStages + 2) / 2;   // an activation scale tile (256 values) serves two stages
constexpr int kScaleTileBytes = kBT * 16;        // 256 tokens x 16 groups

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ------------------------------------------------------------------------------------------------- device

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive
// alone orders them only against generic writes).
__device__ __forceinline__ void fence_reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

#if BASALT_CUDA_CC >= 90
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block
// may then end).
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :
                 : "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(src))
                 : "memory");
}
__device__ __forceinline__ void stores_read() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// 16 bytes to shared memory, the first `n` of them from src and zeros after
__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
}

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Params {
    TmaDesc a_codes, a_scales, b_codes[2], b_scales[2];
    TmaDesc out;          // the BF16 output rows (SwiGLU's H, a BF16 product's rows or the BF16 add's residual)
    const float* gs;
    const float* ws[2];   // the matrix scales (SwiGLU: gate, up)
    float* dst;           // the plain product's output (FP32, or BF16 under BF)
    __nv_bfloat16* hdst;  // SwiGLU's output (BF16)
    int64_t ld;
    int tokens, K, tok_tiles;
    float* amax;          // SwiGLU (optional): each token's largest |output|, raised with atomicMax (zeroed by the caller)
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};
static_assert(offsetof(Params, a_codes) % 64 == 0 && sizeof(TmaDesc) % 64 == 0, "descriptors sit on the map boundary");

struct alignas(128) Shared {
    alignas(128) uint8_t a_codes[kStages][kBT * 64];
    alignas(128) uint8_t b_codes[kStages][kBR * 64];
    alignas(16) uint32_t a_scale4[kScaleSlots][kBT * 4];
    alignas(16) uint8_t b_scales[kStages][2][kBR * kK64 * 4];
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t tile_in;    // a BF16 output: the tile is the consumers' (an Add's residual is in it)
    alignas(8) uint64_t tile_out;   // a BF16 output: every consumer warp has written its part of the tile
    alignas(16) float gs[kBT];      // a BF16 output: the tile's token scales (zero past the call's tokens)
};
constexpr int kSmem = (int) sizeof(Shared);
static_assert(kSmem <= 99 * 1024, "one block's shared memory");
// A block's BF16 output tile takes the code stages' memory once the K loop is over: slabs of kSlabRows rows (128 bytes
// a token).
constexpr int kSlabRows = 64;
constexpr int kFetchStages = 12;   // stages before the K loop's end an Add asks for its residual lines
static_assert(offsetof(Shared, a_codes) == 0 && offsetof(Shared, b_codes) == sizeof(Shared::a_codes), "the code stages are one run");
static_assert(kBT * kBR * 2 <= (int) (sizeof(Shared::a_codes) + sizeof(Shared::b_codes)), "the output tile fits the code stages");
static_assert(kWarpRows == kSlabRows && kMmaRows == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");

template <int N, class F> __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) f(std::integral_constant<int, N>{});
    else if constexpr (N > 1) with_live<N - 1>(live, f);
}

// SWIGLU: a block's 128 rows are 64 gate rows and the same 64 up rows (two descriptor sets, each warp holds the gate and
// the up product of the same outputs), and the output is silu(s_gate g) (s_up u).  ADD: dst += the product.
// BF: the plain product's dst is BF16, rounded once (Add widens it, adds in fp32 and rounds once).  F32: SwiGLU's output
// is FP32 (dst), stored from the accumulators as the plain product's is.
template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
__global__ __launch_bounds__(kThreads, 1) void kernel(const __grid_constant__ Params p) {
    constexpr int kWarpTokens = BT / 4, kMmaTokens = kWarpTokens / 16;
    constexpr int kSlabBytes = BT * kSlabRows * 2;
    constexpr int branches = SWIGLU ? 2 : 1;
    constexpr int loaded_rows = kBR / branches;
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    Shared& sh = *reinterpret_cast<Shared*>(shared_bytes);
    const CUtensorMap* a_codes_map = reinterpret_cast<const CUtensorMap*>(&p.a_codes);
    const CUtensorMap* a_scales_map = reinterpret_cast<const CUtensorMap*>(&p.a_scales);
    const CUtensorMap* b_codes_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_codes[0]),
                                         reinterpret_cast<const CUtensorMap*>(&p.b_codes[1])};
    const CUtensorMap* b_scales_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_scales[0]),
                                          reinterpret_cast<const CUtensorMap*>(&p.b_scales[1])};
    // BF16 outputs go through the block's tile: `rows_out` rows of BT tokens, in slabs
    constexpr bool staged = (SWIGLU && !F32) || BF;
    constexpr int rows_out = SWIGLU ? kBR / 2 : kBR;
    constexpr int slabs = rows_out / kSlabRows;
    const CUtensorMap* out_map = reinterpret_cast<const CUtensorMap*>(&p.out);
    unsigned char* tile = shared_bytes;

    // token tiles fastest: the CTAs that run together share one weight tile, so the matrix is read about once
    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * loaded_rows;
    const int token_begin = tok_tile * kBT;
    const int K = p.K;
    const int ktiles = K / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], kConsumerWarps);
        }
        mbar_init(&sh.tile_in, 1);
        mbar_init(&sh.tile_out, kConsumerWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < kProducerThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x >= 32) return;
        // the producer warp: every lane keeps the ring's pace (so the lanes can each do a share of the copies and
        // prefetches below), the first lane issues the tensor copies
        const bool lead = threadIdx.x == 0;
        const auto issue = [&](int kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.empty[stage], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                constexpr uint32_t kScaleBytes = BT * 16;
                constexpr uint32_t kTx = BT * 64 + kBR * 64 + kScaleBytes + branches * kBR * kK64 * 4;
                // a scale tile covers two K stages: fetched on the even one, the odd one expects that many bytes fewer
                const bool load_scales = (kt & 1) == 0;
                mbar_expect_tx(&sh.full[stage], load_scales ? kTx : kTx - kScaleBytes);
                tma_load_2d(sh.a_codes[stage], a_codes_map, kt * 64, token_begin, &sh.full[stage]);
#pragma unroll
                for (int b = 0; b < branches; ++b)
                    tma_load_2d(sh.b_codes[stage] + b * loaded_rows * 64, b_codes_map[b], kt * 64, row_begin,
                                &sh.full[stage]);
                if (load_scales) {
                    const int scale_tile = tok_tile * (K / 256) + kt / 2;
                    tma_load_2d(sh.a_scale4[(kt / 2) % kScaleSlots], a_scales_map, 0, scale_tile * 16, &sh.full[stage]);
                }
#pragma unroll
                for (int b = 0; b < branches; ++b) {
                    const int scale_row = ((row_begin / 128) * (K / 64) + kt * kK64) * 32;
                    tma_load_2d(sh.b_scales[stage][b], b_scales_map[b], 0, scale_row, &sh.full[stage]);
                }
            }
        };
        const int first = min(kStages, ktiles);   // the ring's first fill waits for no stage
#pragma unroll 1
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (staged) {   // the tile's token scales, 16-byte pieces, while the first stages come in
#pragma unroll
            for (int i = 0; i < BT / 4 / 32; ++i) {
                const int c = (int) threadIdx.x + i * 32;
                const int t = token_begin + c * 4;
                cp16z(sh.gs + c * 4, p.gs + t, min(max(p.tokens - t, 0), 4) * 4);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        const int fetch_at = max(first, ktiles - kFetchStages);
#pragma unroll 1
        for (int kt = first; kt < ktiles; ++kt) {
            issue(kt);
            if constexpr (ADD && BF) {
                if (kt == fetch_at) {   // the residual tile's lines (8 tokens x 2 lines a lane) toward the last level cache
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int t = token_begin + (int) threadIdx.x * 8 + (i >> 1);
                        if (t < p.tokens)
                            asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const __nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + row_begin + (i & 1) * 64) : "memory");
                    }
                }
            }
        }
        if constexpr (staged) {
            // the stages are the consumers' until every warp has left the last one; then the code stages' memory is the
            // output tile: an Add's residual comes in first, the consumers write it, and it goes out
            for (int kt = ktiles; kt < ktiles + kStages; ++kt) mbar_wait(&sh.empty[kt % kStages], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                if constexpr (ADD) {
                    mbar_expect_tx(&sh.tile_in, slabs * kSlabBytes);
#pragma unroll
                    for (int s = 0; s < slabs; ++s)
                        tma_load_2d(tile + s * kSlabBytes, out_map, row_begin + s * kSlabRows, token_begin, &sh.tile_in);
                } else {
                    mbar_arrive(&sh.tile_in);
                }
            }
            mbar_wait(&sh.tile_out, 0);
            if (lead) {
#pragma unroll
                for (int s = 0; s < slabs; ++s) tma_store_2d(out_map, row_begin + s * kSlabRows, token_begin, tile + s * kSlabBytes);
                stores_read();
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const int ct = (int) threadIdx.x - kProducerThreads;
    const int lane = ct & 31, warp = ct >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;   // token quarter, row half

    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    // One x4 load supplies two adjacent eight-row weight fragments. The upper
    // half of the warp addresses the second fragment in the same branch.
    const int b_row_offset = (lane & 7) + (lane >> 4) * 8;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;

    float acc[kMmaTokens][kMmaRows][4] = {};
    // `live` of this warp's 16-token fragments hold tokens of the call: the others run no MMA, their sums are never
    // stored, and every stored output keeps its own K order
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
#pragma unroll
            for (int k64 = 0; k64 < kK64; ++k64) {
                unsigned af[kMmaTokens][4], bf[kMmaRows][2], asc[kMmaTokens], bsc[kMmaRows];
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
                    const int plane_row = warp_m * kWarpTokens + mm * 16;
                    const int row = plane_row + a_row_offset;
                    const int lb = k64 * 32 + a_column_byte;
                    const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                    ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], smem_addr(sh.a_codes[stage] + row * 64 + pb));
                    asc[mm] = sh.a_scale4[(kt / 2) % kScaleSlots][(plane_row + sfa_row) * 4 + (kt & 1) * kK64 + k64];
                }
#pragma unroll
                for (int mn = 0; mn < kMmaRows; ++mn) {
                    constexpr int per_branch = kMmaRows / branches;
                    const int branch = mn / per_branch, fragment = mn % per_branch;
                    const int pair_row = warp_n * (kWarpRows / branches) + fragment * 8;
                    if ((mn & 1) == 0) {
                        const int row = branch * loaded_rows + pair_row + b_row_offset;
                        const int lb = k64 * 32 + b_column_byte;
                        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                        ldmatrix_x4(bf[mn][0], bf[mn][1], bf[mn + 1][0], bf[mn + 1][1],
                                    smem_addr(sh.b_codes[stage] + row * 64 + pb));
                    }
                    const int srow = (row_begin & 127) + pair_row + sfb_row;
                    bsc[mn] = *reinterpret_cast<const unsigned*>(sh.b_scales[stage][branch] +
                                                                 (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
                }
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
#pragma unroll
                    for (int mn = 0; mn < kMmaRows; ++mn) mma_fp4(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
                }
            }
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
    };
    // A short block owns the first half of the only scale tile. The unused half is zero in
    // quantize_static's packed layout too. Each writer owns both bytes.
    const auto store_scale = [&](int t, int b, uint8_t value) {
        const int64_t tile = (int64_t) (t / kBT) * (p.q_cols / 256) + b / 16;
        uint8_t* dst = p.q_scales + tile * kScaleTileBytes + (t % kBT) * 16 + (b & 15);
        *dst = value;
        if constexpr (BT == kBT / 2) dst[BT * 16] = 0;
    };
    const int live_fragments = (p.tokens - token_begin - warp_m * kWarpTokens + 15) / 16;
    if (live_fragments > 0) {
        with_live<kMmaTokens>(live_fragments, consume);
    } else {   // no live token: the barrier protocol alone keeps the producer's refills going
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
        if constexpr (staged)
            if (lane == 0) mbar_arrive(&sh.tile_out);   // it writes nothing into the tile
        if constexpr (SWIGLU && F32)
            if (p.q_codes)   // a quantized SwiGLU: its tokens' scales of the warp's two groups are zero
                for (int i = lane; i < kWarpTokens * 2; i += 32) {
                    const int t = token_begin + warp_m * kWarpTokens + i / 2, b = (row_begin + warp_n * 32) / 16 + (i & 1);
                    store_scale(t, b, 0);
                }
        return;
    }

    // The epilogue straight from the accumulators: thread (lane) holds tokens lane / 4 and lane / 4 + 8 of each 16-token
    // fragment, weight rows 2 * (lane & 3) and +1 of each 8-row fragment.  The scale is a rounded multiply, and the
    // add after it a separate rounded add, so a column's bits do not depend on whether its tile is full.
    const float s0 = *p.ws[0];
    const float s1 = SWIGLU ? *p.ws[1] : 0.0f;
    if constexpr (staged) {
        // Into the block's tile, a token row at a time.  A token past the call has a zero scale: its rows are written
        // too (the store leaves them out), so the loops have no branch and the rows' arithmetic runs side by side.
        mbar_wait(&sh.tile_in, 0);
        [[maybe_unused]] float amax[kMmaTokens][2];   // SwiGLU: each of the thread's tokens' largest |value|
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                const float g = sh.gs[tl];
                if constexpr (SWIGLU) {
                    // the thread's pair of output fragment f: token row tl, 16-byte piece 4 warp_n + f (swizzled by the token)
                    unsigned char* pr = tile + tl * 128 + (lane & 3) * 4;
                    const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                    float m = 0.0f;
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], ag);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[e] = __fmul_rn(kernels::silu_quotient(gg), uu);
                        }
                        const __nv_bfloat162 hv = __floats2bfloat162_rn(v[0], v[1]);   // the amax is of the stored values
                        m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                        *reinterpret_cast<__nv_bfloat162*>(pr + (((warp_n * 4 + f) ^ (tl & 7)) << 4)) = hv;
                    }
                    amax[mm][h] = m;
                } else {
                    // the thread's pair of fragment f: the warp's slab, token row tl, 16-byte piece f (swizzled by the token)
                    unsigned char* pr = tile + warp_n * kSlabBytes + tl * 128 + (lane & 3) * 4;
                    const float alpha = __fmul_rn(g, s0);
                    float2 res[kMmaRows];   // Add: every residual pair read before any is written back
                    if constexpr (ADD) {
#pragma unroll
                        for (int f = 0; f < kMmaRows; ++f)
                            res[f] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)));
                    }
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) {
                        float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                        *reinterpret_cast<__nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)) = __floats2bfloat162_rn(v.x, v.y);
                    }
                }
            }
        // the tile's writes (generic proxy) are ordered before the store's async-proxy read
        fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.tile_out);
        if constexpr (SWIGLU && F32) {
            if (p.q_codes) {
                const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
                const int t_pair[2] = {tm0, tm1};
                const float g_pair[2] = {gs0, gs1};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = t_pair[h];
                    const bool live = t < p.tokens;
                    const float g = g_pair[h];
                    float v[4][2];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float gg0 = acc0[mt][nt][2 * h + 0] * (g * ws0), uu0 = acc1[mt][nt][2 * h + 0] * (g * ws1);
                        const float gg1 = acc0[mt][nt][2 * h + 1] * (g * ws0), uu1 = acc1[mt][nt][2 * h + 1] * (g * ws1);
                        v[nt][0] = live ? __fmul_rn(kernels::silu_quotient(gg0), uu0) : 0.0f;
                        v[nt][1] = live ? __fmul_rn(kernels::silu_quotient(gg1), uu1) : 0.0f;
                    }
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int nt = 2 * grp; nt < 2 * grp + 2; ++nt)
                            m = fmaxf(m, fmaxf(fabsf(v[nt][0]), fabsf(v[nt][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int nt = 2 * grp + k;
                            const unsigned short c = (unsigned short) (f32_to_e2m1_rn_d(v[nt][0] * inv) | (f32_to_e2m1_rn_d(v[nt][1] * inv) << 4));
                            w[k] = (uint32_t) (c & 0xff) << (8 * tig);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (r0 + wn * 32) / 16 + grp;
                        if (tig == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            p.q_scales[((int64_t) (t / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] =
                                (uint8_t) sb;
                        }
                    }
                    if (live && r0 == 0 && wn == 0 && tig == 0) p.q_gs[t] = qg;
                }
            }
        }
        if constexpr (SWIGLU && !F32) {
            if (p.amax) {   // each token's largest |value|: the four lanes of the token, then one atomic (max is exact)
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                        float m = amax[mm][h];
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        if ((lane & 3) == 0 && t < p.tokens) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                    }
            }
        }
    } else {
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                // a quantized SwiGLU runs every token of the tile, as zeros past the call's (their group shuffles take
                // the whole warp, and their scales are zero)
                const bool live = t < p.tokens;
                if (!live && !(SWIGLU && p.q_codes)) continue;
                const float g = live ? p.gs[t] : 0.0f;
                float* out = p.dst + (int64_t) t * p.ld;
                const float alpha = __fmul_rn(g, s0);
                if constexpr (SWIGLU) {   // gate fragments f, up fragments f + 4: output rows warp_n 32 + 8 f
                    const float au = __fmul_rn(g, s1);
                    const int o0 = row_begin + warp_n * 32 + 2 * (lane & 3);
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], alpha);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;   // (a dead fragment's sums are not set)
                        }
                    if (!p.q_codes) {
#pragma unroll
                        for (int f = 0; f < 4; ++f) *reinterpret_cast<float2*>(out + o0 + 8 * f) = make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static's arithmetic on the warp's two groups of 16 outputs (fragments 0-1 and 2-3): the
                    // four lanes of the token hold pairs 4 f' + (lane & 3) of a group, codes byte (lane & 3) and 4 + (lane & 3)
                    const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            unsigned short c;
                            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                                : "=h"(c) : "f"(v[f][0] * inv), "f"(v[f][1] * inv));   // the first source is the high nibble
                            w[k] = (uint32_t) (c & 0xff) << (8 * (lane & 3));
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + warp_n * 32) / 16 + grp;   // the group's index in the row
                        if ((lane & 3) == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            store_scale(t, b, (uint8_t) sb);
                        }
                    }
                    if (live && row_begin == 0 && warp_n == 0 && (lane & 3) == 0) p.q_gs[t] = qg;
                    continue;
                }
                const int r0 = row_begin + warp_n * kWarpRows + 2 * (lane & 3);
                float2 res[kMmaRows];   // ADD: every residual pair loaded before any is written back
                if constexpr (ADD) {
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) res[f] = __ldcg(reinterpret_cast<const float2*>(out + r0 + 8 * f));
                }
#pragma unroll
                for (int f = 0; f < kMmaRows; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                    *reinterpret_cast<float2*>(out + r0 + 8 * f) = v;
                }
            }
    }
}

// A supplied row maximum makes all 16-value groups independent. The other paths
// compute row reductions in one warp.

// Token scale g = amax / (6 * 448); per 16 values
// a UE4M3 scale of block amax / (6 g); codes round to nearest even on x / (scale * g), value 2b in byte b's low nibble.
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn (Xn: FP32,
// or rounded to BF16).
// AMAX: each row's largest |value| is given (rowmax), so the row is read once.  In: float or __nv_bfloat16 rows.
#else
// Ampere (sm_86) / Ada (sm_89) NVFP4 dense GEMM + SwiGLU using exact E2M1*UE4M3 -> FP16 + m16n8k16 FP16 Tensor Cores.

struct Params {
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* b_codes[2];
    const uint8_t* b_scales[2];
    const float* gs;
    const float* ws[2];
    float* dst;
    __nv_bfloat16* hdst;
    float* amax;
    int64_t ld;
    int rows, K, tokens, tok_tiles;
};

__device__ __forceinline__ uint8_t f32_to_e2m1_rn_d(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = (uint8_t) ((bits >> 28) & 8u);
    const float a = fabsf(v);
    uint8_t c;
    if (!(a > 0.25f)) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return sign | c;
}

// Exact UE4M3 (unsigned 7-bit E4M3) -> IEEE FP16 bit pattern (4 instructions, 0 ld.local).
__device__ __forceinline__ uint16_t ue4m3_to_f16_bits_d(unsigned b) {
    const unsigned v = b & 0x7Fu;
    if (v == 0x7Fu) return 0x7E00u;  // NaN
    if (v < 8u) return (uint16_t) ((__byte_perm(0x1E1C1800u, 0x23222120u, v) & 0xFFu) << 8);
    return (uint16_t) ((v << 7) + 0x2000u);
}

// Decode 16 E2M1 nibbles (uint2) * UE4M3 scale -> 16 IEEE FP16 values (uint4 x 2) using register-only PRMT LUTs (0 ld.local).
__device__ __forceinline__ void decode_nvfp4_16_f16(uint2 cw, uint8_t sc_byte, uint16_t* dst16) {
    const uint16_t sb = ue4m3_to_f16_bits_d(sc_byte);
    const unsigned sc_u32 = (unsigned) sb | ((unsigned) sb << 16);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc_u32);

    auto dec8 = [&](unsigned w, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
        const unsigned a_lo = w & 0x07070707u;
        const unsigned a_hi = (w >> 4) & 0x07070707u;
        const unsigned sel_lo = __byte_perm(a_lo | (a_lo >> 4), 0u, 0x4420u);
        const unsigned sel_hi = __byte_perm(a_hi | (a_hi >> 4), 0u, 0x4420u);
        const unsigned lo_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((w & 0x08080808u) << 4);
        const unsigned hi_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (w & 0x80808080u);
        const unsigned p0 = __byte_perm(lo_hi, hi_hi, 0x5140u);
        const unsigned p1 = __byte_perm(lo_hi, hi_hi, 0x7362u);
        const unsigned u0 = __byte_perm(0u, p0, 0x5040u);
        const unsigned u1 = __byte_perm(0u, p0, 0x7060u);
        const unsigned u2 = __byte_perm(0u, p1, 0x5040u);
        const unsigned u3 = __byte_perm(0u, p1, 0x7060u);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), sc2);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), sc2);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), sc2);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), sc2);
        o0 = *reinterpret_cast<const uint32_t*>(&h0);
        o1 = *reinterpret_cast<const uint32_t*>(&h1);
        o2 = *reinterpret_cast<const uint32_t*>(&h2);
        o3 = *reinterpret_cast<const uint32_t*>(&h3);
    };

    uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
    dec8(cw.x, o0, o1, o2, o3);
    dec8(cw.y, o4, o5, o6, o7);
    *reinterpret_cast<uint4*>(dst16) = make_uint4(o0, o1, o2, o3);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(o4, o5, o6, o7);
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* smem_ptr) {
    const unsigned addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, const void* smem_ptr) {
    const unsigned addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma_f16_f32_d(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
    if (val <= 0.0f) return;
    atomicMax(reinterpret_cast<unsigned*>(addr), __float_as_uint(val));
}

// sm_86 high-throughput FP16->FP32 Tensor Core NVFP4 x NVFP4 GEMM (~45 TFLOP/s on RTX 3060):
// 256 threads (8 warps = 2x4): !SWIGLU uses 128x128x32 (4x4 MMA/warp), SWIGLU uses 64x128x32 (2x4 MMA/warp x 2).
// Register-prefetched 2-stage double buffer, zero-spill PRMT LUT decode, bank-conflict-free ldmatrix.x4/.x2.
template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ void __launch_bounds__(256, 2) kernel_sm86(const Params p) {
    constexpr int kBT_s = SWIGLU ? 64 : 128;
    constexpr int kBR_s = 128;
    constexpr int kBK_s = 32;
    constexpr int kLd_s = 40;  // 40 halfs = 80B = 20 banks -> 0 bank conflicts on ldmatrix!
    constexpr int kWM = SWIGLU ? 2 : 4;  // m16 tiles per warp (32 or 64 rows)
    constexpr int kWN = 4;               // n8 tiles per warp (32 cols)

    __shared__ __align__(16) uint16_t sa[2][kBT_s][kLd_s];
    __shared__ __align__(16) uint16_t sb[2][kBR_s][kLd_s];

    const int tile_idx = (int) blockIdx.x;
    const int tt = tile_idx % p.tok_tiles;
    const int rt = tile_idx / p.tok_tiles;
    const int t0 = tt * kBT_s;
    const int r0 = rt * kBR_s;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // 2x4 warps
    const int group = lane >> 2, tig = lane & 3;

    // 256 threads load B (128 rows x 2 groups = 256 groups -> 1 group/thread!)
    const int brow = tid >> 1;
    const int bg_in = tid & 1;
    const int br = r0 + brow;
    const bool b_live = br < p.rows;

    // For A: !SWIGLU loads 128 rows x 2 groups = 256 groups (1/thread); SWIGLU loads 64 rows x 2 = 128 groups (tid < 128)
    const int arow = tid >> 1;
    const int ag_in = tid & 1;
    const int at = t0 + arow;
    const bool a_live = (arow < kBT_s) && (at < p.tokens);

    const int n_k256 = p.K >> 8;
    const int n_k64 = p.K >> 6;
    const int k_steps = p.K / kBK_s;

    const uint8_t* a_code_base = p.a_codes + (size_t) at * (p.K >> 1) + ag_in * 8;
    const uint8_t* b0_code_base = p.b_codes[0] + (size_t) br * (p.K >> 1) + bg_in * 8;
    const uint8_t* b1_code_base = SWIGLU ? (p.b_codes[1] + (size_t) br * (p.K >> 1) + bg_in * 8) : nullptr;
    const int64_t a_sc_row_off = (int64_t) (at >> 8) * n_k256 * 4096 + (at & 255) * 16;
    const int64_t b_sc_row_off = (int64_t) (br >> 7) * n_k64 * 512 + (br & 31) * 16 + ((br & 127) >> 5) * 4;

    auto fetch_a = [&](int ks, uint2& cw, uint8_t& sc) {
        if (a_live) {
            const int g = ks * 2 + ag_in;
            cw = *reinterpret_cast<const uint2*>(a_code_base + (size_t) ks * 16);
            sc = p.a_scales[a_sc_row_off + (int64_t) (g >> 4) * 4096 + (g & 15)];
        } else {
            cw = make_uint2(0, 0);
            sc = 0;
        }
    };
    auto fetch_b = [&](const uint8_t* code_base, const uint8_t* sc_base, int ks, uint2& cw, uint8_t& sc) {
        if (b_live) {
            const int g = ks * 2 + bg_in;
            cw = *reinterpret_cast<const uint2*>(code_base + (size_t) ks * 16);
            sc = sc_base[b_sc_row_off + (int64_t) (g >> 2) * 512 + (g & 3)];
        } else {
            cw = make_uint2(0, 0);
            sc = 0;
        }
    };
    auto store_a = [&](int st, uint2 cw, uint8_t sc) {
        if (arow < kBT_s) {
            if (a_live) decode_nvfp4_16_f16(cw, sc, &sa[st][arow][ag_in * 16]);
            else {
                *reinterpret_cast<uint4*>(&sa[st][arow][ag_in * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sa[st][arow][ag_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto store_b = [&](int st, uint2 cw, uint8_t sc) {
        if (b_live) decode_nvfp4_16_f16(cw, sc, &sb[st][brow][bg_in * 16]);
        else {
            *reinterpret_cast<uint4*>(&sb[st][brow][bg_in * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sb[st][brow][bg_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
    };

    float acc0[kWM][kWN][4] = {};
    float acc1[SWIGLU ? kWM : 1][SWIGLU ? kWN : 1][4] = {};

    const int ld_a_row = lane & 15;
    const int ld_a_col = (lane >> 4) * 8;
    const int ld_b_row = lane & 7;
    const int ld_b_col = ((lane >> 3) & 1) * 8;

    auto compute_tile = [&](int st_a, int st_b, auto& acc) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            unsigned af[kWM][4], bf[kWN][2];
#pragma unroll
            for (int mt = 0; mt < kWM; ++mt) {
                const int m0 = wm * (kWM * 16) + mt * 16;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &sa[st_a][m0 + ld_a_row][ko + ld_a_col]);
            }
#pragma unroll
            for (int nt = 0; nt < kWN; ++nt) {
                const int n0 = wn * (kWN * 8) + nt * 8;
                ldmatrix_x2(bf[nt][0], bf[nt][1], &sb[st_b][n0 + ld_b_row][ko + ld_b_col]);
            }
#pragma unroll
            for (int mt = 0; mt < kWM; ++mt)
#pragma unroll
                for (int nt = 0; nt < kWN; ++nt)
                    mma_f16_f32_d(acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
        }
    };

    uint2 a_cw, b0_cw, b1_cw;
    uint8_t a_sc, b0_sc, b1_sc;
    fetch_a(0, a_cw, a_sc);
    fetch_b(b0_code_base, p.b_scales[0], 0, b0_cw, b0_sc);
    store_a(0, a_cw, a_sc);
    store_b(0, b0_cw, b0_sc);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        const int next = ks + 1;
        if constexpr (!SWIGLU) {
            const int cur = ks & 1;
            const int nxt = cur ^ 1;
            if (next < k_steps) {
                fetch_a(next, a_cw, a_sc);
                fetch_b(b0_code_base, p.b_scales[0], next, b0_cw, b0_sc);
            }
            compute_tile(cur, cur, acc0);
            if (next < k_steps) {
                store_a(nxt, a_cw, a_sc);
                store_b(nxt, b0_cw, b0_sc);
                __syncthreads();
            }
        } else {
            const int cur_a = ks & 1;
            const int nxt_a = cur_a ^ 1;
            fetch_b(b1_code_base, p.b_scales[1], ks, b1_cw, b1_sc);
            compute_tile(cur_a, 0, acc0);
            store_b(1, b1_cw, b1_sc);
            __syncthreads();
            if (next < k_steps) {
                fetch_a(next, a_cw, a_sc);
                fetch_b(b0_code_base, p.b_scales[0], next, b0_cw, b0_sc);
            }
            compute_tile(cur_a, 1, acc1);
            if (next < k_steps) {
                store_a(nxt_a, a_cw, a_sc);
                store_b(0, b0_cw, b0_sc);
                __syncthreads();
            }
        }
    }

    const float ws0 = *p.ws[0];
    const float ws1 = SWIGLU ? *p.ws[1] : 0.0f;

    if constexpr (SWIGLU && F32) {
        if (p.q_codes) {
            const float qg = *p.q_g;
            const float raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f;
            const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
            for (int mt = 0; mt < kWM; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tm = t0 + wm * (kWM * 16) + mt * 16 + group + h * 8;
                    const bool live = tm < p.tokens;
                    const float g = live ? p.gs[tm] : 0.0f;
                    const float alpha = __fmul_rn(g, ws0);
                    const float au = __fmul_rn(g, ws1);
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const float gg0 = __fmul_rn(acc0[mt][f][2 * h + 0], alpha);
                        const float uu0 = __fmul_rn(acc1[mt][f][2 * h + 0], au);
                        const float gg1 = __fmul_rn(acc0[mt][f][2 * h + 1], alpha);
                        const float uu1 = __fmul_rn(acc1[mt][f][2 * h + 1], au);
                        v[f][0] = live ? __fmul_rn(kernels::silu_quotient(gg0), uu0) : 0.0f;
                        v[f][1] = live ? __fmul_rn(kernels::silu_quotient(gg1), uu1) : 0.0f;
                    }
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f)
                            m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb_q = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb_q, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t wq[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            const uint8_t c0 = f32_to_e2m1_rn_d(v[f][0] * inv);
                            const uint8_t c1 = f32_to_e2m1_rn_d(v[f][1] * inv);
                            const uint32_t c = (uint32_t) c0 | ((uint32_t) c1 << 4);
                            wq[k] = c << (8 * tig);
                            wq[k] |= __shfl_xor_sync(0xffffffffu, wq[k], 1);
                            wq[k] |= __shfl_xor_sync(0xffffffffu, wq[k], 2);
                        }
                        const int b = (r0 + wn * 32) / 16 + grp;
                        if (tig == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) tm * (p.q_cols / 2) + 8 * b) = make_uint2(wq[0], wq[1]);
                            p.q_scales[((int64_t) (tm / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (tm % kBT) * 16 + (b & 15)] =
                                (uint8_t) sb_q;
                        }
                    }
                    if (live && r0 == 0 && wn == 0 && tig == 0) p.q_gs[tm] = qg;
                }
            }
            return;
        }
    }

#pragma unroll
    for (int mt = 0; mt < kWM; ++mt) {
        const int tm0 = t0 + wm * (kWM * 16) + mt * 16 + group;
        const int tm1 = tm0 + 8;
        const float gs0 = tm0 < p.tokens ? p.gs[tm0] : 0.0f;
        const float gs1 = tm1 < p.tokens ? p.gs[tm1] : 0.0f;
        float row_max0 = 0.0f, row_max1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < kWN; ++nt) {
            const int rn = r0 + wn * (kWN * 8) + nt * 8 + 2 * tig;
            if (rn >= p.rows) continue;
            if constexpr (SWIGLU && F32) {
                if (tm0 < p.tokens) {
                    const float g0 = acc0[mt][nt][0] * (gs0 * ws0), u0 = acc1[mt][nt][0] * (gs0 * ws1);
                    const float g1 = acc0[mt][nt][1] * (gs0 * ws0), u1 = acc1[mt][nt][1] * (gs0 * ws1);
                    p.dst[(size_t) tm0 * p.ld + rn] = __fmul_rn(kernels::silu_quotient(g0), u0);
                    p.dst[(size_t) tm0 * p.ld + rn + 1] = __fmul_rn(kernels::silu_quotient(g1), u1);
                }
                if (tm1 < p.tokens) {
                    const float g2 = acc0[mt][nt][2] * (gs1 * ws0), u2 = acc1[mt][nt][2] * (gs1 * ws1);
                    const float g3 = acc0[mt][nt][3] * (gs1 * ws0), u3 = acc1[mt][nt][3] * (gs1 * ws1);
                    p.dst[(size_t) tm1 * p.ld + rn] = __fmul_rn(kernels::silu_quotient(g2), u2);
                    p.dst[(size_t) tm1 * p.ld + rn + 1] = __fmul_rn(kernels::silu_quotient(g3), u3);
                }
            } else if constexpr (SWIGLU) {
                if (tm0 < p.tokens) {
                    const float g0 = acc0[mt][nt][0] * (gs0 * ws0), u0 = acc1[mt][nt][0] * (gs0 * ws1);
                    const float g1 = acc0[mt][nt][1] * (gs0 * ws0), u1 = acc1[mt][nt][1] * (gs0 * ws1);
                    const __nv_bfloat16 h0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    const __nv_bfloat16 h1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    p.hdst[(size_t) tm0 * p.ld + rn] = h0;
                    p.hdst[(size_t) tm0 * p.ld + rn + 1] = h1;
                    if (p.amax) row_max0 = fmaxf(row_max0, fmaxf(fabsf(__bfloat162float(h0)), fabsf(__bfloat162float(h1))));
                }
                if (tm1 < p.tokens) {
                    const float g2 = acc0[mt][nt][2] * (gs1 * ws0), u2 = acc1[mt][nt][2] * (gs1 * ws1);
                    const float g3 = acc0[mt][nt][3] * (gs1 * ws0), u3 = acc1[mt][nt][3] * (gs1 * ws1);
                    const __nv_bfloat16 h2 = __float2bfloat16_rn((g2 / (1.0f + __expf(-g2))) * u2);
                    const __nv_bfloat16 h3 = __float2bfloat16_rn((g3 / (1.0f + __expf(-g3))) * u3);
                    p.hdst[(size_t) tm1 * p.ld + rn] = h2;
                    p.hdst[(size_t) tm1 * p.ld + rn + 1] = h3;
                    if (p.amax) row_max1 = fmaxf(row_max1, fmaxf(fabsf(__bfloat162float(h2)), fabsf(__bfloat162float(h3))));
                }
            } else if constexpr (BF) {
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.dst);
                if (tm0 < p.tokens) {
                    float v0 = acc0[mt][nt][0] * (gs0 * ws0), v1 = acc0[mt][nt][1] * (gs0 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { v0 += __bfloat162float(o[0]); v1 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v0); o[1] = __float2bfloat16_rn(v1);
                }
                if (tm1 < p.tokens) {
                    float v2 = acc0[mt][nt][2] * (gs1 * ws0), v3 = acc0[mt][nt][3] * (gs1 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { v2 += __bfloat162float(o[0]); v3 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v2); o[1] = __float2bfloat16_rn(v3);
                }
            } else {
                if (tm0 < p.tokens) {
                    float* o = p.dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][0] * (gs0 * ws0); o[1] += acc0[mt][nt][1] * (gs0 * ws0); }
                    else               { o[0]  = acc0[mt][nt][0] * (gs0 * ws0); o[1]  = acc0[mt][nt][1] * (gs0 * ws0); }
                }
                if (tm1 < p.tokens) {
                    float* o = p.dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][2] * (gs1 * ws0); o[1] += acc0[mt][nt][3] * (gs1 * ws0); }
                    else               { o[0]  = acc0[mt][nt][2] * (gs1 * ws0); o[1]  = acc0[mt][nt][3] * (gs1 * ws0); }
                }
            }
        }
        if constexpr (SWIGLU) {
            if (p.amax) {
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
                if (tig == 0) {
                    if (tm0 < p.tokens) atomic_max_pos_float(&p.amax[tm0], row_max0);
                    if (tm1 < p.tokens) atomic_max_pos_float(&p.amax[tm1], row_max1);
                }
            }
        }
    }
}

// ---- sm_86 strip-chunked NVFP4->FP16 dequant + cuBLAS FP16->FP32 path (~42 TFLOP/s on RTX 3060) ----

__global__ void dequant_a_f16_kernel(const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
                                     int tokens, int K, uint16_t* __restrict__ out_f16) {
    const int n_g = K >> 4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n_g;
    if (idx >= total) return;
    const int t = (int) (idx / n_g);
    const int g = (int) (idx - (int64_t) t * n_g);
    const int n_k256 = K >> 8;
    const uint2 cw = *reinterpret_cast<const uint2*>(a_codes + (size_t) t * (K >> 1) + (size_t) g * 8);
    const int64_t sc_idx = ((int64_t) (t >> 8) * n_k256 + (g >> 4)) * 4096 + (t & 255) * 16 + (g & 15);
    decode_nvfp4_16_f16(cw, a_scales[sc_idx], out_f16 + (size_t) t * K + (size_t) g * 16);
}

__global__ void dequant_w_f16_kernel(const uint8_t* __restrict__ b_codes, const uint8_t* __restrict__ b_scales,
                                     int r0, int strip_rows, int K, uint16_t* __restrict__ out_f16) {
    const int n_g = K >> 4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) strip_rows * n_g;
    if (idx >= total) return;
    const int rl = (int) (idx / n_g);
    const int g = (int) (idx - (int64_t) rl * n_g);
    const int r = r0 + rl;
    const int n_k64 = K >> 6;
    const uint2 cw = *reinterpret_cast<const uint2*>(b_codes + (size_t) r * (K >> 1) + (size_t) g * 8);
    const int64_t sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
    decode_nvfp4_16_f16(cw, b_scales[sc_idx], out_f16 + (size_t) rl * K + (size_t) g * 16);
}

__global__ void scale_plain_f32_kernel(float* __restrict__ dst, int64_t ld, int r0, int strip_rows, int tokens,
                                       const float* __restrict__ gs, const float* __restrict__ ws) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float sc = gs[t] * (*ws);
    float4* p = reinterpret_cast<float4*>(dst + (int64_t) t * ld + r0 + (c4 << 2));
    float4 v = *p;
    v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
    *p = v;
}

template <bool ADD, bool BF>
__global__ void epilogue_plain_strip_kernel(const float* __restrict__ src, float* __restrict__ dst_raw, int64_t ld,
                                            int r0, int strip_rows, int tokens,
                                            const float* __restrict__ gs, const float* __restrict__ ws) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float sc = gs[t] * (*ws);
    const float4 v = *reinterpret_cast<const float4*>(src + (int64_t) t * strip_rows + (c4 << 2));
    float s0 = v.x * sc, s1 = v.y * sc, s2 = v.z * sc, s3 = v.w * sc;
    if constexpr (BF) {
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(dst_raw) + (int64_t) t * ld + r0 + (c4 << 2);
        if constexpr (ADD) {
            const uint2 cur = *reinterpret_cast<const uint2*>(o);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
            s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
        }
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(s2, s3);
        *reinterpret_cast<uint2*>(o) = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    } else {
        float4* o = reinterpret_cast<float4*>(dst_raw + (int64_t) t * ld + r0 + (c4 << 2));
        if constexpr (ADD) {
            const float4 cur = *o;
            s0 += cur.x; s1 += cur.y; s2 += cur.z; s3 += cur.w;
        }
        *o = make_float4(s0, s1, s2, s3);
    }
}

__global__ void epilogue_swiglu_qstatic_strip_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                                     int r0, int strip_rows, int tokens, int eff_tokens, int q_cols,
                                                     const float* __restrict__ gs, const float* __restrict__ ws0,
                                                     const float* __restrict__ ws1, const float* __restrict__ q_g,
                                                     uint8_t* __restrict__ q_codes, uint8_t* __restrict__ q_scales,
                                                     float* __restrict__ q_gs) {
    const int n_grp = strip_rows >> 4;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t grp_id = tid >> 2;
    const int lane4 = (int) (tid & 3);
    const int64_t total_grp = (int64_t) eff_tokens * n_grp;
    if (grp_id >= total_grp) return;

    const int t = (int) (grp_id / n_grp);
    const int b_loc = (int) (grp_id - (int64_t) t * n_grp);
    const int b = (r0 >> 4) + b_loc;
    const bool live = t < tokens;

    const float qg = *q_g;
    if (live && r0 == 0 && b_loc == 0 && lane4 == 0) q_gs[t] = qg;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (live) {
        const float g_tok = gs[t];
        const float ag = __fmul_rn(g_tok, *ws0);
        const float au = __fmul_rn(g_tok, *ws1);
        const int64_t off = (int64_t) t * strip_rows + (b_loc << 4) + (lane4 << 2);
        const float4 gv = *reinterpret_cast<const float4*>(gbuf + off);
        const float4 uv = *reinterpret_cast<const float4*>(ubuf + off);
        v0 = __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.x, ag)), __fmul_rn(uv.x, au));
        v1 = __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.y, ag)), __fmul_rn(uv.y, au));
        v2 = __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.z, ag)), __fmul_rn(uv.z, au));
        v3 = __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.w, ag)), __fmul_rn(uv.w, au));
    }

    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));

    const float raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * qg;
    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;

    const uint32_t b0 = (uint32_t) f32_to_e2m1_rn_d(v0 * inv) | ((uint32_t) f32_to_e2m1_rn_d(v1 * inv) << 4);
    const uint32_t b1 = (uint32_t) f32_to_e2m1_rn_d(v2 * inv) | ((uint32_t) f32_to_e2m1_rn_d(v3 * inv) << 4);
    const uint16_t pair16 = (uint16_t) (b0 | (b1 << 8));
    if (live) {
        *reinterpret_cast<uint16_t*>(q_codes + (int64_t) t * (q_cols >> 1) + (b << 3) + (lane4 << 1)) = pair16;
    }
    if (lane4 == 0) {
        q_scales[((int64_t) (t / kBT) * (q_cols / 256) + (b >> 4)) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] = (uint8_t) sb;
    }
}

template <bool F32_OUT>
__global__ void epilogue_swiglu_strip_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                             int r0, int strip_rows, int tokens, int64_t ld,
                                             const float* __restrict__ gs, const float* __restrict__ ws0,
                                             const float* __restrict__ ws1, float* __restrict__ dst_f32,
                                             __nv_bfloat16* __restrict__ hdst, float* __restrict__ amax) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float g_tok = gs[t];
    const float ag = __fmul_rn(g_tok, *ws0);
    const float au = __fmul_rn(g_tok, *ws1);
    const int64_t src_off = (int64_t) t * strip_rows + (c4 << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gbuf + src_off);
    const float4 uv = *reinterpret_cast<const float4*>(ubuf + src_off);
    if constexpr (F32_OUT) {
        const float4 out = make_float4(
            __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.x, ag)), __fmul_rn(uv.x, au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.y, ag)), __fmul_rn(uv.y, au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.z, ag)), __fmul_rn(uv.z, au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn(gv.w, ag)), __fmul_rn(uv.w, au)));
        *reinterpret_cast<float4*>(dst_f32 + (int64_t) t * ld + r0 + (c4 << 2)) = out;
    } else {
        auto fn = [](float g, float u) -> __nv_bfloat16 { return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u); };
        const __nv_bfloat16 h0 = fn(gv.x * ag, uv.x * au);
        const __nv_bfloat16 h1 = fn(gv.y * ag, uv.y * au);
        const __nv_bfloat16 h2 = fn(gv.z * ag, uv.z * au);
        const __nv_bfloat16 h3 = fn(gv.w * ag, uv.w * au);
        __nv_bfloat16* o = hdst + (int64_t) t * ld + r0 + (c4 << 2);
        o[0] = h0; o[1] = h1; o[2] = h2; o[3] = h3;
        if (amax) {
            float m = fmaxf(fmaxf(fabsf(__bfloat162float(h0)), fabsf(__bfloat162float(h1))),
                            fmaxf(fabsf(__bfloat162float(h2)), fabsf(__bfloat162float(h3))));
            atomic_max_pos_float(&amax[t], m);
        }
    }
}

struct Sm86BlasCtx {
    std::mutex mu;
    cublasHandle_t h = nullptr;
    void* blas_ws = nullptr;
    uint8_t* buf = nullptr;
    size_t buf_cap = 0;
    bool failed = false;
    // Cached single-strip dequantized INT8 weight at buf[0..w_bytes] + scales at buf[w_bytes..]
    const void* cached_w_ptr = nullptr;
    int cached_w_row0 = 0;
    int cached_w_rows = 0;
    int cached_w_K = 0;

    bool init(size_t need_bytes) {
        if (failed) return false;
        if (!h) {
            if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { failed = true; return false; }
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
            cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
            constexpr size_t kWs = 8u << 20;
            if (cudaMalloc(&blas_ws, kWs) == cudaSuccess) {
                cublasSetWorkspace(h, blas_ws, kWs);
            } else {
                cudaGetLastError();
                blas_ws = nullptr;
            }
        }
        if (need_bytes > buf_cap) {
            const size_t alloc_bytes = std::max(need_bytes, (size_t) (132u << 20));
            uint8_t* fresh = nullptr;
            if (cudaMalloc(&fresh, alloc_bytes) != cudaSuccess) {
                cudaGetLastError();
                if (alloc_bytes == need_bytes || cudaMalloc(&fresh, need_bytes) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                if (buf) cudaFree(buf);
                buf = fresh;
                buf_cap = need_bytes;
                cached_w_ptr = nullptr;
                return true;
            }
            if (buf) cudaFree(buf);
            buf = fresh;
            buf_cap = alloc_bytes;
            cached_w_ptr = nullptr;
        }
        return true;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        if (buf) {
            cudaDeviceSynchronize();
            cudaFree(buf);
            buf = nullptr;
            buf_cap = 0;
            cached_w_ptr = nullptr;
        }
    }
};

Sm86BlasCtx& sm86_blas_ctx() {
    static Sm86BlasCtx ctxs[16];
    int dev = 0;
    cudaGetDevice(&dev);
    return ctxs[dev >= 0 && dev < 16 ? dev : 0];
}

void release_sm86_scratch() { sm86_blas_ctx().release(); }


// ---- sm_86 INT8 IMMA (CUBLAS_COMPUTE_32I, ~92 TOP/s/card on RTX 3060, 2x faster than FP16->FP32) ----
__device__ __forceinline__ int8_t f32_to_i8_rn(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return (int8_t) q;
}

__device__ __forceinline__ uint32_t pack4_i8(float v0, float v1, float v2, float v3) {
    return ((uint32_t)(uint8_t)f32_to_i8_rn(v0)) |
           ((uint32_t)(uint8_t)f32_to_i8_rn(v1) << 8) |
           ((uint32_t)(uint8_t)f32_to_i8_rn(v2) << 16) |
           ((uint32_t)(uint8_t)f32_to_i8_rn(v3) << 24);
}

// One block per token (or weight row): 1-pass register-only NVFP4 -> symmetric per-row INT8 + FP32 scale.
// Supports K <= kThreads * kMaxG * 16 (256*3*16 = 12288, 512*3*16 = 24576).
template <int kThreads, int kMaxG, bool IS_WEIGHT>
__global__ void __launch_bounds__(kThreads)
dequant_nvfp4_to_i8_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                           int row_offset, int K, int8_t* __restrict__ out_i8, float* __restrict__ out_scale) {
    __shared__ float s_max[kThreads / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rl = blockIdx.x;
    const int r = row_offset + rl;
    const int n_g = K >> 4;
    const int n_k256 = K >> 8;
    const int n_k64 = K >> 6;

    __half2 h2[kMaxG][8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxG; ++j) {
        const int g = tid + j * kThreads;
        if (g < n_g) {
            const uint2 cw = *reinterpret_cast<const uint2*>(codes + (size_t) r * (K >> 1) + (size_t) g * 8);
            int64_t sc_idx;
            if constexpr (IS_WEIGHT) {
                sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
            } else {
                sc_idx = ((int64_t) (r >> 8) * n_k256 + (g >> 4)) * 4096 + (r & 255) * 16 + (g & 15);
            }
            decode_nvfp4_16_f16(cw, scales[sc_idx], reinterpret_cast<uint16_t*>(h2[j]));
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float2 f = __half22float2(h2[j][m]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float row_max = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) row_max = fmaxf(row_max, s_max[w]);
    const float inv = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (tid == 0) out_scale[rl] = row_max * (1.0f / 127.0f);

    int8_t* dst = out_i8 + (size_t) rl * K;
#pragma unroll
    for (int j = 0; j < kMaxG; ++j) {
        const int g = tid + j * kThreads;
        if (g < n_g) {
            const float2 f0 = __half22float2(h2[j][0]), f1 = __half22float2(h2[j][1]);
            const float2 f2 = __half22float2(h2[j][2]), f3 = __half22float2(h2[j][3]);
            const float2 f4 = __half22float2(h2[j][4]), f5 = __half22float2(h2[j][5]);
            const float2 f6 = __half22float2(h2[j][6]), f7 = __half22float2(h2[j][7]);
            uint4 pk;
            pk.x = pack4_i8(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
            pk.y = pack4_i8(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
            pk.z = pack4_i8(f4.x * inv, f4.y * inv, f5.x * inv, f5.y * inv);
            pk.w = pack4_i8(f6.x * inv, f6.y * inv, f7.x * inv, f7.y * inv);
            *reinterpret_cast<uint4*>(dst + (size_t) g * 16) = pk;
        }
    }
}

template <bool ADD, bool BF>
__global__ void epilogue_plain_i32_strip_kernel(const int32_t* __restrict__ src, float* __restrict__ dst_raw, int64_t ld,
                                                int r0, int strip_rows, int tokens,
                                                const float* __restrict__ gs, const float* __restrict__ a_sc,
                                                const float* __restrict__ w_sc_row, const float* __restrict__ ws) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float tok_sc = gs[t] * a_sc[t] * (*ws);
    const int4 iv = *reinterpret_cast<const int4*>(src + (int64_t) t * strip_rows + (c4 << 2));
    const float4 rsc = *reinterpret_cast<const float4*>(w_sc_row + (c4 << 2));
    float s0 = (float) iv.x * (rsc.x * tok_sc);
    float s1 = (float) iv.y * (rsc.y * tok_sc);
    float s2 = (float) iv.z * (rsc.z * tok_sc);
    float s3 = (float) iv.w * (rsc.w * tok_sc);
    if constexpr (BF) {
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(dst_raw) + (int64_t) t * ld + r0 + (c4 << 2);
        if constexpr (ADD) {
            const uint2 cur = *reinterpret_cast<const uint2*>(o);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
            s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
        }
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(s2, s3);
        *reinterpret_cast<uint2*>(o) = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    } else {
        float4* o = reinterpret_cast<float4*>(dst_raw + (int64_t) t * ld + r0 + (c4 << 2));
        if constexpr (ADD) {
            const float4 cur = *o;
            s0 += cur.x; s1 += cur.y; s2 += cur.z; s3 += cur.w;
        }
        *o = make_float4(s0, s1, s2, s3);
    }
}

__global__ void epilogue_swiglu_qstatic_i32_strip_kernel(const int32_t* __restrict__ gbuf, const int32_t* __restrict__ ubuf,
                                                         int r0, int strip_rows, int tokens, int eff_tokens, int q_cols,
                                                         const float* __restrict__ gs, const float* __restrict__ a_sc,
                                                         const float* __restrict__ w_sc0, const float* __restrict__ w_sc1,
                                                         const float* __restrict__ ws0, const float* __restrict__ ws1,
                                                         const float* __restrict__ q_g,
                                                         uint8_t* __restrict__ q_codes, uint8_t* __restrict__ q_scales,
                                                         float* __restrict__ q_gs) {
    const int n_grp = strip_rows >> 4;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t grp_id = tid >> 2;
    const int lane4 = (int) (tid & 3);
    const int64_t total_grp = (int64_t) eff_tokens * n_grp;
    if (grp_id >= total_grp) return;

    const int t = (int) (grp_id / n_grp);
    const int b_loc = (int) (grp_id - (int64_t) t * n_grp);
    const int b = (r0 >> 4) + b_loc;
    const bool live = t < tokens;

    const float qg = *q_g;
    if (live && r0 == 0 && b_loc == 0 && lane4 == 0) q_gs[t] = qg;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (live) {
        const float g_tok = gs[t] * a_sc[t];
        const float ag = __fmul_rn(g_tok, *ws0);
        const float au = __fmul_rn(g_tok, *ws1);
        const int col = (b_loc << 4) + (lane4 << 2);
        const int64_t off = (int64_t) t * strip_rows + col;
        const int4 gv = *reinterpret_cast<const int4*>(gbuf + off);
        const int4 uv = *reinterpret_cast<const int4*>(ubuf + off);
        const float4 r0s = *reinterpret_cast<const float4*>(w_sc0 + col);
        const float4 r1s = *reinterpret_cast<const float4*>(w_sc1 + col);
        v0 = __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.x, r0s.x * ag)), __fmul_rn((float) uv.x, r1s.x * au));
        v1 = __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.y, r0s.y * ag)), __fmul_rn((float) uv.y, r1s.y * au));
        v2 = __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.z, r0s.z * ag)), __fmul_rn((float) uv.z, r1s.z * au));
        v3 = __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.w, r0s.w * ag)), __fmul_rn((float) uv.w, r1s.w * au));
    }

    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));

    const float raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * qg;
    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;

    const uint32_t b0 = (uint32_t) f32_to_e2m1_rn_d(v0 * inv) | ((uint32_t) f32_to_e2m1_rn_d(v1 * inv) << 4);
    const uint32_t b1 = (uint32_t) f32_to_e2m1_rn_d(v2 * inv) | ((uint32_t) f32_to_e2m1_rn_d(v3 * inv) << 4);
    const uint16_t pair16 = (uint16_t) (b0 | (b1 << 8));
    if (live) {
        *reinterpret_cast<uint16_t*>(q_codes + (int64_t) t * (q_cols >> 1) + (b << 3) + (lane4 << 1)) = pair16;
    }
    if (lane4 == 0) {
        q_scales[((int64_t) (t / kBT) * (q_cols / 256) + (b >> 4)) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] = (uint8_t) sb;
    }
}

template <bool F32_OUT>
__global__ void epilogue_swiglu_i32_strip_kernel(const int32_t* __restrict__ gbuf, const int32_t* __restrict__ ubuf,
                                                 int r0, int strip_rows, int tokens, int64_t ld,
                                                 const float* __restrict__ gs, const float* __restrict__ a_sc,
                                                 const float* __restrict__ w_sc0, const float* __restrict__ w_sc1,
                                                 const float* __restrict__ ws0, const float* __restrict__ ws1,
                                                 float* __restrict__ dst_f32, __nv_bfloat16* __restrict__ hdst,
                                                 float* __restrict__ amax) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float g_tok = gs[t] * a_sc[t];
    const float ag = __fmul_rn(g_tok, *ws0);
    const float au = __fmul_rn(g_tok, *ws1);
    const int col = c4 << 2;
    const int64_t src_off = (int64_t) t * strip_rows + col;
    const int4 gv = *reinterpret_cast<const int4*>(gbuf + src_off);
    const int4 uv = *reinterpret_cast<const int4*>(ubuf + src_off);
    const float4 r0s = *reinterpret_cast<const float4*>(w_sc0 + col);
    const float4 r1s = *reinterpret_cast<const float4*>(w_sc1 + col);
    if constexpr (F32_OUT) {
        const float4 out = make_float4(
            __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.x, r0s.x * ag)), __fmul_rn((float) uv.x, r1s.x * au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.y, r0s.y * ag)), __fmul_rn((float) uv.y, r1s.y * au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.z, r0s.z * ag)), __fmul_rn((float) uv.z, r1s.z * au)),
            __fmul_rn(kernels::silu_quotient(__fmul_rn((float) gv.w, r0s.w * ag)), __fmul_rn((float) uv.w, r1s.w * au)));
        *reinterpret_cast<float4*>(dst_f32 + (int64_t) t * ld + r0 + col) = out;
    } else {
        auto fn = [](float g, float u) -> __nv_bfloat16 { return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u); };
        const __nv_bfloat16 h0 = fn((float) gv.x * r0s.x * ag, (float) uv.x * r1s.x * au);
        const __nv_bfloat16 h1 = fn((float) gv.y * r0s.y * ag, (float) uv.y * r1s.y * au);
        const __nv_bfloat16 h2 = fn((float) gv.z * r0s.z * ag, (float) uv.z * r1s.z * au);
        const __nv_bfloat16 h3 = fn((float) gv.w * r0s.w * ag, (float) uv.w * r1s.w * au);
        __nv_bfloat16* o = hdst + (int64_t) t * ld + r0 + col;
        o[0] = h0; o[1] = h1; o[2] = h2; o[3] = h3;
        if (amax) {
            float m = fmaxf(fmaxf(fabsf(__bfloat162float(h0)), fabsf(__bfloat162float(h1))),
                            fmaxf(fabsf(__bfloat162float(h2)), fabsf(__bfloat162float(h3))));
            atomic_max_pos_float(&amax[t], m);
        }
    }
}

bool sm86_use_i8_prefill() {
    static const bool enabled = []() {
        const char* v = std::getenv("BASALT_SM86_PREFILL_FP16");
        return !(v && v[0] == '1');
    }();
    return enabled;
}

template <bool SWIGLU, bool ADD, bool BF, bool F32>
bool launch_sm86_cublas_i8(const Params& p, cudaStream_t s) {
    if (!sm86_use_i8_prefill()) return false;
    if (p.tokens < 128 || (p.tokens & 3) != 0 || p.rows < 256 || p.K < 256 || p.K > 24576 || (p.rows & 127) != 0)
        return false;
    Sm86BlasCtx& ctx = sm86_blas_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);

    auto up256 = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t a_bytes = up256((size_t) p.tokens * p.K * sizeof(int8_t));
    const size_t a_sc_bytes = up256((size_t) p.tokens * sizeof(float));

    constexpr size_t kMaxScratch = 160u << 20;
    const size_t per_row_bytes = (size_t) p.K * sizeof(int8_t) +
                                 (SWIGLU ? 2u : 1u) * ((size_t) p.tokens * sizeof(int32_t) + sizeof(float));
    size_t avail = kMaxScratch > (a_bytes + a_sc_bytes) ? (kMaxScratch - a_bytes - a_sc_bytes) : 0;
    int max_strip = (int) (avail / std::max<size_t>(per_row_bytes, 1));
    max_strip = (max_strip / 256) * 256;
    if (max_strip < 256) max_strip = 256;
    const int strip_cap = std::min(p.rows, std::min(max_strip, 8192));

    const size_t w_bytes = up256((size_t) strip_cap * p.K * sizeof(int8_t));
    const size_t w_sc_bytes = up256((size_t) strip_cap * sizeof(float));
    const size_t c_bytes = up256((size_t) p.tokens * strip_cap * sizeof(int32_t));
    const size_t need = a_bytes + a_sc_bytes + w_bytes + (SWIGLU ? 2 * w_sc_bytes : w_sc_bytes) +
                        (SWIGLU ? 2 * c_bytes : c_bytes) + 256;
    if (!ctx.init(need)) return false;
    ctx.cached_w_ptr = nullptr;

    uint8_t* ptr = ctx.buf;
    int8_t* a_i8 = reinterpret_cast<int8_t*>(ptr); ptr += a_bytes;
    float* a_sc = reinterpret_cast<float*>(ptr); ptr += a_sc_bytes;
    int8_t* w_i8 = reinterpret_cast<int8_t*>(ptr); ptr += w_bytes;
    float* w_sc0 = reinterpret_cast<float*>(ptr); ptr += w_sc_bytes;
    float* w_sc1 = SWIGLU ? reinterpret_cast<float*>(ptr) : nullptr; if (SWIGLU) ptr += w_sc_bytes;
    int32_t* c0 = reinterpret_cast<int32_t*>(ptr); ptr += c_bytes;
    int32_t* c1 = SWIGLU ? reinterpret_cast<int32_t*>(ptr) : nullptr;

    if (p.K <= 12288) {
        dequant_nvfp4_to_i8_kernel<256, 3, false><<<(unsigned) p.tokens, 256, 0, s>>>(
            p.a_codes, p.a_scales, 0, p.K, a_i8, a_sc);
    } else {
        dequant_nvfp4_to_i8_kernel<512, 3, false><<<(unsigned) p.tokens, 512, 0, s>>>(
            p.a_codes, p.a_scales, 0, p.K, a_i8, a_sc);
    }

    cublasSetStream(ctx.h, s);
    const int32_t one_i = 1, zero_i = 0;
    const int eff_tokens = (SWIGLU && F32 && p.q_codes) ? (((p.tokens + kBT - 1) / kBT) * kBT) : p.tokens;

    for (int r0 = 0; r0 < p.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, p.rows - r0);
        if (p.K <= 12288) {
            dequant_nvfp4_to_i8_kernel<256, 3, true><<<(unsigned) sr, 256, 0, s>>>(
                p.b_codes[0], p.b_scales[0], r0, p.K, w_i8, w_sc0);
        } else {
            dequant_nvfp4_to_i8_kernel<512, 3, true><<<(unsigned) sr, 512, 0, s>>>(
                p.b_codes[0], p.b_scales[0], r0, p.K, w_i8, w_sc0);
        }
        if (cublasGemmEx(ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, sr, p.tokens, p.K,
                         &one_i, w_i8, CUDA_R_8I, p.K, a_i8, CUDA_R_8I, p.K,
                         &zero_i, c0, CUDA_R_32I, sr, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if constexpr (SWIGLU) {
            if (p.K <= 12288) {
                dequant_nvfp4_to_i8_kernel<256, 3, true><<<(unsigned) sr, 256, 0, s>>>(
                    p.b_codes[1], p.b_scales[1], r0, p.K, w_i8, w_sc1);
            } else {
                dequant_nvfp4_to_i8_kernel<512, 3, true><<<(unsigned) sr, 512, 0, s>>>(
                    p.b_codes[1], p.b_scales[1], r0, p.K, w_i8, w_sc1);
            }
            if (cublasGemmEx(ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, sr, p.tokens, p.K,
                             &one_i, w_i8, CUDA_R_8I, p.K, a_i8, CUDA_R_8I, p.K,
                             &zero_i, c1, CUDA_R_32I, sr, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            if constexpr (F32) {
                if (p.q_codes) {
                    const int64_t tot_t = (int64_t) eff_tokens * (sr >> 4) * 4;
                    epilogue_swiglu_qstatic_i32_strip_kernel<<<(unsigned) ((tot_t + 255) / 256), 256, 0, s>>>(
                        c0, c1, r0, sr, p.tokens, eff_tokens, p.q_cols, p.gs, a_sc, w_sc0, w_sc1,
                        p.ws[0], p.ws[1], p.q_g, p.q_codes, p.q_scales, p.q_gs);
                } else {
                    const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
                    epilogue_swiglu_i32_strip_kernel<true><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                        c0, c1, r0, sr, p.tokens, p.ld, p.gs, a_sc, w_sc0, w_sc1, p.ws[0], p.ws[1], p.dst, nullptr, nullptr);
                }
            } else {
                const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
                epilogue_swiglu_i32_strip_kernel<false><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                    c0, c1, r0, sr, p.tokens, p.ld, p.gs, a_sc, w_sc0, w_sc1, p.ws[0], p.ws[1], nullptr, p.hdst, p.amax);
            }
        } else {
            const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
            epilogue_plain_i32_strip_kernel<ADD, BF><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                c0, p.dst, p.ld, r0, sr, p.tokens, p.gs, a_sc, w_sc0, p.ws[0]);
        }
    }
    return true;
}

template <bool SWIGLU, bool ADD, bool BF, bool F32>
bool launch_sm86_cublas(const Params& p, cudaStream_t s) {
    if (p.tokens < 128 || p.rows < 256 || p.K < 256 || (p.rows & 127) != 0) return false;
    Sm86BlasCtx& ctx = sm86_blas_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);

    const size_t align256 = 256;
    auto up256 = [](size_t v) { return (v + 255) & ~(size_t) 255; };

    const size_t a_bytes = up256((size_t) p.tokens * p.K * sizeof(uint16_t));
    const bool direct_plain = !SWIGLU && !ADD && !BF;

    constexpr size_t kMaxScratch = 160u << 20;
    const size_t per_row_bytes = (size_t) p.K * sizeof(uint16_t) +
                                 (SWIGLU ? 2u : (direct_plain ? 0u : 1u)) * (size_t) p.tokens * sizeof(float);
    size_t avail = kMaxScratch > a_bytes ? (kMaxScratch - a_bytes) : 0;
    int max_strip = (int) (avail / std::max<size_t>(per_row_bytes, 1));
    max_strip = (max_strip / 256) * 256;
    if (max_strip < 256) max_strip = 256;
    const int strip_cap = std::min(p.rows, std::min(max_strip, 4096));

    const size_t w_bytes = up256((size_t) strip_cap * p.K * sizeof(uint16_t));
    const size_t c_bytes = direct_plain ? 0 : up256((size_t) p.tokens * strip_cap * sizeof(float));
    const size_t need = a_bytes + w_bytes + (SWIGLU ? 2 * c_bytes : c_bytes) + align256;
    if (!ctx.init(need)) return false;
    ctx.cached_w_ptr = nullptr;

    uint16_t* a_f16 = reinterpret_cast<uint16_t*>(ctx.buf);
    uint16_t* w_f16 = reinterpret_cast<uint16_t*>(ctx.buf + a_bytes);
    float* c0 = direct_plain ? nullptr : reinterpret_cast<float*>(ctx.buf + a_bytes + w_bytes);
    float* c1 = SWIGLU ? reinterpret_cast<float*>(ctx.buf + a_bytes + w_bytes + c_bytes) : nullptr;

    {
        const int64_t total_g = (int64_t) p.tokens * (p.K >> 4);
        dequant_a_f16_kernel<<<(unsigned) ((total_g + 255) / 256), 256, 0, s>>>(p.a_codes, p.a_scales, p.tokens, p.K, a_f16);
    }

    cublasSetStream(ctx.h, s);
    const float one = 1.0f, zero = 0.0f;
    const int eff_tokens = (SWIGLU && F32 && p.q_codes) ? (((p.tokens + kBT - 1) / kBT) * kBT) : p.tokens;

    for (int r0 = 0; r0 < p.rows; r0 += strip_cap) {
        const int sr = std::min(strip_cap, p.rows - r0);
        const int64_t wg_tot = (int64_t) sr * (p.K >> 4);
        dequant_w_f16_kernel<<<(unsigned) ((wg_tot + 255) / 256), 256, 0, s>>>(p.b_codes[0], p.b_scales[0], r0, sr, p.K, w_f16);
        float* dst0 = direct_plain ? (p.dst + r0) : c0;
        const int ldc0 = direct_plain ? (int) p.ld : sr;
        if (cublasGemmEx(ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, sr, p.tokens, p.K,
                         &one, w_f16, CUDA_R_16F, p.K, a_f16, CUDA_R_16F, p.K,
                         &zero, dst0, CUDA_R_32F, ldc0, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if constexpr (SWIGLU) {
            dequant_w_f16_kernel<<<(unsigned) ((wg_tot + 255) / 256), 256, 0, s>>>(p.b_codes[1], p.b_scales[1], r0, sr, p.K, w_f16);
            if (cublasGemmEx(ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, sr, p.tokens, p.K,
                             &one, w_f16, CUDA_R_16F, p.K, a_f16, CUDA_R_16F, p.K,
                             &zero, c1, CUDA_R_32F, sr, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            if constexpr (F32) {
                if (p.q_codes) {
                    const int64_t tot_t = (int64_t) eff_tokens * (sr >> 4) * 4;
                    epilogue_swiglu_qstatic_strip_kernel<<<(unsigned) ((tot_t + 255) / 256), 256, 0, s>>>(
                        c0, c1, r0, sr, p.tokens, eff_tokens, p.q_cols, p.gs, p.ws[0], p.ws[1], p.q_g,
                        p.q_codes, p.q_scales, p.q_gs);
                } else {
                    const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
                    epilogue_swiglu_strip_kernel<true><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                        c0, c1, r0, sr, p.tokens, p.ld, p.gs, p.ws[0], p.ws[1], p.dst, nullptr, nullptr);
                }
            } else {
                const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
                epilogue_swiglu_strip_kernel<false><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                    c0, c1, r0, sr, p.tokens, p.ld, p.gs, p.ws[0], p.ws[1], nullptr, p.hdst, p.amax);
            }
        } else if (direct_plain) {
            const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
            scale_plain_f32_kernel<<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(p.dst, p.ld, r0, sr, p.tokens, p.gs, p.ws[0]);
        } else {
            const int64_t tot4 = (int64_t) p.tokens * (sr >> 2);
            epilogue_plain_strip_kernel<ADD, BF><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                c0, p.dst, p.ld, r0, sr, p.tokens, p.gs, p.ws[0]);
        }
    }
    return true;
}

#endif  // BASALT_CUDA_CC >= 90

constexpr int kAmaxThreads = 128;

// fixed_g: one calibrated scale for every token (a checkpoint's static input_scale) in place of amax / (6 * 448); a
// value past 6 * 448 * g saturates.
template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows, const float* __restrict__ nw = nullptr,
                                float eps = 0.0f, Xn* __restrict__ xn = nullptr, const float* __restrict__ rowmax = nullptr,
                                const float* __restrict__ fixed_g = nullptr) {
    constexpr int threads = AMAX ? kAmaxThreads : 32;
    const int lane = threadIdx.x % threads;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / threads) + threadIdx.x / threads;
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {   // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += threads) *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In* xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4*) (xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2*) (xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4*) (xr + c);
        } else {
            const uint2 u = *(const uint2*) (xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4*) (nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else if (!fixed_g || (NORM && xn)) {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4*) (xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(xn + r * cols + 16 * b + 4 * i) =
                            make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = fixed_g ? *fixed_g : amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += threads) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));   // the first source is the high nibble
#else
            c = (unsigned short) (f32_to_e2m1_rn_d(v[2 * j] * inv) | (f32_to_e2m1_rn_d(v[2 * j + 1] * inv) << 4));
#endif
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------------- host

#if BASALT_CUDA_CC >= 90
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// A byte matrix [rows][cols] (row stride `stride` bytes), box [box_r][box_c], into a kernel argument.
TmaDesc map_2d(const void* base, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r,
               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promo, const char* what,
               CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "fp4 dense: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    CUtensorMap m;
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
    if (f(&m, type, 2, const_cast<void*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp4 dense: tensor map of %s failed", what);
        std::exit(1);
    }
    TmaDesc d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

#endif

int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

struct RereadShape {
    unsigned grid, threads;
    size_t smem;
};
RereadShape reread_shape(int64_t rows, int64_t cols) {
#if BASALT_CUDA_CC == 121
    constexpr int64_t kL2Bytes = 20 << 20;
    if (rows * cols * (int64_t) sizeof(float) > kL2Bytes)
        return {(unsigned) (padded(rows) / 2), 64, 48 << 10};
#endif
    return {(unsigned) (padded(rows) / 8), 256, 0};
}

#if BASALT_CUDA_CC >= 90
template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
void launch_tile(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    constexpr int loaded_rows = kBR / (SWIGLU ? 2 : 1);
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<BT, SWIGLU, ADD, BF, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    const uint8_t* a = (const uint8_t*) act;
    const int64_t code_bytes = tokens * (K / 2);
    p.a_codes = map_2d(a, K / 2, tokens, K / 2, 64, BT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation codes");
    p.a_scales = map_2d(a + code_bytes, 256, padded(tokens) / kBT * (K / 256) * 16, 256, 256, BT / 16,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    const void* w[2] = {w0, w1};
    for (int b = 0; b < (SWIGLU ? 2 : 1); ++b) {
        const uint8_t* wb = (const uint8_t*) w[b];
        p.b_codes[b] = map_2d(wb, K / 2, rows, K / 2, 64, loaded_rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "weight codes");
        p.b_scales[b] = map_2d(wb + rows * K / 2, 16, (uint64_t) rows * K / 256, 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    }
    if constexpr ((SWIGLU && !F32) || BF) {   // the BF16 rows a block's tile is stored to (and, for the add, loaded from)
        const void* out = SWIGLU ? (const void*) p.hdst : (const void*) p.dst;
        p.out = map_2d(out, (uint64_t) rows, (uint64_t) tokens, (uint64_t) p.ld * 2, kSlabRows, BT, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, "output rows", CU_TENSOR_MAP_DATA_TYPE_UINT16);
    }
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kBT - 1) / kBT);
    const int64_t row_tiles = rows / loaded_rows;
    kernel<BT, SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kThreads, kSmem, s>>>(p);
    ck(cudaGetLastError(), "product");
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
#if BASALT_CUDA_CC == 121
    if (tokens <= kBT / 2)
        return launch_tile<kBT / 2, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
#endif
    launch_tile<kBT, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
}
#else
template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false> void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K,
                                             const void* act, int64_t tokens, cudaStream_t s) {
    const uint8_t* a = static_cast<const uint8_t*>(act);
    p.a_codes = a;
    p.a_scales = a + (size_t) tokens * (size_t) (K / 2);
    const uint8_t* wb0 = static_cast<const uint8_t*>(w0);
    p.b_codes[0] = wb0;
    p.b_scales[0] = wb0 + (size_t) rows * (size_t) (K / 2);
    if constexpr (SWIGLU) {
        const uint8_t* wb1 = static_cast<const uint8_t*>(w1);
        p.b_codes[1] = wb1;
        p.b_scales[1] = wb1 + (size_t) rows * (size_t) (K / 2);
    }
    p.rows = (int) rows;
    p.K = (int) K;
    p.tokens = (int) tokens;
    if (launch_sm86_cublas_i8<SWIGLU, ADD, BF, F32>(p, s) || launch_sm86_cublas<SWIGLU, ADD, BF, F32>(p, s)) {
        ck(cudaGetLastError(), "product");
        return;
    }
    constexpr int kBT_s = SWIGLU ? 64 : 128;
    constexpr int kBR_s = 128;
    const int64_t eff_tokens = (SWIGLU && F32 && p.q_codes) ? padded(tokens) : tokens;
    p.tok_tiles = (int) ((eff_tokens + kBT_s - 1) / kBT_s);
    const int row_tiles = (int) ((rows + kBR_s - 1) / kBR_s);
    kernel_sm86<SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), 256, 0, s>>>(p);
    ck(cudaGetLastError(), "product");
}
#endif

// `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst, int64_t ld,
           const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) || !al(b, 16) ||
        !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows, (long long) K,
                           (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<false><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, ld, rows);
    ck(cudaGetLastError(), "quantize");
}

void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize_static %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                    (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "quantize_static");
}

void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize_static %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "rms_norm_quantize_static");
}

void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    constexpr int per_block = 256 / kAmaxThreads;
    const unsigned grid = (unsigned) ((padded(rows) + per_block - 1) / per_block);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                          static_cast<float*>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, cols, rows, w, eps,
        reinterpret_cast<__nv_bfloat16*>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu_f32");
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.dst = dst;
    p.ld = ld;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, out, rows, "swiglu_quantize_static");
    if (rows % 256 || out == act || out_gs == gs) {
        basalt::log::error("basalt", "fp4 dense: swiglu_quantize_static: %lld rows, or its output over its input", (long long) rows);
        std::exit(1);
    }
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.q_codes = (uint8_t*) out;
    p.q_scales = p.q_codes + (size_t) tokens * (size_t) (rows / 2);
    p.q_gs = out_gs;
    p.q_g = input_scale;
    p.q_cols = (int) rows;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

namespace {

// Direct FP32 -> symmetric per-row INT8 + FP32 scale (1 block per row, 256 threads).
// Fast register-cached path for cols <= 8192 (covers E=6656, qd=4096 in a single DRAM read).
template <int kThreads, int kMaxVec4>
__global__ void __launch_bounds__(kThreads)
quantize_i8_reg_kernel(const float* __restrict__ x, int cols, int8_t* __restrict__ out, float* __restrict__ out_sc) {
    __shared__ float s_max[kThreads / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x;
    const int n4 = cols >> 2;
    const float4* __restrict__ src = reinterpret_cast<const float4*>(x + (size_t) row * cols);
    float4 vals[kMaxVec4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVec4; ++j) {
        const int idx = tid + j * kThreads;
        if (idx < n4) {
            const float4 v = src[idx];
            vals[j] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float rmax = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) rmax = fmaxf(rmax, s_max[w]);
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (tid == 0) out_sc[row] = rmax * (1.0f / 127.0f);
    uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(out + (size_t) row * cols);
#pragma unroll
    for (int j = 0; j < kMaxVec4; ++j) {
        const int idx = tid + j * kThreads;
        if (idx < n4) {
            const float4 v = vals[j];
            dst[idx] = pack4_i8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

__global__ void __launch_bounds__(256)
quantize_i8_generic_kernel(const float* __restrict__ x, int cols, int8_t* __restrict__ out, float* __restrict__ out_sc) {
    __shared__ float s_max[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x;
    const int n4 = cols >> 2;
    const float4* __restrict__ src = reinterpret_cast<const float4*>(x + (size_t) row * cols);
    float amax = 0.0f;
    for (int idx = tid; idx < n4; idx += 256) {
        const float4 v = src[idx];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float rmax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_max[w]);
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (tid == 0) out_sc[row] = rmax * (1.0f / 127.0f);
    uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(out + (size_t) row * cols);
    for (int idx = tid; idx < n4; idx += 256) {
        const float4 v = src[idx];
        dst[idx] = pack4_i8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
}

// Fused RMSNorm(FP32) -> symmetric per-row INT8 + FP32 scale (1 DRAM read of x & w for cols <= 8192).
template <int kThreads, int kMaxVec4>
__global__ void __launch_bounds__(kThreads)
rms_norm_quantize_i8_reg_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int cols,
                                int8_t* __restrict__ out, float* __restrict__ out_sc,
                                const float* __restrict__ input_scale) {
    __shared__ float s_ss[kThreads / 32];
    __shared__ float s_max[kThreads / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x;
    const int n4 = cols >> 2;
    const float4* __restrict__ src = reinterpret_cast<const float4*>(x + (size_t) row * cols);
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(w);
    float4 vals[kMaxVec4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVec4; ++j) {
        const int idx = tid + j * kThreads;
        if (idx < n4) {
            const float4 v = src[idx];
            vals[j] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    float tot_ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kThreads / 32; ++k) tot_ss += s_ss[k];
    const float inv_rms = rsqrtf(tot_ss / (float) cols + eps);
    const float lim = input_scale ? (6.0f * 448.0f * (*input_scale)) : 0.0f;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVec4; ++j) {
        const int idx = tid + j * kThreads;
        if (idx < n4) {
            const float4 wt = w4[idx];
            float4 v = vals[j];
            v.x *= inv_rms * wt.x;
            v.y *= inv_rms * wt.y;
            v.z *= inv_rms * wt.z;
            v.w *= inv_rms * wt.w;
            if (lim > 0.0f) {
                v.x = fminf(fmaxf(v.x, -lim), lim);
                v.y = fminf(fmaxf(v.y, -lim), lim);
                v.z = fminf(fmaxf(v.z, -lim), lim);
                v.w = fminf(fmaxf(v.w, -lim), lim);
            }
            vals[j] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float rmax = 0.0f;
#pragma unroll
    for (int k = 0; k < kThreads / 32; ++k) rmax = fmaxf(rmax, s_max[k]);
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (tid == 0) out_sc[row] = rmax * (1.0f / 127.0f);
    uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(out + (size_t) row * cols);
#pragma unroll
    for (int j = 0; j < kMaxVec4; ++j) {
        const int idx = tid + j * kThreads;
        if (idx < n4) {
            const float4 v = vals[j];
            dst[idx] = pack4_i8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

template <bool SILU>
__global__ void epilogue_i8_act_f32_kernel(const int32_t* __restrict__ src, float* __restrict__ dst, int64_t ld,
                                           int r0, int strip_rows, int tokens,
                                           const float* __restrict__ a_sc, const float* __restrict__ w_sc,
                                           const float* __restrict__ ws) {
    const int n4 = strip_rows >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n4;
    if (idx >= total) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float tok_sc = a_sc[t] * (*ws);
    const int4 iv = *reinterpret_cast<const int4*>(src + (int64_t) t * strip_rows + (c4 << 2));
    const float4 rsc = *reinterpret_cast<const float4*>(w_sc + (c4 << 2));
    float s0 = (float) iv.x * (rsc.x * tok_sc);
    float s1 = (float) iv.y * (rsc.y * tok_sc);
    float s2 = (float) iv.z * (rsc.z * tok_sc);
    float s3 = (float) iv.w * (rsc.w * tok_sc);
    if constexpr (SILU) {
        s0 = kernels::silu_quotient(s0);
        s1 = kernels::silu_quotient(s1);
        s2 = kernels::silu_quotient(s2);
        s3 = kernels::silu_quotient(s3);
    }
    *reinterpret_cast<float4*>(dst + (int64_t) t * ld + r0 + (c4 << 2)) = make_float4(s0, s1, s2, s3);
}

// Single-strip epilogue: val[t, r] = silu_gate[t, r] * (c0[t, r] * w_sc[r] * a_sc[t] * (*ws)) -> symmetric per-row INT8.
// 1 block per token, 256 threads, fully coalesced reads of c0 & silu_gate and coalesced uint32_t writes of out_i8.
__global__ void __launch_bounds__(256)
epilogue_i8_act_mul_qi8_kernel(const int32_t* __restrict__ src, const float* __restrict__ silu_gate, int64_t ld_gate,
                               int rows, const float* __restrict__ a_sc, const float* __restrict__ w_sc,
                               const float* __restrict__ ws, int8_t* __restrict__ out_i8, float* __restrict__ out_sc,
                               const float* __restrict__ input_scale) {
    __shared__ float s_max[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.x;
    const int n4 = rows >> 2;
    const float tok_sc = a_sc[t] * (*ws);
    const float lim = input_scale ? (6.0f * 448.0f * (*input_scale)) : 0.0f;
    const int4* __restrict__ c4 = reinterpret_cast<const int4*>(src + (int64_t) t * rows);
    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(silu_gate + (int64_t) t * ld_gate);
    const float4* __restrict__ ws4 = reinterpret_cast<const float4*>(w_sc);
    float amax = 0.0f;
    for (int idx = tid; idx < n4; idx += 256) {
        const int4 iv = c4[idx];
        const float4 gv = g4[idx];
        const float4 rsc = ws4[idx];
        float v0 = gv.x * ((float) iv.x * (rsc.x * tok_sc));
        float v1 = gv.y * ((float) iv.y * (rsc.y * tok_sc));
        float v2 = gv.z * ((float) iv.z * (rsc.z * tok_sc));
        float v3 = gv.w * ((float) iv.w * (rsc.w * tok_sc));
        if (lim > 0.0f) {
            v0 = fminf(fmaxf(v0, -lim), lim);
            v1 = fminf(fmaxf(v1, -lim), lim);
            v2 = fminf(fmaxf(v2, -lim), lim);
            v3 = fminf(fmaxf(v3, -lim), lim);
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float rmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) rmax = fmaxf(rmax, s_max[k]);
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (tid == 0) out_sc[t] = rmax * (1.0f / 127.0f);
    uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(out_i8 + (int64_t) t * rows);
    for (int idx = tid; idx < n4; idx += 256) {
        const int4 iv = c4[idx];
        const float4 gv = g4[idx];
        const float4 rsc = ws4[idx];
        float v0 = gv.x * ((float) iv.x * (rsc.x * tok_sc));
        float v1 = gv.y * ((float) iv.y * (rsc.y * tok_sc));
        float v2 = gv.z * ((float) iv.z * (rsc.z * tok_sc));
        float v3 = gv.w * ((float) iv.w * (rsc.w * tok_sc));
        if (lim > 0.0f) {
            v0 = fminf(fmaxf(v0, -lim), lim);
            v1 = fminf(fmaxf(v1, -lim), lim);
            v2 = fminf(fmaxf(v2, -lim), lim);
            v3 = fminf(fmaxf(v3, -lim), lim);
        }
        dst[idx] = pack4_i8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    }
}

enum class I8ActMode { Plain, Silu, MulQi8 };

template <I8ActMode MODE>
bool launch_sm86_i8_act(const void* w, const float* w_scale, int64_t rows, int64_t K,
                        const int8_t* a_i8, const float* a_sc, int64_t tokens,
                        float* dst, int64_t ld, const float* silu_gate, int64_t ld_gate,
                        int8_t* out_i8, float* out_sc, const float* input_scale, cudaStream_t s,
                        int64_t total_rows = 0, int64_t row_off = 0) {
    if (!sm86_use_i8_prefill()) return false;
    if (total_rows == 0) total_rows = rows;
    if (tokens < 128 || rows < 256 || K < 256 || K > 24576 || (rows & 127) != 0 ||
        row_off < 0 || (row_off & 127) != 0 || row_off + rows > total_rows)
        return false;
    const int64_t tok_pad = (tokens + 3) & ~int64_t(3);
    Sm86BlasCtx& ctx = sm86_blas_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);

    auto up256 = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    constexpr size_t kMaxScratch = 160u << 20;
    const size_t per_row_bytes = (size_t) K * sizeof(int8_t) + (size_t) tok_pad * sizeof(int32_t) + sizeof(float);
    int max_strip = (int) (kMaxScratch / std::max<size_t>(per_row_bytes, 1));
    max_strip = (max_strip / 256) * 256;
    if (max_strip < 256) max_strip = 256;
    const int strip_cap = (int) std::min<int64_t>(rows, std::min<int>(max_strip, 16384));
    if constexpr (MODE == I8ActMode::MulQi8) {
        if (strip_cap < rows) return false;   // MulQi8 requires full single-strip per-row amax
    }

    const size_t w_bytes = up256((size_t) strip_cap * (size_t) K * sizeof(int8_t));
    const size_t w_sc_bytes = up256((size_t) strip_cap * sizeof(float));
    const size_t c_bytes = up256((size_t) tok_pad * (size_t) strip_cap * sizeof(int32_t));
    const size_t need = w_bytes + w_sc_bytes + c_bytes + 256;
    if (!ctx.init(need)) return false;

    uint8_t* ptr = ctx.buf;
    int8_t* w_i8 = reinterpret_cast<int8_t*>(ptr); ptr += w_bytes;
    float* w_sc0 = reinterpret_cast<float*>(ptr); ptr += w_sc_bytes;
    int32_t* c0 = reinterpret_cast<int32_t*>(ptr);

    const uint8_t* b_codes = static_cast<const uint8_t*>(w);
    const uint8_t* b_scales = b_codes + (size_t) total_rows * ((size_t) K >> 1);
    const bool single_strip = (strip_cap >= rows);

    cublasSetStream(ctx.h, s);
    const int32_t one_i = 1, zero_i = 0;

    for (int r0 = 0; r0 < (int) rows; r0 += strip_cap) {
        const int sr = (int) std::min<int64_t>(strip_cap, rows - r0);
        const bool cache_hit = single_strip && ctx.cached_w_ptr == b_codes &&
                               ctx.cached_w_row0 == (int) row_off &&
                               ctx.cached_w_rows == (int) rows && ctx.cached_w_K == (int) K;
        if (!cache_hit) {
            if (K <= 12288) {
                dequant_nvfp4_to_i8_kernel<256, 3, true><<<(unsigned) sr, 256, 0, s>>>(
                    b_codes, b_scales, (int) (row_off + r0), (int) K, w_i8, w_sc0);
            } else {
                dequant_nvfp4_to_i8_kernel<512, 3, true><<<(unsigned) sr, 512, 0, s>>>(
                    b_codes, b_scales, (int) (row_off + r0), (int) K, w_i8, w_sc0);
            }
            if (single_strip) {
                ctx.cached_w_ptr = b_codes;
                ctx.cached_w_row0 = (int) row_off;
                ctx.cached_w_rows = (int) rows;
                ctx.cached_w_K = (int) K;
            } else {
                ctx.cached_w_ptr = nullptr;
            }
        }
        if (cublasGemmEx(ctx.h, CUBLAS_OP_T, CUBLAS_OP_N, sr, (int) tok_pad, (int) K,
                         &one_i, w_i8, CUDA_R_8I, (int) K, a_i8, CUDA_R_8I, (int) K,
                         &zero_i, c0, CUDA_R_32I, sr, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if constexpr (MODE == I8ActMode::MulQi8) {
            epilogue_i8_act_mul_qi8_kernel<<<(unsigned) tokens, 256, 0, s>>>(
                c0, silu_gate, ld_gate, sr, a_sc, w_sc0, w_scale, out_i8, out_sc, input_scale);
        } else {
            const int64_t tot4 = tokens * (sr >> 2);
            epilogue_i8_act_f32_kernel<MODE == I8ActMode::Silu><<<(unsigned) ((tot4 + 255) / 256), 256, 0, s>>>(
                c0, dst, ld, r0, sr, (int) tokens, a_sc, w_sc0, w_scale);
        }
    }
    return true;
}

}  // namespace

bool sm86_i8_active() {
    int dev = 0, cc_major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return cc_major < 10 && sm86_use_i8_prefill();
}

void quantize_i8(const float* x, int64_t rows, int64_t cols, int8_t* out, float* out_sc, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cols <= 4096) {
        quantize_i8_reg_kernel<256, 4><<<(unsigned) rows, 256, 0, cs>>>(x, (int) cols, out, out_sc);
    } else if (cols <= 8192) {
        quantize_i8_reg_kernel<256, 8><<<(unsigned) rows, 256, 0, cs>>>(x, (int) cols, out, out_sc);
    } else {
        quantize_i8_generic_kernel<<<(unsigned) rows, 256, 0, cs>>>(x, (int) cols, out, out_sc);
    }
}

void rms_norm_quantize_i8(const float* x, const float* w, float eps, int64_t rows, int64_t cols,
                          int8_t* out, float* out_sc, void* stream, const float* input_scale) {
    if (rows <= 0 || cols <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cols <= 4096) {
        rms_norm_quantize_i8_reg_kernel<256, 4><<<(unsigned) rows, 256, 0, cs>>>(x, w, eps, (int) cols, out, out_sc, input_scale);
    } else {
        rms_norm_quantize_i8_reg_kernel<256, 8><<<(unsigned) rows, 256, 0, cs>>>(x, w, eps, (int) cols, out, out_sc, input_scale);
    }
}

bool product_i8_act(const void* w, const float* w_scale, int64_t rows, int64_t K,
                    const int8_t* a_i8, const float* a_sc, int64_t tokens,
                    float* dst, int64_t ld, void* stream) {
    return launch_sm86_i8_act<I8ActMode::Plain>(
        w, w_scale, rows, K, a_i8, a_sc, tokens, dst, ld, nullptr, 0, nullptr, nullptr, nullptr, static_cast<cudaStream_t>(stream));
}

bool product_i8_act_rows(const void* w, const float* w_scale, int64_t total_rows, int64_t row_off, int64_t rows,
                         int64_t K, const int8_t* a_i8, const float* a_sc, int64_t tokens,
                         float* dst, int64_t ld, void* stream) {
    return launch_sm86_i8_act<I8ActMode::Plain>(
        w, w_scale, rows, K, a_i8, a_sc, tokens, dst, ld, nullptr, 0, nullptr, nullptr, nullptr, static_cast<cudaStream_t>(stream),
        total_rows, row_off);
}

bool product_i8_act_silu(const void* w, const float* w_scale, int64_t rows, int64_t K,
                         const int8_t* a_i8, const float* a_sc, int64_t tokens,
                         float* dst_silu, int64_t ld, void* stream) {
    return launch_sm86_i8_act<I8ActMode::Silu>(
        w, w_scale, rows, K, a_i8, a_sc, tokens, dst_silu, ld, nullptr, 0, nullptr, nullptr, nullptr, static_cast<cudaStream_t>(stream));
}

bool product_i8_act_mul_q_i8(const void* w, const float* w_scale, int64_t rows, int64_t K,
                             const int8_t* a_i8, const float* a_sc,
                             const float* silu_gate, int64_t ld_gate, int64_t tokens,
                             int8_t* out_i8, float* out_sc, void* stream, const float* input_scale) {
    return launch_sm86_i8_act<I8ActMode::MulQi8>(
        w, w_scale, rows, K, a_i8, a_sc, tokens, nullptr, 0, silu_gate, ld_gate, out_i8, out_sc, input_scale, static_cast<cudaStream_t>(stream));
}

void release_scratch() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
    release_sm86_scratch();
#endif
}

}  // namespace basalt::prefill::fp4_dense
