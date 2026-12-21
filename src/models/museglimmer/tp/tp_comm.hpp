#pragma once
// include/basalt/models/museglimmer/tp_comm.hpp - 2-GPU Tensor-Parallel communication for Muse Glimmer.
//
// Zero-doorbell CUDA-graph-safe FP32 All-Reduce, Rank 0 -> Rank 1 broadcast, distributed LM head logit gather, and
// vectorized local FP32 add for prompt DMA All-Reduce. Supports direct P2P (UVA + cudaDeviceEnablePeerAccess) and a
// mapped pinned host fallback when P2P is unavailable.
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::museglimmer {

enum class TpLink { P2P, Host };

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err);
const char* tp_link_name(TpLink link);

struct TpSync {
    static constexpr int kSlots = 4;

    int dev = -1;
    int peer_dev = -1;
    int rank = 0;                   ///< 0 or 1
    int max_f32_elems = 0;          ///< per-slot FP32 capacity
    TpLink link = TpLink::P2P;
    uint8_t* h_region = nullptr;    ///< TpLink::Host: mapped pinned region for mailboxes & flags

    uint64_t* my_epoch = nullptr;   ///< local VRAM [1], monotonic counter
    uint64_t* my_sig = nullptr;     ///< [1] written by peer (VRAM for P2P, mapped host for Host)
    uint64_t* peer_sig = nullptr;   ///< [1] peer's my_sig

    uint32_t* arrive_cnt = nullptr; ///< local VRAM [1], multi-block arrival counter
    uint64_t* local_ready = nullptr;///< local VRAM [1], multi-block broadcast flag

    float* my_recv_f32 = nullptr;   ///< [kSlots * max_f32_elems]
    float* peer_recv_f32 = nullptr; ///< peer's my_recv_f32

    // Separate epoch/signal pair for rank-1 -> rank-0 LM head logit push
    uint64_t* head_epoch = nullptr;
    uint64_t* head_sig = nullptr;
    uint64_t* peer_head_sig = nullptr;
    uint32_t* head_arrive = nullptr;
    float* h_logits = nullptr;      ///< TpLink::Host only: mapped pinned [max_head_rows * vr1] staging
    int64_t h_logits_elems = 0;

    uint32_t* h_abort = nullptr;    ///< mapped host [1], shared across both ranks
    uint32_t* h_timeout = nullptr;  ///< mapped host [1], shared across both ranks
    uint32_t* d_abort = nullptr;    ///< device pointer to h_abort
    uint32_t* d_timeout = nullptr;  ///< device pointer to h_timeout

    bool valid() const { return dev >= 0 && my_epoch != nullptr && my_sig != nullptr && peer_sig != nullptr; }
};

/// Allocates paired TP=2 sync buffers for dev0 (rank 0) and dev1 (rank 1).
/// `host_logits_elems`: if link == Host, allocates a mapped host staging buffer of this many floats for LM head gather.
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t host_logits_elems, TpLink link,
                   std::string& err);

/// Frees paired TP=2 sync buffers.
void tp_sync_free(TpSync pair[2]);

/// Signals the host-mapped abort flag so any spinning GPU wait exits cleanly.
void tp_sync_abort(const TpSync& sync);

/// True if a wait of the pair timed out or the abort word is up.
bool tp_sync_timed_out(const TpSync& sync);

/// Recovers a timed-out/aborted pair so subsequent windows start from epoch 0 cleanly.
bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err);

/// Zero-doorbell CUDA-graph-safe FP32 All-Reduce: out[i] = in_r0[i] + in_r1[i] on both ranks.
/// `n_elems` must be divisible by 4. Supports in-place (in_local == out).
void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream);

/// Zero-doorbell CUDA-graph-safe Rank 0 -> Rank 1 FP32 broadcast:
/// Rank 0 calls with src != nullptr (dst ignored); Rank 1 calls with dst != nullptr (src ignored).
/// `n_elems` must be divisible by 4 and <= sync.max_f32_elems (chunked automatically if larger).
void tp_bcast_f32(const float* src_r0, float* dst_r1, int n_elems, const TpSync& sync, void* stream);

/// Rank 1 pushes [T x r1] FP32 logits into Rank 0's `peer_logits_dst[t * ld_dst + 0..r1-1]` (P2P) or `sync.h_logits` (Host)
/// and signals peer_head_sig. `r1` and `ld_dst` must be divisible by 4.
void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream);

/// Rank 0 waits for Rank 1's tp_push_logits_f32 signal (and for TpLink::Host scatters `sync.h_logits` into `dst_r1`).
void tp_wait_logits(float* dst_r1, int T, int r1, int ld_dst, const TpSync& sync, void* stream);

/// Fused zero-doorbell CUDA-graph-safe FP32 All-Reduce + Post-Norm + Residual + Next-Norm (BF16 and/or FP32 out).
/// Eliminates intermediate DRAM round-trip of `in_local` and fuses 2 kernels into 1 per sublayer.
/// Requires `1 <= rows <= 16`, `width <= 8192`, `width % 4 == 0`, `rows * width <= sync.max_f32_elems`.
void tp_allreduce_norm(const float* in_local, float* x_resid,
                       const float* w_post, float eps_post,
                       const float* w_next, float eps_next,
                       void* out_bf16, float* out_f32,
                       int rows, int width, const TpSync& sync, void* stream);

/// Local vectorized FP32 accumulation: inout[i] += peer[i] (`n_elems` divisible by 4).
void tp_add_f32(float* inout, const float* peer, int64_t n_elems, void* stream);

/// Prompt Reduce-Scatter local sum: sums `inout[i] + peer[i]` in full FP32, rounds once to BF16,
/// writes BF16 into `out_bf16[i]` AND writes the identical rounded BF16-as-FP32 value back to `inout[i]`.
void tp_add_pack_bf16(float* inout, const float* peer, uint16_t* out_bf16, int64_t n_elems, void* stream);

/// Packs FP32 partial into FP16 (10-bit mantissa, clamped) for half-bandwidth Reduce-Scatter / short All-Reduce.
void tp_pack_f16(const float* in_f32, uint16_t* out_f16, int64_t n_elems, void* stream);

/// Adds peer FP16 partial into local FP32 (in FP32), rounds once to FP16 for bit-symmetry,
/// writes FP16 to `out_f16` AND identical rounded FP16-as-FP32 back to `inout_f32`.
void tp_add_f16_pack_f16(float* inout_f32, const uint16_t* peer_f16, uint16_t* out_f16, int64_t n_elems, void* stream);

/// Adds peer FP16 partial into local FP32 (rounded to FP16-as-FP32 for bit-symmetry across ranks).
void tp_add_f16_to_f32(float* inout_f32, const uint16_t* peer_f16, int64_t n_elems, void* stream);

/// Unpacks FP16 peer All-Gather result to FP32: out_f32[i] = float(in_f16[i]).
void tp_unpack_f16_to_f32(const uint16_t* in_f16, float* out_f32, int64_t n_elems, void* stream);

/// Prompt All-Gather unpack: widens BF16 `in_bf16[i]` to FP32 `out_f32[i]` (`n_elems` divisible by 4).
void tp_unpack_bf16_to_f32(const uint16_t* in_bf16, float* out_f32, int64_t n_elems, void* stream);

}  // namespace basalt::models::museglimmer
