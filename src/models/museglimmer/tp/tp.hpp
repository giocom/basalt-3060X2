// src/models/museglimmer/tp.hpp - 2-GPU Tensor-Parallel (TP=2) state and helpers for Muse Glimmer.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/tp/tp_comm.hpp"
#include "models/museglimmer/pack.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
class PromptPath;
struct Shared;

/// Simple 2-thread spin/yield host barrier for lockstep prompt All-Reduce event handoff.
struct TpHostBarrier {
    std::atomic<uint64_t> epoch[2]{{0}, {0}};
    std::atomic<bool> aborted{false};
    uint64_t next[2] = {0, 0};

    void reset_abort() { aborted.store(false, std::memory_order_release); }
    void abort() { aborted.store(true, std::memory_order_release); }

    void arrive_and_wait(int rank) {
        const uint64_t ep = ++next[rank];
        epoch[rank].store(ep, std::memory_order_release);
        const int peer = rank ^ 1;
        while (epoch[peer].load(std::memory_order_acquire) < ep) {
            if (aborted.load(std::memory_order_acquire)) return;
        }
    }
};

struct TpShared {
    int devs[2] = {0, 0};
    TpLink link = TpLink::P2P;
    cudaStream_t stream = nullptr;            ///< Rank 1's decode/prompt stream
    std::unique_ptr<Shared> sh;               ///< Rank 1's forward scratch + PromptPath (drafter = false)
    TpSync sync[2];                           ///< Zero-doorbell CUDA-graph-safe sync pair

    // Prompt DMA All-Reduce buffers & synchronization (pipelined BF16 Reduce-Scatter + BF16 All-Gather)
    float* prompt_recv[2] = {nullptr, nullptr};     ///< [kChunk][E] FP32 (TpLink::Host fallback)
    uint16_t* bf16_rs_recv[2] = {nullptr, nullptr}; ///< [kChunk/2][E] BF16 in qp_+0 (P2P Reduce-Scatter / short AR recv)
    uint16_t* bf16_ag_recv[2] = {nullptr, nullptr}; ///< [kChunk/2][E] BF16 in qp_+13M (P2P All-Gather recv)
    uint16_t* bf16_send_o[2] = {nullptr, nullptr};  ///< [kChunk/2][E] BF16 in qg_+0 (O_proj RS/AG send, disjoint from gate)
    uint16_t* bf16_send_ffn[2] = {nullptr, nullptr};///< [kChunk/2][E] BF16 in att_+0 (FFN_down RS/AG send, disjoint from next QKV)
    bool prompt_recv_owned[2] = {false, false};
    bool bf16_disjoint_ok = false;                  ///< true when qp_/qg_/att_ hold disjoint BF16 comm buffers
    float* host_prompt[2] = {nullptr, nullptr};     ///< TpLink::Host only: pinned staging [kChunk][E]
    cudaStream_t copy_stream[2] = {nullptr, nullptr};  ///< Dedicated DMA copy streams for overlapped Reduce-Scatter
    cudaEvent_t prompt_ready[2] = {nullptr, nullptr};
    cudaEvent_t prompt_copied[2] = {nullptr, nullptr};
    cudaEvent_t rs_compute_done[2] = {nullptr, nullptr};
    cudaEvent_t rs_copy_done[2] = {nullptr, nullptr};
    cudaEvent_t ag_ready[2] = {nullptr, nullptr};
    cudaEvent_t embed_done = nullptr;
    TpHostBarrier bar;

    // Batch window graphs (2 graphs per composition: [0]=rank 0, [1]=rank 1)
    model::GraphLru<std::vector<core::CapturedGraph>> batch{128};

    ~TpShared();
    bool init(const MuseGlimmerModel& m, Shared& sh0, int rows, std::string& err);
    void refresh_prompt_ptrs(PromptPath& p0, PromptPath& p1);
    bool sync_streams() const;
    /// Synchronized prompt FP32 All-Reduce across both ranks (small chunks / Host link).
    void prompt_allreduce(int rank, float* inout, int rows, int E, cudaStream_t st);
    /// Pipelined 2-half prompt sublayer: BF16 Reduce-Scatter (13.6 MB) overlapped with Half B compute,
    /// followed by BF16 All-Gather (13.6 MB) on copy_stream overlapped with optional `overlap_ag(offB, rowsB)` on `st`.
    void prompt_pipelined_ar(int rank, float* inout, int rows, int E, cudaStream_t st, bool use_att_send,
                             const std::function<void(int r0, int nr)>& produce,
                             const std::function<void(int offB, int rowsB)>& overlap_ag);
};

/// Dry run of a TP=2 start (memory_plan.hpp).
void plan_tp_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p);

/// Device scratch + PromptPath + sync bytes on a TP=2 rank (`main` = rank 0).
uint64_t tp_card_scratch_bytes(const Geometry& rank_g, const Geometry& full_g, int sessions, bool main, bool drafter,
                               bool has_stq, int64_t vr1 = 0, int vrows = kRows, bool tp_draft = false);

}  // namespace basalt::models::museglimmer
