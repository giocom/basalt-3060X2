// src/models/hy4flash/session_tp_prefill.cpp - Two-GPU Token-Parallel Single-Pass Prefill for --gpu-mode split (STQ).
// Splits each prompt chunk of R tokens across GPU 0 (Half 0: [pos0, pos0+R0)) and GPU 1 (Half 1: [pos0+R0, pos0+R)),
// streams each layer's dense weights (~80-100 MiB) to the guest card over P2P asynchronously while the previous layer
// computes, runs Engram / HC / MLA Attention / Dense FFN 2x in parallel across both GPUs, and executes STQ MoE once
// per layer with a 50/50 disjoint expert split across both independent PCIe links + local wsum_tokens before P2P exchange.
#include "models/hy4flash/session_internal.hpp"

#include <atomic>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace basalt::models::hy4flash {

namespace {

// Reusable lightweight 2-thread barrier with abort support (C++20 compatible without <barrier> overhead).
struct TwoBarrier {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int phase = 0;
    bool aborted = false;

    bool wait() {
        std::unique_lock<std::mutex> lk(mu);
        if (aborted) return false;
        const int my_phase = phase;
        if (++arrived == 2) {
            arrived = 0;
            ++phase;
            cv.notify_all();
            return !aborted;
        }
        cv.wait(lk, [&]() { return phase != my_phase || aborted; });
        return !aborted;
    }

    void abort() {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
    }
};

struct LayerCopyPlan {
    struct Block {
        const void* src_base = nullptr;
        size_t bytes = 0;
        size_t dst_off = 0;
    };
    struct Entry {
        std::string suffix;
        DevTensor tmpl;
        size_t block_idx = 0;
        size_t ptr_delta = 0;
        size_t sc_delta = 0;
        bool has_base = false;
        bool has_sc = false;
    };
    std::vector<Block> blocks;
    std::vector<Entry> entries;
    size_t total_bytes = 0;
};

LayerCopyPlan build_layer_copy_plan(const Hy4Model& m, int l) {
    LayerCopyPlan plan;
    auto list = m.layer_tensors(l);
    std::unordered_map<const void*, size_t> base_to_idx;
    for (const auto& [suf, dt] : list) {
        const void* base = dt->q8_planes_base ? dt->q8_planes_base : dt->ptr;
        auto it = base_to_idx.find(base);
        size_t bi = 0;
        if (it == base_to_idx.end()) {
            bi = plan.blocks.size();
            base_to_idx[base] = bi;
            plan.blocks.push_back({base, (size_t) dt->bytes, 0});
        } else {
            bi = it->second;
            plan.blocks[bi].bytes += (size_t) dt->bytes;
        }
        LayerCopyPlan::Entry e;
        e.suffix = suf;
        e.tmpl = *dt;
        e.block_idx = bi;
        e.ptr_delta = (size_t) (static_cast<const uint8_t*>(dt->ptr) - static_cast<const uint8_t*>(base));
        e.has_base = dt->q8_planes_base != nullptr;
        e.has_sc = dt->q8_planes_scales != nullptr;
        if (e.has_sc) {
            e.sc_delta = (size_t) (reinterpret_cast<const uint8_t*>(dt->q8_planes_scales) -
                                   static_cast<const uint8_t*>(base));
        }
        plan.entries.push_back(std::move(e));
    }
    size_t off = 0;
    for (auto& blk : plan.blocks) {
        off = (off + 255u) & ~size_t(255);
        blk.dst_off = off;
        off += blk.bytes;
    }
    plan.total_bytes = (off + 255u) & ~size_t(255);
    return plan;
}

bool stage_layer_weights_p2p(const LayerCopyPlan& plan, int dev_owner, int dev_guest, uint8_t* dst_arena,
                             cudaStream_t copy_st, std::unordered_map<std::string, DevTensor>& out_map) {
    out_map.clear();
    out_map.reserve(plan.entries.size() * 2 + 1);
    for (const auto& blk : plan.blocks) {
        if (cudaMemcpyPeerAsync(dst_arena + blk.dst_off, dev_guest, blk.src_base, dev_owner, blk.bytes, copy_st) !=
            cudaSuccess)
            return false;
    }
    for (const auto& e : plan.entries) {
        DevTensor dt = e.tmpl;
        uint8_t* base = dst_arena + plan.blocks[e.block_idx].dst_off;
        dt.ptr = base + e.ptr_delta;
        dt.device = dev_guest;
        dt.q8_planes_base = e.has_base ? base : nullptr;
        dt.q8_planes_scales = e.has_sc ? reinterpret_cast<const uint16_t*>(base + e.sc_delta) : nullptr;
        out_map.emplace(e.suffix, std::move(dt));
    }
    return true;
}

}  // namespace

bool Session::prefill_split_tp(const model::PrefillRequest& r, std::string& err) {
    if (r.pos + r.n_tokens > m_.context()) {
        err = "position " + std::to_string(r.pos + r.n_tokens - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    for (int t = 0; t < r.n_tokens; ++t) {
        if (r.tokens[t] < 0 || r.tokens[t] >= g_.n_vocab) {
            err = "token " + std::to_string(r.tokens[t]) + " is out of the vocabulary";
            return false;
        }
    }
    if (r.pos > (int64_t) hist_.size()) {
        err = "position " + std::to_string(r.pos) + " does not follow the state's " + std::to_string(hist_.size());
        return false;
    }
    if (!ensure_positions(r.pos + r.n_tokens, err)) return false;

    const int dev[2] = {m_.card_device(0), m_.card_device(1)};
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, dev[0], dev[1]) != cudaSuccess || !can01 ||
        cudaDeviceCanAccessPeer(&can10, dev[1], dev[0]) != cudaSuccess || !can10) {
        err = "token-parallel prefill requires bidirectional P2P";
        return false;
    }
    for (int c = 0; c < 2; ++c) {
        const core::OnDevice od(dev[c]);
        const cudaError_t pe = cudaDeviceEnablePeerAccess(dev[1 - c], 0);
        if (pe != cudaSuccess) cudaGetLastError();
    }

    cells_valid_ = std::min(cells_valid_, r.pos);
    hist_.resize((size_t) r.pos);
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    place_rope(r.pos, r.n_tokens);

    // Ensure both cards are idle and card 0 is loaded into *this, card 1 is stored in cs_[1].
    set_card(1);
    cudaStreamSynchronize(stream_);
    set_card(0);
    cudaStreamSynchronize(stream_);

    // Build per-layer P2P copy plans and measure max dense layer footprint.
    std::vector<LayerCopyPlan> plans((size_t) g_.n_layers);
    size_t max_layer_b = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        plans[(size_t) l] = build_layer_copy_plan(m_, l);
        max_layer_b = std::max(max_layer_b, plans[(size_t) l].total_bytes);
    }

    const int E = g_.n_embd, L = g_.n_latent, K = g_.n_used, NE = g_.n_expert;
    const int max_half = rows_;
    const int chunk_step = (max_half >= 1024) ? (2 * max_half - 256) : (2 * max_half);
    const int max_chunk = std::min(r.n_tokens, chunk_step);
    const int64_t max_pos = r.pos + r.n_tokens;
    const size_t pair_cap = (size_t) max_half * (size_t) K;

    struct CardRes {
        int dev = 0;
        std::vector<void*> dev_allocs;
        std::vector<void*> host_allocs;
        uint8_t* w_arena[2] = {nullptr, nullptr};
        int w_slots = 0;
        cudaStream_t w_copy_st = nullptr;
        cudaStream_t p2p_st = nullptr;
        cudaEvent_t w_ready[2] = {nullptr, nullptr};
        cudaEvent_t w_free[2] = {nullptr, nullptr};
        cudaEvent_t ev_sync = nullptr;
        cudaEvent_t ev_p2p = nullptr;
        cudaEvent_t ev_tmp_free = nullptr;
        uint8_t* swa_tmp = nullptr;
        uint8_t* swa_tail_tmp = nullptr;
        uint8_t* sparse_cache_tmp = nullptr;
        uint16_t* sparse_ipool_tmp = nullptr;
        float* sparse_ival_tmp = nullptr;
        float* sparse_igate_tmp = nullptr;
        float* ival_tail_tmp = nullptr;
        float* igate_tail_tmp = nullptr;
        uint16_t* xlat_f16_full = nullptr;
        float* xlat_f32_full = nullptr;
        float* lat_out_full = nullptr;
        float* lat_recv = nullptr;
        int32_t* pair_map_full = nullptr;
        float* rw_full_dev = nullptr;
        int32_t* h_ids = nullptr;
        float* h_rw = nullptr;
        int32_t* h_map_pin[2] = {nullptr, nullptr};
        std::unordered_map<std::string, DevTensor> guest_map[2];

        void* dalloc(size_t b) {
            void* p = nullptr;
            if (b == 0) return nullptr;
            if (cudaMalloc(&p, b) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            dev_allocs.push_back(p);
            return p;
        }
        void* halloc(size_t b) {
            void* p = nullptr;
            if (b == 0) return nullptr;
            if (cudaMallocHost(&p, b) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            host_allocs.push_back(p);
            return p;
        }
        void release() {
            const core::OnDevice od(dev);
            if (w_copy_st) cudaStreamSynchronize(w_copy_st);
            if (p2p_st) cudaStreamSynchronize(p2p_st);
            for (int i = 0; i < 2; ++i) {
                if (w_ready[i]) cudaEventDestroy(w_ready[i]);
                if (w_free[i]) cudaEventDestroy(w_free[i]);
            }
            if (ev_sync) cudaEventDestroy(ev_sync);
            if (ev_p2p) cudaEventDestroy(ev_p2p);
            if (ev_tmp_free) cudaEventDestroy(ev_tmp_free);
            if (w_copy_st) cudaStreamDestroy(w_copy_st);
            if (p2p_st) cudaStreamDestroy(p2p_st);
            for (void* p : dev_allocs) cudaFree(p);
            for (void* p : host_allocs) cudaFreeHost(p);
            dev_allocs.clear();
            host_allocs.clear();
        }
    };

    CardRes res[2];
    struct ResGuard {
        CardRes (&r)[2];
        ~ResGuard() {
            r[0].release();
            r[1].release();
        }
    } res_guard{res};

    bool has_swa = false, has_sparse = false;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) has_swa = true;
        else has_sparse = true;
    }

    for (int c = 0; c < 2; ++c) {
        res[c].dev = dev[c];
        const core::OnDevice od(dev[c]);
        if (cudaStreamCreateWithFlags(&res[c].w_copy_st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&res[c].p2p_st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&res[c].ev_sync, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&res[c].ev_p2p, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&res[c].ev_tmp_free, cudaEventDisableTiming) != cudaSuccess) {
            err = "tp prefill: failed to create streams/events";
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&res[c].w_ready[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&res[c].w_free[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "tp prefill: failed to create weight events";
                return false;
            }
        }
        // Try 2-slot double-buffered weight arena; fall back to 1-slot if VRAM is tight.
        res[c].w_arena[0] = (uint8_t*) res[c].dalloc(max_layer_b);
        if (!res[c].w_arena[0]) {
            err = "tp prefill: no VRAM for layer weight arena (" + std::to_string(max_layer_b >> 20) + " MiB)";
            return false;
        }
        res[c].w_slots = 1;
        res[c].w_arena[1] = (uint8_t*) res[c].dalloc(max_layer_b);
        if (res[c].w_arena[1]) res[c].w_slots = 2;

        if (has_swa) {
            res[c].swa_tmp = (uint8_t*) res[c].dalloc(ring_bytes());
            if (c == 0) res[c].swa_tail_tmp = (uint8_t*) res[c].dalloc(ring_bytes());
            if (!res[c].swa_tmp || (c == 0 && !res[c].swa_tail_tmp)) {
                err = "tp prefill: no VRAM for swa_tmp";
                return false;
            }
        }
        if (has_sparse) {
            const size_t max_pools = (size_t) ((max_pos + g_.idx_pool - 1) / g_.idx_pool + 2);
            res[c].sparse_cache_tmp = (uint8_t*) res[c].dalloc((size_t) max_pos * (size_t) sparse_row_bytes());
            res[c].sparse_ipool_tmp = (uint16_t*) res[c].dalloc(max_pools * (size_t) g_.idx_dim * sizeof(uint16_t));
            res[c].sparse_ival_tmp = (float*) res[c].dalloc(raw_bytes());
            res[c].sparse_igate_tmp = (float*) res[c].dalloc(raw_bytes());
            if (c == 0) {
                res[c].ival_tail_tmp = (float*) res[c].dalloc(raw_bytes());
                res[c].igate_tail_tmp = (float*) res[c].dalloc(raw_bytes());
            }
            if (!res[c].sparse_cache_tmp || !res[c].sparse_ipool_tmp ||
                !res[c].sparse_ival_tmp || !res[c].sparse_igate_tmp ||
                (c == 0 && (!res[c].ival_tail_tmp || !res[c].igate_tail_tmp))) {
                err = "tp prefill: no VRAM for sparse tmp caches";
                return false;
            }
        }
        res[c].xlat_f16_full = (uint16_t*) res[c].dalloc((size_t) max_chunk * (size_t) L * sizeof(uint16_t));
        if (max_chunk <= 8192)
            res[c].xlat_f32_full = (float*) res[c].dalloc((size_t) max_chunk * (size_t) L * sizeof(float));
        res[c].lat_out_full = (float*) res[c].dalloc((size_t) max_chunk * (size_t) L * sizeof(float));
        res[c].lat_recv = (float*) res[c].dalloc((size_t) max_half * (size_t) L * sizeof(float));
        res[c].pair_map_full = (int32_t*) res[c].dalloc((size_t) max_chunk * (size_t) K * sizeof(int32_t));
        res[c].rw_full_dev = (float*) res[c].dalloc((size_t) max_chunk * (size_t) K * sizeof(float));
        res[c].h_ids = (int32_t*) res[c].halloc((size_t) max_half * (size_t) K * sizeof(int32_t));
        res[c].h_rw = (float*) res[c].halloc((size_t) max_half * (size_t) K * sizeof(float));
        res[c].h_map_pin[0] = (int32_t*) res[c].halloc((size_t) max_chunk * (size_t) K * sizeof(int32_t));
        res[c].h_map_pin[1] = (int32_t*) res[c].halloc((size_t) max_chunk * (size_t) K * sizeof(int32_t));
        if (!res[c].xlat_f16_full || !res[c].lat_out_full || !res[c].lat_recv ||
            !res[c].pair_map_full || !res[c].rw_full_dev || !res[c].h_ids || !res[c].h_rw ||
            !res[c].h_map_pin[0] || !res[c].h_map_pin[1]) {
            err = "tp prefill: no VRAM/pinned memory for MoE exchange buffers";
            return false;
        }
    }

    basalt::log::info("basalt hy4flash",
                      "token-parallel single-pass prefill: %d tokens (max_half=%d, layer_arena=%.0f MiB x %d/%d)",
                      r.n_tokens, max_half, (double) max_layer_b / 1048576.0, res[0].w_slots, res[1].w_slots);

    // Borrowed shadow Session owning Card 1's CardState.
    Session s1(m_);
    s1.borrowed_ = true;
    s1.cut_ = cut_;
    s1.split_ = false;
    s1.card_ = 1;
    s1.big_bufs_ = true;
    s1.use_joiner_ = false;
    s1.use_graphs_ = false;
    s1.load_card(cs_[1]);
    s1.lossy_ = nullptr;
    s1.cache_ = cache_;
    s1.ival_ = ival_;
    s1.igate_ = igate_;
    s1.ipool_ = ipool_;
    s1.hist_ = hist_;
    s1.rope_ = rope_;
    s1.rope_on_ = rope_on_;
    s1.rope_uploaded_ = rope_uploaded_;
    s1.backed_ = backed_;
    s1.active_state_ = active_state_;
    s1.cells_stride_ = cells_stride_;
    s1.max_heads_ = max_heads_;
    s1.stride_ = stride_;
    s1.link_bytes_ = link_bytes_;

    const bool saved_split = split_;
    split_ = false;
    Session* sess[2] = {this, &s1};
    // Keep permanent owner cache arrays intact to restore at cleanup.
    const std::vector<uint8_t*> perm_cache = cache_;
    const std::vector<float*> perm_ival = ival_;
    const std::vector<float*> perm_igate = igate_;
    const std::vector<uint16_t*> perm_ipool = ipool_;

    struct SessionRestore {
        Session& s0;
        Session& s1;
        bool saved_split;
        int dev0;
        const std::vector<uint8_t*>& perm_cache;
        const std::vector<float*>& perm_ival;
        const std::vector<float*>& perm_igate;
        const std::vector<uint16_t*>& perm_ipool;
        ~SessionRestore() {
            s0.layer_override_ = nullptr;
            s0.layer_override_l_ = -1;
            s0.tp_moe_ = nullptr;
            s0.tp_skip_idx_kv_ = false;
            s0.cache_ = perm_cache;
            s0.ival_ = perm_ival;
            s0.igate_ = perm_igate;
            s0.ipool_ = perm_ipool;
            s1.layer_override_ = nullptr;
            s1.layer_override_l_ = -1;
            s1.tp_moe_ = nullptr;
            s1.tp_skip_idx_kv_ = false;
            s1.store_card(s0.cs_[1]);
            s0.n_stage_dev_ += s1.n_stage_dev_;
            s0.n_stage_bus_ += s1.n_stage_bus_;
            s0.t_pre_ms_ += s1.t_pre_ms_;
            s0.t_moe_ms_ += s1.t_moe_ms_;
            s0.t_build_ms_ += s1.t_build_ms_;
            s0.t_issue_ms_ += s1.t_issue_ms_;
            s0.t_att_ms_ += s1.t_att_ms_;
            s0.t_ffn_ms_ += s1.t_ffn_ms_;
            s0.t_eng_ms_ += s1.t_eng_ms_;
            s0.split_ = saved_split;
            cudaSetDevice(dev0);
        }
    } sess_restore{*this, s1, saved_split, dev[0], perm_cache, perm_ival, perm_igate, perm_ipool};

    // Shared per-layer state coordinated across barriers.
    TwoBarrier bar;
    std::vector<int32_t> hids_full;
    std::vector<float> hrw_full;
    std::vector<uint8_t> exp_mask[2];
    TpMoeCtx moe_ctx[2];
    bool w_free_recorded[2][2] = {{false, false}, {false, false}};
    bool tmp_free_rec[2] = {false, false};
    std::string err_th[2];
    std::atomic<bool> failed{false};
    int completed_tokens = 0;

    auto fail_th = [&](int c, const std::string& msg) {
        if (err_th[c].empty()) err_th[c] = msg;
        failed.store(true, std::memory_order_release);
        bar.abort();
    };

    // Prefetch helper: issues P2P copy of layer `l`'s dense weights into guest's arena slot.
    // Must only be called by the single thread chosen to manage weight prefetch (Thread 0 at barrier).
    auto issue_weight_prefetch = [&](int l) -> bool {
        if (l < 0 || l >= g_.n_layers) return true;
        const int owner = m_.card_of(l);
        const int guest = 1 - owner;
        const int slot = (res[guest].w_slots == 2) ? (l & 1) : 0;
        if (w_free_recorded[guest][slot]) {
            if (cudaStreamWaitEvent(res[guest].w_copy_st, res[guest].w_free[slot], 0) != cudaSuccess) return false;
        }
        if (!stage_layer_weights_p2p(plans[(size_t) l], dev[owner], dev[guest], res[guest].w_arena[slot],
                                     res[guest].w_copy_st, res[guest].guest_map[slot]))
            return false;
        return cudaEventRecord(res[guest].w_ready[slot], res[guest].w_copy_st) == cudaSuccess;
    };

    const int P_pool = std::max(1, g_.idx_pool);

    auto worker = [&](int c) {
        cudaSetDevice(dev[c]);
        Session& S = *sess[c];
        bk::HcPlainArgs hc;
        hc.n_embd = E;
        hc.rms_eps = g_.rms_eps;
        hc.hc_eps = g_.hc_eps;
        hc.magnitude = g_.hc_magnitude;
        const bool fuse_hc = E == 3072;

        for (int t0 = 0; t0 < r.n_tokens; t0 += chunk_step) {
            if (r.stop && r.stop()) break;
            const int chunk_R = std::min(chunk_step, r.n_tokens - t0);
            const int64_t chunk_pos0 = r.pos + t0;
            // Align split boundary pos0 + R0 to g_.idx_pool so Half 0 and Half 1 share zero partial indexer pools.
            int R0 = chunk_R / 2;
            const int64_t split_pos = ((chunk_pos0 + R0) / P_pool) * P_pool;
            R0 = (int) (split_pos - chunk_pos0);
            if (R0 < 1) R0 = std::min(chunk_R - 1, P_pool);
            if (R0 > max_half) R0 = (max_half / P_pool) * P_pool;
            if (chunk_R - R0 > max_half) R0 = chunk_R - max_half;
            const int R1 = chunk_R - R0;
            const int my_R = (c == 0) ? R0 : R1;
            const int my_t0 = (c == 0) ? t0 : (t0 + R0);
            const int64_t my_pos0 = chunk_pos0 + ((c == 0) ? 0 : R0);

            if (S.tier_) S.tier_->begin_token(std::min(my_R, kMaxWindow));
            struct EngDrain { Session& s; ~EngDrain() { s.drain_prefetch(); } } eng_drain{S};
            S.prefetch_engram(my_pos0, my_R);

            // Thread 0 kicks off Layer 0 weight prefetch immediately while both threads embed tokens.
            if (c == 0) {
                if (!issue_weight_prefetch(0)) { fail_th(0, "tp prefill: layer 0 weight prefetch failed"); return; }
            }

            // Embed this card's half of tokens.
            for (int t = 0; t < my_R; ++t) {
                if (!m_.embedding_row(r.tokens[my_t0 + t], S.h_e_ + (size_t) t * E)) {
                    fail_th(c, "tp prefill: no embedding row");
                    return;
                }
            }
            S.put_f32(S.e_, S.h_e_, S.d_e_, (int64_t) my_R * E);
            fill_streams(S.e_, E, my_R, S.X_, S.stream_);

            if (!bar.wait()) return;

            for (int l = 0; l < g_.n_layers; ++l) {
                const int owner = m_.card_of(l);
                const int guest = 1 - owner;
                const int slot = (res[guest].w_slots == 2) ? (l & 1) : 0;
                const bool swa = g_.swa[(size_t) l];

                // Bind weights and temporary KV cache pointers for Layer l.
                S.q8_sc_reset();
                if (c == guest) {
                    if (cudaStreamWaitEvent(S.stream_, res[guest].w_ready[slot], 0) != cudaSuccess) {
                        fail_th(c, "tp prefill: wait w_ready failed");
                        return;
                    }
                    S.layer_override_ = &res[guest].guest_map[slot];
                    S.layer_override_l_ = l;
                    if (swa) {
                        S.cache_[(size_t) l] = res[guest].swa_tmp;
                    } else {
                        S.cache_[(size_t) l] = res[guest].sparse_cache_tmp;
                        S.ipool_[(size_t) l] = res[guest].sparse_ipool_tmp;
                        S.ival_[(size_t) l] = res[guest].sparse_ival_tmp;
                        S.igate_[(size_t) l] = res[guest].sparse_igate_tmp;
                    }
                } else {
                    S.layer_override_ = nullptr;
                    S.layer_override_l_ = -1;
                    S.cache_[(size_t) l] = perm_cache[(size_t) l];
                    if (!swa) {
                        S.ipool_[(size_t) l] = perm_ipool[(size_t) l];
                        S.ival_[(size_t) l] = perm_ival[(size_t) l];
                        S.igate_[(size_t) l] = perm_igate[(size_t) l];
                    }
                }

                // Multi-turn prefix copy: if chunk_pos0 > 0, guest needs prior [0..chunk_pos0) cache/pools from owner.
                if (chunk_pos0 > 0) {
                    if (c == owner) {
                        if (tmp_free_rec[guest]) cudaStreamWaitEvent(S.stream_, res[guest].ev_tmp_free, 0);
                        if (swa) {
                            cudaMemcpyPeerAsync(res[guest].swa_tmp, dev[guest], perm_cache[(size_t) l], dev[owner],
                                                ring_bytes(), S.stream_);
                        } else {
                            cudaMemcpyPeerAsync(res[guest].sparse_cache_tmp, dev[guest], perm_cache[(size_t) l],
                                                dev[owner], (size_t) chunk_pos0 * (size_t) sparse_row_bytes(), S.stream_);
                            const int64_t prior_pools = (chunk_pos0 + P_pool - 1) / P_pool;
                            if (prior_pools > 0)
                                cudaMemcpyPeerAsync(res[guest].sparse_ipool_tmp, dev[guest], perm_ipool[(size_t) l],
                                                    dev[owner], (size_t) prior_pools * (size_t) g_.idx_dim * sizeof(uint16_t),
                                                    S.stream_);
                            cudaMemcpyPeerAsync(res[guest].sparse_ival_tmp, dev[guest], perm_ival[(size_t) l], dev[owner],
                                                raw_bytes(), S.stream_);
                            cudaMemcpyPeerAsync(res[guest].sparse_igate_tmp, dev[guest], perm_igate[(size_t) l], dev[owner],
                                                raw_bytes(), S.stream_);
                        }
                        cudaEventRecord(res[owner].ev_p2p, S.stream_);
                    }
                    if (!bar.wait()) return;
                    if (c == guest) cudaStreamWaitEvent(S.stream_, res[owner].ev_p2p, 0);
                }

                // Step 1: Parallel Engram + HC_Attn + RMSNorm.
                std::string e;
                if (!S.engram(l, my_pos0, my_R, r.tokens + my_t0, e)) { fail_th(c, e); return; }
                bk::hc_mixes_plain(S.X_, S.F(l, "hc_attn_fn.weight"), S.F(l, "hc_attn_scale.weight"),
                                   S.F(l, "hc_attn_base.weight"), my_R, 8, hc, S.hcws_, S.coef_, S.stream_);
                bk::hc_pre_rms_norm(S.X_, S.coef_, bk::kHcCoef, S.F(l, "attn_norm.weight"), my_R, E, g_.rms_eps,
                                    S.cur_, S.xn_, S.stream_);

                // Step 2a: KV Pre-Sync (on sparse layers, BOTH cards fill their own KV + indexer pools in parallel,
                // eliminating Card 1's idle wait and skipping duplicate indexer KV work in Step 2b!).
                if (swa) {
                    if (c == 0) {
                        uint8_t* const saved_c0 = S.cache_[(size_t) l];
                        if (chunk_pos0 > 0 && R0 < g_.window)
                            cudaMemcpyAsync(res[0].swa_tail_tmp, saved_c0, ring_bytes(), cudaMemcpyDeviceToDevice, S.stream_);
                        S.cache_[(size_t) l] = res[0].swa_tail_tmp;
                        S.tp_prepare_swa_tail(l, chunk_pos0, R0);
                        S.cache_[(size_t) l] = saved_c0;
                        uint8_t* dst_c1 = (owner == 1) ? perm_cache[(size_t) l] : res[1].swa_tmp;
                        if (owner == 0 && tmp_free_rec[1]) cudaStreamWaitEvent(S.stream_, res[1].ev_tmp_free, 0);
                        cudaMemcpyPeerAsync(dst_c1, dev[1], res[0].swa_tail_tmp, dev[0], ring_bytes(), S.stream_);
                        cudaEventRecord(res[0].ev_sync, S.stream_);
                    }
                    if (!bar.wait()) return;
                    if (c == 1) cudaStreamWaitEvent(S.stream_, res[0].ev_sync, 0);
                } else {
                    if (c == 0) {
                        float* const saved_iv0 = S.ival_[(size_t) l];
                        float* const saved_ig0 = S.igate_[(size_t) l];
                        if (chunk_pos0 > 0) {
                            cudaMemcpyAsync(res[0].ival_tail_tmp, saved_iv0, raw_bytes(), cudaMemcpyDeviceToDevice, S.stream_);
                            cudaMemcpyAsync(res[0].igate_tail_tmp, saved_ig0, raw_bytes(), cudaMemcpyDeviceToDevice, S.stream_);
                        }
                        S.ival_[(size_t) l] = res[0].ival_tail_tmp;
                        S.igate_[(size_t) l] = res[0].igate_tail_tmp;
                        S.tp_fill_sparse_kv_and_pools(l, chunk_pos0, R0);
                        S.ival_[(size_t) l] = saved_iv0;
                        S.igate_[(size_t) l] = saved_ig0;
                        uint8_t* dst_cache1 = (owner == 1) ? perm_cache[(size_t) l] : res[1].sparse_cache_tmp;
                        uint16_t* dst_ipool1 = (owner == 1) ? perm_ipool[(size_t) l] : res[1].sparse_ipool_tmp;
                        if (owner == 0 && tmp_free_rec[1]) cudaStreamWaitEvent(S.stream_, res[1].ev_tmp_free, 0);
                        const size_t row_b = (size_t) sparse_row_bytes();
                        cudaMemcpyPeerAsync(dst_cache1 + (size_t) chunk_pos0 * row_b, dev[1],
                                            S.cache_[(size_t) l] + (size_t) chunk_pos0 * row_b, dev[0],
                                            (size_t) R0 * row_b, S.stream_);
                        const int64_t g0 = chunk_pos0 / P_pool;
                        const int64_t g1 = (chunk_pos0 + R0) / P_pool;
                        if (g1 > g0) {
                            const size_t p_elems = (size_t) g_.idx_dim;
                            cudaMemcpyPeerAsync(dst_ipool1 + (size_t) g0 * p_elems, dev[1],
                                                S.ipool_[(size_t) l] + (size_t) g0 * p_elems, dev[0],
                                                (size_t) (g1 - g0) * p_elems * sizeof(uint16_t), S.stream_);
                        }
                        cudaEventRecord(res[0].ev_sync, S.stream_);
                    } else {
                        // Card 1 fills Half 1 KV + pools in parallel with Card 0 (chunk_pos0 + R0 is P_pool-aligned).
                        S.tp_fill_sparse_kv_and_pools(l, my_pos0, my_R);
                    }
                    if (!bar.wait()) return;
                    if (c == 1) cudaStreamWaitEvent(S.stream_, res[0].ev_sync, 0);
                }

                // Kick off Layer l+1 weight prefetch AFTER Step 2a's barrier so Layer l-1's w_free is guaranteed recorded!
                if (c == 0 && l + 1 < g_.n_layers) {
                    const int g_next = 1 - m_.card_of(l + 1);
                    if (res[g_next].w_slots == 2) {
                        if (!issue_weight_prefetch(l + 1)) {
                            fail_th(0, "tp prefill: layer " + std::to_string(l + 1) + " prefetch failed");
                            return;
                        }
                    }
                }

                // Step 2b: FULL PARALLEL MLA Attention + Output Projection + Post-Norm + HC-Post!
                const double ta = now_ms();
                S.tp_skip_idx_kv_ = !swa;
                const bool att_ok = S.attention(l, my_pos0, my_R, e, fuse_hc);
                S.tp_skip_idx_kv_ = false;
                if (!att_ok) { fail_th(c, e); return; }
                S.t_att_ms_ += now_ms() - ta;
                if (!fuse_hc) bk::hc_post(S.attn_, S.X_, S.coef_, bk::kHcCoef, my_R, E, S.Xn_, S.stream_);
                std::swap(S.X_, S.Xn_);

                // If Card 0 owns layer l's permanent KV cache, Card 1 copies Half 1's finished KV/pools back to Card 0.
                if (owner == 0) {
                    if (c == 0) cudaEventRecord(res[0].ev_p2p, S.stream_);
                    if (!bar.wait()) return;
                    if (c == 1) {
                        // Wait until Card 0 finished reading its SWA ring (for sparse, Card 0 & Card 1 write disjoint ranges!).
                        if (swa) cudaStreamWaitEvent(S.stream_, res[0].ev_p2p, 0);
                        if (swa) {
                            cudaMemcpyPeerAsync(perm_cache[(size_t) l], dev[0], res[1].swa_tmp, dev[1],
                                                ring_bytes(), S.stream_);
                        } else {
                            const size_t row_b = (size_t) sparse_row_bytes();
                            const int64_t pos1 = chunk_pos0 + R0;
                            cudaMemcpyPeerAsync(perm_cache[(size_t) l] + (size_t) pos1 * row_b, dev[0],
                                                res[1].sparse_cache_tmp + (size_t) pos1 * row_b, dev[1],
                                                (size_t) R1 * row_b, S.stream_);
                            const int64_t g1 = pos1 / P_pool;
                            const int64_t g2 = (chunk_pos0 + chunk_R) / P_pool;
                            if (g2 > g1) {
                                const size_t p_elems = (size_t) g_.idx_dim;
                                cudaMemcpyPeerAsync(perm_ipool[(size_t) l] + (size_t) g1 * p_elems, dev[0],
                                                    res[1].sparse_ipool_tmp + (size_t) g1 * p_elems, dev[1],
                                                    (size_t) (g2 - g1) * p_elems * sizeof(uint16_t), S.stream_);
                            }
                            cudaMemcpyPeerAsync(perm_ival[(size_t) l], dev[0], res[1].sparse_ival_tmp, dev[1],
                                                raw_bytes(), S.stream_);
                            cudaMemcpyPeerAsync(perm_igate[(size_t) l], dev[0], res[1].sparse_igate_tmp, dev[1],
                                                raw_bytes(), S.stream_);
                        }
                    }
                }
                // Record that this card's stream is done reading/copying its temporary KV buffers for Layer l.
                if (c == guest) {
                    cudaEventRecord(res[c].ev_tmp_free, S.stream_);
                    tmp_free_rec[c] = true;
                }

                // Step 3: Parallel HC_FFN + RMSNorm.
                bk::hc_mixes_plain(S.X_, S.F(l, "hc_ffn_fn.weight"), S.F(l, "hc_ffn_scale.weight"),
                                   S.F(l, "hc_ffn_base.weight"), my_R, 8, hc, S.hcws_, S.coef_, S.stream_);
                bk::hc_pre_rms_norm(S.X_, S.coef_, bk::kHcCoef, S.F(l, "ffn_norm.weight"), my_R, E, g_.rms_eps,
                                    S.cur_, S.xn_, S.stream_);

                const double tf = now_ms();
                if (l < g_.n_dense) {
                    // Dense layer (0, 1): 100% independent parallel FFN!
                    if (!S.ffn(l, my_R, e, fuse_hc)) { fail_th(c, e); return; }
                    S.t_ffn_ms_ += now_ms() - tf;
                    if (fuse_hc) {
                        add_norm_hc_post(S.mlp_, nullptr, S.F(l, "post_ffw_norm.weight"), g_.rms_eps, S.X_, S.coef_,
                                         bk::kHcCoef, my_R, E, S.Xn_, S.stream_);
                    } else {
                        bk::rms_norm_rows(S.mlp_, S.F(l, "post_ffw_norm.weight"), S.mlp2_, my_R, E, g_.rms_eps, S.stream_);
                        bk::hc_post(S.mlp2_, S.X_, S.coef_, bk::kHcCoef, my_R, E, S.Xn_, S.stream_);
                    }
                    std::swap(S.X_, S.Xn_);
                } else {
                    // MoE layer (2..41): Parallel router + head -> P2P xlat exchange -> 50/50 single-pass STQ MoE -> P2P lat_out exchange -> parallel tail!
                    S.moe_router(l, my_R, S.ids_, S.rw_, /*lossy=*/false);
                    cudaEventRecord(S.ids_ev_, S.stream_);
                    cudaStreamWaitEvent(S.ids_st_, S.ids_ev_, 0);
                    cudaMemcpyAsync(res[c].h_ids, S.ids_, (size_t) my_R * K * sizeof(int32_t), cudaMemcpyDeviceToHost, S.ids_st_);
                    cudaMemcpyAsync(res[c].h_rw, S.rw_, (size_t) my_R * K * sizeof(float), cudaMemcpyDeviceToHost, S.ids_st_);
                    cudaEventRecord(S.ids_done_, S.ids_st_);

                    S.moe_head(l, my_R, /*prompt=*/true);
                    // Convert local xlat_ [my_R, L] FP32 -> FP16 directly into our own slice of xlat_f16_full!
                    const size_t my_off = (c == 0) ? 0 : (size_t) R0;
                    f32_to_f16(S.xlat_, res[c].xlat_f16_full + my_off * (size_t) L, (int64_t) my_R * L, S.stream_);
                    if (res[c].xlat_f32_full) {
                        cudaMemcpyAsync(res[c].xlat_f32_full + my_off * (size_t) L, S.xlat_,
                                        (size_t) my_R * (size_t) L * sizeof(float), cudaMemcpyDeviceToDevice, S.stream_);
                    }
                    // Also P2P-send our FP16 (and FP32 when <= 8K for grouped v8 small experts!) xlat slice!
                    cudaEventRecord(res[c].ev_sync, S.stream_);
                    cudaStreamWaitEvent(res[c].p2p_st, res[c].ev_sync, 0);
                    cudaMemcpyPeerAsync(res[1 - c].xlat_f16_full + my_off * (size_t) L, dev[1 - c],
                                        res[c].xlat_f16_full + my_off * (size_t) L, dev[c],
                                        (size_t) my_R * (size_t) L * sizeof(uint16_t), res[c].p2p_st);
                    if (res[c].xlat_f32_full) {
                        cudaMemcpyPeerAsync(res[1 - c].xlat_f32_full + my_off * (size_t) L, dev[1 - c],
                                            S.xlat_, dev[c],
                                            (size_t) my_R * (size_t) L * sizeof(float), res[c].p2p_st);
                    }
                    cudaEventRecord(res[c].ev_p2p, res[c].p2p_st);

                    // Wait for local router ids/weights H2D readback.
                    cudaEventSynchronize(S.ids_done_);

                    if (!bar.wait()) return;

                    // Thread 0 builds combined router arrays & balanced 50/50 disjoint expert masks.
                    const int tl = l - sess[owner]->tier_lo_c_;
                    if (c == 0) {
                        const size_t n_pairs_full = (size_t) chunk_R * (size_t) K;
                        hids_full.resize(n_pairs_full);
                        hrw_full.resize(n_pairs_full);
                        std::memcpy(hids_full.data(), res[0].h_ids, (size_t) R0 * K * sizeof(int32_t));
                        std::memcpy(hids_full.data() + (size_t) R0 * K, res[1].h_ids, (size_t) R1 * K * sizeof(int32_t));
                        std::memcpy(hrw_full.data(), res[0].h_rw, (size_t) R0 * K * sizeof(float));
                        std::memcpy(hrw_full.data() + (size_t) R0 * K, res[1].h_rw, (size_t) R1 * K * sizeof(float));

                        std::vector<int64_t> cnt((size_t) NE, 0);
                        for (size_t p = 0; p < n_pairs_full; ++p) {
                            const int32_t id = hids_full[p];
                            if (id >= 0 && id < NE) ++cnt[(size_t) id];
                        }
                        exp_mask[0].assign((size_t) NE, 0);
                        exp_mask[1].assign((size_t) NE, 0);

                        core::ExpertTier* owner_tier = sess[owner]->tier_.get();
                        std::vector<int> ram_exps;
                        ram_exps.reserve((size_t) NE);
                        int64_t pairs_c[2] = {0, 0};
                        double work_c[2] = {0.0, 0.0};
                        // Assign owner's VRAM-resident experts to owner (0 PCIe cost!), respecting pair_cap.
                        for (int ex = 0; ex < NE; ++ex) {
                            if (cnt[(size_t) ex] == 0) continue;
                            const auto src = owner_tier->locate(tl, ex);
                            if (src.dev && pairs_c[owner] + cnt[(size_t) ex] <= (int64_t) pair_cap) {
                                exp_mask[owner][(size_t) ex] = 1;
                                pairs_c[owner] += cnt[(size_t) ex];
                                // VRAM expert cost: dequant + GEMM (no PCIe), ~0.65x of a RAM expert's time.
                                work_c[owner] += 0.55 + 0.004 * (double) cnt[(size_t) ex];
                            } else {
                                ram_exps.push_back(ex);
                            }
                        }
                        // Sort RAM experts by pair count descending (LPT scheduling for near-perfect 50/50 finish!).
                        std::sort(ram_exps.begin(), ram_exps.end(),
                                  [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
                        for (int ex : ram_exps) {
                            const int64_t ne = cnt[(size_t) ex];
                            const double cost = 1.0 + 0.004 * (double) ne;
                            int pick = (work_c[0] <= work_c[1]) ? 0 : 1;
                            if (pairs_c[pick] + ne > (int64_t) pair_cap) pick = 1 - pick;
                            exp_mask[pick][(size_t) ex] = 1;
                            pairs_c[pick] += ne;
                            work_c[pick] += cost;
                        }

                        for (int k = 0; k < 2; ++k) {
                            moe_ctx[k].hids = hids_full.data();
                            moe_ctx[k].rw_dev = res[k].rw_full_dev;
                            moe_ctx[k].x_f16_full = res[k].xlat_f16_full;
                            moe_ctx[k].x_f32_full = res[k].xlat_f32_full;
                            moe_ctx[k].lat_out_full = res[k].lat_out_full;
                            moe_ctx[k].pair_map_dev = res[k].pair_map_full;
                            moe_ctx[k].h_map_pin = res[k].h_map_pin[l & 1];
                            moe_ctx[k].src_tier = owner_tier;
                            moe_ctx[k].is_guest = (k == guest);
                            moe_ctx[k].mask = exp_mask[k].data();
                        }
                    }

                    if (!bar.wait()) return;

                    // Wait for the other card's xlat_f16 P2P slice + upload full rw_full_dev (450 KB).
                    cudaStreamWaitEvent(S.stream_, res[1 - c].ev_p2p, 0);
                    cudaMemcpyAsync(res[c].rw_full_dev, hrw_full.data(), (size_t) chunk_R * K * sizeof(float),
                                    cudaMemcpyHostToDevice, S.stream_);

                    // Run disjoint 50/50 STQ MoE + local wsum_tokens into res[c].lat_out_full [chunk_R, L]!
                    S.tp_moe_ = &moe_ctx[c];
                    const bool moe_ok = S.moe_prompt_stq(l, tl, chunk_R, e);
                    S.tp_moe_ = nullptr;
                    if (!moe_ok) { fail_th(c, e); return; }

                    // Exchange the other card's slice of lat_out_full over full-duplex P2P!
                    // Card 0 sends [R0..chunk_R) -> Card 1's lat_recv; Card 1 sends [0..R0) -> Card 0's lat_recv.
                    const size_t send_off = (c == 0) ? (size_t) R0 : 0;
                    const int send_rows = (c == 0) ? R1 : R0;
                    cudaEventRecord(res[c].ev_sync, S.stream_);
                    cudaStreamWaitEvent(res[c].p2p_st, res[c].ev_sync, 0);
                    cudaMemcpyPeerAsync(res[1 - c].lat_recv, dev[1 - c],
                                        res[c].lat_out_full + send_off * (size_t) L, dev[c],
                                        (size_t) send_rows * (size_t) L * sizeof(float), res[c].p2p_st);
                    cudaEventRecord(res[c].ev_p2p, res[c].p2p_st);

                    if (!bar.wait()) return;

                    cudaStreamWaitEvent(S.stream_, res[1 - c].ev_p2p, 0);
                    add_vectors(res[c].lat_out_full + my_off * (size_t) L, res[c].lat_recv, S.lat_out_,
                                my_R * L, S.stream_);

                    // Step 4: Parallel moe_tail (wru + wsdn) + add_norm_hc_post!
                    S.moe_tail(l, my_R);
                    S.t_ffn_ms_ += now_ms() - tf;
                    if (fuse_hc) {
                        add_norm_hc_post(S.moe_out_, S.sh_, S.F(l, "post_ffw_norm.weight"), g_.rms_eps, S.X_,
                                         S.coef_, bk::kHcCoef, my_R, E, S.Xn_, S.stream_);
                    } else {
                        add_vectors(S.moe_out_, S.sh_, S.mlp_, my_R * E, S.stream_);
                        bk::rms_norm_rows(S.mlp_, S.F(l, "post_ffw_norm.weight"), S.mlp2_, my_R, E, g_.rms_eps, S.stream_);
                        bk::hc_post(S.mlp2_, S.X_, S.coef_, bk::kHcCoef, my_R, E, S.Xn_, S.stream_);
                    }
                    std::swap(S.X_, S.Xn_);
                }

                // Mark guest's weight arena slot free on guest's stream (for Layer l+2 reuse).
                if (c == guest) {
                    cudaEventRecord(res[guest].w_free[slot], S.stream_);
                    w_free_recorded[guest][slot] = true;
                }

                // Dense layers (0, 1) have no MoE barriers, and chunk_pos0 > 0 / 1-slot arenas need end-of-layer event ordering.
                if (l < g_.n_dense || chunk_pos0 > 0 || res[0].w_slots == 1 || res[1].w_slots == 1) {
                    if (!bar.wait()) return;
                    if (c == 0 && l + 1 < g_.n_layers) {
                        const int g_next = 1 - m_.card_of(l + 1);
                        if (res[g_next].w_slots == 1) {
                            if (!issue_weight_prefetch(l + 1)) {
                                fail_th(0, "tp prefill: layer " + std::to_string(l + 1) + " 1-slot prefetch failed");
                                return;
                            }
                        }
                    }
                }
            }

            if (S.tier_) S.tier_->pump(-1, core::ExpertTier::kAllPieces);
            if (cudaStreamSynchronize(S.stream_) != cudaSuccess) {
                fail_th(c, "tp prefill: stream sync failed");
                return;
            }
            if (!bar.wait()) return;
            if (c == 0) {
                completed_tokens = t0 + chunk_R;
                core::progress_beat();
                if (r.progress) r.progress(completed_tokens);
            }
            if (!bar.wait()) return;
        }
    };

    std::thread t1(worker, 1);
    worker(0);
    t1.join();

    if (completed_tokens < r.n_tokens) hist_.resize((size_t) (r.pos + completed_tokens));
    if (failed.load(std::memory_order_acquire)) {
        err = !err_th[0].empty() ? err_th[0] : (!err_th[1].empty() ? err_th[1] : "token-parallel prefill failed");
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
