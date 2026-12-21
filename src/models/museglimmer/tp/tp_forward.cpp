// src/models/museglimmer/tp_forward.cpp - 2-GPU Tensor-Parallel (TP=2) decode graphs and prompt execution.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cstring>
#include <exception>
#include <thread>

namespace basalt::models::museglimmer {
namespace { constexpr int64_t kWarmKeys = 8192; }

TpShared::~TpShared() {
    sync_streams();
    batch.clear();
    if (embed_done) {
        const core::OnDevice on(devs[0]);
        cudaEventDestroy(embed_done);
    }
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[r]);
        if (prompt_ready[r]) cudaEventDestroy(prompt_ready[r]);
        if (prompt_copied[r]) cudaEventDestroy(prompt_copied[r]);
        if (prompt_recv[r] && prompt_recv_owned[r]) cudaFree(prompt_recv[r]);
        if (host_prompt[r]) cudaFreeHost(host_prompt[r]);
    }
    if (stream) {
        const core::OnDevice on(devs[1]);
        sh.reset();
        cudaStreamDestroy(stream);
    }
    tp_sync_free(sync);
}

bool TpShared::sync_streams() const {
    if (!stream) return true;
    const core::OnDevice on(devs[1]);
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool TpShared::init(const MuseGlimmerModel& m, Shared& sh0, int rows, std::string& err) {
    devs[0] = m.device_of(0);
    devs[1] = m.device_of(1);
    link = m.tp_link();
    const int E = m.geo().n_embd;

    {
        const core::OnDevice on(devs[1]);
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create TP rank 1 stream on CUDA" + std::to_string(devs[1]);
            return false;
        }
        sh = std::make_unique<Shared>();
        if (!sh->init(m, rows, false, err, true, /*tp_rank=*/1) || !sh->prompt.init(m, err, /*tp_rank=*/1)) {
            err = "CUDA" + std::to_string(devs[1]) + ": " + err;
            return false;
        }
    }

    const int max_ar_elems = rows * E;
    const int64_t host_logits_elems = (link == TpLink::Host) ? (int64_t) rows * m.tp_vr1() : 0;
    if (!tp_sync_alloc(sync, devs[0], devs[1], max_ar_elems, host_logits_elems, link, err)) return false;

    const size_t prompt_bytes = (size_t) kChunk * (size_t) E * sizeof(float);
    PromptPath* ppaths[2] = {&sh0.prompt, &sh->prompt};
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[r]);
        bool mem_ok = true;
        if (ppaths[r]->attn_pool_bytes() >= prompt_bytes && ppaths[r]->attn_pool_f32() != nullptr) {
            prompt_recv[r] = ppaths[r]->attn_pool_f32();
            prompt_recv_owned[r] = false;
        } else {
            mem_ok = cudaMalloc(&prompt_recv[r], prompt_bytes) == cudaSuccess;
            prompt_recv_owned[r] = mem_ok;
        }
        if (!mem_ok ||
            cudaEventCreateWithFlags(&prompt_ready[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&prompt_copied[r], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for TP prompt All-Reduce buffers on CUDA" + std::to_string(devs[r]);
            return false;
        }
        if (link == TpLink::Host) {
            if (cudaHostAlloc(&host_prompt[r], prompt_bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "out of pinned memory for TP host prompt staging";
                return false;
            }
        }
    }
    {
        const core::OnDevice on(devs[0]);
        if (cudaEventCreateWithFlags(&embed_done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create TP embed event";
            return false;
        }
    }
    return true;
}

void TpShared::prompt_allreduce(int rank, float* inout, int rows, int E, cudaStream_t st) {
    const int peer = rank ^ 1;
    const int64_t n_elems = (int64_t) rows * E;
    const size_t bytes = (size_t) n_elems * sizeof(float);

    // Mark that this rank is finished with its attention pool (qp_/qg_/att_) and previous recv reads
    cudaEventRecord(prompt_copied[rank], st);
    bar.arrive_and_wait(rank);
    cudaStreamWaitEvent(st, prompt_copied[peer], 0);

    if (link == TpLink::P2P) {
        cudaMemcpyPeerAsync(prompt_recv[peer], devs[peer], inout, devs[rank], bytes, st);
    } else {
        cudaMemcpyAsync(host_prompt[rank], inout, bytes, cudaMemcpyDeviceToHost, st);
    }
    cudaEventRecord(prompt_ready[rank], st);

    // Barrier B: both ranks have recorded prompt_ready[rank]
    bar.arrive_and_wait(rank);

    cudaStreamWaitEvent(st, prompt_ready[peer], 0);
    if (link == TpLink::Host) {
        cudaMemcpyAsync(prompt_recv[rank], host_prompt[peer], bytes, cudaMemcpyHostToDevice, st);
    }
    tp_add_f32(inout, prompt_recv[rank], n_elems, st);
}

bool Session::tp_init(std::string& err) {
    if (sh_->tp) return true;
    auto tp = std::make_unique<TpShared>();
    if (!tp->init(m_, *sh_, sh_->R, err)) return false;
    sh_->tp = std::move(tp);
    return true;
}

bool Session::tp_sync() const {
    return !sh_ || !sh_->tp || sh_->tp->sync_streams();
}

KvSegs Session::kv_segs_rank(int rank, int l) const {
    if (rank == 0) return kv_segs(l);
    KvSegs s;
    if (!view_) {
        s.c[0] = tp_caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->tp_caches_[(size_t) l];
    return s;
}

void Session::tp_layers(int rank, Shared& x, int rows, int64_t full_keys, cudaStream_t st, bool tree) {
    const Geometry& rg = m_.rank_geo();
    const int E = rg.n_embd;
    const int64_t qd = (int64_t) rg.n_head * rg.hd;
    const int64_t kd = (int64_t) rg.n_kv * rg.hd;
    const int64_t QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    const TpSync& sy = sh_->tp->sync[rank];

    for (int l = 0; l < rg.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l, rank);
        const LayerShape& s = w.sh;

        // 1. Local QGKV projection (half heads)
        product(x, w.qgkv, x.qg, QG, rows, x.act, st);

        // 2. Local attention prep & decode (half Q heads, half KV heads)
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs_rank(rank, l);
        p.tree = tree ? x.tree : nullptr;
        p.warm_keys = kWarmKeys;
        attn_prep(p, rows, st);

        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        attn_rows(a, qd, rows, st);

        // 3. Local O projection -> partial FP32 [rows][E] -> P2P All-Reduce #1
        product(x, w.o, x.tmp, E, rows, x.act, st);
        tp_allreduce_f32(x.tmp, x.tmp, rows * E, sy, st);

        // 4. Replicated post-attention norm + residual + FFN input norm
        add_norm_pack(x.x, x.tmp, w.post_attn, rg.post_eps, w.ffn_norm, rg.rms_eps, x.act, rows, E, st);

        // 5. Local SwiGLU (half FFN) + local Down projection -> partial FP32 [rows][E] -> P2P All-Reduce #2
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = E;
        c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, rg.n_ff};
        c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, rg.n_ff};
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        c.act_out = x.act_h;
        wg::gemm(c, x.act, rows, x.ws, st);
        product(x, w.down, x.mlp, E, rows, x.act_h, st);
        tp_allreduce_f32(x.mlp, x.mlp, rows * E, sy, st);

        // 6. Replicated post-FFW norm + residual + next layer attn_norm (or final output_norm)
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
        if (l + 1 < rg.n_layers) {
            fe.next_w = m_.layer(l + 1, rank).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(rank), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);

        // 7. DFlash-2 taps directly on Rank 0 (zero P2P copies!)
        if (rank == 0) {
            for (int j = 0; j < kTaps; ++j)
                if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);
        }
    }
}

void Session::tp_rank_body(int rank, int rows, int head, int64_t full_keys, float* logits, bool tree) {
    Shared& x = rank == 0 ? *x_ : *sh_->tp->sh;
    const cudaStream_t st = rank == 0 ? stream_ : sh_->tp->stream;
    const TpSync& sy = sh_->tp->sync[rank];
    const int E = g_.n_embd;

    bk::PdlScope pdl(true, true);
    if (rank == 0) {
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, st);
    }
    // Broadcast embedded residual x [rows][E] from Rank 0 -> Rank 1 (zero-doorbell, CUDA graph safe)
    tp_bcast_f32(rank == 0 ? x.x : nullptr, rank == 1 ? x.x : nullptr, rows * E, sy, st);
    wg::norm_pack(x.x, m_.layer(0, rank).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);

    tp_layers(rank, x, rows, full_keys, st, tree);

    if (head <= 0) return;

    const int64_t Vr = g_.vocab_rows();
    const int64_t Vr0 = m_.tp_vr0();
    const int64_t Vr1 = m_.tp_vr1();
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, st);
    if (rank == 0) {
        const Mat& h0 = m_.head(0);
        product(x, h0, x.hraw, Vr, head, x.act, st);
        tp_wait_logits(x.hraw + Vr0, head, (int) Vr1, (int) Vr, sy, st);
        softcap_rows(x.hraw, Vr, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, st);
    } else {
        const Mat& h1 = m_.head(1);
        product(x, h1, x.hraw, Vr1, head, x.act, st);
        tp_push_logits_f32(x.hraw, x_->hraw + Vr0, head, (int) Vr1, (int) Vr, sy, st);
    }
}

bool Session::tp_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, bool tree, std::string& err) {
    TpShared& tp = *sh_->tp;
    if (tp_sync_timed_out(tp.sync[0]) || tp_sync_timed_out(tp.sync[1])) {
        std::string rerr;
        tp_graphs_.clear();
        tp.batch.clear();
        if (!tp_sync_recover(tp.sync, 5000, rerr)) {
            err = rerr;
            return false;
        }
        err = "previous TP window timed out (recovered)";
        return false;
    }

    // Stage positions (and tree table if active) into Rank 1 using its own pinned staging ring
    const int slot = (int) (tp_stage_n_++ % kStage);
    {
        const core::OnDevice on(m_.device_of(1));
        core::window_sync::host_sync(tp_stage_ev_[slot]);
        int32_t* dst_h = tp_io_h_ + (size_t) slot * 2 * kBatchRows;
        std::memcpy(dst_h, staged_h_, (size_t) 2 * x_->R * 4);
        cudaMemcpyAsync(tp.sh->io, dst_h, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, tp.stream);
        if (tree) {
            int32_t* td_h = tp_tree_h_ + (size_t) slot * kRows * (kTreeSlots + 1);
            std::memcpy(td_h, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4);
            cudaMemcpyAsync(tp.sh->tree, td_h, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, tp.stream);
        }
        cudaEventRecord(tp_stage_ev_[slot], tp.stream);
    }

    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = tp.batch.find(key);
    } else if (auto it = tp_graphs_.find(shape); it != tp_graphs_.end()) {
        gs = &it->second;
    }

    if (!gs) {
        std::vector<core::CapturedGraph> fresh(2);
        for (int r = 1; r >= 0; --r) {
            const core::OnDevice on(m_.device_of(r));
            const cudaStream_t st = r == 1 ? tp.stream : stream_;
            if (!fresh[(size_t) r].begin(st, err)) return false;
            tp_rank_body(r, rows, head, full_keys, logits, tree);
            if (!fresh[(size_t) r].end(st, err)) return false;
        }
        if (view_) gs = &tp.batch.insert(std::move(key), std::move(fresh));
        else gs = &tp_graphs_.emplace(shape, std::move(fresh)).first->second;
    }

    // Launch Rank 1 graph first, then Rank 0 graph (both run simultaneously in lockstep)
    {
        const core::OnDevice on(m_.device_of(1));
        if (!(*gs)[1].launch(tp.stream, err)) return false;
    }
    {
        const core::OnDevice on(m_.device_of(0));
        if (!(*gs)[0].launch(stream_, err)) return false;
    }
    return true;
}

void Session::tp_prompt(const int32_t* tokens, const float* rows_in, int n, int64_t pos0) {
    TpShared& tp = *sh_->tp;
    PromptPath& p0 = sh_->prompt;
    PromptPath& p1 = tp.sh->prompt;
    const int E = g_.n_embd;

    // Step 1: Rank 0 embeds tokens (or picture rows) and copies x_rows + pos to Rank 1
    {
        const core::OnDevice on(m_.device_of(0));
        const int32_t* pos0_d = tokens ? p0.embed(tokens, n, pos0, stream_) : p0.embed_rows(rows_in, n, pos0, stream_);
        if (tp.link == TpLink::P2P) {
            cudaMemcpyPeerAsync(p1.x_rows(), tp.devs[1], p0.x_rows(), tp.devs[0], (size_t) n * E * sizeof(float), stream_);
            cudaMemcpyPeerAsync(p1.pos_rows(), tp.devs[1], pos0_d, tp.devs[0], (size_t) n * sizeof(int32_t), stream_);
        } else {
            cudaMemcpyAsync(p1.x_rows(), p0.x_rows(), (size_t) n * E * sizeof(float), cudaMemcpyDefault, stream_);
            cudaMemcpyAsync(p1.pos_rows(), pos0_d, (size_t) n * sizeof(int32_t), cudaMemcpyDefault, stream_);
        }
        cudaEventRecord(tp.embed_done, stream_);
    }

    // Step 2: Run all 52 layers in lockstep across both GPUs using 2 host threads (zero host-device sync inside loop!)
    std::exception_ptr e0, e1;
    auto ar_cb = [&](int rank, float* inout, int rows, int width, cudaStream_t st) {
        tp.prompt_allreduce(rank, inout, rows, width, st);
    };

    tp.bar.reset_abort();
    std::thread t1([&] {
        try {
            const core::OnDevice on(tp.devs[1]);
            cudaStreamWaitEvent(tp.stream, tp.embed_done, 0);
            p1.forward_tp(1, n, pos0, p1.pos_rows(), tp_caches_, tp.stream, ar_cb);
        } catch (...) {
            tp.bar.abort();
            e1 = std::current_exception();
        }
    });

    try {
        const core::OnDevice on(tp.devs[0]);
        p0.forward_tp(0, n, pos0, p0.pos_rows(), caches_, stream_, ar_cb);
    } catch (...) {
        tp.bar.abort();
        e0 = std::current_exception();
    }

    t1.join();
    if (e0) std::rethrow_exception(e0);
    if (e1) std::rethrow_exception(e1);

    // Ensure Rank 1 finishes all KV writes before returning to caller
    if (!tp.sync_streams()) throw std::runtime_error("TP rank 1 prompt stream failed");
}

}  // namespace basalt::models::museglimmer
