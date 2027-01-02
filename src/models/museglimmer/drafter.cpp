// src/models/museglimmer/drafter.cpp - a Muse Glimmer session's drafter (drafter.hpp): the taps of a window's or a chunk's
// rows, their commit to the session's rings, and a block's drafts.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/session_internal.hpp"
#include "models/museglimmer/split_run.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::museglimmer {
namespace {

// A tap's rows (bf16 in `act`) through its block of the feature projection, added into `dacc` (tap 0 writes it).
void tap_into(const DraftWeights& w, int j, const float* x, int rows, int E, void* act, float* dacc, float* tmp,
              const wg::Workspace& ws, cudaStream_t s) {
    wg::pack(x, E, E, rows, act, s);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = E;
    c.m[0] = {w.fc[j].w, w.fc[j].rows, w.fc[j].scale, j == 0 ? dacc : tmp, E};
    wg::gemm(c, act, rows, ws, s);
    if (j > 0) bk::add_scaled(dacc, tmp, nullptr, (int64_t) rows * E, s);
}

// The context of n rows (dacc: their projected taps) into the session's rings at pos .. (pos_dev: pos on the card, for a graph)
void commit_rows(const DraftWeights& w, const Geometry& g, int rank, const DraftState& ds, const float* dacc, int n, int64_t pos,
                 void* act, float* k, float* v, const int32_t* cpos, const wg::Workspace& ws, cudaStream_t s,
                 const int32_t* pos_dev) {
    DraftOps ops{w, g, act, nullptr, ws, s, nullptr, rank == 1 ? &w.tp_layers : nullptr, nullptr};
    const float* hnorm = rank == 1 ? w.tp_hidden_norm : w.hidden_norm;
    uint16_t* const* dk = rank == 1 ? ds.tp_dk.data() : ds.dk.data();
    uint16_t* const* dv = rank == 1 ? ds.tp_dv.data() : ds.dv.data();
    wg::norm_pack(dacc, hnorm, w.g.eps, g.n_embd, n, act, nullptr, s);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), act, k, v, cpos, n, dk, dv, pos, ds.cells, s, pos_dev);
}

}  // namespace

void Session::drafter_tap(int j, const float* x, int rows) {
    if (!m_.has_drafter() || (view_ && no_context(*view_))) return;
    DraftScratch& d = x_->draft;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, d.dact, d.dacc, d.dtmp, x_->ws, stream_);
}

void Session::drafter_tap_into(int j, const float* x, int rows, void* act, float* dacc, float* tmp, const wg::Workspace& ws,
                               cudaStream_t st) {
    if (!m_.has_drafter()) return;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, act, dacc, tmp, ws, st);
}

// The later card runs no projection in the split. Its activation holds the last tap and its matrix holds the rest.
void* PromptPath::saved_tap(int j) const {
    return j == kTaps - 1 ? dact_ : wb_ + (size_t) (kTaps - 2 - j) * kChunk * m_->geo().n_embd;
}

void PromptPath::finish_taps(const PromptPath& other, int dev, int rows, cudaStream_t st) {
    const size_t bytes = (size_t) rows * m_->geo().n_embd * sizeof(uint16_t);
    for (int j = 0; j < kTaps; ++j) {
        if (kTapLayers[j] < m_->cut().begin(1)) continue;
        split_check(cudaMemcpyPeerAsync(dact_, m_->device(), other.saved_tap(j), dev, bytes, st), "cudaMemcpyPeerAsync");
        project_tap(j, rows, tmp_, st);
    }
}

// A chunk's taps and its commit run the prompt path's products (the BF16 tensor cores over the weights' values, as its
// attention's): only the drafts depend on them.
void PromptPath::drafter_tap(int j, const float* x, int rows, cudaStream_t st) {
    if (!m_->has_drafter()) return;
    const int E = m_->geo().n_embd;
    // Pack where the residual lives. Only the BF16 input to the projection crosses the split.
    if (defer_taps_) {
        wg::pack(x, E, E, rows, saved_tap(j), st);
        return;
    }
    wg::pack(x, E, E, rows, dact_, st);
    if (main_) {
        int dev = 0;
        split_check(cudaGetDevice(&dev), "cudaGetDevice");
        split_check(cudaMemcpyPeerAsync(main_->dact_, m_->device(), dact_, dev, (size_t) rows * E * sizeof(uint16_t), st), "cudaMemcpyPeerAsync");
        split_check(cudaEventRecord(tap_sent_, st), "cudaEventRecord");
        {
            const core::OnDevice on(m_->device());
            split_check(cudaStreamWaitEvent(main_st_, tap_sent_, 0), "cudaStreamWaitEvent");
            main_->project_tap(j, rows, main_->dacc_, main_st_);
            split_check(cudaEventRecord(tap_used_, main_st_), "cudaEventRecord");
        }
        split_check(cudaStreamWaitEvent(st, tap_used_, 0), "cudaStreamWaitEvent");
        return;
    }
    project_tap(j, rows, dacc_, st);
}

void PromptPath::project_tap(int j, int rows, float* sum, cudaStream_t st) {
    const int E = m_->geo().n_embd;
    // the chunk's MLP output is spent once its layer has ended
    product(m_->drafter().fc[j], j == 0 ? sum : mlp_, E, dact_, rows, st);
    if (j > 0) bk::add_scaled(sum, mlp_, nullptr, (int64_t) rows * E, st);
}

void PromptPath::draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st, bool earlier, TpShared* tp) {
    if (!m_->has_drafter()) return;
    const Geometry& g = m_->tp_draft() ? m_->rank_geo() : m_->geo();
    const DraftWeights& w = m_->drafter();
    struct Ops {   // spec::dflash2::context_layers' products: the prompt path's
        PromptPath& p;
        const DraftWeights& w;
        int64_t kd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const DraftLayer& L = w.layers[(size_t) l];
            return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
        }
        void kv(int l, const void* a, float* k, float* v, int n) {
            p.product(w.layers[(size_t) l].k, k, kd, a, n, s);
            p.product(w.layers[(size_t) l].v, v, kd, a, n, s);
        }
    };
    const int64_t kd = (int64_t) w.g.n_kv * w.g.hd;
    Ops ops{*this, w, kd, st};
    // A chunk may hold more rows than the ring has cells: two of them would write one cell in one launch, in no order.
    const int64_t skip = std::max<int64_t>(0, rows - ds.cells);
    rows -= (int) skip;
    pos0 += skip;
    if (cpos_staged_) cudaEventSynchronize(cpos_staged_);
    upload_positions(cpos_h_, cpos_, rows, pos0, st);
    if (cpos_staged_) cudaEventRecord(cpos_staged_, st);
    // The norm consumes the earlier sum before the context layers reuse its rows.
    wg::norm_pack((earlier ? tmp_ : dacc_) + skip * g.n_embd, w.hidden_norm, w.g.eps, g.n_embd, rows, dact_, nullptr, st);
    const bool do_tp = m_->tp_draft() && tp != nullptr;
    if (do_tp) {
        // Overlap Rank 1's 4-KV drafter context commit using its idle prompt buffers + wgemm (0 extra VRAM)
        uint16_t* dact1 = reinterpret_cast<uint16_t*>(tp->sh->prompt.x_rows());
        int32_t* cpos1 = reinterpret_cast<int32_t*>(tp->sh->prompt.attn_pool_f32());
        cudaMemcpyPeerAsync(dact1, tp->devs[1], dact_, tp->devs[0], (size_t) rows * (size_t) g.n_embd * 2, st);
        cudaMemcpyPeerAsync(cpos1, tp->devs[1], cpos_, tp->devs[0], (size_t) rows * 3 * 4, st);
        cudaEventRecord(tp->embed_done, st);
        {
            const core::OnDevice on1(tp->devs[1]);
            cudaStreamWaitEvent(tp->stream, tp->embed_done, 0);
            DraftScratch& d1 = tp->sh->draft;
            DraftOps ops1{w, g, nullptr, nullptr, tp->sh->ws, tp->stream, nullptr, &w.tp_layers, nullptr};
            const spec::dflash2::Shape sh1 = draft_shape(g);
            const int slice_max = tp->sh->R;
            for (int r0 = 0; r0 < rows; r0 += slice_max) {
                const int nr = std::min(slice_max, rows - r0);
                spec::dflash2::context_layers(ops1, w.g.layers, sh1, dact1 + (size_t) r0 * (size_t) g.n_embd,
                                              d1.dk, d1.dv, cpos1 + (size_t) r0 * 3, nr,
                                              ds.tp_dk.data(), ds.tp_dv.data(), pos0 + r0, ds.cells, tp->stream);
            }
            cudaEventRecord(tp->prompt_ready[1], tp->stream);
        }
    }
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), dact_, tmp_, tmp_ + (size_t) rows * kd, cpos_, rows, ds.dk.data(),
                                  ds.dv.data(), pos0, ds.cells, st);
    if (do_tp) cudaStreamWaitEvent(st, tp->prompt_ready[1], 0);
    note_commit(ds, pos0, rows);
}

void Session::draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s) {
    if (!ds_) return;
    DraftScratch& d = x_->draft;
    upload_positions(ds_->cpos_h, d.cpos, n, pos, s);
    if (m_.tp_draft()) {
        TpShared& tp = *sh_->tp;
        DraftScratch& d1 = tp.sh->draft;
        {
            const core::OnDevice on1(m_.device_of(1));
            upload_positions(ds_->tp_cpos_h, d1.cpos, n, pos, tp.stream);
        }
        const int E = g_.n_embd;
        const auto commit_rank = [&](int r, const int32_t* pos_dev) {
            if (r == 0) {
                tp_bcast_f32(dacc, nullptr, n * E, tp.sync[0], s);
                commit_rows(m_.drafter(), m_.rank_geo(), 0, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, s, pos_dev);
            } else {
                tp_bcast_f32(nullptr, d1.dacc, n * E, tp.sync[1], tp.stream);
                commit_rows(m_.drafter(), m_.rank_geo(), 1, *ds_, d1.dacc, n, pos, d1.dact, d1.dk, d1.dv, d1.cpos, tp.sh->ws, tp.stream, pos_dev);
            }
        };
        if (graphs_drafts() && !view_ && s == stream_ && dacc == d.dacc) {
            run_tp_solo(tp_commit_graphs_[n], d, d1, n, 0, [&](int r) { commit_rank(r, r == 0 ? d.cpos : d1.cpos); });
        } else {
            run_tp_direct(m_.device_of(0), m_.device_of(1), [&](int r) { commit_rank(r, nullptr); });
        }
        note_commit(*ds_, pos, n);
        return;
    }
    const auto commit = [&](const int32_t* pos_dev) {
        commit_rows(m_.drafter(), g_, 0, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, s, pos_dev);
    };
    // a graph keeps the sum it was captured on: the scratch's own
    if (graphs_drafts() && !view_ && s == stream_ && dacc == d.dacc) run_solo(commit_graphs_[n], d, n, 0, [&] { commit(d.cpos); });
    else commit(nullptr);
    note_commit(*ds_, pos, n);
}

// Direct the first time (kernels load lazily), then captured, then replayed. A graph that fails has written nothing the direct pass
// does not write again.
void Session::run_solo(SoloGraph& gr, const DraftScratch& d, int rows, int n, const std::function<void()>& body) {
    if (!gr.holds(*ds_, &d, rows, n)) gr.bind(*ds_, &d, rows, n);
    if (gr.failed || !gr.warm) {
        gr.warm = true;
        body();
        return;
    }
    std::string err;
    bool ok = gr.graph.valid();
    if (!ok && gr.graph.begin(stream_, err)) {
        body();
        ok = gr.graph.end(stream_, err);
    }
    if (ok && gr.graph.launch(stream_, err)) return;
    (void) cudaGetLastError();
    basalt::log::warn("basalt museglimmer", "no graph for the drafter's pass of %d rows, launched direct: %s", rows, err.c_str());
    gr.failed = true;
    gr.graph = core::CapturedGraph();
    body();
}

// Dual-rank lockstep CUDA graph capture & replay (Rank 1 captured/launched first, then Rank 0; matches tp_window).
void Session::run_tp_solo(TpSoloGraph& gr, const DraftScratch& d0, const DraftScratch& d1, int rows, int n,
                          const std::function<void(int)>& body_rank) {
    TpShared& tp = *sh_->tp;
    if (!gr.holds(*ds_, &d0, &d1, rows, n)) gr.bind(*ds_, &d0, &d1, rows, n);
    if (gr.failed) {
        run_tp_direct(m_.device_of(0), m_.device_of(1), body_rank);
        return;
    }
    std::string err;
    bool ok = gr.graph[0].valid() && gr.graph[1].valid();
    if (!ok) {
        ok = true;
        for (int r = 1; r >= 0 && ok; --r) {
            const core::OnDevice on(m_.device_of(r));
            const cudaStream_t st = r == 1 ? tp.stream : stream_;
            if (!gr.graph[r].begin(st, err)) {
                ok = false;
                break;
            }
            body_rank(r);
            ok = gr.graph[r].end(st, err);
        }
    }
    if (ok) {
        bool launched = true;
        {
            const core::OnDevice on1(m_.device_of(1));
            launched = gr.graph[1].launch(tp.stream, err);
        }
        if (launched) {
            const core::OnDevice on0(m_.device_of(0));
            launched = gr.graph[0].launch(stream_, err);
        }
        if (launched) return;
    }
    (void) cudaGetLastError();
    basalt::log::warn("basalt museglimmer", "no TP=2 graph for the drafter's pass of %d rows, launched direct: %s", rows, err.c_str());
    gr.failed = true;
    gr.graph[0] = core::CapturedGraph();
    gr.graph[1] = core::CapturedGraph();
    run_tp_direct(m_.device_of(0), m_.device_of(1), body_rank);
}

void Session::drop_draft_graphs() {
    block_graph_ = SoloGraph();
    commit_graphs_.clear();
    tp_block_graph_ = TpSoloGraph();
    tp_commit_graphs_.clear();
}

void Session::draft_reset(int64_t pos) {
    if (!ds_) return;
    if (pos == 0) drop_draft_graphs();   // an emptied slot's rings may be given back
    note_reset(*ds_, pos);
}

// One block after `anchor`, the token at `pos`: a pass of one block (batch_draft.cpp).
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    Session* self = this;
    return draft_blocks(&self, &anchor, &pos, &n, 1);
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!ds_) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        ds.clear_offer();
        return {model::Status::Error, "museglimmer: the drafter failed"};
    }
    if (ds.tree_ready) {
        // a solo window: the whole tree (a row costs a window about 1% of a plain step's time, less than a node far down
        // a likely path is worth), its nodes marked as a tree's by the chance 2: the window takes them all, and its verify
        // reports the kept path's length, as deep as the tree goes
        const bk::DraftTree& tr = *ds.tree_h;
        n = std::min({tr.n_nodes, max_n + 1, ds.pending + 1}) - 1;
        for (int i = 0; i < n; ++i) {
            ids[i] = tr.tokens[i + 1];
            conf[i] = 2.0f;
        }
        ds.tree_offered = n;
        ds.pending = 0;
        return {};
    }
    n = std::min(ds.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds.ids_h[i];
        conf[i] = ds.conf_h[i];
    }
    ds.pending = 0;
    return {};
}

}  // namespace basalt::models::museglimmer
