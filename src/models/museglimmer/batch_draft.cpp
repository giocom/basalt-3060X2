// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once: their blocks side by side in
// passes of as many blocks as the shared scratch's rows hold (the slots of a batch round), each block reading its own
// session's rings. A block's rows come out as they would alone (every product and the attention are row-independent,
// the attention's split set by the rings' cells alone), so its drafts are those of the same block alone; a batch's blocks
// have the rows its asks need. A pass of one block is draft_begin, which walks the block's best-first tree for a solo
// window (tree_window); a lone session's replays from a CUDA graph (draft_solo).
#include "basalt/kernels/head_topk.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

// A pass of S blocks (tokens `tok`, positions `bpos`, R rows in all) through the embedding and the drafter's layers into the
// scratch's x.
void Session::draft_layers(const int32_t* tok, const int32_t* bpos, const spec::dflash2::Seg* seg, int S, const int* r0, int R,
                           cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    embed_tokens(m_, tok, R, d.x, s, false);
    spec::dflash2::Scratch<float> sc;
    sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
    sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = bpos;
    DraftOps ops{w, g_, d.act, d.xn, sh_->ws, s, d.act_h};
    spec::dflash2::block_layers(ops, w.g.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
}

void Session::draft_layers_tp_rank(int rank, const int32_t* tok, const int32_t* bpos, const spec::dflash2::Seg* seg, int S,
                                   const int* r0, int R, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    TpShared& tp = *sh_->tp;
    const DraftScratch& d = rank == 0 ? sh_->draft : tp.sh->draft;
    const wg::Workspace& ws = rank == 0 ? sh_->ws : tp.sh->ws;
    const Geometry& rg = m_.rank_geo();
    if (rank == 0) embed_tokens(m_, tok, R, d.x, s, false);
    tp_bcast_f32(rank == 0 ? d.x : nullptr, rank == 1 ? d.x : nullptr, R * (int) rg.n_embd, tp.sync[rank], s);
    spec::dflash2::Scratch<float> sc;
    sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
    sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = bpos;
    DraftOps ops{w, rg, d.act, d.xn, ws, s, d.act_h, rank == 1 ? &w.tp_layers : nullptr, &tp.sync[rank]};
    spec::dflash2::block_layers(ops, w.g.layers, draft_shape(rg), sc, seg, S, r0, R, d.att_cells, s);
}

// The normed rows `packed` through the model's head and the selector's projection.
void Session::draft_head(const void* packed, int rows, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const Shared& sh = *sh_;
    if (m_.tp()) {
        TpShared& tp = *sh.tp;
        const int64_t E = g_.n_embd;
        const int64_t Vr_ld = g_.vocab_rows();
        const int64_t Vr0 = m_.tp_vr0(), Vr1 = m_.tp_vr1();
        const Mat& h0 = m_.head(0);
        const Mat& h1 = m_.head(1);
        const size_t act_bytes = (size_t) rows * (size_t) E * 2;
        if (tp.link == TpLink::P2P) {
            cudaMemcpyPeerAsync(tp.sh->act, tp.devs[1], packed, tp.devs[0], act_bytes, s);
        } else {
            cudaMemcpyAsync(tp.sh->act, packed, act_bytes, cudaMemcpyDefault, s);
        }
        cudaEventRecord(tp.embed_done, s);
        {
            const core::OnDevice on(tp.devs[1]);
            cudaStreamWaitEvent(tp.stream, tp.embed_done, 0);
            wg::Call c1;
            c1.fmt = wg::Format::Nvfp4;
            c1.K = E;
            c1.m[0] = {h1.w, h1.rows, h1.scale, tp.sh->hraw, Vr1};
            wg::gemm(c1, tp.sh->act, rows, tp.sh->ws, tp.stream);
            tp_push_logits_f32(tp.sh->hraw, sh.hraw + Vr0, rows, (int) Vr1, (int) Vr_ld, tp.sync[1], tp.stream);
        }
        wg::Call c0;
        c0.fmt = wg::Format::Nvfp4;
        c0.K = E;
        c0.m[0] = {h0.w, h0.rows, h0.scale, sh.hraw, Vr_ld};
        wg::gemm(c0, packed, rows, sh.ws, s);
        wg::Call cs;
        cs.fmt = wg::Format::Bf16;
        cs.K = E;
        cs.m[0] = {(const uint8_t*) w.sel_h, w.g.rank, nullptr, sh.draft.sel, w.g.rank};
        wg::gemm(cs, packed, rows, sh.ws, s);
        tp_wait_logits(sh.hraw + Vr0, rows, (int) Vr1, (int) Vr_ld, tp.sync[0], s);
        return;
    }
    const Mat& hm = m_.head();
    product(sh, hm, sh.hraw, hm.rows, rows, packed, s);
    // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
    // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
    // the selector's walk weighs the logprobs' spread: more drafts from the plain rows are kept); the logprobs
    // read them in place, their first n_vocab of each row
    wg::Call cs;
    cs.fmt = wg::Format::Bf16;
    cs.K = g_.n_embd;
    cs.m[0] = {(const uint8_t*) w.sel_h, w.g.rank, nullptr, sh.draft.sel, w.g.rank};
    wg::gemm(cs, packed, rows, sh.ws, s);
}

// A single block's best-first tree over the head's rows 0 .. B - 2 (`tok`: the block's tokens, `anchor`: its first).
void Session::draft_tree(DraftState& ds, const int32_t* tok, const int32_t* anchor, int B, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    if (!m_.draft_head_screen()) {
        const int64_t Vr_ld = g_.vocab_rows();
        bk::row_logprobs(sh_->hraw, B - 1, (int) g_.n_vocab, tok + 1, w.g.top_k, d.lp, d.lp_scratch, s, Vr_ld);
    }
    bk::candidate_tree(d.lp, bk::kLogprobStride, w.g.top_k, d.sel, w.pred, w.succ, w.g.rank, anchor, B - 1,
                       std::min(B, kTreeNodes), ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
}

// A lone session's block. Its tokens and positions go to the card in one copy and its kernels read them there, so while the
// rings hold the block's whole window the pass replays from a graph; else their lowest position is an argument of a direct one.
void Session::draft_solo(int32_t anchor, int64_t pos, int B) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    DraftState& ds = *ds_;
    ds.blk_h[0] = anchor;
    std::fill(ds.blk_h + 1, ds.blk_h + B, w.g.mask_id);
    fill_positions(ds.blk_h + B, B, pos);
    cudaMemcpyAsync(ds.blk, ds.blk_h, (size_t) B * 4 * 4, cudaMemcpyHostToDevice, stream_);
    const int32_t *tok = ds.blk, *bpos = ds.blk + B;
    const bool dev = can_graph_draft(ds.from, pos, w.g.window);
    const bool screened = m_.draft_head_screen() != nullptr;
    if (m_.tp_draft()) {
        TpShared& tp = *sh_->tp;
        const DraftScratch& d1 = tp.sh->draft;
        {
            const core::OnDevice on1(m_.device_of(1));
            std::memcpy(ds.tp_blk_h, ds.blk_h, (size_t) B * 4 * 4);
            cudaMemcpyAsync(ds.tp_blk, ds.tp_blk_h, (size_t) B * 4 * 4, cudaMemcpyHostToDevice, tp.stream);
        }
        const int r0[2] = {0, B};
        const auto run_head_tree = [&] {
            wg::norm_pack(d.x + g_.n_embd, w.norm, w.g.eps, g_.n_embd, B - 1, d.act, nullptr, stream_);
            if (screened) {
                wg::Call cs;
                cs.fmt = wg::Format::Bf16;
                cs.K = g_.n_embd;
                cs.m[0] = {(const uint8_t*) w.sel_h, w.g.rank, nullptr, d.sel, w.g.rank};
                wg::gemm(cs, d.act, B - 1, sh_->ws, stream_);
                const Mat& h0 = m_.head(0);
                bk::head_topk::run_screened_nvfp4(
                    static_cast<const uint16_t*>(d.act), B - 1, (int) g_.n_embd, m_.draft_head_screen(),
                    h0.w, h0.rows, m_.head(1).w, m_.tp_vr1(), h0.scale, g_.n_vocab, d.lp, bk::kLogprobStride, sh_->hraw, stream_);
            } else {
                draft_head(d.act, B - 1, stream_);
            }
            draft_tree(ds, tok, tok, B, stream_);
        };
        const auto pass_rank = [&](int r) {
            const int32_t* rtok = r == 0 ? ds.blk : ds.tp_blk;
            const int32_t* rbpos = rtok + B;
            const cudaStream_t st = r == 0 ? stream_ : tp.stream;
            const spec::dflash2::Seg seg{r == 0 ? ds.dk.data() : ds.tp_dk.data(),
                                         r == 0 ? ds.dv.data() : ds.tp_dv.data(),
                                         pos, B, ds.cells, dev ? 0 : ds.from, dev ? rbpos : nullptr};
            bk::PdlScope pdl(true, true);
            draft_layers_tp_rank(r, rtok, rbpos, &seg, 1, r0, B, st);
            if (r == 0 && screened) run_head_tree();
        };
        if (dev) {
            run_tp_solo(tp_block_graph_, d, d1, B, screened ? B - 1 : 0, pass_rank);
        } else {
            run_tp_direct(m_.device_of(0), m_.device_of(1), pass_rank);
        }
        if (!screened) run_head_tree();
        return;
    }
    const auto pass = [&] {
        const spec::dflash2::Seg seg{ds.dk.data(), ds.dv.data(), pos, B, ds.cells, dev ? 0 : ds.from, dev ? bpos : nullptr};
        const int r0[2] = {0, B};
        {
            bk::PdlScope pdl(true, true);
            draft_layers(tok, bpos, &seg, 1, r0, B, stream_);
            wg::norm_pack(d.x + g_.n_embd, w.norm, w.g.eps, g_.n_embd, B - 1, d.act, nullptr, stream_);
            if (screened) {
                wg::Call cs;
                cs.fmt = wg::Format::Bf16;
                cs.K = g_.n_embd;
                cs.m[0] = {(const uint8_t*) w.sel_h, w.g.rank, nullptr, d.sel, w.g.rank};
                wg::gemm(cs, d.act, B - 1, sh_->ws, stream_);
                const Mat& h0 = m_.head(0);
                const uint8_t* h1_w = m_.tp() ? m_.head(1).w : nullptr;
                const int64_t vr1 = m_.tp() ? m_.tp_vr1() : 0;
                bk::head_topk::run_screened_nvfp4(
                    static_cast<const uint16_t*>(d.act), B - 1, (int) g_.n_embd, m_.draft_head_screen(),
                    h0.w, h0.rows, h1_w, vr1, h0.scale, g_.n_vocab, d.lp, bk::kLogprobStride, sh_->hraw, stream_);
            } else {
                draft_head(d.act, B - 1, stream_);
            }
        }
        draft_tree(ds, tok, tok, B, stream_);
    };
    if (dev && (!m_.tp() || screened)) run_solo(block_graph_, d, B, B - 1, pass);
    else pass();
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return {model::Status::Error, "museglimmer: a draft batch of sessions of another model"};
    }
    return draft_blocks(ss.data(), anchors, pos, n, count);
}

// Session i's block after anchors[i], the token at pos[i]; no block (and no drafts) when n[i] < 1, its rings lack the row
// before pos[i] or the context has no room for a block. Every block offers its B - 1 drafts, capped by the window and the
// context (the policy picks the window from their chances).
model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    const bool tree = count == 1;
    // A batch's blocks have the rows its longest ask needs, an even number: eight slots that verify 4 drafts each take one pass
    // of 48 rows, not two of 64. The drafter keeps nearly all of its accepted length at a shorter block than it was trained on
    // (DFlash, arXiv 2602.06036, table 8); the drafts change, never the output.
    constexpr int kBlockStep = 2;
    const int ask = count == 1 ? dg.block - 1 : *std::max_element(n, n + count);
    const int B = std::min(dg.block, (std::max(ask, 1) + kBlockStep) / kBlockStep * kBlockStep);
    struct Block {
        int slot, drafts, row;
    };
    std::vector<Block> act;
    int total = 0;
    for (int i = 0; i < count; ++i) ss[i]->ds_->clear_offer();
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        if (model::Result b = x.kv_back(std::min<int64_t>(pos[i] + B, m_.context())); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        // A batch needs only the requested prefix. A solo tree scores the whole block.
        int drafts = (int) std::min<int64_t>({B - 1, x.max_window() - 1, m_.context() - pos[i] - 1});
        if (count > 1) drafts = std::min(drafts, n[i]);
        act.push_back({i, drafts, total});
        note_written(ds, pos[i] + B);   // the block's own keys go into the ring
        total += tree ? B - 1 : drafts;
    }
    if (act.empty()) return {};
    // the passes run on the first block's session's stream, after every other session's own work; the main scratch's
    // drafter buffers take one pass at a time
    Shared& sh = *sh_;
    DraftScratch& d = sh.draft;
    const cudaStream_t s = ss[act[0].slot]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a].slot]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, sh.draft_done, 0);
    if (sh.split && sh.split->stage0_idle) cudaStreamWaitEvent(s, sh.split->stage0_idle, 0);
    Session& first = *ss[act[0].slot];
    const bool solo = tree && first.graphs_drafts();
    if (solo) first.draft_solo(anchors[act[0].slot], pos[act[0].slot], B);
    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    // The layers need B rows per block, but the head and selector only need the chosen prefixes.
    // Keep them in the context projection's idle BF16 buffer across passes when they fit one window.
    const bool combine = act.size() > (size_t) per && total <= sh.R && total <= wg::kRows;
    for (size_t a0 = 0; !solo && a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        spec::dflash2::Seg seg1[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k].slot;
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
            if (m_.tp_draft()) {
                const core::OnDevice on1(m_.device_of(1));
                cudaMemcpyAsync(sh.tp->sh->draft.bpos + (size_t) r0[k] * 3, ds.pos_h, (size_t) B * 3 * 4,
                                cudaMemcpyHostToDevice, sh.tp->stream);
                seg1[k] = {ds.tp_dk.data(), ds.tp_dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
            }
        }
        const size_t end = a0 + (size_t) S;
        const int start = act[a0].row;
        const int limit = end == act.size() ? total : act[end].row;
        const int base = combine ? 0 : start;
        const int Rh = limit - base;
        {
            bk::PdlScope pdl(true, true);
            if (m_.tp_draft()) {
                run_tp_direct(m_.device_of(0), m_.device_of(1), [&](int r) {
                    if (r == 1) draft_layers_tp_rank(1, nullptr, sh.tp->sh->draft.bpos, seg1, S, r0, R, sh.tp->stream);
                    else draft_layers_tp_rank(0, d.tok, d.bpos, seg, S, r0, R, s);
                });
            } else {
                draft_layers(d.tok, d.bpos, seg, S, r0, R, s);
            }
            // the drafts' rows: normed, the model's head (its logits as the model draws from them), the selector's projection
            const float* rows = d.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k) {
                    const Block& b = act[a0 + (size_t) k];
                    cudaMemcpyAsync(d.tmp + (size_t) (b.row - start) * E, d.x + (size_t) (r0[k] + 1) * E,
                                    (size_t) b.drafts * E * 4, cudaMemcpyDeviceToDevice, s);
                }
                rows = d.tmp;
            }
            auto* packed = static_cast<uint16_t*>(combine ? d.dact : d.act);
            wg::norm_pack(rows, w.norm, dg.eps, E, limit - start, packed + (size_t) (start - base) * E, nullptr, s);
            if (combine && end < act.size()) continue;
            if (m_.draft_head_screen()) {
                wg::Call cs;
                cs.fmt = wg::Format::Bf16;
                cs.K = E;
                cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
                wg::gemm(cs, packed, Rh, sh.ws, s);
                const Mat& h0 = m_.head(0);
                const uint8_t* h1_w = m_.tp() ? m_.head(1).w : nullptr;
                const int64_t vr1 = m_.tp() ? m_.tp_vr1() : 0;
                float* lp_dst = tree ? d.lp : d.lp_scratch;
                bk::head_topk::run_screened_nvfp4(
                    packed, Rh, E, m_.draft_head_screen(), h0.w, h0.rows, h1_w, vr1, h0.scale, V,
                    lp_dst, bk::kLogprobStride, sh.hraw, s);
            } else {
                draft_head(packed, Rh, s);
            }
        }
        const int64_t Vr_ld = g_.vocab_rows();
        for (size_t a = combine ? 0 : a0; a < end; ++a) {
            const Block& b = act[a];
            DraftState& ds = *ss[b.slot]->ds_;
            if (tree) {   // draft_end offers the tree's nodes directly. Only a batch needs the separate path.
                draft_tree(ds, d.tok, ds.anchor, B, s);
                continue;
            }
            const int row = b.row - base;
            const float* lp_rows = d.lp;
            if (m_.draft_head_screen()) {
                lp_rows = d.lp_scratch + (size_t) row * bk::kLogprobStride;
            } else {
                // Every block has the same B - 1 mask ids after its anchor, including the last pass's first block.
                bk::row_logprobs(sh.hraw + (size_t) row * Vr_ld, b.drafts, (int) V, d.tok + 1, dg.top_k, d.lp,
                                 d.lp_scratch, s, Vr_ld);
            }
            bk::candidate_path(lp_rows, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                               ds.anchor, b.drafts, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
            cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) b.drafts * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) b.drafts * 4, cudaMemcpyDeviceToHost, s);
        }
    }
    if (tree) cudaMemcpyAsync(first.ds_->tree_h, first.ds_->tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
    cudaEventRecord(sh.draft_done, s);
    // each session's draft_end syncs its own stream: it waits for the passes
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a].slot]->stream_, sh.draft_done, 0);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    for (const Block& b : act) {
        DraftState& ds = *ss[b.slot]->ds_;
        ds.pending = b.drafts;
        ds.tree_ready = tree;
    }
    return {};
}

// The drafter's context of a batch window, inside its graph: every row's tap sum normed and through each drafter layer's k
// and v products once, then the keys and values prepared into each segment's session's rings in one launch a layer, a
// segment's cells from its first row's position on the card (the window's staged positions). A product's row does not
// depend on the rows beside it and the launch is bitwise one a segment, so each ring holds what its session's own commit of
// the segment writes. The rows' positions [R][3] were staged by batch_stage; batch_take notes each ring's new end.
void Session::batch_commit(const model::BatchView& v, float* dacc_o, void* dact_o, float* dk_o, float* dv_o, int32_t* cpos_o,
                           const int32_t* io_o, const wg::Workspace* ws_o) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    DraftScratch& d = sh_->draft;
    float* dacc = dacc_o ? dacc_o : d.dacc;
    void* dact = dact_o ? dact_o : d.dact;
    float* dk = dk_o ? dk_o : d.dk;
    float* dv = dv_o ? dv_o : d.dv;
    int32_t* cpos = cpos_o ? cpos_o : d.cpos;
    const int32_t* io = io_o ? io_o : x_->io;
    const wg::Workspace& ws = ws_o ? *ws_o : sh_->ws;
    const cudaStream_t s = v.stream;
    const int R = v.w.rows, E = g_.n_embd;
    const Geometry& dg_geo = m_.tp_draft() ? m_.rank_geo() : g_;
    const spec::dflash2::Shape sh = draft_shape(dg_geo);
    if (m_.tp_draft()) {
        TpShared& tp = *sh_->tp;
        DraftScratch& d1 = tp.sh->draft;
        std::memcpy(ds_->tp_cpos_h, ds_->cpos_h, (size_t) R * 3 * 4);
        run_tp_direct(m_.device_of(0), m_.device_of(1), [&](int r) {
            if (r == 1) {
                cudaMemcpyAsync(d1.cpos, ds_->tp_cpos_h, (size_t) R * 3 * 4, cudaMemcpyHostToDevice, tp.stream);
                tp_bcast_f32(nullptr, d1.dacc, R * E, tp.sync[1], tp.stream);
                wg::norm_pack(d1.dacc, w.tp_hidden_norm, dg.eps, E, R, d1.dact, nullptr, tp.stream);
                DraftOps ops1{w, dg_geo, d1.dact, nullptr, tp.sh->ws, tp.stream, nullptr, &w.tp_layers, nullptr};
                kernels::PrepSegs ps1{};
                ps1.n = v.n;
                for (int i = 0; i < v.n; ++i) {
                    ps1.row0[i] = v.w.segs[(size_t) i].row0;
                    ps1.cell0[i] = tp.sh->io + tp.sh->R + ps1.row0[i];
                }
                ps1.row0[v.n] = R;
                for (int l = 0; l < dg.layers; ++l) {
                    ops1.kv(l, d1.dact, d1.dk, d1.dv, R);
                    for (int i = 0; i < v.n; ++i) {
                        DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
                        ps1.kc[i] = ds.tp_dk[(size_t) l];
                        ps1.vc[i] = ds.tp_dv[(size_t) l];
                    }
                    kernels::attn_qk_prepare_segs(nullptr, d1.dk, d1.dv, nullptr, ops1.layer(l).k_norm, sh.eps, sh.rope, d1.cpos, 0,
                                                  sh.n_kv, nullptr, ps1, tp.stream, sh.head_dim, false, ds_->cells);
                }
            } else {
                tp_bcast_f32(dacc, nullptr, R * E, tp.sync[0], s);
                wg::norm_pack(dacc, w.hidden_norm, dg.eps, E, R, dact, nullptr, s);
                DraftOps ops{w, dg_geo, dact, nullptr, ws, s};
                kernels::PrepSegs ps{};
                ps.n = v.n;
                for (int i = 0; i < v.n; ++i) {
                    ps.row0[i] = v.w.segs[(size_t) i].row0;
                    ps.cell0[i] = io + x_->R + ps.row0[i];
                }
                ps.row0[v.n] = R;
                for (int l = 0; l < dg.layers; ++l) {
                    ops.kv(l, dact, dk, dv, R);
                    for (int i = 0; i < v.n; ++i) {
                        DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
                        ps.kc[i] = ds.dk[(size_t) l];
                        ps.vc[i] = ds.dv[(size_t) l];
                    }
                    kernels::attn_qk_prepare_segs(nullptr, dk, dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, cpos, 0, sh.n_kv, nullptr, ps, s,
                                                  sh.head_dim, false, ds_->cells);
                }
            }
        });
        return;
    }
    wg::norm_pack(dacc, w.hidden_norm, dg.eps, E, R, dact, nullptr, s);
    DraftOps ops{w, dg_geo, dact, nullptr, ws, s};
    kernels::PrepSegs ps{};
    ps.n = v.n;
    for (int i = 0; i < v.n; ++i) {
        ps.row0[i] = v.w.segs[(size_t) i].row0;
        ps.cell0[i] = io + x_->R + ps.row0[i];   // the segment's first position (stage)
    }
    ps.row0[v.n] = R;
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, dact, dk, dv, R);
        for (int i = 0; i < v.n; ++i) {
            DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, dk, dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace basalt::models::museglimmer
