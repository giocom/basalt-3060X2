// src/models/museglimmer/tp_forward.cpp - 2-GPU Tensor-Parallel (TP=2) decode graphs and prompt execution.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/adapter/apply.hpp"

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
        if (copy_stream[r]) cudaStreamSynchronize(copy_stream[r]);
        if (copy_stream[r]) cudaStreamDestroy(copy_stream[r]);
        if (prompt_ready[r]) cudaEventDestroy(prompt_ready[r]);
        if (prompt_copied[r]) cudaEventDestroy(prompt_copied[r]);
        if (rs_compute_done[r]) cudaEventDestroy(rs_compute_done[r]);
        if (rs_copy_done[r]) cudaEventDestroy(rs_copy_done[r]);
        if (ag_ready[r]) cudaEventDestroy(ag_ready[r]);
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
        if (!sh->init(m, rows, Shared::Role::Later, err, /*tp_rank=*/1) || !sh->prompt.init(m, err, /*tp_rank=*/1)) {
            err = "CUDA" + std::to_string(devs[1]) + ": " + err;
            return false;
        }
    }

    const int max_ar_elems = rows * E;
    const int64_t host_logits_elems = (link == TpLink::Host) ? (int64_t) rows * m.tp_vr1() : 0;
    if (!tp_sync_alloc(sync, devs[0], devs[1], max_ar_elems, host_logits_elems, link, err)) return false;

    const size_t prompt_bytes = (size_t) kChunk * (size_t) E * sizeof(float);
    const size_t half_bf16 = ((size_t) (kChunk / 2) * (size_t) E * sizeof(uint16_t) + 255u) & ~size_t(255u);
    const size_t need_pool = std::max(prompt_bytes, 4u * half_bf16);
    PromptPath* ppaths[2] = {&sh0.prompt, &sh->prompt};
    bf16_disjoint_ok = (link == TpLink::P2P);
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[r]);
        bool mem_ok = true;
        uint8_t* pool_base = nullptr;
        if (ppaths[r]->attn_pool_bytes() >= need_pool && ppaths[r]->attn_pool_f32() != nullptr) {
            pool_base = reinterpret_cast<uint8_t*>(ppaths[r]->attn_pool_f32());
            prompt_recv_owned[r] = false;
        } else {
            mem_ok = cudaMalloc(&pool_base, need_pool) == cudaSuccess;
            prompt_recv_owned[r] = mem_ok;
            bf16_disjoint_ok = false;
        }
        if (mem_ok) {
            prompt_recv[r] = reinterpret_cast<float*>(pool_base);
            if (!prompt_recv_owned[r] && ppaths[r]->qp_bytes() >= half_bf16 &&
                ppaths[r]->att_bytes() >= half_bf16) {
                // rs_recv & ag_recv never overlap in time (separated by prompt_ready barrier): both live in qp_ (16 MiB).
                // send lives in att_ (16 MiB) for both O_proj (post-quantize) and FFN_down, leaving qg_ (34 MiB) 100% free!
                uint16_t* qp_h = reinterpret_cast<uint16_t*>(ppaths[r]->attn_pool_f32());
                uint16_t* att_h = reinterpret_cast<uint16_t*>(ppaths[r]->att_rows());
                bf16_rs_recv[r] = qp_h;
                bf16_ag_recv[r] = qp_h;
                bf16_send_o[r] = att_h;
                bf16_send_ffn[r] = att_h;
            } else {
                bf16_disjoint_ok = false;
                bf16_rs_recv[r] = reinterpret_cast<uint16_t*>(pool_base);
                bf16_ag_recv[r] = reinterpret_cast<uint16_t*>(pool_base + half_bf16);
                bf16_send_o[r] = reinterpret_cast<uint16_t*>(pool_base + 2u * half_bf16);
                bf16_send_ffn[r] = bf16_send_o[r];
            }
        }
        if (!mem_ok ||
            cudaStreamCreateWithFlags(&copy_stream[r], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&prompt_ready[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&prompt_copied[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&rs_compute_done[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&rs_copy_done[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ag_ready[r], cudaEventDisableTiming) != cudaSuccess) {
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
    batch.set_cap(model::BatchShared::graph_cap(m.sessions()));
    return true;
}

void TpShared::refresh_prompt_ptrs(PromptPath& p0, PromptPath& p1) {
    const int E = p0.model_embd();
    const size_t half_bf16 = ((size_t) (kChunk / 2) * (size_t) E * sizeof(uint16_t) + 255u) & ~size_t(255u);
    PromptPath* ppaths[2] = {&p0, &p1};
    for (int r = 0; r < 2; ++r) {
        if (!prompt_recv_owned[r] && ppaths[r]->attn_pool_f32() != nullptr) {
            uint8_t* pool_base = reinterpret_cast<uint8_t*>(ppaths[r]->attn_pool_f32());
            prompt_recv[r] = reinterpret_cast<float*>(pool_base);
            if (bf16_disjoint_ok) {
                uint16_t* qp_h = reinterpret_cast<uint16_t*>(pool_base);
                uint16_t* att_h = reinterpret_cast<uint16_t*>(ppaths[r]->att_rows());
                bf16_rs_recv[r] = qp_h;
                bf16_ag_recv[r] = qp_h;
                bf16_send_o[r] = att_h;
                bf16_send_ffn[r] = att_h;
            } else {
                bf16_rs_recv[r] = reinterpret_cast<uint16_t*>(pool_base);
                bf16_ag_recv[r] = reinterpret_cast<uint16_t*>(pool_base + half_bf16);
                bf16_send_o[r] = reinterpret_cast<uint16_t*>(pool_base + 2u * half_bf16);
                bf16_send_ffn[r] = bf16_send_o[r];
            }
        }
    }
}

void TpShared::prompt_allreduce(int rank, float* inout, int rows, int E, cudaStream_t st) {
    const int peer = rank ^ 1;
    const int64_t n_elems = (int64_t) rows * E;

    // Fast FP16 half-bandwidth P2P All-Reduce (slices of <= kChunk/2 rows; 2x faster than FP32 P2P with zero extra VRAM)
    if (link == TpLink::P2P && (E & 3) == 0 && bf16_send_o[rank] && bf16_rs_recv[peer]) {
        const int slice = kChunk / 2;
        for (int r0 = 0; r0 < rows; r0 += slice) {
            const int nr = std::min(slice, rows - r0);
            const int64_t ne = (int64_t) nr * E;
            float* ptr = inout + (size_t) r0 * E;
            tp_pack_f16(ptr, bf16_send_o[rank], ne, st);
            cudaEventRecord(prompt_copied[rank], st);
            bar.arrive_and_wait(rank);
            cudaStreamWaitEvent(st, prompt_copied[peer], 0);
            cudaMemcpyPeerAsync(bf16_rs_recv[peer], devs[peer], bf16_send_o[rank], devs[rank],
                                (size_t) ne * sizeof(uint16_t), st);
            cudaEventRecord(prompt_ready[rank], st);
            bar.arrive_and_wait(rank);
            cudaStreamWaitEvent(st, prompt_ready[peer], 0);
            tp_add_f16_to_f32(ptr, bf16_rs_recv[rank], ne, st);
        }
        return;
    }

    const size_t bytes = (size_t) n_elems * sizeof(float);
    cudaEventRecord(prompt_copied[rank], st);
    bar.arrive_and_wait(rank);
    cudaStreamWaitEvent(st, prompt_copied[peer], 0);

    if (link == TpLink::P2P) {
        cudaMemcpyPeerAsync(prompt_recv[peer], devs[peer], inout, devs[rank], bytes, st);
    } else {
        cudaMemcpyAsync(host_prompt[rank], inout, bytes, cudaMemcpyDeviceToHost, st);
    }
    cudaEventRecord(prompt_ready[rank], st);
    bar.arrive_and_wait(rank);

    cudaStreamWaitEvent(st, prompt_ready[peer], 0);
    if (link == TpLink::Host) {
        cudaMemcpyAsync(prompt_recv[rank], host_prompt[peer], bytes, cudaMemcpyHostToDevice, st);
    }
    tp_add_f32(inout, prompt_recv[rank], n_elems, st);
}

void TpShared::prompt_pipelined_ar(int rank, float* inout, int rows, int E, cudaStream_t st, bool use_att_send,
                                   const std::function<void(int r0, int nr)>& produce,
                                   const std::function<void(int offB, int rowsB)>& overlap_ag) {
    if (!produce || link != TpLink::P2P || rows < 512) {
        if (produce) produce(0, rows);
        prompt_allreduce(rank, inout, rows, E, st);
        if (overlap_ag) overlap_ag(0, rows);
        return;
    }
    const int peer = rank ^ 1;
    const int r_mid = (rows / 2) & ~3;   // multiple of 4 for INT8 IMMA alignment, <= kChunk/2 (1024)
    const int r0_n = r_mid;
    const int r1_n = rows - r_mid;
    // Half A is what this rank sends to peer; Half B is what this rank owns & sums locally
    const int offA = (rank == 0) ? r_mid : 0;
    const int rowsA = (rank == 0) ? r1_n : r0_n;
    const int offB = (rank == 0) ? 0 : r_mid;
    const int rowsB = (rank == 0) ? r0_n : r1_n;
    uint16_t* my_send = use_att_send ? bf16_send_ffn[rank] : bf16_send_o[rank];

    // 1. Signal that this rank's qp_ (bf16_rs_recv[rank]) is dead & safe for peer to overwrite
    cudaEventRecord(prompt_copied[rank], st);
    bar.arrive_and_wait(rank);

    // 2. Compute Half A -> pack FP16 (13.6 MB, 10-bit mantissa) -> launch RS on dedicated copy_stream
    produce(offA, rowsA);
    tp_pack_f16(inout + (size_t) offA * E, my_send, (int64_t) rowsA * E, st);
    cudaEventRecord(rs_compute_done[rank], st);
    cudaStreamWaitEvent(copy_stream[rank], rs_compute_done[rank], 0);
    cudaStreamWaitEvent(copy_stream[rank], prompt_copied[peer], 0);
    cudaMemcpyPeerAsync(bf16_rs_recv[peer], devs[peer], my_send, devs[rank],
                        (size_t) rowsA * (size_t) E * sizeof(uint16_t), copy_stream[rank]);
    cudaEventRecord(rs_copy_done[rank], copy_stream[rank]);

    // 3. Overlap Half B compute while copy_stream transfers Half A FP16 over PCIe!
    produce(offB, rowsB);
    bar.arrive_and_wait(rank);

    // 4. Wait for peer's Half B FP16 partial + our RS send completion -> FP32 sum + FP16 pack into my_send
    cudaStreamWaitEvent(st, rs_copy_done[peer], 0);
    cudaStreamWaitEvent(st, rs_copy_done[rank], 0);
    tp_add_f16_pack_f16(inout + (size_t) offB * E, bf16_rs_recv[rank], my_send, (int64_t) rowsB * E, st);

    // 5. Launch FP16 All-Gather (13.6 MB) on dedicated copy_stream AND overlap Half B next-stage compute on `st`!
    cudaEventRecord(prompt_ready[rank], st);
    bar.arrive_and_wait(rank);
    cudaStreamWaitEvent(copy_stream[rank], prompt_ready[rank], 0);
    cudaStreamWaitEvent(copy_stream[rank], prompt_ready[peer], 0);
    cudaMemcpyPeerAsync(bf16_ag_recv[peer], devs[peer], my_send, devs[rank],
                        (size_t) rowsB * (size_t) E * sizeof(uint16_t), copy_stream[rank]);
    cudaEventRecord(ag_ready[rank], copy_stream[rank]);

    if (overlap_ag) overlap_ag(offB, rowsB);
    bar.arrive_and_wait(rank);

    // 6. Wait for peer's FP16 All-Gather (and our own AG send to free my_send) -> unpack Half A to FP32
    cudaStreamWaitEvent(st, ag_ready[peer], 0);
    cudaStreamWaitEvent(st, ag_ready[rank], 0);
    tp_unpack_f16_to_f32(bf16_ag_recv[rank], inout + (size_t) offA * E, (int64_t) rowsA * E, st);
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

void Session::tp_layers(int rank, Shared& x, int rows, cudaStream_t st, bool tree) {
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
        if (w.stq_qgkv.blob) stq_dense_gemm(dense_of(w.stq_qgkv), x.act, true, x.qg, QG, rows, x.stq, st);
        else product(x, w.qgkv, x.qg, QG, rows, x.act, st);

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
        a.max_keys = s.window > 0 ? s.window : m_.context();
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        if (w.stq_o.blob) {
            a.stq_suh = w.stq_o.suh();
            a.stq_hi = x.stq.act_hi;
            a.stq_inv = x.stq.act_inv;
            a.stq_r0 = 0;
            a.stq_T = rows;
        }
        attn_rows(a, qd, rows, st);

        // 3+4. Local O projection -> fused P2P All-Reduce + post_attn norm + residual + ffn_norm (1 kernel, 0 DRAM round-trip!)
        if (w.stq_o.blob) stq_dense_gemm_prepped(dense_of(w.stq_o), x.tmp, E, rows, x.stq, st);
        else product(x, w.o, x.tmp, E, rows, x.act, st);
        const bool use_fused = (rows <= 16 && E <= 8192);
        if (use_fused) {
            tp_allreduce_norm(x.tmp, x.x, w.post_attn, rg.post_eps, w.ffn_norm, rg.rms_eps,
                              x.act, nullptr, rows, E, sy, st);
        } else {
            tp_allreduce_f32(x.tmp, x.tmp, rows * E, sy, st);
            add_norm_pack(x.x, x.tmp, w.post_attn, rg.post_eps, w.ffn_norm, rg.rms_eps, x.act, rows, E, st);
        }

        // 5+6. Local SwiGLU (half FFN) + local Down -> fused P2P All-Reduce + post_ffw norm + residual + next norm
        if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_dense_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x.act, true, x.mlp, E, rows,
                          x.stq, st);
        } else {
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
        }
        const bool has_next = (l + 1 < rg.n_layers);
        const bool steer = touched(l, At::Stream);
        if (steer) {
            if (use_fused) {
                tp_allreduce_norm(x.mlp, x.x, w.post_ffw, rg.post_eps, nullptr, 0.0f, nullptr, nullptr, rows, E, sy, st);
            } else {
                tp_allreduce_f32(x.mlp, x.mlp, rows * E, sy, st);
                FfnEnd fe;
                fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
                ffn_end(fe, rows, E, st);
            }
            const adapter::Step on{place_of(l, At::Stream), x.x, E};
            adapter::window(*m_.adapters(), m_.device_of(rank), {&on, 1}, x.x, adapter::Num::F32, adapter::Num::F32,
                            rows, x.io + 2 * x.R, x.ad_z, st);
            if (has_next) {
                wg::norm_pack(x.x, m_.layer(l + 1, rank).attn_norm, rg.rms_eps, E, rows, x.act, nullptr, st);
            } else {
                wg::norm_pack(x.x, m_.output_norm(rank), rg.rms_eps, E, rows, x.act, x.xn, st);
            }
        } else if (use_fused) {
            tp_allreduce_norm(x.mlp, x.x, w.post_ffw, rg.post_eps,
                              has_next ? m_.layer(l + 1, rank).attn_norm : m_.output_norm(rank), rg.rms_eps,
                              has_next ? x.act : nullptr, has_next ? nullptr : x.xn,
                              rows, E, sy, st);
        } else {
            tp_allreduce_f32(x.mlp, x.mlp, rows * E, sy, st);
            FfnEnd fe;
            fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
            if (has_next) {
                fe.next_w = m_.layer(l + 1, rank).attn_norm, fe.act = x.act;
            } else {
                fe.next_w = m_.output_norm(rank), fe.xn = x.xn;
            }
            ffn_end(fe, rows, E, st);
        }

        // 7. DFlash-2 taps directly on Rank 0 (zero P2P copies!)
        if (rank == 0) {
            for (int j = 0; j < kTaps; ++j)
                if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);
        }
    }
}

void Session::tp_rank_body(int rank, int rows, int head, float* logits, bool tree) {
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

    tp_layers(rank, x, rows, st, tree);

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

bool Session::tp_window(int rows, int head, float* logits, uint64_t shape, bool tree, std::string& err) {
    TpShared& tp = *sh_->tp;
    if (tp_sync_timed_out(tp.sync[0]) || tp_sync_timed_out(tp.sync[1])) {
        std::string rerr;
        tp_graphs_.clear();
        tp.batch.clear();
        drop_draft_graphs();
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
        const size_t io_n = (size_t) (g_.adapter_rank > 0 ? 3 : 2) * (size_t) x_->R;
        int32_t* dst_h = tp_io_h_ + (size_t) slot * 3 * kBatchRows;
        std::memcpy(dst_h, staged_h_, io_n * 4);
        cudaMemcpyAsync(tp.sh->io, dst_h, io_n * 4, cudaMemcpyHostToDevice, tp.stream);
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
        key = {(uint64_t) adapted_, (uint64_t) m_.context(), (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = tp.batch.find(key);
    } else {
        gs = tp_graphs_.find(shape);
    }

    if (!gs) {
        if (view_) tp.batch.make_room();
        else tp_graphs_.make_room();
        std::vector<core::CapturedGraph> fresh(2);
        for (int r = 1; r >= 0; --r) {
            const core::OnDevice on(m_.device_of(r));
            const cudaStream_t st = r == 1 ? tp.stream : stream_;
            if (!fresh[(size_t) r].begin(st, err)) return false;
            tp_rank_body(r, rows, head, logits, tree);
            if (!fresh[(size_t) r].end(st, err)) return false;
        }
        if (view_) gs = &tp.batch.insert(std::move(key), std::move(fresh));
        else gs = &tp_graphs_.insert(shape, std::move(fresh));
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

void Session::tp_prompt(const int32_t* tokens, const float* rows_in, int n, int64_t pos0,
                        std::span<const PromptPath::PictureRows> pics) {
    TpShared& tp = *sh_->tp;
    PromptPath& p0 = sh_->prompt;
    PromptPath& p1 = tp.sh->prompt;
    tp.refresh_prompt_ptrs(p0, p1);
    const int E = g_.n_embd;

    // Step 1: Rank 0 embeds tokens (or picture rows), overlays inline picture embeddings, and copies x_rows + pos to Rank 1
    {
        const core::OnDevice on(m_.device_of(0));
        const int32_t* pos0_d = tokens ? p0.embed(tokens, n, pos0, stream_) : p0.embed_rows(rows_in, n, pos0, stream_);
        for (const PromptPath::PictureRows& p : pics)
            cudaMemcpyAsync(p0.x_rows() + (size_t) p.at * E, p.rows, (size_t) p.n * E * sizeof(float),
                            cudaMemcpyHostToDevice, stream_);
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
    auto ar_cb = [&](int rank, float* inout, int rows, int width, cudaStream_t st, bool use_att_send,
                     const std::function<void(int, int)>& produce,
                     const std::function<void(int, int)>& overlap_ag) {
        tp.prompt_pipelined_ar(rank, inout, rows, width, st, use_att_send, produce, overlap_ag);
    };

    tp.bar.reset_abort();
    std::thread t1([&] {
        try {
            const core::OnDevice on(tp.devs[1]);
            cudaStreamWaitEvent(tp.stream, tp.embed_done, 0);
            p1.forward_tp(1, n, pos0, p1.pos_rows(), tp_caches_, tp.stream, ar_cb, adapter_);
        } catch (...) {
            tp.bar.abort();
            e1 = std::current_exception();
        }
    });

    try {
        const core::OnDevice on(tp.devs[0]);
        p0.forward_tp(0, n, pos0, p0.pos_rows(), caches_, stream_, ar_cb, adapter_);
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
