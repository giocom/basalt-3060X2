// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * C);
    // The two projection outputs are dead during attention. Size their storage
    // for one pair of expanded key and value planes, shared by every layer.
    const size_t plane = std::max(C * E, ((size_t) stage_cells * kd + 1) / 2);
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    const size_t qg_at = (c.at + 255) & ~(size_t) 255;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    const size_t qg_bytes = c.at - qg_at;
    const size_t att_at = (c.at + 255) & ~(size_t) 255;
    att_ = c.take<float>(C * qd);
    const size_t att_bytes = c.at - att_at;
    const size_t attn_pool_bytes = c.at - qp_at;
    attn_pool_bytes_ = attn_pool_bytes;
    qp_bytes_ = qp_bytes;
    qg_bytes_ = qg_bytes;
    att_bytes_ = att_bytes;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    a4_pool_bytes_ = 0;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else {
        const size_t a4_at = (c.at + 255) & ~(size_t) 255;
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        a4_pool_bytes_ = c.at - a4_at;
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dacc_base_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    draft_pool_bytes_ = 0;
    if (use_draft) {
        const size_t draft_at = (c.at + 255) & ~(size_t) 255;
        wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(1);
        dacc_ = c.take<float>(C * E), dacc_base_ = dacc_, dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
        draft_pool_bytes_ = c.at - draft_at;
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (cpos_staged_) cudaEventDestroy(cpos_staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err, int tp_rank) {
    m_ = &m;
    tp_rank_ = tp_rank;
    const bool use_draft = m.has_drafter() && tp_rank != 1;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&cpos_staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter() && tp_rank_ != 1;
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    const Geometry& g = m_->rank_geo();
    Carve c;
    const int64_t cells = !m_->cut().split() && !m_->tp() && m_->kv_type() != KvType::F16 ? m_->context() : 0;
    layout(c, g, use_draft, has_stq, cells, mx8);
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, g, use_draft, has_stq, cells, mx8);
    if (zero_) cudaMemset(zero_, 0, sizeof(float));
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    embed_tokens(m, io_, rows, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

int32_t* PromptPath::pos_rows() const { return io_ + kChunk; }
int PromptPath::model_embd() const { return m_ ? m_->geo().n_embd : 0; }

const int32_t* PromptPath::embed(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    museglimmer::embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    return io_ + kChunk;
}

const int32_t* PromptPath::embed_rows(const float* rows_in, int rows, int64_t pos0, cudaStream_t st) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(rows, pos0, st);
    cudaMemcpyAsync(x_, rows_in, (size_t) rows * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // rows_in may be pageable
    return pos;
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    bool last_is_tap = false;
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] == g.n_layers - 1) last_is_tap = true;
    const bool skip_last_tail = m.flags().prompt_skip && (l1 == g.n_layers) && (g.n_layers > 1) && !last_is_tap;
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (skip_last_tail && l == g.n_layers - 1) {
            // PromptPath produces no logits (head_rows_=0) and DFlash-2 taps stop before the last layer:
            // only K/V projections and KV-cache writes are observable; skip global attn, O, FFN, and cvec.
            if (mx8) {
                mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
                mx::Product mp = one(w.qgkv, mxa_);
                mp.dst = qg_, mp.ld_dst = QG;
                mx::run(mp, st);
            } else if (w.stq_qgkv.blob) {
                stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
            } else {
                fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
            }
            Prep p;
            p.q = nullptr, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldk = p.ldv = QG, p.pos = pos;
            p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
            p.q_out = nullptr;
            p.kv.c[0] = caches[(size_t) l];
            attn_prep(p, rows, st);
            if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        if (a.kv_type != KvType::F16 && !m.cut().split() && rows >= 128 && pos0 + rows >= 4096) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
        }
        attn_prompt(a, rows, st);
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = tmp_, p.ld_dst = E;
            mx::run(p, st);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (mx8 || m.layer(l + 1).stq_qgkv.blob != nullptr);
        const bool steer = m.cvec().covers(l);
        if (next_stq && !steer) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (steer) {
            m.cvec().apply(x_, l, rows, E, st);
            if (next_stq) bk::rms_norm_rows(x_, m.layer(l + 1).attn_norm, tmp_, rows, E, g.rms_eps, st);
        }
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

void PromptPath::forward_tp(int rank, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                            cudaStream_t st,
                            const std::function<void(int, float*, int, int, cudaStream_t, bool,
                                                     const std::function<void(int, int)>&,
                                                     const std::function<void(int, int)>&)>& allreduce) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& rg = m.rank_geo();
    const int E = rg.n_embd;
    const int64_t qd = (int64_t) rg.n_head * rg.hd, kd = (int64_t) rg.n_kv * rg.hd, QG = 2 * qd + 2 * kd, F = rg.n_ff;
    bk::PdlScope pdl(false, true);

    // [sm_86 TP=2 fast path]: direct INT8 activations (zero NVFP4 round-trips), 1x weight dequant (Sm86BlasCtx cache),
    // BF16 Reduce-Scatter + BF16 All-Gather fully overlapped with gate Half B & next.qgkv Half B!
    const int r_mid = (rows / 2) & ~3;
    const int offA = (rank == 0) ? r_mid : 0;
    const int rowsA = (rank == 0) ? (rows - r_mid) : r_mid;
    const int offB = (rank == 0) ? 0 : r_mid;
    const int rowsB = (rank == 0) ? r_mid : (rows - r_mid);
    const size_t half_bf16 = ((size_t) (kChunk / 2) * (size_t) E * sizeof(uint16_t) + 255u) & ~size_t(255u);
    bool last_is_tap = false;
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] == rg.n_layers - 1) last_is_tap = true;
    const bool skip_last_tail = m.flags().prompt_skip && (rg.n_layers > 1) && !last_is_tap;
    const bool can_slice_kv_i8 =
        skip_last_tail && (2 * kd >= 256) && ((2 * kd) & 127) == 0 && ((2 * qd) & 127) == 0 && E >= 256 && E <= 8192;

    if (m.pack().has_stq) {
        const StqPromptMode smode = stq_prompt_mode();
        const bool stq_pipelined_blas =
            (smode == StqPromptMode::Fp16Blas || smode == StqPromptMode::Int8) && m.tp_link() == TpLink::P2P &&
            rows >= 512 && rowsA >= 128 && rowsB >= 128 &&
            qp_bytes_ >= half_bf16 && att_bytes_ >= half_bf16 &&
            qg_bytes_ >= (size_t) rows * (size_t) F &&
            (size_t) std::max(rowsA, rowsB) * (size_t) F <= (size_t) kChunk * (size_t) E;
        if (stq_pipelined_blas) {
            const bool use_f16b = (smode == StqPromptMode::Fp16Blas);
            uint16_t* const f16_down = stq_.hi_down;
            int8_t* const i8_down = reinterpret_cast<int8_t*>(qg_);
            float* const i8_down_sc = gsd_;
            const auto run_qgkv = [&](int l, int r0, int nr, bool kv_only) {
                const LayerWeights& wl = m.layer(l, rank);
                stq_rms_norm_f32(x_ + (size_t) r0 * E, wl.attn_norm, rg.rms_eps, nr, E, tmp_ + (size_t) r0 * E, st);
                if (kv_only) {
                    StqDenseMat kv = dense_of(wl.stq_qgkv);
                    kv.trellis += (size_t) (2 * qd / 32) * (size_t) (E / 16) * 4u * (size_t) kv.rate_n;
                    kv.svh += 2 * qd;
                    kv.rows = 2 * kd;
                    stq_prompt_gemm(kv, tmp_ + (size_t) r0 * E, false, qg_ + (size_t) r0 * (2 * kd), 2 * kd, nr, stq_, st);
                } else {
                    stq_prompt_gemm(dense_of(wl.stq_qgkv), tmp_ + (size_t) r0 * E, false, qg_ + (size_t) r0 * QG, QG, nr, stq_, st);
                }
            };
            run_qgkv(0, 0, rows, false);
            for (int l = 0; l < rg.n_layers; ++l) {
                const LayerWeights& w = m.layer(l, rank);
                const LayerShape& s = w.sh;
                if (skip_last_tail && l == rg.n_layers - 1) {
                    Prep p;
                    p.q = nullptr, p.k = qg_, p.v = qg_ + kd, p.ldk = p.ldv = 2 * kd, p.pos = pos;
                    p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
                    p.kv_type = m.layer_kv_type(l);
                    p.q_out = nullptr;
                    p.kv.c[0] = caches[(size_t) l];
                    attn_prep(p, rows, st);
                    break;
                }
                Prep p;
                p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
                p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
                p.kv_type = m.layer_kv_type(l);
                p.q_out = qp_;
                p.kv.c[0] = caches[(size_t) l];
                attn_prep(p, rows, st);

                AttnPrompt a;
                a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l);
                a.kv = caches[(size_t) l];
                a.out = att_;
                attn_prompt(a, rows, st);

                // Copy att_ -> qg_ so bf16_send_o (att_) cannot clobber Half B O_proj input
                cudaMemcpyAsync(qg_, att_, (size_t) rows * (size_t) qd * sizeof(float), cudaMemcpyDeviceToDevice, st);

                // O_proj pipelined AR: RS hidden behind O_proj Half B (cached w.stq_o!), AG hidden behind add_norm + gate Half B!
                allreduce(
                    rank, tmp_, rows, E, st, /*use_att_send=*/false,
                    [&](int r0, int nr) {
                        stq_prompt_gemm(dense_of(w.stq_o), qg_ + (size_t) r0 * qd, false, tmp_ + (size_t) r0 * E, E, nr, stq_, st);
                    },
                    [&](int ob, int nb) {
                        add_norm(x_ + (size_t) ob * E, tmp_ + (size_t) ob * E, w.post_attn, rg.post_eps, nb, E, st);
                        const bool ok = use_f16b
                            ? stq_prompt_f16b_gate_silu(dense_of(w.stq_gate), x_ + (size_t) ob * E, w.ffn_norm, rg.rms_eps, mlp_, nb, st)
                            : stq_prompt_i8_gate_silu(dense_of(w.stq_gate), x_ + (size_t) ob * E, w.ffn_norm, rg.rms_eps, mlp_, nb, st);
                        if (!ok) throw std::runtime_error("museglimmer prompt: stq gate Half B failed");
                    });

                // Half A post-attn + gate (hits cached w.stq_gate -> 0 re-dequant!); silu(gate_A) -> tmp_
                add_norm(x_ + (size_t) offA * E, tmp_ + (size_t) offA * E, w.post_attn, rg.post_eps, rowsA, E, st);
                {
                    const bool ok = use_f16b
                        ? stq_prompt_f16b_gate_silu(dense_of(w.stq_gate), x_ + (size_t) offA * E, w.ffn_norm, rg.rms_eps, tmp_, rowsA, st)
                        : stq_prompt_i8_gate_silu(dense_of(w.stq_gate), x_ + (size_t) offA * E, w.ffn_norm, rg.rms_eps, tmp_, rowsA, st);
                    if (!ok) throw std::runtime_error("museglimmer prompt: stq gate Half A failed");
                }

                // up * silu(gate) -> Hadamard + down_in (Half B caches w.stq_up -> Half A hits cache!)
                if (use_f16b) {
                    if (!stq_prompt_f16b_up_mul_down_in(dense_of(w.stq_up), x_ + (size_t) offB * E, w.ffn_norm, rg.rms_eps,
                                                        mlp_, w.stq_down.suh(), f16_down + (size_t) offB * F, i8_down_sc + offB,
                                                        rowsB, st) ||
                        !stq_prompt_f16b_up_mul_down_in(dense_of(w.stq_up), x_ + (size_t) offA * E, w.ffn_norm, rg.rms_eps,
                                                        tmp_, w.stq_down.suh(), f16_down + (size_t) offA * F, i8_down_sc + offA,
                                                        rowsA, st))
                        throw std::runtime_error("museglimmer prompt: stq f16b up*silu failed");
                } else {
                    if (!stq_prompt_i8_up_mul_down_in(dense_of(w.stq_up), x_ + (size_t) offB * E, w.ffn_norm, rg.rms_eps,
                                                      mlp_, w.stq_down.suh(), i8_down + (size_t) offB * F, i8_down_sc + offB,
                                                      rowsB, stq_, st) ||
                        !stq_prompt_i8_up_mul_down_in(dense_of(w.stq_up), x_ + (size_t) offA * E, w.ffn_norm, rg.rms_eps,
                                                      tmp_, w.stq_down.suh(), i8_down + (size_t) offA * F, i8_down_sc + offA,
                                                      rowsA, stq_, st))
                        throw std::runtime_error("museglimmer prompt: stq i8 up*silu failed");
                }

                // FFN_down pipelined AR: RS hidden behind down Half B (cached w.stq_down!), AG hidden behind ffn_end + next.qgkv Half B!
                allreduce(
                    rank, mlp_, rows, E, st, /*use_att_send=*/true,
                    [&](int r0, int nr) {
                        const bool ok = use_f16b
                            ? stq_prompt_f16b_gemm_prepped(dense_of(w.stq_down), f16_down + (size_t) r0 * F, i8_down_sc + r0,
                                                           mlp_ + (size_t) r0 * E, E, nr, st)
                            : stq_prompt_i8_gemm_prequant(dense_of(w.stq_down), i8_down + (size_t) r0 * F, i8_down_sc + r0,
                                                          mlp_ + (size_t) r0 * E, E, nr, st);
                        if (!ok) throw std::runtime_error("museglimmer prompt: stq down failed");
                    },
                    [&](int ob, int nb) {
                        FfnEnd fe;
                        fe.x = x_ + (size_t) ob * E, fe.mlp = mlp_ + (size_t) ob * E;
                        fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
                        ffn_end(fe, nb, E, st);
                        if (m.cvec().covers(l)) m.cvec().apply(x_ + (size_t) ob * E, l, nb, E, st);
                        if (l + 1 < rg.n_layers) {
                            run_qgkv(l + 1, ob, nb, skip_last_tail && (l + 1 == rg.n_layers - 1));
                        }
                    });

                // Half A ffn_end + next.qgkv (hits cached wn.stq_qgkv -> 0 re-dequant!)
                {
                    FfnEnd fe;
                    fe.x = x_ + (size_t) offA * E, fe.mlp = mlp_ + (size_t) offA * E;
                    fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
                    ffn_end(fe, rowsA, E, st);
                    if (m.cvec().covers(l)) m.cvec().apply(x_ + (size_t) offA * E, l, rowsA, E, st);
                }
                if (l + 1 < rg.n_layers) {
                    run_qgkv(l + 1, offA, rowsA, skip_last_tail && (l + 1 == rg.n_layers - 1));
                }
                if (rank == 0) {
                    for (int j = 0; j < kTaps; ++j)
                        if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
                }
            }
            return;
        }
        // Single-pass full-chunk M=rows STQ path (FP16 override, non-P2P, or small chunks rows < 512):
        for (int l = 0; l < rg.n_layers; ++l) {
            const LayerWeights& w = m.layer(l, rank);
            const LayerShape& s = w.sh;
            stq_rms_norm_f32(x_, w.attn_norm, rg.rms_eps, rows, E, tmp_, st);
            if (skip_last_tail && l == rg.n_layers - 1) {
                StqDenseMat kv = dense_of(w.stq_qgkv);
                kv.trellis += (size_t) (2 * qd / 32) * (size_t) (E / 16) * 4u * (size_t) kv.rate_n;
                kv.svh += 2 * qd;
                kv.rows = 2 * kd;
                stq_prompt_gemm(kv, tmp_, false, qg_, 2 * kd, rows, stq_, st);
                Prep p;
                p.q = nullptr;
                p.k = qg_;
                p.v = qg_ + kd;
                p.ldk = p.ldv = 2 * kd;
                p.pos = pos;
                p.q_scale = rg.q_scale / std::sqrt((float) rg.hd);
                p.rope = w.rope;
                p.eps = rg.rms_eps;
                p.sh = s;
                p.kv_type = m.layer_kv_type(l);
                p.q_out = nullptr;
                p.kv.c[0] = caches[(size_t) l];
                attn_prep(p, rows, st);
                break;
            }
            stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
            Prep p;
            p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
            p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
            p.kv_type = m.layer_kv_type(l);
            p.q_out = qp_;
            p.kv.c[0] = caches[(size_t) l];
            attn_prep(p, rows, st);

            AttnPrompt a;
            a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l);
            a.kv = caches[(size_t) l];
            a.out = att_;
            attn_prompt(a, rows, st);

            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
            allreduce(rank, tmp_, rows, E, st, /*use_att_send=*/false, nullptr, nullptr);
            add_norm(x_, tmp_, w.post_attn, rg.post_eps, rows, E, st);

            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down),
                                x_, w.ffn_norm, rg.rms_eps, mlp_, E, rows, stq_, st);
            allreduce(rank, mlp_, rows, E, st, /*use_att_send=*/true, nullptr, nullptr);

            FfnEnd fe;
            fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
            ffn_end(fe, rows, E, st);
            if (m.cvec().covers(l)) m.cvec().apply(x_, l, rows, E, st);
            if (rank == 0) {
                for (int j = 0; j < kTaps; ++j)
                    if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
            }
        }
        return;
    }

    const bool use_fast_i8 =
        fp4d::sm86_i8_active() && m.tp_link() == TpLink::P2P &&
        rows >= 512 && rowsA >= 128 && rowsB >= 128 &&
        E <= 8192 && qd <= 8192 &&
        a4_pool_bytes_ >= (size_t) ((rows + 3) & ~3) * (size_t) std::max<int64_t>(E, qd) &&
        qp_bytes_ >= half_bf16 && att_bytes_ >= half_bf16 &&
        qg_bytes_ >= (size_t) ((rows + 3) & ~3) * (size_t) F &&
        (size_t) std::max(rowsA, rowsB) * (size_t) F <= (size_t) kChunk * (size_t) E;

    if (use_fast_i8) {
        int8_t* const i8_in = reinterpret_cast<int8_t*>(a4_);
        float* const i8_in_sc = gs_;
        int8_t* const i8_down = reinterpret_cast<int8_t*>(qg_);   // alive only during up -> down (dead before next QKV)
        float* const i8_down_sc = gsd_;

        // Layer 0 QKV (computed once before loop; subsequent layers' QKV Half B overlaps previous FFN_down All-Gather!)
        {
            const LayerWeights& w0 = m.layer(0, rank);
            fp4d::rms_norm_quantize_i8(x_, w0.attn_norm, rg.rms_eps, rows, E, i8_in, i8_in_sc, st);
            if (!fp4d::product_i8_act(w0.qgkv.w, w0.qgkv.scale, QG, E, i8_in, i8_in_sc, rows, qg_, QG, st)) {
                fp4d::rms_norm_quantize(x_, w0.attn_norm, rg.rms_eps, rows, E, a4_, gs_, nullptr, st);
                fp4d::product(w0.qgkv.w, w0.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
            }
        }

        for (int l = 0; l < rg.n_layers; ++l) {
            const LayerWeights& w = m.layer(l, rank);
            const LayerShape& s = w.sh;
            if (skip_last_tail && l == rg.n_layers - 1) {
                // PromptPath produces no logits and DFlash-2 taps stop at layer 49:
                // only K/V cache writes on the last (global) layer are observable.
                Prep p;
                p.q = nullptr;
                p.k = can_slice_kv_i8 ? qg_ : (qg_ + 2 * qd);
                p.v = can_slice_kv_i8 ? (qg_ + kd) : (qg_ + 2 * qd + kd);
                p.ldk = p.ldv = can_slice_kv_i8 ? (2 * kd) : QG;
                p.pos = pos;
                p.q_scale = rg.q_scale / std::sqrt((float) rg.hd);
                p.rope = w.rope;
                p.eps = rg.rms_eps;
                p.sh = s;
                p.kv_type = m.layer_kv_type(l);
                p.q_out = nullptr;
                p.kv.c[0] = caches[(size_t) l];
                attn_prep(p, rows, st);
                break;
            }
            Prep p;
            p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
            p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
            p.kv_type = m.layer_kv_type(l);
            p.q_out = qp_;
            p.kv.c[0] = caches[(size_t) l];
            attn_prep(p, rows, st);
            AttnPrompt a;
            a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l);
            a.kv = caches[(size_t) l];
            a.out = att_;
            attn_prompt(a, rows, st);

            // Direct FP32 -> INT8 for O_proj (zero NVFP4 round-trip)
            fp4d::quantize_i8(att_, rows, qd, i8_in, i8_in_sc, st);

            // O_proj pipelined AR: RS(BF16) hidden behind O_proj Half B; AG(BF16) hidden behind add_norm+gate Half B!
            allreduce(
                rank, tmp_, rows, E, st, /*use_att_send=*/false,
                [&](int r0, int nr) {
                    if (!fp4d::product_i8_act(w.o.w, w.o.scale, E, qd, i8_in + (size_t) r0 * qd, i8_in_sc + r0,
                                              nr, tmp_ + (size_t) r0 * E, E, st)) {
                        throw std::runtime_error("museglimmer prompt: sm86 i8 O_proj failed");
                    }
                },
                [&](int ob, int nb) {
                    add_norm(x_ + (size_t) ob * E, tmp_ + (size_t) ob * E, w.post_attn, rg.post_eps, nb, E, st);
                    fp4d::rms_norm_quantize_i8(x_ + (size_t) ob * E, w.ffn_norm, rg.rms_eps, nb, E,
                                               i8_in + (size_t) ob * E, i8_in_sc + ob, st, w.in_gate_up);
                    // silu(gate_B) -> mlp_ (52 MiB, dead until FFN_down); caches dequantized w.gate for Half A!
                    if (!fp4d::product_i8_act_silu(w.gate.w, w.gate.scale, F, E, i8_in + (size_t) ob * E, i8_in_sc + ob,
                                                   nb, mlp_, F, st)) {
                        throw std::runtime_error("museglimmer prompt: sm86 i8 gate Half B failed");
                    }
                });

            // Half A post-attn + gate (hits cached w.gate in Sm86BlasCtx -> zero re-dequant!); silu(gate_A) -> tmp_
            add_norm(x_ + (size_t) offA * E, tmp_ + (size_t) offA * E, w.post_attn, rg.post_eps, rowsA, E, st);
            fp4d::rms_norm_quantize_i8(x_ + (size_t) offA * E, w.ffn_norm, rg.rms_eps, rowsA, E,
                                       i8_in + (size_t) offA * E, i8_in_sc + offA, st, w.in_gate_up);
            if (!fp4d::product_i8_act_silu(w.gate.w, w.gate.scale, F, E, i8_in + (size_t) offA * E, i8_in_sc + offA,
                                           rowsA, tmp_, F, st)) {
                throw std::runtime_error("museglimmer prompt: sm86 i8 gate Half A failed");
            }

            // FFN up * silu(gate) -> direct INT8 in qg_ (19.5 MiB <= 68 MiB); w.up dequantized once, cached for Half A!
            if (!fp4d::product_i8_act_mul_q_i8(w.up.w, w.up.scale, F, E, i8_in + (size_t) offB * E, i8_in_sc + offB,
                                               mlp_, F, rowsB, i8_down + (size_t) offB * F, i8_down_sc + offB, st, w.in_down) ||
                !fp4d::product_i8_act_mul_q_i8(w.up.w, w.up.scale, F, E, i8_in + (size_t) offA * E, i8_in_sc + offA,
                                               tmp_, F, rowsA, i8_down + (size_t) offA * F, i8_down_sc + offA, st, w.in_down)) {
                throw std::runtime_error("museglimmer prompt: sm86 i8 up*silu failed");
            }

            // FFN_down pipelined AR: RS(BF16) hidden behind down Half B; AG(BF16) hidden behind ffn_end+next.qgkv Half B!
            allreduce(
                rank, mlp_, rows, E, st, /*use_att_send=*/true,
                [&](int r0, int nr) {
                    if (!fp4d::product_i8_act(w.down.w, w.down.scale, E, F, i8_down + (size_t) r0 * F, i8_down_sc + r0,
                                              nr, mlp_ + (size_t) r0 * E, E, st)) {
                        throw std::runtime_error("museglimmer prompt: sm86 i8 FFN_down failed");
                    }
                },
                [&](int ob, int nb) {
                    FfnEnd fe;
                    fe.x = x_ + (size_t) ob * E, fe.mlp = mlp_ + (size_t) ob * E;
                    fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
                    ffn_end(fe, nb, E, st);
                    if (m.cvec().covers(l)) m.cvec().apply(x_ + (size_t) ob * E, l, nb, E, st);
                    if (l + 1 < rg.n_layers) {
                        const LayerWeights& wn = m.layer(l + 1, rank);
                        fp4d::rms_norm_quantize_i8(x_ + (size_t) ob * E, wn.attn_norm, rg.rms_eps, nb, E,
                                                   i8_in + (size_t) ob * E, i8_in_sc + ob, st);
                        // qg_[ob] is safe: i8_down finished before AG, and bf16_send_ffn lives in att_!
                        if (can_slice_kv_i8 && l + 1 == rg.n_layers - 1) {
                            if (!fp4d::product_i8_act_rows(wn.qgkv.w, wn.qgkv.scale, QG, 2 * qd, 2 * kd, E,
                                                           i8_in + (size_t) ob * E, i8_in_sc + ob,
                                                           nb, qg_ + (size_t) ob * (2 * kd), 2 * kd, st)) {
                                throw std::runtime_error("museglimmer prompt: sm86 i8 last.kv Half B failed");
                            }
                        } else if (!fp4d::product_i8_act(wn.qgkv.w, wn.qgkv.scale, QG, E, i8_in + (size_t) ob * E, i8_in_sc + ob,
                                                         nb, qg_ + (size_t) ob * QG, QG, st)) {
                            throw std::runtime_error("museglimmer prompt: sm86 i8 next.qgkv Half B failed");
                        }
                    }
                });

            // Half A ffn_end + next.qgkv (hits cached wn.qgkv in Sm86BlasCtx -> zero re-dequant!)
            {
                FfnEnd fe;
                fe.x = x_ + (size_t) offA * E, fe.mlp = mlp_ + (size_t) offA * E;
                fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
                ffn_end(fe, rowsA, E, st);
                if (m.cvec().covers(l)) m.cvec().apply(x_ + (size_t) offA * E, l, rowsA, E, st);
            }
            if (l + 1 < rg.n_layers) {
                const LayerWeights& wn = m.layer(l + 1, rank);
                fp4d::rms_norm_quantize_i8(x_ + (size_t) offA * E, wn.attn_norm, rg.rms_eps, rowsA, E,
                                           i8_in + (size_t) offA * E, i8_in_sc + offA, st);
                if (can_slice_kv_i8 && l + 1 == rg.n_layers - 1) {
                    if (!fp4d::product_i8_act_rows(wn.qgkv.w, wn.qgkv.scale, QG, 2 * qd, 2 * kd, E,
                                                   i8_in + (size_t) offA * E, i8_in_sc + offA,
                                                   rowsA, qg_ + (size_t) offA * (2 * kd), 2 * kd, st)) {
                        throw std::runtime_error("museglimmer prompt: sm86 i8 last.kv Half A failed");
                    }
                } else if (!fp4d::product_i8_act(wn.qgkv.w, wn.qgkv.scale, QG, E, i8_in + (size_t) offA * E, i8_in_sc + offA,
                                                 rowsA, qg_ + (size_t) offA * QG, QG, st)) {
                    throw std::runtime_error("museglimmer prompt: sm86 i8 next.qgkv Half A failed");
                }
            }
            if (rank == 0) {
                for (int j = 0; j < kTaps; ++j)
                    if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
            }
        }
        return;
    }

    // Generic / fallback path (FP16 override, non-P2P, or small chunks rows < 512)
    fp4d::rms_norm_quantize(x_, m.layer(0, rank).attn_norm, rg.rms_eps, rows, E, a4_, gs_, nullptr, st);
    for (int l = 0; l < rg.n_layers; ++l) {
        const LayerWeights& w = m.layer(l, rank);
        const LayerShape& s = w.sh;
        if (skip_last_tail && l == rg.n_layers - 1) {
            fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
            Prep p;
            p.q = nullptr, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldk = p.ldv = QG, p.pos = pos;
            p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
            p.kv_type = m.layer_kv_type(l);
            p.q_out = nullptr;
            p.kv.c[0] = caches[(size_t) l];
            attn_prep(p, rows, st);
            break;
        }
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = rg.q_scale / std::sqrt((float) rg.hd), p.rope = w.rope, p.eps = rg.rms_eps, p.sh = s;
        p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l);
        a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        allreduce(rank, tmp_, rows, E, st, false, [&](int r0, int nr) {
            fp4d::quantize(att_ + (size_t) r0 * qd, nr, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, nr, tmp_ + (size_t) r0 * E, E, false, st);
        }, nullptr);
        add_norm(x_, tmp_, w.post_attn, rg.post_eps, rows, E, st);
        allreduce(rank, mlp_, rows, E, st, true, [&](int r0, int nr) {
            fp4d::rms_norm_quantize_static(x_ + (size_t) r0 * E, w.ffn_norm, rg.rms_eps, nr, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, nr, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, nr, mlp_ + (size_t) r0 * E, E, false, st);
        }, nullptr);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = rg.post_eps, fe.eps = rg.rms_eps;
        ffn_end(fe, rows, E, st);
        if (m.cvec().covers(l)) m.cvec().apply(x_, l, rows, E, st);
        if (l + 1 < rg.n_layers)
            fp4d::rms_norm_quantize(x_, m.layer(l + 1, rank).attn_norm, rg.rms_eps, rows, E, a4_, gs_, nullptr, st);
        if (rank == 0) {
            for (int j = 0; j < kTaps; ++j)
                if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        }
    }
}

}  // namespace basalt::models::museglimmer
