// src/models/museglimmer/tp.cpp - 2-GPU Tensor-Parallel (TP=2) model loading, memory fit, and memory planning.
#include "models/museglimmer/tp/tp.hpp"

#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kTpCardSlack = 64 * kMiB;

uint64_t tp_main_reserve(const model::LoadRequest& req) {
    return (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0).mib * kMiB;
}

bool tp_geometry_ok(const Pack& pack, bool vision, int64_t& vr0, int64_t& vr1, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    if (pack.mx8) {
        err = "museglimmer: gpu-mode tensor does not support MXFP8 packs";
        return false;
    }
    const Geometry& g = pack.geo;
    if (g.n_head < 2 || g.n_head % 2 != 0 || g.n_kv < 2 || g.n_kv % 2 != 0 || g.n_ff % 2 != 0) {
        err = "museglimmer: gpu-mode tensor requires even n_head, n_kv, and n_ff";
        return false;
    }
    const int64_t E = g.n_embd;
    const int64_t qd_h = (int64_t) (g.n_head / 2) * g.hd;
    const int64_t kd_h = (int64_t) (g.n_kv / 2) * g.hd;
    const int64_t ff_h = g.n_ff / 2;
    const int64_t Vr = g.vocab_rows();
    const int64_t blocks = Vr / 128;
    (void) vision;
    // token_embd lives in mapped pinned Host RAM (0 MiB GPU 0 VRAM), so head stays 50/50 symmetric even with --vision.
    const int64_t b0 = (blocks + 1) / 2;
    vr0 = b0 * 128;
    vr1 = Vr - vr0;
    if (!nvfp4p::fits(qd_h, E) || !nvfp4p::fits(kd_h, E) || !nvfp4p::fits(E, qd_h) ||
        !nvfp4p::fits(ff_h, E) || !nvfp4p::fits(E, ff_h) ||
        !nvfp4p::fits(vr0, E) || !nvfp4p::fits(vr1, E)) {
        err = "museglimmer: model dimensions do not divide cleanly on 128x64 NVFP4 boundaries for TP=2";
        return false;
    }
    if (pack.has_stq && ((E % 128) != 0 || (qd_h % 128) != 0 || (kd_h % 128) != 0 || (ff_h % 128) != 0)) {
        err = "museglimmer: STQ_PAIR1 TP=2 requires E, qd/2, kd/2, and n_ff/2 to be multiples of 128";
        return false;
    }
    return true;
}

bool tp_drafter_ok(const Pack& pack) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const char* env = std::getenv("BASALT_MG_TP_DRAFTER");
    if (env && env[0] == '0') return false;
    if (pack.mx8) return false;
    const Geometry& g = pack.geo;
    const DraftGeometry& d = g.draft;
    if (d.layers <= 0 || d.n_head < 2 || d.n_head % 2 != 0 || d.n_kv < 2 || d.n_kv % 2 != 0 || d.n_ff % 2 != 0)
        return false;
    const int64_t E = g.n_embd;
    const int64_t qd_h = (int64_t) (d.n_head / 2) * d.hd;
    const int64_t kd_h = (int64_t) (d.n_kv / 2) * d.hd;
    const int64_t ff_h = d.n_ff / 2;
    return nvfp4p::fits(qd_h, E) && nvfp4p::fits(kd_h, E) && nvfp4p::fits(E, qd_h) &&
           nvfp4p::fits(ff_h, E) && nvfp4p::fits(E, ff_h);
}

Geometry make_rank_geo(const Geometry& g, bool tp_draft = false) {
    Geometry r = g;
    r.n_head = g.n_head / 2;
    r.n_kv = g.n_kv / 2;
    r.n_ff = g.n_ff / 2;
    if (tp_draft) {
        r.draft.n_head = g.draft.n_head / 2;
        r.draft.n_kv = g.draft.n_kv / 2;
        r.draft.n_ff = g.draft.n_ff / 2;
    }
    return r;
}

}  // namespace

bool MuseGlimmerModel::tp_open(const model::GpuCards& gpus, std::string& err) {
    if (gpus.cards.size() != 2) {
        err = "museglimmer: gpu-mode tensor requires exactly 2 GPUs";
        return false;
    }
    if (!tp_geometry_ok(pack_, flags_.vision, tp_vr0_, tp_vr1_, err)) return false;
    tp_devs_[0] = gpus.cards[0].device;
    tp_devs_[1] = gpus.cards[1].device;
    if (!tp_link_choose(tp_devs_[0], tp_devs_[1], "", tp_link_, err)) {
        err = "museglimmer: " + err;
        return false;
    }
    if (tp_link_ == TpLink::P2P) {
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(tp_devs_[r]);
            const cudaError_t e = cudaDeviceEnablePeerAccess(tp_devs_[r ^ 1], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                tp_link_ = TpLink::Host;
                break;
            }
            cudaGetLastError();
        }
    }
    tp_ = true;
    tp_draft_ = flags_.draft && tp_link_ == TpLink::P2P && tp_drafter_ok(pack_);
    tp_geo_ = make_rank_geo(pack_.geo, tp_draft_);
    tp_weight_bytes_[0] = tp_weight_bytes_[1] = 0;
    // Match split-K / SM planning to the main card so both ranks use identical product schedules
    kernels::wgemm::plan_device(tp_devs_[0]);
    core::plan_sms_device(tp_devs_[0]);
    basalt::log::info("basalt museglimmer",
                      "gpu-mode tensor: TP=2 on CUDA%d + CUDA%d over %s (heads %d->%dQ/%d->%dKV, FFN %lld->%lld, head %lld+%lld)",
                      tp_devs_[0], tp_devs_[1], tp_link_name(tp_link_),
                      pack_.geo.n_head, tp_geo_.n_head, pack_.geo.n_kv, tp_geo_.n_kv,
                      (long long) pack_.geo.n_ff, (long long) tp_geo_.n_ff,
                      (long long) tp_vr0_, (long long) tp_vr1_);
    return true;
}

bool MuseGlimmerModel::tp_load_row_shard(const std::string& name, int64_t full_rows, int64_t K, int64_t r0, int64_t nr,
                                         int rank, core::LoadPlan& reads, int file, Mat& out, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(full_rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != full_rows || !nvfp4p::fits(nr, K) || (r0 % 128) != 0) {
        err = name + ".weight: invalid NVFP4_PLANES for TP row shard";
        return false;
    }
    load_dev_ = tp_devs_[rank];
    const uint64_t shard_bytes = (uint64_t) nvfp4p::bytes(nr, K);
    uint8_t* p = static_cast<uint8_t*>(device_buf(shard_bytes));
    if (!p) {
        err = "out of device memory loading " + name + " (TP rank " + std::to_string(rank) + ")";
        return false;
    }
    const uint64_t codes_row_b = (uint64_t) K / 2;
    const uint64_t codes_off = (uint64_t) r0 * codes_row_b;
    const uint64_t codes_len = (uint64_t) nr * codes_row_b;

    const uint64_t full_scales_off = (uint64_t) nvfp4p::scale_offset(full_rows, K);
    const uint64_t tile_row_b = (uint64_t) (K / 64) * 512u;
    const uint64_t scales_off = full_scales_off + (uint64_t) (r0 / 128) * tile_row_b;
    const uint64_t scales_len = (uint64_t) (nr / 128) * tile_row_b;

    core::LoadItem ic;
    ic.file = file, ic.off = t->offset + codes_off, ic.bytes = codes_len, ic.dev = p, ic.device = load_dev_;
    reads.add(ic);

    core::LoadItem is;
    is.file = file, is.off = t->offset + scales_off, is.bytes = scales_len, is.dev = p + codes_len, is.device = load_dev_;
    reads.add(is);

    out.w = p;
    out.rows = nr;
    out.K = K;
    out.scale = small_f32(name + ".scale", reads, file, err);
    if (!out.scale) return false;
    weight_bytes_ += shard_bytes;
    tp_weight_bytes_[rank] += shard_bytes;
    return true;
}

bool MuseGlimmerModel::tp_load_qgkv_shard(const std::string& name, int64_t qd, int64_t kd, int64_t E,
                                          int rank, core::LoadPlan& reads, int file, Mat& out, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t full_rows = 2 * qd + 2 * kd;
    const int64_t qd_h = qd / 2, kd_h = kd / 2;
    const int64_t nr = 2 * qd_h + 2 * kd_h;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(full_rows, E) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != E || (int64_t) t->shape[1] != full_rows) {
        err = name + ".weight: invalid NVFP4_PLANES for TP qgkv shard";
        return false;
    }
    load_dev_ = tp_devs_[rank];
    const uint64_t shard_bytes = (uint64_t) nvfp4p::bytes(nr, E);
    uint8_t* p = static_cast<uint8_t*>(device_buf(shard_bytes));
    if (!p) {
        err = "out of device memory loading " + name + " (TP rank " + std::to_string(rank) + ")";
        return false;
    }
    const int64_t src_r0[4] = {
        rank * qd_h,                    // Q half
        qd + rank * qd_h,               // Gate half
        2 * qd + rank * kd_h,           // K half
        2 * qd + kd + rank * kd_h,      // V half
    };
    const int64_t seg_nr[4] = {qd_h, qd_h, kd_h, kd_h};

    const uint64_t codes_row_b = (uint64_t) E / 2;
    const uint64_t full_scales_off = (uint64_t) nvfp4p::scale_offset(full_rows, E);
    const uint64_t tile_row_b = (uint64_t) (E / 64) * 512u;

    uint64_t dst_c = 0;
    uint64_t dst_s = (uint64_t) nvfp4p::scale_offset(nr, E);
    for (int i = 0; i < 4; ++i) {
        const uint64_t clen = (uint64_t) seg_nr[i] * codes_row_b;
        core::LoadItem ic;
        ic.file = file, ic.off = t->offset + (uint64_t) src_r0[i] * codes_row_b, ic.bytes = clen;
        ic.dev = p + dst_c, ic.device = load_dev_;
        reads.add(ic);
        dst_c += clen;

        const uint64_t slen = (uint64_t) (seg_nr[i] / 128) * tile_row_b;
        core::LoadItem is;
        is.file = file, is.off = t->offset + full_scales_off + (uint64_t) (src_r0[i] / 128) * tile_row_b, is.bytes = slen;
        is.dev = p + dst_s, is.device = load_dev_;
        reads.add(is);
        dst_s += slen;
    }

    out.w = p;
    out.rows = nr;
    out.K = E;
    out.scale = small_f32(name + ".scale", reads, file, err);
    if (!out.scale) return false;
    weight_bytes_ += shard_bytes;
    tp_weight_bytes_[rank] += shard_bytes;
    return true;
}

bool MuseGlimmerModel::tp_load_col_shard(const std::string& name, int64_t rows, int64_t K,
                                         core::LoadPlan& reads, int file, Mat& out0, Mat& out1,
                                         std::vector<uint8_t>& scratch_src, std::vector<uint8_t>& scratch_r0,
                                         std::vector<uint8_t>& scratch_r1, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t K_h = K / 2;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K_h)) {
        err = name + ".weight: invalid NVFP4_PLANES for TP col shard";
        return false;
    }
    const size_t full_b = (size_t) t->bytes;
    const size_t shard_b = nvfp4p::bytes(rows, K_h);
    scratch_src.resize(full_b);
    scratch_r0.resize(shard_b);
    scratch_r1.resize(shard_b);
    if (!platform::pread_all(fd_, scratch_src.data(), full_b, t->offset)) {
        err = "cannot read " + name + ".weight";
        return false;
    }

    // Split codes [rows][K/2] into two halves [rows][K/4]
    const size_t row_full = (size_t) K / 2;
    const size_t row_half = (size_t) K_h / 2;
    const uint8_t* src = scratch_src.data();
    uint8_t* d0 = scratch_r0.data();
    uint8_t* d1 = scratch_r1.data();
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* sr = src + (size_t) r * row_full;
        std::memcpy(d0 + (size_t) r * row_half, sr, row_half);
        std::memcpy(d1 + (size_t) r * row_half, sr + row_half, row_half);
    }

    // Split 512-byte scale tiles [rows/128][K/64][512] into [rows/128][K_h/64][512]
    const int64_t row_blks = rows / 128;
    const size_t blk_full = (size_t) (K / 64) * 512u;
    const size_t blk_half = (size_t) (K_h / 64) * 512u;
    const uint8_t* sc_src = src + nvfp4p::scale_offset(rows, K);
    uint8_t* sc_d0 = d0 + nvfp4p::scale_offset(rows, K_h);
    uint8_t* sc_d1 = d1 + nvfp4p::scale_offset(rows, K_h);
    for (int64_t b = 0; b < row_blks; ++b) {
        const uint8_t* sb = sc_src + (size_t) b * blk_full;
        std::memcpy(sc_d0 + (size_t) b * blk_half, sb, blk_half);
        std::memcpy(sc_d1 + (size_t) b * blk_half, sb + blk_half, blk_half);
    }

    Mat* outs[2] = {&out0, &out1};
    const uint8_t* hbufs[2] = {d0, d1};
    for (int r = 0; r < 2; ++r) {
        load_dev_ = tp_devs_[r];
        void* dp = device_buf(shard_b);
        if (!dp) {
            err = "out of device memory loading " + name + " (TP rank " + std::to_string(r) + ")";
            return false;
        }
        {
            const core::OnDevice on(load_dev_);
            if (core::device_copy(dp, hbufs[r], shard_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "failed copying " + name + " to CUDA" + std::to_string(load_dev_);
                return false;
            }
        }
        outs[r]->w = static_cast<uint8_t*>(dp);
        outs[r]->rows = rows;
        outs[r]->K = K_h;
        outs[r]->scale = small_f32(name + ".scale", reads, file, err);
        if (!outs[r]->scale) return false;
        weight_bytes_ += shard_b;
        tp_weight_bytes_[r] += shard_b;
    }
    return true;
}

bool MuseGlimmerModel::tp_load_stq_row_shard(const std::string& name, int64_t full_rows, int64_t K, int64_t r0,
                                             int64_t nr, int rank, core::LoadPlan& reads, int file, StqMat& out,
                                             std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != full_rows ||
        t->bytes != stq_pair_blob_bytes(full_rows, K, rate_n) ||
        (r0 % 128) != 0 || (nr % 128) != 0 || (K % 128) != 0) {
        err = name + ".weight: invalid STQ_PAIR1 for TP row shard";
        return false;
    }
    load_dev_ = tp_devs_[rank];
    const uint64_t shard_bytes = stq_pair_blob_bytes(nr, K, rate_n);
    uint8_t* p = static_cast<uint8_t*>(device_buf(shard_bytes));
    if (!p) {
        err = "out of device memory loading " + name + " (TP rank " + std::to_string(rank) + ")";
        return false;
    }
    const uint64_t bp_bytes = (uint64_t) (K / 16) * 4u * (uint64_t) rate_n;
    const uint64_t full_tr = (uint64_t) (full_rows / 32) * bp_bytes;
    const uint64_t shard_tr = (uint64_t) (nr / 32) * bp_bytes;

    core::LoadItem itr;
    itr.file = file, itr.off = t->offset + (uint64_t) (r0 / 32) * bp_bytes, itr.bytes = shard_tr;
    itr.dev = p, itr.device = load_dev_;
    reads.add(itr);

    core::LoadItem isu;
    isu.file = file, isu.off = t->offset + full_tr, isu.bytes = 2u * (uint64_t) K;
    isu.dev = p + shard_tr, isu.device = load_dev_;
    reads.add(isu);

    core::LoadItem isv;
    isv.file = file, isv.off = t->offset + full_tr + 2u * (uint64_t) K + 2u * (uint64_t) r0;
    isv.bytes = 2u * (uint64_t) nr;
    isv.dev = p + shard_tr + 2u * (uint64_t) K, isv.device = load_dev_;
    reads.add(isv);

    out.blob = p;
    out.rows = nr;
    out.K = K;
    out.rate_n = rate_n;
    out.bytes = shard_bytes;
    weight_bytes_ += shard_bytes;
    tp_weight_bytes_[rank] += shard_bytes;
    return true;
}

bool MuseGlimmerModel::tp_load_stq_qgkv_shard(const std::string& name, int64_t qd, int64_t kd, int64_t E, int rank,
                                              core::LoadPlan& reads, int file, StqMat& out, std::string& err) {
    const int64_t full_rows = 2 * qd + 2 * kd;
    const int64_t qd_h = qd / 2, kd_h = kd / 2;
    const int64_t nr = 2 * qd_h + 2 * kd_h;
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != E || (int64_t) t->shape[1] != full_rows ||
        t->bytes != stq_pair_blob_bytes(full_rows, E, rate_n) ||
        (qd_h % 128) != 0 || (kd_h % 128) != 0 || (E % 128) != 0) {
        err = name + ".weight: invalid STQ_PAIR1 for TP qgkv shard";
        return false;
    }
    load_dev_ = tp_devs_[rank];
    const uint64_t shard_bytes = stq_pair_blob_bytes(nr, E, rate_n);
    uint8_t* p = static_cast<uint8_t*>(device_buf(shard_bytes));
    if (!p) {
        err = "out of device memory loading " + name + " (TP rank " + std::to_string(rank) + ")";
        return false;
    }
    const int64_t src_r0[4] = {
        rank * qd_h,
        qd + rank * qd_h,
        2 * qd + rank * kd_h,
        2 * qd + kd + rank * kd_h,
    };
    const int64_t seg_nr[4] = {qd_h, qd_h, kd_h, kd_h};

    const uint64_t bp_bytes = (uint64_t) (E / 16) * 4u * (uint64_t) rate_n;
    const uint64_t full_tr = (uint64_t) (full_rows / 32) * bp_bytes;
    const uint64_t shard_tr = (uint64_t) (nr / 32) * bp_bytes;

    uint64_t dst_tr = 0;
    uint64_t dst_sv = shard_tr + 2u * (uint64_t) E;
    for (int i = 0; i < 4; ++i) {
        const uint64_t tr_len = (uint64_t) (seg_nr[i] / 32) * bp_bytes;
        core::LoadItem itr;
        itr.file = file, itr.off = t->offset + (uint64_t) (src_r0[i] / 32) * bp_bytes, itr.bytes = tr_len;
        itr.dev = p + dst_tr, itr.device = load_dev_;
        reads.add(itr);
        dst_tr += tr_len;

        const uint64_t sv_len = 2u * (uint64_t) seg_nr[i];
        core::LoadItem isv;
        isv.file = file, isv.off = t->offset + full_tr + 2u * (uint64_t) E + 2u * (uint64_t) src_r0[i], isv.bytes = sv_len;
        isv.dev = p + dst_sv, isv.device = load_dev_;
        reads.add(isv);
        dst_sv += sv_len;
    }
    core::LoadItem isu;
    isu.file = file, isu.off = t->offset + full_tr, isu.bytes = 2u * (uint64_t) E;
    isu.dev = p + shard_tr, isu.device = load_dev_;
    reads.add(isu);

    out.blob = p;
    out.rows = nr;
    out.K = E;
    out.rate_n = rate_n;
    out.bytes = shard_bytes;
    weight_bytes_ += shard_bytes;
    tp_weight_bytes_[rank] += shard_bytes;
    return true;
}

bool MuseGlimmerModel::tp_load_stq_col_shard(const std::string& name, int64_t rows, int64_t K,
                                             StqMat& out0, StqMat& out1,
                                             std::vector<uint8_t>& scratch_src, std::vector<uint8_t>& scratch_r0,
                                             std::vector<uint8_t>& scratch_r1, std::string& err) {
    const int64_t K_h = K / 2;
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != stq_pair_blob_bytes(rows, K, rate_n) ||
        (rows % 128) != 0 || (K_h % 128) != 0) {
        err = name + ".weight: invalid STQ_PAIR1 for TP col shard";
        return false;
    }
    const size_t full_b = (size_t) t->bytes;
    const size_t shard_b = (size_t) stq_pair_blob_bytes(rows, K_h, rate_n);
    scratch_src.resize(full_b);
    scratch_r0.resize(shard_b);
    scratch_r1.resize(shard_b);
    if (!platform::pread_all(fd_, scratch_src.data(), full_b, t->offset)) {
        err = "cannot read " + name + ".weight";
        return false;
    }

    const int64_t n_bp = rows / 32;
    const size_t bp_full = (size_t) (K / 16) * 4u * (size_t) rate_n;
    const size_t bp_half = (size_t) (K_h / 16) * 4u * (size_t) rate_n;
    const uint8_t* src = scratch_src.data();
    uint8_t* d0 = scratch_r0.data();
    uint8_t* d1 = scratch_r1.data();
    for (int64_t bp = 0; bp < n_bp; ++bp) {
        const uint8_t* sp = src + (size_t) bp * bp_full;
        std::memcpy(d0 + (size_t) bp * bp_half, sp, bp_half);
        std::memcpy(d1 + (size_t) bp * bp_half, sp + bp_half, bp_half);
    }

    const size_t full_tr = (size_t) n_bp * bp_full;
    const size_t shard_tr = (size_t) n_bp * bp_half;
    const size_t suh_h = 2u * (size_t) K_h;
    const size_t svh_b = 2u * (size_t) rows;
    // Split suh[K] -> suh0[K/2], suh1[K/2]; replicate svh[rows]
    std::memcpy(d0 + shard_tr, src + full_tr, suh_h);
    std::memcpy(d1 + shard_tr, src + full_tr + suh_h, suh_h);
    std::memcpy(d0 + shard_tr + suh_h, src + full_tr + 2u * suh_h, svh_b);
    std::memcpy(d1 + shard_tr + suh_h, src + full_tr + 2u * suh_h, svh_b);

    StqMat* outs[2] = {&out0, &out1};
    const uint8_t* hbufs[2] = {d0, d1};
    for (int r = 0; r < 2; ++r) {
        load_dev_ = tp_devs_[r];
        void* dp = device_buf(shard_b);
        if (!dp) {
            err = "out of device memory loading " + name + " (TP rank " + std::to_string(r) + ")";
            return false;
        }
        {
            const core::OnDevice on(load_dev_);
            if (core::device_copy(dp, hbufs[r], shard_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "failed copying " + name + " to CUDA" + std::to_string(load_dev_);
                return false;
            }
        }
        outs[r]->blob = static_cast<const uint8_t*>(dp);
        outs[r]->rows = rows;
        outs[r]->K = K_h;
        outs[r]->rate_n = rate_n;
        outs[r]->bytes = shard_b;
        weight_bytes_ += shard_b;
        tp_weight_bytes_[r] += shard_b;
    }
    return true;
}

std::string MuseGlimmerModel::tp_report(size_t card) const {
    if (!tp_ || card >= 2) return {};
    char buf[192];
    std::snprintf(buf, sizeof buf, "TP=2 rank %zu (%dQ/%dKV heads, FFN %lld, head %lld rows, %s)",
                  card, tp_geo_.n_head, tp_geo_.n_kv, (long long) tp_geo_.n_ff,
                  (long long) (card == 0 ? tp_vr0_ : tp_vr1_), tp_link_name(tp_link_));
    return buf;
}

model::Result MuseGlimmerModel::tp_fit(int64_t want, uint64_t vision_extra) {
    const Geometry& g = pack_.geo;
    const int n_sess = std::max(flags_.sessions, 1);
    const uint64_t reserve = tp_main_reserve(flags_);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    kv_floor_ = flags_.kv_floor;
    card_spare_ = reserve;
    pool_spares_.clear();
    floor_shapes_.clear();

    // Build a Pack view with rank geometry for KV floor sizing (n_kv_local = g.n_kv / 2 across all layers)
    Pack rank_pack;
    rank_pack.geo = tp_geo_;
    rank_pack.has_stq = pack_.has_stq;

    std::vector<model::KvFloorAt> at;
    for (int r = 0; r < 2; ++r) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(tp_devs_[r]);
            core::gpu_mem_info(&free_b, &total_b);
        }
        const uint64_t spare = r == 1 ? reserve + vision_extra : reserve;
        core::KvFloorShape shape = kv_floor_shape(rank_pack, kv_, want, n_sess, has_drafter(), verify_rows(), gran, 0, g.n_layers, r == 0);
        shape.label = "CUDA" + std::to_string(tp_devs_[r]);
        const uint64_t own =
            tp_card_scratch_bytes(tp_geo_, g, n_sess, r == 0, has_drafter(), pack_.has_stq, tp_vr1_, verify_rows(), tp_draft_) +
            kTpCardSlack + (r == 0 ? kSessionOwn : 0);
        const uint64_t need = own + spare + shape.plan.conv(want);
        if (need > free_b) {
            return {model::Status::Error,
                    core::refuse_settings("gpu-mode tensor: --max-context " + std::to_string(want) + " needs " +
                                          std::to_string(need >> 20) + " MiB on CUDA" + std::to_string(tp_devs_[r]) +
                                          " (TP rank " + std::to_string(r) + "), " + std::to_string(free_b >> 20) +
                                          " MiB available; lower --max-context")};
        }
        at.push_back({shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)});
        pool_spares_.push_back(spare);
        floor_shapes_.push_back(shape);
    }
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(flags_.kv_floor, at, laid); !e.empty())
        return {model::Status::Error, e};
    floor_extras_.clear();
    for (const model::KvFloorLaid& l : laid) floor_extras_.push_back(l.extra);
    floor_shape_ = floor_shapes_[0];
    ctx_ = want;
    basalt::log::info("basalt museglimmer",
                      "weights: %.2f GiB total (CUDA%d %.2f GiB, CUDA%d %.2f GiB) TP=2 over %s; context %lld x %d sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB, tp_devs_[0], (double) tp_weight_bytes_[0] / (double) kGiB,
                      tp_devs_[1], (double) tp_weight_bytes_[1] / (double) kGiB, tp_link_name(tp_link_),
                      (long long) ctx_, n_sess, kv_name(kv_));
    return {};
}

void plan_tp_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p) {
    if (ask.cards.size() != 2) {
        p.reason = "museglimmer: gpu-mode tensor requires exactly 2 cards";
        return;
    }
    int64_t vr0 = 0, vr1 = 0;
    std::string err;
    if (!tp_geometry_ok(pack, ask.req.vision, vr0, vr1, err)) {
        p.why = err;
        return;
    }
    const Geometry& g = pack.geo;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    const int n_sess = std::max(ask.req.sessions, 1);
    const bool draft = ask.req.draft && g.draft.layers > 0;
    const bool tp_draft = draft && tp_drafter_ok(pack);
    const Geometry rg = make_rank_geo(g, tp_draft);
    const uint64_t reserve = tp_main_reserve(ask.req);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;

    // Split weight bytes across rank 0 and rank 1
    uint64_t w_card[2] = {0, 0};
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;
        if (name.ends_with(".ffn_up.input_scale")) continue;
        if (name == "token_embd.weight") {
            continue;   // mapped pinned Host RAM (0 MiB GPU 0 VRAM)
        } else if (name == "token_embd.scale") {
            w_card[0] += core::cuda_malloc_bytes(t.bytes);
        } else if (name == "output.weight") {
            const uint64_t b0 = (uint64_t) kernels::nvfp4p::bytes(vr0, g.n_embd);
            const uint64_t b1 = (uint64_t) kernels::nvfp4p::bytes(vr1, g.n_embd);
            w_card[0] += core::cuda_malloc_bytes(b0);
            w_card[1] += core::cuda_malloc_bytes(b1);
        } else if (t.type == 30) {   // BF16 norm -> replicated FP32 on both ranks
            const uint64_t nb = core::cuda_malloc_bytes(t.bytes * 2);
            w_card[0] += nb;
            w_card[1] += nb;
        } else if (t.bytes <= 4) {   // scalar scales -> replicated on both ranks
            const uint64_t sb = core::cuda_malloc_bytes(t.bytes);
            w_card[0] += sb;
            w_card[1] += sb;
        } else if (t.section == "stq") {   // STQ_PAIR1 layer projections -> split 50/50 + replicated suh/svh (~40 KiB)
            const uint64_t hb = core::cuda_malloc_bytes(t.bytes / 2 + 65536u);
            w_card[0] += hb;
            w_card[1] += hb;
        } else {   // layer projections -> split 50/50
            const uint64_t hb = core::cuda_malloc_bytes(t.bytes / 2);
            w_card[0] += hb;
            w_card[1] += hb;
        }
    }
    if (draft) {
        if (tp_draft) {
            for (const auto& [name, t] : pack.tensors) {
                if (!name.starts_with("dflash.")) continue;
                const uint64_t b = core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
                if (name.starts_with("dflash.blk.")) {
                    if (name.find("conv.weight") != std::string::npos || t.type == kTypeBF16 || t.bytes <= 4) {
                        w_card[0] += b;
                        w_card[1] += b;
                    } else {
                        const uint64_t hb = core::cuda_malloc_bytes(t.bytes / 2);
                        w_card[0] += hb;
                        w_card[1] += hb;
                    }
                } else {
                    w_card[0] += b;
                    if (name == "dflash.hidden_norm.weight") w_card[1] += b;
                }
            }
        } else {
            w_card[0] += drafter_card_bytes(pack);
        }
    }
    const uint64_t rope_b = core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) +
                            core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    w_card[0] += rope_b;
    w_card[1] += rope_b;

    Pack rank_pack;
    rank_pack.geo = rg;
    rank_pack.has_stq = pack.has_stq;

    p.cards.clear();
    for (int r = 0; r < 2; ++r) {
        model::CardMemory c;
        c.device = ask.cards[(size_t) r].device;
        c.role = r == 0 ? "main (TP 0)" : "TP 1";
        c.free = ask.cards[(size_t) r].free;
        c.total = ask.cards[(size_t) r].total;
        c.weights = w_card[r];
        c.reserve = reserve + (r == 1 ? vision_room(pack, ask.req.vision, false) : 0);
        const int vrows = verify_rows(pack, ask.req, false);
        c.workspace = tp_card_scratch_bytes(rg, g, n_sess, r == 0, draft, pack.has_stq, vr1, vrows, tp_draft) + kTpCardSlack;
        const core::KvFloorShape shape = kv_floor_shape(rank_pack, kv, want, n_sess, draft, vrows, gran, 0, g.n_layers, r == 0);
        c.kv_full = shape.plan.conv(want) + (r == 0 ? kSessionOwn : 0);
        for (int l = 0; l < g.n_layers; ++l)
            if (!g.swa[(size_t) l]) c.kv_per_token += 2 * (uint64_t) kv_cell_bytes(layer_kv(kv, false), rg.n_kv, rg.hd);
        const uint64_t need = c.weights + c.workspace + c.reserve + c.kv_full;
        if (need > c.free) {
            if (p.why.empty()) {
                p.why = "gpu-mode tensor: --max-context " + std::to_string(want) + " needs " +
                        std::to_string(need >> 20) + " MiB on CUDA" + std::to_string(c.device) + ", " +
                        std::to_string(c.free >> 20) + " MiB free";
            }
        }
        p.cards.push_back(c);
    }
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::museglimmer
