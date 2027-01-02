// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' kernel projections and the selector BF16 as stored, the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include <cstdlib>
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    const core::OnDevice on(load_dev_);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = tp_draft_ ? tp_geo_.draft : d;
    const uint64_t before = weight_bytes_;
    const uint64_t tp_before0 = tp_weight_bytes_[0];
    const uint64_t tp_before1 = tp_weight_bytes_[1];
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    load_dev_ = tp_ ? tp_devs_[0] : device_;
    const uint64_t r0_head_before = weight_bytes_;
    for (int j = 0; j < kTaps; ++j)
        if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    if (tp_draft_) {
        tp_weight_bytes_[0] += (weight_bytes_ - r0_head_before);
        load_dev_ = tp_devs_[1];
        if (!(w->tp_hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err))) return false;
        load_dev_ = tp_devs_[0];
    }
    const char* env_cnv = std::getenv("BASALT_MG_DRAFT_CONV_NVFP4");
    const bool conv_nvfp4 = !(env_cnv && env_cnv[0] == '0') && basalt::kernels::nvfp4p::fits(dyn, E);
    std::vector<uint16_t> conv_host;
    uint16_t* conv_tmp_dev = nullptr;
    const int dev0 = tp_ ? tp_devs_[0] : device_;
    if (conv_nvfp4) {
        conv_host.resize((size_t) dyn * (size_t) E);
        const core::OnDevice on(dev0);
        if (cudaMalloc(&conv_tmp_dev, conv_host.size() * 2) != cudaSuccess) conv_tmp_dev = nullptr;
    }
    auto free_conv_tmp = [&] {
        if (conv_tmp_dev) {
            const core::OnDevice on(dev0);
            cudaFree(conv_tmp_dev);
            conv_tmp_dev = nullptr;
        }
    };
    auto load_conv = [&](const std::string& name, const uint16_t*& bf16_0, Mat& nv_0,
                         const uint16_t** bf16_1, Mat* nv_1) -> bool {
        if (!conv_tmp_dev) {
            load_dev_ = dev0;
            const uint64_t b0 = weight_bytes_;
            bf16_0 = bf16_as_stored(name, dyn, E, reads, file, err);
            if (!bf16_0) return false;
            if (tp_draft_) tp_weight_bytes_[0] += (weight_bytes_ - b0);
            if (bf16_1) {
                load_dev_ = tp_devs_[1];
                const uint64_t b1 = weight_bytes_;
                *bf16_1 = bf16_as_stored(name, dyn, E, reads, file, err);
                if (!*bf16_1) return false;
                tp_weight_bytes_[1] += (weight_bytes_ - b1);
                load_dev_ = dev0;
            }
            return true;
        }
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) dyn * (uint64_t) E * 2 || t->shape.size() != 2 ||
            (int64_t) t->shape[0] != E || (int64_t) t->shape[1] != dyn) {
            err = name + (t ? " is not BF16 [" + std::to_string(dyn) + "][" + std::to_string(E) + "]" : " is missing");
            return false;
        }
        if (!platform::pread_all(fd_, conv_host.data(), t->bytes, t->offset)) {
            err = "cannot read " + name;
            return false;
        }
        const uint64_t nb = (uint64_t) basalt::kernels::nvfp4p::bytes(dyn, E);
        load_dev_ = dev0;
        void* planes = device_buf(nb);
        float* sc = static_cast<float*>(device_buf(4));
        if (!planes || !sc) {
            err = "out of device memory quantizing " + name;
            return false;
        }
        {
            const core::OnDevice on(dev0);
            if (core::device_copy(conv_tmp_dev, conv_host.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "copy failed quantizing " + name;
                return false;
            }
            basalt::kernels::nvfp4p::from_bf16(conv_tmp_dev, dyn, E, planes, sc, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "sync failed quantizing " + name;
                return false;
            }
        }
        nv_0.w = static_cast<const uint8_t*>(planes);
        nv_0.scale = sc;
        nv_0.rows = dyn;
        nv_0.K = E;
        weight_bytes_ += nb + 4;
        if (tp_draft_) tp_weight_bytes_[0] += nb + 4;
        if (nv_1) {
            load_dev_ = tp_devs_[1];
            void* planes1 = device_buf(nb);
            float* sc1 = static_cast<float*>(device_buf(4));
            if (!planes1 || !sc1) {
                err = "out of device memory replicating " + name + " to TP rank 1";
                return false;
            }
            const core::OnDevice on(tp_devs_[1]);
            if (cudaMemcpyPeer(planes1, tp_devs_[1], planes, dev0, nb) != cudaSuccess ||
                cudaMemcpyPeer(sc1, tp_devs_[1], sc, dev0, 4) != cudaSuccess) {
                err = "P2P copy failed replicating " + name + " to TP rank 1";
                return false;
            }
            nv_1->w = static_cast<const uint8_t*>(planes1);
            nv_1->scale = sc1;
            nv_1->rows = dyn;
            nv_1->K = E;
            weight_bytes_ += nb + 4;
            tp_weight_bytes_[1] += nb + 4;
            load_dev_ = dev0;
        }
        return true;
    };
    w->layers.assign((size_t) d.layers, DraftLayer{});
    if (tp_draft_) w->tp_layers.assign((size_t) d.layers, DraftLayer{});
    std::vector<uint8_t> sc_src, sc_r0, sc_r1;
    const int64_t qd_h = qd / 2, kd_h = kd / 2, ff_h = d.n_ff / 2;
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (tp_draft_) {
            DraftLayer& L1 = w->tp_layers[(size_t) l];
            DraftLayer* Ls[2] = {&L, &L1};
            for (int r = 0; r < 2; ++r) {
                if (!tp_load_row_shard(b + "attn_q", qd, E, r * qd_h, qd_h, r, reads, file, Ls[r]->q, err) ||
                    !tp_load_row_shard(b + "attn_k", kd, E, r * kd_h, kd_h, r, reads, file, Ls[r]->k, err) ||
                    !tp_load_row_shard(b + "attn_v", kd, E, r * kd_h, kd_h, r, reads, file, Ls[r]->v, err) ||
                    !tp_load_row_shard(b + "ffn_gate", d.n_ff, E, r * ff_h, ff_h, r, reads, file, Ls[r]->gate, err) ||
                    !tp_load_row_shard(b + "ffn_up", d.n_ff, E, r * ff_h, ff_h, r, reads, file, Ls[r]->up, err)) {
                    free_conv_tmp();
                    return false;
                }
            }
            if (!tp_load_col_shard(b + "attn_output", E, qd, reads, file, L.o, L1.o, sc_src, sc_r0, sc_r1, err) ||
                !tp_load_col_shard(b + "ffn_down", E, d.n_ff, reads, file, L.down, L1.down, sc_src, sc_r0, sc_r1, err)) {
                free_conv_tmp();
                return false;
            }
            if (!load_conv(b + "attn_conv.weight", L.conv_a, L.conv_a_nv, &L1.conv_a, &L1.conv_a_nv) ||
                !load_conv(b + "ffn_conv.weight", L.conv_f, L.conv_f_nv, &L1.conv_f, &L1.conv_f_nv)) {
                free_conv_tmp();
                return false;
            }
            for (int r = 0; r < 2; ++r) {
                load_dev_ = tp_devs_[r];
                if (!(Ls[r]->attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) ||
                    !(Ls[r]->ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
                    !(Ls[r]->q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) ||
                    !(Ls[r]->k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
                    !(Ls[r]->base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) ||
                    !(Ls[r]->base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err))) {
                    free_conv_tmp();
                    return false;
                }
            }
            load_dev_ = dev0;
        } else {
            load_dev_ = dev0;
            if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
                !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
                !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
                !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err)) {
                free_conv_tmp();
                return false;
            }
            if (!load_conv(b + "attn_conv.weight", L.conv_a, L.conv_a_nv, nullptr, nullptr) ||
                !load_conv(b + "ffn_conv.weight", L.conv_f, L.conv_f_nv, nullptr, nullptr) ||
                !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
                !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
                !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err))) {
                free_conv_tmp();
                return false;
            }
        }
    }
    free_conv_tmp();
    load_dev_ = device_;
    w->bytes = weight_bytes_ - before;
    w->tp_bytes[0] = tp_weight_bytes_[0] - tp_before0;
    w->tp_bytes[1] = tp_weight_bytes_[1] - tp_before1;
    if (tp_draft_) {
        basalt::log::info("basalt museglimmer",
                          "drafter: DFlash 2, %d layers, blocks of %d, TP=2 sharded (%dQ/%dKV, FFN %lld/GPU, CUDA%d %.2f GiB + CUDA%d %.2f GiB)",
                          d.layers, d.block, w->g.n_head, w->g.n_kv, (long long) w->g.n_ff,
                          tp_devs_[0], (double) w->tp_bytes[0] / (double) (1ull << 30),
                          tp_devs_[1], (double) w->tp_bytes[1] / (double) (1ull << 30));
    } else {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    }
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
