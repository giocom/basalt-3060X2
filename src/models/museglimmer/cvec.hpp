// src/models/museglimmer/cvec.hpp - control vector on Muse-Glimmer's FP32 residual stream.
//
// Matches llama.cpp's llama_adapter_cvec with projection mode (--cvec-mode project|add, --cvec-dir per-layer|single:L,
// --control-vector-layer-range A B): after layer l's FFN residual write (before the next layer's attn_norm / final
// output_norm / DFlash-2 drafter tap), each token's residual row h of width n_embd becomes:
//   project (mode == 0): h <- h - s_l (h . v_l) v_l,   v_l = d_l / |d_l|, s_l = |d_l|
//   add     (mode == 1): h <- h + d_l
// Replicated to every GPU card the model uses (single, split, or TP=2), switched per request via a device flag so
// captured CUDA graphs remain valid across cvec=0|1 transitions.
#pragma once

#include "basalt/model/cvec_flags.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// CUDA kernel launcher (implemented in kernels/cvec.cu).
void cvec_apply_kernel_launch(float* x, const float* dir, const float* s, const int* on, int mode, int layer,
                              int rows, int width, void* stream);

class Cvec {
public:
    Cvec() = default;
    ~Cvec() { free_all(); }
    Cvec(const Cvec&) = delete;
    Cvec& operator=(const Cvec&) = delete;

    bool load(const model::CvecFlags& cf, int n_layers, int n_embd, const std::vector<int>& devices, std::string& err);
    void free_all();

    bool loaded() const { return !steered_.empty(); }
    bool covers(int l) const {
        return l >= first_ && l <= last_ && l >= 0 && l < (int) steered_.size() && steered_[(size_t) l];
    }

    void set_enabled(bool on);
    bool enabled() const { return loaded() && on_host_; }

    /// Apply layer `layer`'s vector to `rows` FP32 rows of width `width` at `x` on the CURRENT CUDA device.
    void apply(float* x, int layer, int rows, int width, void* stream) const;

private:
    static constexpr int kMaxDevices = 64;
    struct DevTables {
        float* dir = nullptr;
        float* s = nullptr;
        int* on = nullptr;
    };
    DevTables dev_[kMaxDevices];
    int mode_ = 1;
    int first_ = 0, last_ = -1;
    int n_embd_ = 0;
    bool on_host_ = false;
    std::vector<bool> steered_;
};

}  // namespace basalt::models::museglimmer
