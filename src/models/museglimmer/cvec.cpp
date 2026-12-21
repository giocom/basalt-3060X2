// src/models/museglimmer/cvec.cpp - GGUF control vector loader and multi-GPU state for Muse-Glimmer.
#include "models/museglimmer/cvec.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace basalt::models::museglimmer {

void Cvec::free_all() {
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!dev_[d].dir && !dev_[d].s && !dev_[d].on) continue;
        const core::OnDevice guard(d);
        if (dev_[d].dir) cudaFree(dev_[d].dir);
        if (dev_[d].s) cudaFree(dev_[d].s);
        if (dev_[d].on) cudaFree(dev_[d].on);
        dev_[d] = DevTables{};
    }
    steered_.clear();
    first_ = 0;
    last_ = -1;
    n_embd_ = 0;
    on_host_ = false;
}

bool Cvec::load(const model::CvecFlags& cf, int n_layers, int n_embd, const std::vector<int>& devices, std::string& err) {
    free_all();
    if (cf.files.empty()) return true;
    const int64_t L = n_layers, N = n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);

    for (const auto& [path, scale] : cf.files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "museglimmer" && hint->s != "muse-glimmer") {
                basalt::log::warn("basalt museglimmer", "%s was made for '%s', not muse-glimmer", path.c_str(), hint->s.c_str());
            }
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) {
                err = path + ": no direction.<layer> tensors";
                return false;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    const int first = cf.first <= 0 ? 1 : cf.first;
    const int last = (cf.last <= 0 || cf.last >= L) ? (int) L - 1 : cf.last;
    const int single = cf.mode == 0 ? cf.single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }

    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (cf.mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) {
        err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
        return false;
    }

    const int flag = 1;
    for (int d : devices) {
        if (d < 0 || d >= kMaxDevices) {
            free_all();
            err = "control vector: unsupported device index " + std::to_string(d);
            return false;
        }
        if (dev_[d].dir != nullptr) continue;   // deduplicate
        const core::OnDevice guard(d);
        DevTables& t = dev_[d];
        if (cudaMalloc(&t.dir, dir.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.s, s.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
            core::device_copy(t.dir, dir.data(), dir.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(t.s, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
            free_all();
            err = "control vector: device allocation failed on CUDA" + std::to_string(d);
            return false;
        }
    }

    mode_ = cf.mode;
    first_ = first;
    last_ = last;
    n_embd_ = n_embd;
    on_host_ = true;
    steered_.assign((size_t) L, false);
    for (int64_t l = 0; l < L; ++l) steered_[(size_t) l] = s[(size_t) l] != 0.0f;

    basalt::log::info("basalt museglimmer", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                      cf.mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

void Cvec::set_enabled(bool on) {
    if (!loaded() || on == on_host_) return;
    const int v = on ? 1 : 0;
    for (int d = 0; d < kMaxDevices; ++d) {
        if (dev_[d].on == nullptr) continue;
        const core::OnDevice guard(d);
        cudaDeviceSynchronize();
        core::device_copy(dev_[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    on_host_ = on;
}

void Cvec::apply(float* x, int layer, int rows, int width, void* stream) const {
    if (!loaded() || rows <= 0) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMaxDevices || dev_[d].dir == nullptr)
        throw std::runtime_error("museglimmer cvec: control vector not uploaded on current device");
    cvec_apply_kernel_launch(x, dev_[d].dir, dev_[d].s, dev_[d].on, mode_, layer, rows, width, stream);
}

}  // namespace basalt::models::museglimmer
