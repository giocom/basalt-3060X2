#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"

namespace basalt::models::qwen4exp::generate {

int sources(Context& context) {
    auto& o = *context.o;
    auto& expert_files = *context.expert_files;
    auto& err = *context.err;
    auto& g = *context.g;

    // ---- the CPU expert pool
    //
    // The experts are loaded into a RESIDENT ARENA by default.  The mmap path is kept behind `--mmap-experts`; it is
    // the low-RAM mode, not the fast one.
    //
    // `FileExpertSource` maps the pack's file, and mapped file pages are the first thing the OS reclaims; the engine's
    // rate then depends on whether the page cache happens to hold the experts file.  The arena is anonymous memory the
    // engine owns, so the pool's rate does not depend on the page cache.
    //
    // It is pinned (registered with CUDA) when the driver allows it, and the GPU's DMA out of it feeds the cache
    // fills and the PCIe share of the misses.  When `cudaHostRegister` fails the arena falls back to 4 KB anonymous
    // pages, reported by `note()`.  A stale CUDA error left set by a failed `cudaHostRegister` would be read later by
    // `gr_read`'s launch check: see the note in `pinned.cu`.
    basalt::core::FileExpertSource src;
    {   // the card, and whether this build has code for it (a binary built for other GPUs fails at its first kernel
        // otherwise, after the whole expert arena has loaded) - before the arena starts loading
        int dev = 0;
        cudaDeviceProp p{};
        const bool named = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!named) cudaGetLastError();
        const char* name = named && p.name[0] ? p.name : "(an unnamed GPU)";
        basalt::log::info("basalt generate", "GPU %d: %s, compute capability %d.%d", dev, name,
                     p.major, p.minor);
        {   // a build whose libcudart is older than its headers (a CUDA 13 kit with a dangling libcudart.so that
            // CMake resolved to the system's CUDA 12 one) reads cudaDeviceProp shifted - silently, and slowly
            int rt = 0;
            if (cudaRuntimeGetVersion(&rt) == cudaSuccess && rt / 1000 != CUDART_VERSION / 1000)
                basalt::log::warn("basalt generate", "this engine was compiled with CUDA %d.%d headers but "
                                     "loaded a CUDA %d.%d runtime (libcudart): GPU properties can read wrong and some "
                                     "kernels go unused. Rebuild it against one toolkit (cmake -DCUDAToolkit_ROOT=<the "
                                     "toolkit>, with its libcudart.so present)",
                             CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10, rt / 1000, rt % 1000 / 10);
        }
        const std::string e = basalt::core::device_code_error();
        if (!e.empty()) {
            basalt::log::error("basalt generate", "this engine has no code for %s (sm_%d%d): %s - rebuild it for this "
                                 "card (build it for this GPU's architecture)", name, p.major, p.minor, e.c_str());
            return 1;
        }
    }
    basalt::core::ArenaExpertSource arena_src;
    basalt::core::ExpertSource* srcp = nullptr;
    if (g.dense()) {
        // a dense model has no experts: no source, arena or pool (the stages that read them skip themselves)
    } else if (o.mmap_experts) {
        // The low-RAM mode: the experts come from the model file through the OS cache instead of a pinned copy in
        // RAM, for a machine whose GPU holds most of them but whose RAM cannot hold them all.
        if (!src.open(expert_files.experts, g.n_layers, g.n_expert, err)) {
            return fatal_start_error(err);
        }
        std::vector<int32_t> layer_group;
        if (context.multi_gpu != nullptr && *context.multi_gpu && context.split_at != nullptr && !context.split_at->empty()) {
            layer_group.resize((size_t) g.n_layers, 0);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                int32_t st = 0;
                while ((size_t) st < context.split_at->size() && l >= (*context.split_at)[(size_t) st]) ++st;
                layer_group[(size_t) l] = st;
            }
        }
        const int64_t dedup = src.detect_layer_aliases(layer_group.empty() ? nullptr : &layer_group);
        if (dedup > 0) {
            if (context.expert_total_bytes != nullptr) *context.expert_total_bytes = src.expert_bytes();
            if (context.profile != nullptr && !context.profile->empty()) {
                auto& profile = *context.profile;
                const size_t total = (size_t) g.n_layers * (size_t) g.n_expert;
                std::vector<double> score(total, 0.0);
                std::vector<size_t> first_rank(total, profile.size());
                std::vector<uint8_t> seen(total, 0);
                for (size_t r = 0; r < profile.size(); ++r) {
                    const int64_t l = profile[r].first, e = profile[r].second;
                    if (l < 0 || e < 0 || l >= g.n_layers || e >= g.n_expert) continue;
                    const int64_t cl = src.canon_layer(l);
                    const size_t idx = (size_t) cl * (size_t) g.n_expert + (size_t) e;
                    score[idx] += 1.0 / (double) (r + 64);
                    if (r < first_rank[idx]) first_rank[idx] = r;
                    seen[idx] = 1;
                }
                std::vector<std::pair<int32_t, int32_t>> dedup_profile;
                dedup_profile.reserve(total);
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    if (src.canon_layer(l) != l) continue;
                    for (int64_t e = 0; e < g.n_expert; ++e) {
                        const size_t idx = (size_t) l * (size_t) g.n_expert + (size_t) e;
                        if (seen[idx]) dedup_profile.emplace_back((int32_t) l, (int32_t) e);
                    }
                }
                std::sort(dedup_profile.begin(), dedup_profile.end(), [&](const auto& a, const auto& b) {
                    const size_t ia = (size_t) a.first * (size_t) g.n_expert + (size_t) a.second;
                    const size_t ib = (size_t) b.first * (size_t) g.n_expert + (size_t) b.second;
                    if (score[ia] != score[ib]) return score[ia] > score[ib];
                    if (first_rank[ia] != first_rank[ib]) return first_rank[ia] < first_rank[ib];
                    return a < b;
                });
                const size_t before = profile.size();
                profile.swap(dedup_profile);
                if (o.peer_device >= 1 && o.peer_devices.size() == 1 && o.gpus.given.size() == 2) {
                    size_t at = 0, fill = 0;
                    (void) peer_hot_share_order(profile, o.gpus.given[1], at, fill);
                }
                basalt::log::info("basalt generate", "deduplicated expert profile: %zu -> %zu unique canonical pairs",
                                  before, profile.size());
            }
        }
        basalt::log::info("basalt generate", "experts via mmap%s",
                          o.resident_cpu_experts ? " (resident mode)" : " (--mmap-experts)");
        srcp = &src;
    } else {
        if (!arena_src.open(expert_files, g.n_layers, g.n_expert, /*threads=*/6, err, o.shared_expert_arena)) {
            return fatal_start_error(err);
        }
        if (!arena_src.ram_warning().empty())   // said before the load's numbers, which it explains
            basalt::log::warn("basalt generate", "%s", arena_src.ram_warning().c_str());
        basalt::log::info("basalt generate", "expert arena: %s", arena_src.note().c_str());
        if (arena_src.load_gib_per_second() > 0)   // 0: another engine had filled the shared arena
            basalt::log::info("basalt generate", "loaded %.2f GiB at %.2f GiB/s",
                         (double) basalt::kernels::cpu::expert_layout().total / (1024.0 * 1024 * 1024),
                         arena_src.load_gib_per_second());
        srcp = &arena_src;
    }
    // the pool is built once the start-up picks are known (below, with the resident RAM plan)
    std::optional<basalt::kernels::cpu::ExpertPool> pool_store;
    uint64_t auto_resident_bytes = 0;   // the start-up pick for the RAM copy (used when no budget is given)

    context.src = &src;
    context.arena_src = &arena_src;
    context.srcp = &srcp;
    context.pool_store = &pool_store;
    context.auto_resident_bytes = &auto_resident_bytes;
    return cache_size(context);
}

}
