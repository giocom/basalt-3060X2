// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

namespace basalt::models::qwen4exp::serve {

void Session::between_requests() {
    if (!profile_save_due(!e_.heat.empty(), e_.o.expert_profile_save_min, e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic");
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    if (heat.empty()) return;
    std::vector<uint8_t> resident =
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    std::vector<double> heat_full;
    const std::vector<double>* heat_ptr = &heat;
    if (srcp != nullptr && srcp->has_layer_aliases()) {
        heat_full = heat;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t cl = srcp->canon_layer(l);
            if (cl == l) continue;
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const size_t dst = (size_t) (l * g.n_expert + ex);
                const size_t src_i = (size_t) (cl * g.n_expert + ex);
                if (dst < resident.size() && src_i < resident.size()) resident[dst] = resident[src_i];
                if (dst < heat_full.size() && src_i < heat_full.size()) heat_full[dst] = heat_full[src_i];
            }
        }
        heat_ptr = &heat_full;
    }
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, *heat_ptr,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, o.model, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

}  // namespace basalt::models::qwen4exp::serve
