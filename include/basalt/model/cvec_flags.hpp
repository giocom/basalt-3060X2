// include/basalt/model/cvec_flags.hpp - control vector flags shared across session models (llama.cpp's GGUF format
// with --cvec-mode add|project and --cvec-dir per-layer|single:L).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace basalt::model {

struct CvecFlags {
    std::vector<std::pair<std::string, float>> files;   ///< --control-vector / --control-vector-scaled: (path, scale)
    int first = 0;                                      ///< --control-vector-layer-range first (0 = default 1)
    int last = 0;                                       ///< --control-vector-layer-range last (0 = default n_layers - 1)
    int mode = 1;                                       ///< --cvec-mode: 0 = project, 1 = add (matches flags.toml default)
    int single = -1;                                    ///< --cvec-dir: -1 = per-layer, >= 0 = single:L (project mode)
};

}  // namespace basalt::model
