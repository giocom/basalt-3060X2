// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = (BASALT_CUDA_CC >= 90 ? 4 : 3), ST_G = (BASALT_CUDA_CC >= 90 ? 4 : 2), MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST_G, 1, MW>();
    return k;
}

// Each warp loads activations for two row tiles and uses the same weight fragments across up to
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order.
constexpr int RS_W = (BASALT_CUDA_CC >= 90 ? 128 : 64), MW_W = (BASALT_CUDA_CC >= 90 ? 2 : 1), RS_WG = (BASALT_CUDA_CC >= 90 ? 64 : 32);
const Kernel& nvfp4_wide(int nt) {
#if BASALT_CUDA_CC >= 90
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, true>();
#else
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, false>();
#endif
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// Above 8 columns the warp owns matching gate and up tiles. At 17..32 columns one pair per warp
// keeps eight warps working on the 128-row line. The other paired widths use two pairs per warp.
// Short windows through 8 columns split the line across two 64-row blocks.
const Kernel& nvfp4_swiglu_wide(int nt) {
#if BASALT_CUDA_CC >= 90
    constexpr int pair_tiles = 4, pair_stages = 2;
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, true>(),
                        k4 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, true>(),
                        k8 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, true>();
#else
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST_G, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST_G, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST_G, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST_G, 4, MW_W, 2, false>();
#endif
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
