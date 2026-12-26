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
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order. The tensor cores run
// a tile's columns whether rows fill them or not, so there is a kernel for every 8 columns up to 32, then every 16.
constexpr int RS_W = (BASALT_CUDA_CC >= 90 ? 128 : 64), MW_W = (BASALT_CUDA_CC >= 90 ? 2 : 1), RS_WG = (BASALT_CUDA_CC >= 90 ? 64 : 32);
const Kernel& nvfp4_wide(int nt) {
#if BASALT_CUDA_CC >= 90
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k3 = make_kernel<F, RS_W, 1, CH, ST, 3, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, true>(),
                        k6 = make_kernel<F, RS_W, 1, CH, ST, 3, MW_W, 2, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 3 ? k4 : nt > 2 ? k3 : nt > 1 ? k2 : k1;
#else
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
#endif
}

const Kernel& nvfp4_swiglu_wide(int nt, int64_t rows, int64_t K) {
#if BASALT_CUDA_CC >= 90
    if (nt <= 2 && rows == 19968 && K == 6656) {
        static const Kernel short1 = make_kernel<F, RS_WG, 2, CH, ST, 1, 1, 1, true>(),
                            short2 = make_kernel<F, RS_WG, 2, CH, ST, 2, 1, 1, true>();
        return nt == 1 ? short1 : short2;
    }
    constexpr int pair_tiles = 4, pair_stages = 2;
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, true>(),
                        k3 = make_kernel<F, RS_W, 2, CH, pair_stages, 3, 2, 1, true>(),
                        k4 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, true>(),
                        k6 = make_kernel<F, RS_W, 2, CH, pair_stages, 3, pair_tiles, 2, true>(),
                        k8 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 3 ? k4 : nt > 2 ? k3 : nt > 1 ? k2 : k1;
#else
    (void) rows; (void) K;
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST_G, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST_G, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST_G, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST_G, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
#endif
}

}  // namespace basalt::kernels::wgemm::detail
