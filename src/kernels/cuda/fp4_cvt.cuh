#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu).
// Software fallbacks for < sm_89 / < sm_100 (Ampere sm_86).

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    // Register-only PRMT LUT for sm_86: avoids local-memory stack spill (ld.local) of kMag[8].
    // All 8 E2M1 FP16 magnitudes have 0x00 low byte and fit in two 32-bit registers:
    // {0x00, 0x38, 0x3C, 0x3E} and {0x40, 0x42, 0x44, 0x46}.
    const uint32_t sel_lo = (w & 0x7u) | ((w >> 4) & 0x70u) | ((w >> 8) & 0x700u) | ((w >> 12) & 0x7000u);
    const uint32_t sel_hi = ((w >> 4) & 0x7u) | ((w >> 8) & 0x70u) | ((w >> 12) & 0x700u) | ((w >> 16) & 0x7000u);
    const uint32_t lo_h = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((w & 0x08080808u) << 4);
    const uint32_t hi_h = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (w & 0x80808080u);
    const uint32_t p01 = __byte_perm(lo_h, hi_h, 0x5140u);
    const uint32_t p23 = __byte_perm(lo_h, hi_h, 0x7362u);
    d[0] = __byte_perm(p01, 0u, 0x1404u);
    d[1] = __byte_perm(p01, 0u, 0x3424u);
    d[2] = __byte_perm(p23, 0u, 0x1404u);
    d[3] = __byte_perm(p23, 0u, 0x3424u);
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#else
    auto e4m3_to_f16 = [](uint32_t b) -> uint32_t {
        const uint32_t s = (b & 0x80u) << 8;
        const uint32_t v = b & 0x7Fu;
        const uint32_t norm = (v << 7) + 0x2000u;
        const uint32_t sub = (__byte_perm(0x1E1C1800u, 0x23222120u, v & 7u) & 0xFFu) << 8;
        return (v == 0x7Fu) ? 0x7FFFu : (s | ((v < 8u) ? sub : norm));
    };
    lo = e4m3_to_f16(w & 0xFFu) | (e4m3_to_f16((w >> 8) & 0xFFu) << 16);
    hi = e4m3_to_f16((w >> 16) & 0xFFu) | (e4m3_to_f16((w >> 24) & 0xFFu) << 16);
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
#else
    uint32_t lo, hi;
    e4m3x4_f16x2(db & 0xFFFFu, lo, hi);
    return *reinterpret_cast<const __half2*>(&lo);
#endif
}

}  // namespace basalt::kernels
