// src/kernels/cpu/nvfp4_avx2_evex256.cpp - nvfp4_avx2_rows.inc built with EVEX 256-bit AVX-512VL+VNNI (`vpdpbusd ymm`),
// emitting zero 512-bit ZMM instructions to avoid Cascade Lake License 2 turbo downclocking.
// Only called behind cpu_avx512_novbmi_ok().
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#define _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32
#define BASALT_NVFP4_VNNI_INT8 0
#define BASALT_NVFP4_VNNI 1
#define BASALT_NVFP4_EXPORT(name) name##_evex256
#include "nvfp4_avx2_rows.inc"
