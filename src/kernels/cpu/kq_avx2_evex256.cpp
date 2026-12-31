// src/kernels/cpu/kq_avx2_evex256.cpp - kq_avx2_rows.inc built with EVEX 256-bit AVX-512VL+VNNI (`vpdpbusd/vpdpwssd ymm`),
// emitting zero 512-bit ZMM instructions to avoid Cascade Lake License 2 turbo downclocking.
// Only called behind cpu_avx512_novbmi_ok().
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#define _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32
#define _mm256_dpwssd_avx_epi32 _mm256_dpwssd_epi32
#define BASALT_KQ_AVX2_VNNI 1
#define BASALT_KQ_EXPORT(name) name##_evex256
#include "kq_avx2_rows.inc"
