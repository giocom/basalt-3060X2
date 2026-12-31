// src/kernels/cpu/iq_avx2_evex256.cpp - iq_avx2_rows.inc built with EVEX 256-bit AVX-512VL+VNNI (`vpdpbusd/vpdpwssd ymm`)
// and BMI2, emitting zero 512-bit ZMM instructions to avoid Cascade Lake License 2 turbo downclocking.
// Only called behind cpu_avx512_novbmi_ok().
#include "basalt/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#define _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32
#define _mm256_dpwssd_avx_epi32 _mm256_dpwssd_epi32
#define BASALT_IQ_VNNI 1
#define BASALT_IQ_BMI2 1
#define BASALT_IQ_EXPORT(name) name##_evex256
#include "iq_avx2_rows.inc"
