// src/kernels/cpu/iq1_avx2_evex256.cpp - iq1_avx2_rows.inc built with EVEX 256-bit AVX-512VL+VNNI (`vpdpbusd ymm`)
// and BMI2, emitting zero 512-bit ZMM instructions to avoid Cascade Lake License 2 turbo downclocking.
// Only called behind cpu_avx512_novbmi_ok().
#include "basalt/kernels/cpu/iq1_avx2.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32
#define BASALT_IQ1_VNNI 1
#define BASALT_IQ1_BMI2 1
#define BASALT_IQ1_EXPORT(name) name##_evex256
#include "iq1_avx2_rows.inc"
