// include/basalt/kernels/head_topk.hpp - a draft block's candidates: the 16 likeliest rows of a row-scaled int8 head (the
// pack's head_i8 rows, held as bit planes: kernels/i8p.cuh, then FP32 row scales) for each column of BF16 activations,
// without the logits: producer blocks of 64 rows score a tile of columns on BF16 tensor cores (the codes widened exactly)
// and keep each column's best 16 as score/id keys, merged in rounds of 32 groups.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: its fused linear top-k (src/ops/linear/topk/fp8/kernel/mma.cuh,
// merge.cu) on its FP8 row-scaled head. See THIRD_PARTY_LICENSES.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::head_topk {

constexpr int kHidden = 2048, kHiddenQ80 = 2560, kHiddenMg = 6656, kTop = 16;

/// The device scratch of calls of up to `max_columns` columns over `rows` head rows.
size_t scratch_bytes(int64_t rows, int max_columns);

/// For column c < columns: source row r(c) = (c / per) * block + (block - per) + c % per of `x` (BF16 [..][kHidden]; per =
/// block: every row) gets the head's 16 best rows by score code . x * scale in `out` + r(c) * stride, row_logprobs'
/// layout: [0], [1] zero, [2 + 2j] the j-th row (int bits), [3 + 2j] its score, the best first, the lower row on a tie.
/// `row_ids` (device, `rows` entries; null: every row of the head, `rows` of them): the rows the call scores, position p
/// scoring head row row_ids[p] (a negative entry scores nothing) and naming it by that row. A list whose length is a
/// multiple of 128 takes the few-column producers.
void run(const uint16_t* x, int columns, int block, int per, const uint8_t* planes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream);

/// Bytes for the 2-bit screening copy of `rows` listed rows, and scratch for run_screened over up to `max_columns`.
size_t screen_bytes(int64_t rows);
size_t screen_scratch_bytes(int64_t rows, int max_columns);

/// Pack copy rows [row0, row0 + n) into `screen` (screen_bytes(n_cap) bytes) from `planes` and `row_scales`.
/// When `row_ids` is non-null, copy row r is packed from head row row_ids[r]; a negative entry leaves the row unchanged.
void screen_pack(const uint8_t* planes, const float* row_scales, const int32_t* row_ids, int64_t row0, int64_t n,
                 void* screen, int64_t n_cap, void* stream);

/// Two-stage screened top-16 per column: quantizes BF16 activations, streams the 2-bit copy once per chunk of up to 32
/// columns on int8 tensor cores, and rescores each column's near-best candidates (up to 128) exactly from `planes` and
/// `row_scales`. Same mapping and output layout as `run`.
void run_screened(const uint16_t* x, int columns, int block, int per, const void* screen, const uint8_t* planes,
                  const float* row_scales, const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch,
                  void* stream);

/// Generalized 2-bit screening buffer / scratch sizing for hidden width `hidden` (kHidden or kHiddenQ80).
size_t screen_bytes_for(int64_t rows, int hidden);
size_t screen_scratch_bytes_for(int64_t rows, int max_columns, int hidden);

/// Pack copy rows [row0, row0 + n) into `screen` (screen_bytes_for(n_cap, kHiddenQ80) bytes) from a Q8_0 bit-plane
/// head (`q80p.cuh`, n_in = kHiddenQ80 = 2560).
void screen_pack_q80p(const uint8_t* q80p_weights, const int32_t* row_ids, int64_t row0, int64_t n, void* screen,
                      int64_t n_cap, void* stream);

/// Two-stage screened top-16 per column for a Q8_0 bit-plane head (n_in = kHiddenQ80 = 2560): 2-bit tensor-core screen
/// over `rows` rows, then exact Q8_0 rescore of each column's near-best candidates (up to 128).
void run_screened_q80p(const uint16_t* x, int columns, int block, int per, const void* screen,
                       const uint8_t* q80p_weights, const int32_t* row_ids, int64_t rows, float* out, int stride,
                       void* scratch, void* stream);

/// 1-bit sign screen + exact NVFP4 rescore for Muse-Glimmer (hidden = kHiddenMg = 6656), single-GPU or TP=2 P2P.
size_t nvfp4_screen_bytes(int64_t rows, int hidden);
size_t nvfp4_screen_scratch_bytes(int64_t rows, int max_columns, int hidden);
void nvfp4_screen_pack(const uint8_t* h0_w, int64_t vr0, const uint8_t* h1_w, int64_t vr1, const float* h_scale,
                       int64_t n_vocab, int hidden, void* screen, void* stream);
void run_screened_nvfp4(const uint16_t* x, int columns, int hidden, const void* screen,
                        const uint8_t* h0_w, int64_t vr0, const uint8_t* h1_w, int64_t vr1,
                        const float* h_scale, int64_t n_vocab, float* out, int stride, void* scratch, void* stream);

}  // namespace basalt::kernels::head_topk
