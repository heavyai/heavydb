// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;
namespace dense_sum_top_k {
constexpr size_t tile_rows = 2048;
constexpr size_t max_limit = 16;
constexpr size_t max_stride_words = 32;

inline size_t candidate_count(size_t rows, size_t limit) {
  return ((rows + tile_rows - 1) / tile_rows) * (limit + 1);
}

// Input and output consist of complete fixed-width rows. Output starts with
// a zero status word, set to nonzero if any sum requires general comparison.
int shortlist(const int8_t* data,
              int rows,
              int limit,
              int stride_words,
              int key_word,
              int8_t* output,
              CUstream_st* stream);
}  // namespace dense_sum_top_k
