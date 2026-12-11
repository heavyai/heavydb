/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/WideDecimalSumState.h"

#define DEFINE_WIDE_ADDITIVE(op, policy)                                                 \
  extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_##op(uint64_t* d0,            \
                                                                uint64_t* d1,            \
                                                                uint64_t* d2,            \
                                                                uint64_t* d3,            \
                                                                uint64_t* count,         \
                                                                uint64_t s0,             \
                                                                uint64_t s1,             \
                                                                uint64_t s2,             \
                                                                uint64_t s3,             \
                                                                uint64_t src_count) {    \
    wide_decimal_sum::merge_private<wide_decimal_sum::CountPolicy::policy>(              \
        {{d0, d1, d2, d3}, count}, {{{s0, s1, s2, s3}}, src_count});                     \
  }                                                                                      \
  extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_##op##_shared(                \
      uint64_t* d0,                                                                      \
      uint64_t* d1,                                                                      \
      uint64_t* d2,                                                                      \
      uint64_t* d3,                                                                      \
      uint64_t* count,                                                                   \
      uint64_t s0,                                                                       \
      uint64_t s1,                                                                       \
      uint64_t s2,                                                                       \
      uint64_t s3,                                                                       \
      uint64_t src_count) {                                                              \
    wide_decimal_sum::merge_shared<wide_decimal_sum::CountPolicy::policy>(               \
        {{d0, d1, d2, d3}, count}, {{{s0, s1, s2, s3}}, src_count});                     \
  }                                                                                      \
  extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_##op##_row_shared(            \
      int8_t* dst, const int8_t* src) {                                                  \
    wide_decimal_sum::merge_strided_shared<wide_decimal_sum::CountPolicy::policy>(       \
        reinterpret_cast<uint64_t*>(dst), 1, reinterpret_cast<const uint64_t*>(src), 1); \
  }

DEFINE_WIDE_ADDITIVE(sum, Presence)
DEFINE_WIDE_ADDITIVE(avg, Rows)
#undef DEFINE_WIDE_ADDITIVE

// Included once in each native runtime. No SQL target selects this ABI until
// its descriptor and reducers carry all five slots.
extern "C" RUNTIME_EXPORT DEVICE void agg_wide_decimal_sum_shared(uint64_t* d0,
                                                                  uint64_t* d1,
                                                                  uint64_t* d2,
                                                                  uint64_t* d3,
                                                                  uint64_t* seen,
                                                                  const uint64_t lo,
                                                                  const uint64_t hi) {
  wide_decimal_sum::update_shared({{d0, d1, d2, d3}, seen}, {{lo, hi}});
}
