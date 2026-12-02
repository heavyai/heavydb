/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/WideDecimalSumState.h"

extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_sum(uint64_t* d0,
                                                             uint64_t* d1,
                                                             uint64_t* d2,
                                                             uint64_t* d3,
                                                             uint64_t* seen,
                                                             const uint64_t s0,
                                                             const uint64_t s1,
                                                             const uint64_t s2,
                                                             const uint64_t s3,
                                                             const uint64_t src_seen) {
  wide_decimal_sum::merge_private({{d0, d1, d2, d3}, seen},
                                  {{{s0, s1, s2, s3}}, src_seen});
}

extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_sum_row_shared(
    int8_t* dst,
    const int8_t* src) {
  wide_decimal_sum::merge_strided_shared(
      reinterpret_cast<uint64_t*>(dst), 1, reinterpret_cast<const uint64_t*>(src), 1);
}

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

extern "C" RUNTIME_EXPORT DEVICE void merge_wide_decimal_sum_shared(
    uint64_t* d0,
    uint64_t* d1,
    uint64_t* d2,
    uint64_t* d3,
    uint64_t* seen,
    const uint64_t s0,
    const uint64_t s1,
    const uint64_t s2,
    const uint64_t s3,
    const uint64_t src_seen) {
  wide_decimal_sum::merge_shared({{d0, d1, d2, d3}, seen},
                                 {{{s0, s1, s2, s3}}, src_seen});
}
