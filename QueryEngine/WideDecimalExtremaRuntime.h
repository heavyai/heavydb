/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/WideDecimalExtremaState.h"

// Keep host lock code out of GPU query IR: each GPU call resolves to the
// CUDA implementation in the runtime fatbin, including its warp vote.
#define DEFINE_WIDE_EXTREMUM(op, minimum)                                                \
  extern "C" RUNTIME_EXPORT NEVER_INLINE DEVICE void merge_wide_decimal_##op(            \
      uint64_t* d0,                                                                      \
      uint64_t* d1,                                                                      \
      uint64_t* d2,                                                                      \
      uint64_t* d3,                                                                      \
      uint64_t* seen,                                                                    \
      uint64_t s0,                                                                       \
      uint64_t s1,                                                                       \
      uint64_t s2,                                                                       \
      uint64_t s3,                                                                       \
      uint64_t valid) {                                                                  \
    wide_decimal_extrema::merge_private<minimum>({{d0, d1, d2, d3}, seen},               \
                                                 {{{s0, s1, s2, s3}}, valid});           \
  }                                                                                      \
  extern "C" RUNTIME_EXPORT NEVER_INLINE DEVICE void merge_wide_decimal_##op##_shared(   \
      uint64_t* d0,                                                                      \
      uint64_t* d1,                                                                      \
      uint64_t* d2,                                                                      \
      uint64_t* d3,                                                                      \
      uint64_t* seen,                                                                    \
      uint64_t s0,                                                                       \
      uint64_t s1,                                                                       \
      uint64_t s2,                                                                       \
      uint64_t s3,                                                                       \
      uint64_t valid) {                                                                  \
    wide_decimal_extrema::merge_shared<minimum>({{d0, d1, d2, d3}, seen},                \
                                                {{{s0, s1, s2, s3}}, valid});            \
  }                                                                                      \
  extern "C" RUNTIME_EXPORT NEVER_INLINE                                                 \
      DEVICE void merge_wide_decimal_##op##_row_shared(int8_t* dst, const int8_t* src) { \
    wide_decimal_extrema::merge_strided_shared<minimum>(                                 \
        reinterpret_cast<uint64_t*>(dst), 1, reinterpret_cast<const uint64_t*>(src), 1); \
  }

DEFINE_WIDE_EXTREMUM(min, true)
DEFINE_WIDE_EXTREMUM(max, false)
#undef DEFINE_WIDE_EXTREMUM
