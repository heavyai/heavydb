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

namespace wide_decimal_sum {
template <CountPolicy policy>
DEVICE inline void add_grouped_i64(const Slots dst,
                                   uint64_t coefficient,
                                   const uint64_t valid,
                                   const uint32_t safe_lanes) {
  if (!valid) {
    return;
  }
#ifdef __CUDA_ARCH__
  uint64_t rows = 1;
#if __CUDA_ARCH__ >= 800
  const auto active = __activemask();
  const auto peers =
      __match_any_sync(active, reinterpret_cast<unsigned long long>(dst.words[0]));
  const auto n = static_cast<uint32_t>(__popc(peers));
  if (n > 1 && n <= safe_lanes) {
    // Redux supports 32-bit elements. Digits of at most 27 bits cannot
    // overflow across a warp; their unsigned reconstruction adds modulo 2^64.
    // The caller's checked coefficient bound makes that the exact signed sum.
    constexpr uint32_t mask = (uint32_t{1} << 27) - 1;
    const auto lo = __reduce_add_sync(peers, static_cast<uint32_t>(coefficient) & mask);
    const auto mid =
        __reduce_add_sync(peers, static_cast<uint32_t>(coefficient >> 27) & mask);
    const auto hi = __reduce_add_sync(peers, static_cast<uint32_t>(coefficient >> 54));
    if ((threadIdx.x & 31u) != static_cast<uint32_t>(__ffs(peers) - 1)) {
      return;
    }
    coefficient = uint64_t{lo} + (uint64_t{mid} << 27) + (uint64_t{hi} << 54);
    rows = n;
  }
#endif
  const uint64_t sign = uint64_t{0} - (coefficient >> 63);
  merge_shared<policy>(dst, {{{coefficient, sign, sign, sign}}, rows});
#else
  add_i64_shared<policy>(dst, coefficient);
#endif
}
}  // namespace wide_decimal_sum

#define DEFINE_GROUPED_DECIMAL_I64(op, policy)                                \
  extern "C" RUNTIME_EXPORT DEVICE void agg_grouped_decimal_##op##_i64(       \
      uint64_t* d0,                                                           \
      uint64_t* d1,                                                           \
      uint64_t* d2,                                                           \
      uint64_t* d3,                                                           \
      uint64_t* count,                                                        \
      uint64_t coefficient,                                                   \
      uint64_t valid,                                                         \
      uint32_t safe_lanes) {                                                  \
    wide_decimal_sum::add_grouped_i64<wide_decimal_sum::CountPolicy::policy>( \
        {{d0, d1, d2, d3}, count}, coefficient, valid, safe_lanes);           \
  }

DEFINE_GROUPED_DECIMAL_I64(sum, Presence)
DEFINE_GROUPED_DECIMAL_I64(avg, Rows)
#undef DEFINE_GROUPED_DECIMAL_I64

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
