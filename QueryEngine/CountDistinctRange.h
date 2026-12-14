/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

// Zero means that an exact bitmap has no representable positive bit count.
constexpr int64_t count_distinct_bitmap_bits(const int64_t min,
                                             const int64_t max,
                                             const int64_t bucket = 0) {
  if (max < min || bucket < 0) {
    return 0;
  }
  // Ordered int64_t endpoints can be up to UINT64_MAX apart.
  const auto span = static_cast<uint64_t>(max) - static_cast<uint64_t>(min);
  const auto last_bit = bucket ? span / static_cast<uint64_t>(bucket) : span;
  return last_bit < static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
             ? static_cast<int64_t>(last_bit) + 1
             : 0;
}

// Saturation preserves an inclusive comparison with any size_t budget.
constexpr size_t count_distinct_saturating_product(const size_t a, const size_t b) {
  constexpr auto limit = std::numeric_limits<size_t>::max();
  return b && a > limit / b ? limit : a * b;
}

constexpr bool count_distinct_bitmap_budget_reached(const size_t bits,
                                                    const size_t sub_bitmaps,
                                                    const bool gpu,
                                                    const size_t groups,
                                                    const size_t budget_bytes) {
  size_t bytes = bits / 8 + (bits % 8 != 0);
  if (gpu || sub_bitmaps > 1) {
    bytes = (bytes + 7) & ~size_t(7);
  }
  return count_distinct_saturating_product(
             count_distinct_saturating_product(bytes, sub_bitmaps), groups) >=
         budget_bytes;
}
