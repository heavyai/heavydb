/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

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
