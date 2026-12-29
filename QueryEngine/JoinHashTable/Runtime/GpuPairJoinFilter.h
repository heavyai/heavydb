/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda.h>
#include <cstdint>

namespace gpu_pair_filter {
constexpr uint32_t kFirst = 0x9e3779b1u;
constexpr uint32_t kSecond = 0x85ebca77u;
constexpr uint32_t kMaxWords = 1u << 19;
constexpr uint32_t kWordShift = 13;
constexpr uint32_t kBitShift = 8;
static_assert((UINT32_MAX >> kWordShift) == kMaxWords - 1);

// Cost gate, not a correctness requirement. Amortize a scan of the build table
// over many probes. Bound the scratch allocation to 2 MiB on each device.
constexpr uint32_t word_count(uint64_t slots, uint64_t probes_per_device) {
  if (!slots || slots > (1u << 22) || probes_per_device < (1u << 20) ||
      probes_per_device / slots < 32) {
    return 0;
  }
  uint32_t words = 1;
  while (words < kMaxWords && words * 2 < slots) {
    words *= 2;
  }
  return words;
}

void build(int8_t* table, uint32_t slots, uint32_t count, CUstream stream);
}  // namespace gpu_pair_filter
