/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/WideDecimal.h"

namespace wide_decimal {
// For p <= 18 the minimum i64 is outside the entire declared numeric domain.
// Use it to signal failure; the IR caller handles SQL NULL separately.
HOST DEVICE inline int64_t narrow_cast(Int256 term,
                                       unsigned source_scale,
                                       unsigned precision,
                                       unsigned target_scale) {
  Int128 result;
  if (precision > 18 ||
      finalize(term, source_scale, precision, target_scale, result) != Status::Ok) {
    return INT64_MIN;
  }
  return result.words[1] ? -static_cast<int64_t>(uint64_t(0) - result.words[0])
                         : static_cast<int64_t>(result.words[0]);
}
}  // namespace wide_decimal
