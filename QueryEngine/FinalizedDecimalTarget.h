/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/WideDecimal.h"

#include <cstddef>
#include <iosfwd>
#include <optional>
#include <stdexcept>

namespace result_set {

// A finalized result, not an aggregate state. The coefficient is scaled by 10^-scale.
struct FinalizedDecimalTarget {
  std::optional<wide_decimal::Int128> coefficient;
  int32_t scale;
};

std::ostream& operator<<(std::ostream& out, const FinalizedDecimalTarget& target);

struct FinalizedDecimalSlots {
  wide_decimal::Int128 coefficient;
  uint64_t valid;
};
static_assert(sizeof(FinalizedDecimalSlots) == 24 &&
              offsetof(FinalizedDecimalSlots, valid) == 16);

// The caller must have an explicit three-slot layout; precision does not imply it.
inline FinalizedDecimalTarget readFinalizedDecimal(const FinalizedDecimalSlots& slots,
                                                   const int32_t scale) {
  if (scale < 0 || scale > 38 || slots.valid > 1) {
    throw std::invalid_argument("Invalid finalized DECIMAL scale or validity");
  }
  return {
      slots.valid ? std::optional<wide_decimal::Int128>(slots.coefficient) : std::nullopt,
      scale};
}

}  // namespace result_set
