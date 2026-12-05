/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/FinalizedDecimalTarget.h"

#include <arrow/api.h>

#include <charconv>
#include <cstring>

namespace result_set {

inline arrow::Decimal128 decimalCoefficient(const wide_decimal::Int128& coefficient) {
  int64_t high;
  std::memcpy(&high, &coefficient.words[1], sizeof(high));
  return arrow::Decimal128(high, coefficient.words[0]);
}

// Convert the finalized scaled value once, not each limb or an intermediate term.
inline double presentDecimalAsDouble(const wide_decimal::Int128& coefficient,
                                     const int32_t scale) {
  const auto decimal = decimalCoefficient(coefficient).ToString(scale);
  double result;
  const auto end = decimal.data() + decimal.size();
  const auto parsed = std::from_chars(decimal.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::runtime_error("Cannot present wide DECIMAL as DOUBLE");
  }
  return result;
}

inline arrow::Status appendFinalizedDecimal(arrow::Decimal128Builder& builder,
                                            const FinalizedDecimalTarget& target,
                                            const bool nullable) {
  const auto& type = static_cast<const arrow::Decimal128Type&>(*builder.type());
  if (type.scale() != target.scale || target.scale < 0 ||
      target.scale > type.precision()) {
    return arrow::Status::Invalid("Finalized DECIMAL and Arrow field scales differ");
  }
  if (!target.coefficient) {
    return nullable ? builder.AppendNull()
                    : arrow::Status::Invalid("NULL in a NOT NULL DECIMAL field");
  }
  const auto value = decimalCoefficient(*target.coefficient);
  if (!value.FitsInPrecision(type.precision())) {
    return arrow::Status::Invalid("Finalized DECIMAL exceeds Arrow field precision");
  }
  return builder.Append(value);
}

inline FinalizedDecimalTarget readArrowDecimal(const arrow::Decimal128Array& array,
                                               const int64_t row) {
  if (row < 0 || row >= array.length()) {
    throw std::out_of_range("DECIMAL row is outside the Arrow array");
  }
  const auto& type = static_cast<const arrow::Decimal128Type&>(*array.type());
  const auto scale = type.scale();
  if (scale < 0 || scale > type.precision()) {
    throw std::invalid_argument("Arrow scale cannot be represented by SQL DECIMAL");
  }
  if (array.IsNull(row)) {
    return {std::nullopt, scale};
  }
  const arrow::Decimal128 value(array.GetValue(row));
  return {
      wide_decimal::Int128{{value.low_bits(), static_cast<uint64_t>(value.high_bits())}},
      scale};
}

}  // namespace result_set
