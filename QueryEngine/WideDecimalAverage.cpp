/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "QueryEngine/WideDecimalAverage.h"

#include <boost/multiprecision/cpp_int.hpp>

#include <iterator>
#include <limits>
#include <stdexcept>

namespace wide_decimal {

double average_to_double(const Int256& sum,
                         const uint64_t count,
                         const unsigned source_scale) {
  using boost::multiprecision::cpp_int;
  using boost::multiprecision::cpp_rational;
  static_assert(std::numeric_limits<double>::is_iec559 &&
                std::numeric_limits<double>::digits == 53 &&
                std::numeric_limits<double>::max_exponent == 1024);
  if (!count || source_scale > 76) {
    throw std::invalid_argument("Invalid wide decimal AVG count or source scale");
  }
  cpp_int numerator;
  import_bits(numerator, std::begin(sum.words), std::end(sum.words), 64, false);
  if (sum.words[3] >> 63) {
    numerator -= cpp_int(1) << 256;
  }
  const cpp_int denominator = count * pow(cpp_int(10), source_scale);
  // Unbounded cpp_rational rounds the quotient to nearest, ties to even. Every
  // nonzero result in this domain is normal, including 1 / (UINT64_MAX * 10^76).
  return cpp_rational(numerator, denominator).convert_to<double>();
}

}  // namespace wide_decimal
