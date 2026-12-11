/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "QueryEngine/WideDecimalAverage.h"
#include "Shared/WideDecimal.h"

#include <gtest/gtest.h>
#include <boost/multiprecision/cpp_int.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace {
using boost::multiprecision::cpp_int;
using namespace wide_decimal;

template <typename T>
cpp_int integer(const T& x) {
  constexpr unsigned count = sizeof(x.words) / sizeof(uint64_t);
  cpp_int value = (x.words[count - 1] >> 63) ? -1 : 0;
  for (unsigned i = count; i--;) {
    value = value * (cpp_int(1) << 64) + x.words[i];
  }
  return value;
}

Int256 coefficient(cpp_int x) {
  Int256 out;
  const cpp_int modulus = cpp_int(1) << 256;
  EXPECT_TRUE(x >= -modulus / 2 && x < modulus / 2);
  if (x < 0) {
    x += modulus;
  }
  for (auto& limb : out.words) {
    limb = static_cast<uint64_t>(x & ((cpp_int(1) << 64) - 1));
    x >>= 64;
  }
  return out;
}

cpp_int pow10(unsigned n) {
  cpp_int p = 1;
  while (n--) {
    p *= 10;
  }
  return p;
}

void check_conversion(const Int256 input, unsigned from, unsigned p, unsigned to) {
  const cpp_int x = integer(input);
  cpp_int expected = abs(x);
  if (from > to) {
    const auto divisor = pow10(from - to);
    expected = (expected + divisor / 2) / divisor;
  } else {
    expected *= pow10(to - from);
  }
  Int128 output{{23, 45}};
  const auto status = finalize(input, from, p, to, output);
  if (expected >= pow10(p)) {
    EXPECT_EQ(Status::Overflow, status);
    EXPECT_EQ(23u, output.words[0]);
    EXPECT_EQ(45u, output.words[1]);
  } else {
    ASSERT_EQ(Status::Ok, status);
    EXPECT_EQ(x < 0 ? -expected : expected, integer(output));
  }
}

TEST(WideDecimal, SignedProductAndExtension) {
  constexpr auto min = std::numeric_limits<int64_t>::min();
  constexpr auto max = std::numeric_limits<int64_t>::max();
  const std::array<int64_t, 9> xs{
      min, min + 1, -INT64_C(4294967296), -1, 0, 1, INT64_C(4294967296), max - 1, max};
  auto check = [](int64_t a, int64_t b) {
    const cpp_int expected = cpp_int(a) * b;
    auto product = multiply(a, b);
    EXPECT_EQ(expected, integer(product));
    EXPECT_EQ(expected, integer(extend(product)));
  };
  for (auto a : xs) {
    for (auto b : xs) {
      check(a, b);
    }
  }
  std::mt19937_64 engine(4407);
  std::uniform_int_distribution<int64_t> distribution(min, max);
  for (int i = 0; i < 600; ++i) {
    auto a = distribution(engine);
    check(a, distribution(engine));
  }
}

TEST(WideDecimal, SignedMergeAndCancellation) {
  const auto max = std::numeric_limits<int64_t>::max();
  const auto pos = multiply(max, max);
  const auto neg = multiply(max, -max);
  Int256 partial{}, cancellations{};
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(accumulate(partial, pos));
    ASSERT_TRUE(accumulate(cancellations, neg));
  }
  EXPECT_EQ(cpp_int(8) * max * max, integer(partial));  // Also exceeds signed 128.
  ASSERT_TRUE(add(partial, cancellations));
  EXPECT_EQ(0, integer(partial));

  const cpp_int sign = cpp_int(1) << 255;
  for (int step : {-1, 1}) {
    const cpp_int endpoint = step < 0 ? cpp_int(-sign) : cpp_int(sign - 1);
    auto total = coefficient(endpoint);
    EXPECT_FALSE(add(total, coefficient(step)));
    EXPECT_EQ(endpoint, integer(total));
    EXPECT_TRUE(add(total, coefficient(-step)));
    EXPECT_EQ(endpoint - step, integer(total));
  }
}

TEST(WideDecimal, WideSumAndFinalRounding) {
  Int256 total{};
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(accumulate(total, multiply(INT64_C(7567369190000), 1000000)));
  }
  Int128 raw;
  ASSERT_EQ(Status::Ok, finalize(total, 12, 38, 12, raw));
  EXPECT_EQ(cpp_int("60538953520000000000"), integer(raw));
  ASSERT_EQ(Status::Ok, finalize(total, 12, 18, 2, raw));
  EXPECT_EQ(INT64_C(6053895352), integer(raw));
  EXPECT_EQ(integer(multiply(200, 150)), integer(multiply(300, 100)));

  for (int s : {-1, 1}) {
    // 0.0049 + 0.0049 rounds to 0.01 after accumulation.
    Int256 v{};
    ASSERT_TRUE(accumulate(v, multiply(s * 49, 1)));
    ASSERT_TRUE(add(v, v));
    ASSERT_EQ(Status::Ok, finalize(v, 4, 2, 2, raw));
    EXPECT_EQ(s, integer(raw));
    check_conversion(coefficient(s * 9995), 3, 3, 2);  // Rounding carry past p.
    for (unsigned k : {1u, 9u, 10u, 18u, 19u, 38u, 76u}) {
      const cpp_int half = pow10(k) / 2;
      for (int d : {-1, 0, 1}) {
        check_conversion(coefficient(s * (half + d)), k, 38, 0);
      }
    }
    for (unsigned p : {1u, 18u, 19u, 38u}) {
      check_conversion(coefficient(s * (pow10(p) - 1)), 0, p, 0);
      check_conversion(coefficient(s * pow10(p)), 0, p, 0);
    }
  }
  check_conversion(coefficient(-(cpp_int(1) << 255)), 76, 38, 0);
  check_conversion(coefficient((cpp_int(1) << 255) - 1), 0, 38, 38);
  raw = {{11, 17}};
  for (auto args :
       {std::array<unsigned, 3>{0, 0, 0}, {0, 39, 0}, {0, 5, 6}, {77, 38, 0}}) {
    EXPECT_EQ(Status::InvalidType, finalize(total, args[0], args[1], args[2], raw));
    EXPECT_EQ(11u, raw.words[0]);
    EXPECT_EQ(17u, raw.words[1]);
  }
}

TEST(WideDecimal, PartitionAndScaleOracle) {
  std::mt19937_64 rand(4091);
  for (int i = 0; i < 1200; ++i) {
    const Int256 x{{rand(), rand(), rand(), rand()}};
    const Int256 y{{rand(), rand(), rand(), rand()}};
    const cpp_int expected = integer(x) + integer(y);
    const cpp_int sign = cpp_int(1) << 255;
    auto sum = x;
    const bool fits = expected >= -sign && expected < sign;
    EXPECT_EQ(fits, add(sum, y));
    EXPECT_EQ(fits ? expected : integer(x), integer(sum));
    const unsigned from = rand() % 77;
    const unsigned precision = 1 + rand() % 38;
    const unsigned to = rand() % (precision + 1);
    check_conversion(sum, from, precision, to);
    check_conversion(extend(multiply(int64_t(i) - 600, int64_t(i))), from, precision, to);
  }
}

TEST(WideDecimalAverage, RoundsFullRatioAtAdjacentMidpoints) {
  constexpr uint64_t count = uint64_t{1} << 54;
  struct Midpoint {
    uint64_t numerator;
    double lower, even, upper;
  };
  for (const auto& m :
       {Midpoint{count + 2, 1.0, 1.0, 0x1.0000000000001p0},
        Midpoint{
            count + 6, 0x1.0000000000001p0, 0x1.0000000000002p0, 0x1.0000000000002p0},
        Midpoint{2 * count - 2, 0x1.fffffffffffffp0, 2.0, 2.0}}) {
    const cpp_int midpoint = m.numerator * pow10(50);
    for (int sign : {-1, 1}) {
      // One coefficient unit decides the rounding direction. Converting the
      // sum to binary64 before division loses that distinction.
      for (int delta : {-1, 0, 1}) {
        const auto input = coefficient(sign * (midpoint + delta));
        const double expected = sign * (delta < 0   ? m.lower
                                        : delta > 0 ? m.upper
                                                    : m.even);
        EXPECT_EQ(expected, average_to_double(input, count, 50));
      }
    }
  }
}

// Express a normal positive binary64 exactly in units of the smallest subnormal.
cpp_int binary64_units(uint64_t bits) {
  constexpr uint64_t hidden = uint64_t{1} << 52;
  return cpp_int(hidden | (bits & (hidden - 1))) << ((bits >> 52) - 1);
}

TEST(WideDecimalAverage, ExactRoundingIntervalOracle) {
  auto check = [](const Int256& input, uint64_t count, unsigned scale) {
    const double result = average_to_double(input, count, scale);
    const cpp_int n = integer(input);
    EXPECT_EQ(n < 0, std::signbit(result));
    if (!n) {
      EXPECT_EQ(0.0, result);
      return;
    }
    const double mag = std::abs(result);
    ASSERT_GE(mag, 0x1p-318);
    ASSERT_LE(mag, 0x1p255);
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(mag));
    std::memcpy(&bits, &mag, sizeof(bits));
    // Compare the exact rational to both surrounding half-ulp boundaries.
    // Odd significands do not own either tie. No float division in the oracle.
    const cpp_int twice_n = abs(n) << 1075;
    const cpp_int d = count * pow10(scale);
    const cpp_int center = binary64_units(bits);
    const cpp_int lower = (binary64_units(bits - 1) + center) * d;
    const cpp_int upper = (binary64_units(bits + 1) + center) * d;
    EXPECT_TRUE((bits & 1) ? lower < twice_n && twice_n < upper
                           : lower <= twice_n && twice_n <= upper);
  };
  const uint64_t max_count = std::numeric_limits<uint64_t>::max();
  const cpp_int limit = cpp_int(1) << 255;
  for (unsigned scale : {0u, 1u, 38u, 54u, 76u}) {
    for (uint64_t count : {uint64_t{1}, max_count}) {
      check(coefficient(0), count, scale);
      check(coefficient(-1), count, scale);
      check(coefficient(1), count, scale);
      check(coefficient(-limit), count, scale);
      check(coefficient(limit - 1), count, scale);
    }
  }
  std::mt19937_64 rand(2783);
  for (unsigned i = 0; i < 1000; ++i) {
    const Int256 input{{rand(), rand(), rand(), rand()}};
    const uint64_t count = rand();
    check(input, count ? count : 1, i % 77);
  }
}
}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
