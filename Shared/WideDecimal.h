/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/funcannotations.h"

#include <cstdint>

namespace wide_decimal {

// Signed two's complement, least significant word first. No reserved NULL value.
struct Int128 {
  uint64_t words[2];
};
struct Int256 {
  uint64_t words[4];
};
static_assert(sizeof(Int128) == 16 && alignof(Int128) == 8, "Int128 layout");
static_assert(sizeof(Int256) == 32 && alignof(Int256) == 8, "Int256 layout");

enum class Status : uint8_t { Ok, InvalidType, Overflow };

namespace detail {
template <unsigned N>
HOST DEVICE inline void negate(uint64_t (&words)[N]) {
  uint64_t carry = 1;
  for (unsigned i = 0; i < N; ++i) {
    words[i] = ~words[i] + carry;
    carry &= words[i] == 0;
  }
}

// Use 32-bit digits so multiply/divide by a decimal chunk never needs 128-bit
// runtime helpers in device code. factor and divisor are at most 10^9.
template <unsigned N>
HOST DEVICE inline bool scale_up(uint64_t (&words)[N], const uint32_t factor) {
  uint64_t carry = 0;
  for (unsigned i = 0; i < N; ++i) {
    const uint64_t lo = uint64_t(uint32_t(words[i])) * factor + carry;
    const uint64_t hi = (words[i] >> 32) * factor + (lo >> 32);
    words[i] = (hi << 32) | uint32_t(lo);
    carry = hi >> 32;
  }
  return carry == 0;
}

HOST DEVICE inline uint32_t divide(Int256& mag, const uint32_t divisor) {
  uint64_t rem = 0;
  for (int i = 3; i >= 0; --i) {
    const uint64_t upper = (rem << 32) | (mag.words[i] >> 32);
    const uint64_t lower = ((upper % divisor) << 32) | uint32_t(mag.words[i]);
    mag.words[i] = ((upper / divisor) << 32) | (lower / divisor);
    rem = lower % divisor;
  }
  return static_cast<uint32_t>(rem);
}

HOST DEVICE inline uint32_t power10(unsigned digits) {
  uint32_t power = 1;
  while (digits--) {
    power *= 10;
  }
  return power;
}

template <unsigned N>
HOST DEVICE inline bool increase_scale(uint64_t (&words)[N], unsigned places) {
  while (places >= 9) {
    if (!scale_up(words, 1000000000)) {
      return false;
    }
    places -= 9;
  }
  return !places || scale_up(words, power10(places));
}
HOST DEVICE inline uint64_t multiply_high(const uint64_t ua, const uint64_t ub) {
#if defined(__CUDA_ARCH__)
  return __umul64hi(ua, ub);
#elif defined(__SIZEOF_INT128__)
  return static_cast<uint64_t>((static_cast<__uint128_t>(ua) * ub) >> 64);
#else
  // Same unsigned high-half decomposition as QueryEngine/DecimalDivision.h.
  const uint64_t l = uint64_t(uint32_t(ua)) * uint32_t(ub);
  const uint64_t m1 = (ua >> 32) * uint32_t(ub);
  const uint64_t m2 = uint32_t(ua) * (ub >> 32);
  const uint64_t carry = (l >> 32) + uint32_t(m1) + uint32_t(m2);
  return (ua >> 32) * (ub >> 32) + (m1 >> 32) + (m2 >> 32) + (carry >> 32);
#endif
}
}  // namespace detail

HOST DEVICE inline Int128 multiply(const int64_t a, const int64_t b) {
  const auto ua = static_cast<uint64_t>(a);
  const auto ub = static_cast<uint64_t>(b);
  uint64_t hi = detail::multiply_high(ua, ub);
  // Sign extension contributes only to the high word modulo 2^128.
  hi -= a < 0 ? ub : 0;
  hi -= b < 0 ? ua : 0;
  return {{ua * ub, hi}};
}

// The next multiply in a chained expression consumes the full previous
// coefficient. Its scale is the sum of the operand scales, not a rounded scale.
HOST DEVICE inline Int256 multiply(Int128 a, Int128 b) {
  const bool a_negative = a.words[1] >> 63;
  const bool b_negative = b.words[1] >> 63;
  if (a_negative) {
    detail::negate(a.words);
  }
  if (b_negative) {
    detail::negate(b.words);
  }
  const auto a0 = a.words[0], a1 = a.words[1];
  const auto b0 = b.words[0], b1 = b.words[1];
  Int256 r{
      {a0 * b0, detail::multiply_high(a0, b0), a1 * b1, detail::multiply_high(a1, b1)}};
  for (unsigned i = 0; i < 2; ++i) {
    const auto x = a.words[i], y = b.words[1 - i];
    const auto lo = x * y, hi = detail::multiply_high(x, y);
    r.words[1] += lo;
    const uint64_t carry = r.words[1] < lo;
    r.words[2] += hi;
    const bool upper_carry = r.words[2] < hi;
    r.words[2] += carry;
    r.words[3] += upper_carry || r.words[2] < carry;
  }
  if (a_negative != b_negative) {
    detail::negate(r.words);
  }
  return r;
}

HOST DEVICE inline Int256 extend(const Int128 x) {
  const uint64_t sign = uint64_t(0) - (x.words[1] >> 63);
  return {{x.words[0], x.words[1], sign, sign}};
}

// Owned state only: no atomic publication. A failed merge leaves dst unchanged.
HOST DEVICE inline bool add(Int256& dst, const Int256 rhs) {
  Int256 sum;
  uint64_t carry = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const auto s = dst.words[i] + rhs.words[i];
    sum.words[i] = s + carry;
    carry = (s < dst.words[i]) | (sum.words[i] < s);
  }
  if ((~(dst.words[3] ^ rhs.words[3]) & (sum.words[3] ^ dst.words[3])) >> 63) {
    return false;
  }
  dst = sum;
  return true;
}

HOST DEVICE inline bool accumulate(Int256& dst, const Int128 term) {
  return add(dst, extend(term));
}

// Convert a completed non-NULL coefficient to DECIMAL(precision,target_scale).
// Divide the magnitude without rounding intermediate chunks. For half-away rounding
// only the most significant discarded digit matters. Output is unchanged on error.
HOST DEVICE inline Status finalize(Int256 value,
                                   const unsigned source_scale,
                                   const unsigned precision,
                                   const unsigned target_scale,
                                   Int128& out) {
  if (!precision || precision > 38 || target_scale > precision || source_scale > 76) {
    return Status::InvalidType;
  }
  const bool negative = value.words[3] >> 63;
  if (negative) {
    detail::negate(value.words);
  }
  if (source_scale > target_scale) {
    unsigned places = source_scale - target_scale;
    while (places > 9) {
      detail::divide(value, 1000000000);
      places -= 9;
    }
    const uint32_t divisor = detail::power10(places);
    if (detail::divide(value, divisor) >= divisor / 2) {
      for (unsigned i = 0; i < 4; ++i) {
        if (++value.words[i] != 0) {
          break;
        }
      }
    }
  } else if (!detail::increase_scale(value.words, target_scale - source_scale)) {
    return Status::Overflow;
  }

  Int128 limit{{1, 0}};
  detail::increase_scale(limit.words, precision);  // 10^38 fits in signed 128 bits.
  if (value.words[3] || value.words[2] || value.words[1] > limit.words[1] ||
      (value.words[1] == limit.words[1] && value.words[0] >= limit.words[0])) {
    return Status::Overflow;
  }
  Int128 result{{value.words[0], value.words[1]}};
  if (negative) {
    detail::negate(result.words);
  }
  out = result;
  return Status::Ok;
}

}  // namespace wide_decimal
