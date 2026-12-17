/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/WideDecimal.h"

#include <cstddef>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace wide_decimal_sum {

// An additive partial, not a finalized value. Initialize all five slots to zero.
// The fifth word is a presence bit for SUM and the non-NULL row count for AVG.
enum class CountPolicy { Presence, Rows };

struct Partial {
  wide_decimal::Int256 total;
  uint64_t seen;
};
static_assert(sizeof(Partial) == 40 && alignof(Partial) == 8, "SUM partial layout");

// A grouped row and five columns can both provide these addresses. Slots must
// be distinct, naturally aligned, and live for the entire accumulation phase.
struct Slots {
  uint64_t* words[4];
  uint64_t* seen;
};

HOST DEVICE inline Slots slots(Partial& p) {
  return {{&p.total.words[0], &p.total.words[1], &p.total.words[2], &p.total.words[3]},
          &p.seen};
}

namespace detail {
HOST DEVICE inline uint64_t fetch_add(uint64_t* dst, uint64_t value) {
#ifdef __CUDA_ARCH__
  return atomicAdd(reinterpret_cast<unsigned long long*>(dst),
                   static_cast<unsigned long long>(value));
#elif defined(_MSC_VER) && !defined(__clang__)
  return _InterlockedExchangeAdd64(reinterpret_cast<volatile __int64*>(dst),
                                   static_cast<__int64>(value));
#else
  static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr),
                "wide SUM requires native aligned 64-bit atomics");
  return __atomic_fetch_add(dst, value, __ATOMIC_RELAXED);
#endif
}

HOST DEVICE inline void mark_seen(uint64_t* dst) {
#ifdef __CUDA_ARCH__
  atomicExch(reinterpret_cast<unsigned long long*>(dst), 1ULL);
#elif defined(_MSC_VER) && !defined(__clang__)
  _InterlockedExchange64(reinterpret_cast<volatile __int64*>(dst), 1);
#else
  __atomic_store_n(dst, uint64_t{1}, __ATOMIC_RELAXED);
#endif
}

// Each limb accounts for its own wraps from the fetch-add's previous value.
// Other writers can interleave: the next limb ultimately receives exactly the
// sum of all outgoing carries. No reader may inspect a live destination.
template <bool shared, CountPolicy policy = CountPolicy::Presence>
HOST DEVICE inline void add(const Slots dst,
                            const wide_decimal::Int256 term,
                            const uint64_t rows = 1) {
  uint64_t carry = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const uint64_t addend = term.words[i] + carry;
    carry = addend < term.words[i];
    if (addend) {
      uint64_t old;
      if constexpr (shared) {
        old = fetch_add(dst.words[i], addend);
      } else {
        old = *dst.words[i];
        *dst.words[i] = old + addend;
      }
      carry |= old + addend < old;
    }
  }
  if constexpr (policy == CountPolicy::Rows) {
    // The partials are disjoint subsets of the same bounded input.
    if constexpr (shared) {
      fetch_add(dst.seen, rows);
    } else {
      *dst.seen += rows;
    }
  } else if constexpr (shared) {
    mark_seen(dst.seen);
  } else {
    *dst.seen = 1;
  }
}
}  // namespace detail

// Only accepted, non-NULL inputs enter the row operation. With at most 2^64
// signed 128-bit terms, every sum (including any partial) fits in signed 256.
HOST DEVICE inline void update_shared(const Slots dst, const wide_decimal::Int128 value) {
  detail::add<true>(dst, wide_decimal::extend(value));
}

// Sources must be disjoint completed partials of the same aggregate and scale;
// synchronize producers before reading them. Seen is validity, not a fence.
template <CountPolicy policy = CountPolicy::Presence>
HOST DEVICE inline void merge_shared(const Slots dst, const Partial src) {
  if (src.seen) {
    detail::add<true, policy>(dst, src.total, src.seen);
  }
}

// Non-grouped row functions update per-thread allocas. In particular these
// are not global/shared addresses on CUDA and must not receive atomicAdd.
template <CountPolicy policy = CountPolicy::Presence>
HOST DEVICE inline void merge_private(const Slots dst, const Partial src) {
  if (src.seen) {
    detail::add<false, policy>(dst, src.total, src.seen);
  }
}

// CPU dispatch need not give a grouped result slot a unique writer. Mix with
// full-width merges using the same atomic limb protocol; propagate only the
// carry or borrow belonging to this fetch-add, never a later writer's value.
template <CountPolicy policy>
HOST DEVICE inline void add_i64_shared(const Slots dst, const uint64_t coefficient) {
  if (coefficient) {
    const auto before = detail::fetch_add(dst.words[0], coefficient);
    const bool negative = coefficient >> 63;
    if ((before + coefficient < before) != negative) {
      for (unsigned i = 1; i < 4; ++i) {
        const auto old = detail::fetch_add(dst.words[i], negative ? UINT64_MAX : 1);
        if (negative ? old != 0 : old != UINT64_MAX) {
          break;
        }
      }
    }
  }
  if constexpr (policy == CountPolicy::Rows) {
    detail::fetch_add(dst.seen, 1);
  } else {
    detail::mark_seen(dst.seen);
  }
}

template <CountPolicy policy = CountPolicy::Presence>
HOST DEVICE inline void merge_strided_shared(uint64_t* dst,
                                             const std::size_t dst_stride,
                                             const uint64_t* src,
                                             const std::size_t src_stride) {
  merge_shared<policy>(
      {{dst, dst + dst_stride, dst + 2 * dst_stride, dst + 3 * dst_stride},
       dst + 4 * dst_stride},
      {{{src[0], src[src_stride], src[2 * src_stride], src[3 * src_stride]}},
       src[4 * src_stride]});
}

// launchCpuCode/launchGpuCode return one independent column per physical
// slot. Keep each lane's five words together through the fragment reduction.
template <CountPolicy policy = CountPolicy::Presence>
inline Partial reduce_columns(const int64_t* const* columns, std::size_t entries) {
  Partial out{};
  for (std::size_t i = 0; i < entries; ++i) {
    if (columns[4][i]) {
      merge_private<policy>(slots(out),
                            {{{static_cast<uint64_t>(columns[0][i]),
                               static_cast<uint64_t>(columns[1][i]),
                               static_cast<uint64_t>(columns[2][i]),
                               static_cast<uint64_t>(columns[3][i])}},
                             static_cast<uint64_t>(columns[4][i])});
    }
  }
  return out;
}

enum class Result : uint8_t { Value, Null, InvalidType, Overflow };

// Leave out untouched on NULL or error; do not reserve a value for SQL NULL.
HOST DEVICE inline Result finalize(const Partial src,
                                   const unsigned source_scale,
                                   const unsigned precision,
                                   const unsigned target_scale,
                                   wide_decimal::Int128& out) {
  wide_decimal::Int128 result;
  const auto status =
      wide_decimal::finalize(src.seen ? src.total : wide_decimal::Int256{},
                             source_scale,
                             precision,
                             target_scale,
                             result);
  if (status == wide_decimal::Status::InvalidType) {
    return Result::InvalidType;
  }
  if (status == wide_decimal::Status::Overflow) {
    return Result::Overflow;
  }
  if (!src.seen) {
    return Result::Null;
  }
  out = result;
  return Result::Value;
}
}  // namespace wide_decimal_sum
