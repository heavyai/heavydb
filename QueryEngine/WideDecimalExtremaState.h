/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/WideDecimalSumState.h"

#ifdef __CUDACC__
#include <cuda/atomic>
#endif

namespace wide_decimal_extrema {
using wide_decimal_sum::Partial;
using wide_decimal_sum::Slots;

template <bool minimum>
HOST DEVICE inline void choose(const Slots dst,
                               const wide_decimal::Int256& candidate,
                               const bool occupied) {
  bool replace = !occupied;
  if (occupied) {
    for (int i = 3; i >= 0; --i) {
      // Flipping the top sign bit orders signed two's-complement words as unsigned.
      const uint64_t bias = i == 3 ? uint64_t{1} << 63 : 0;
      const uint64_t current = *dst.words[i] ^ bias;
      const uint64_t next = candidate.words[i] ^ bias;
      if (next != current) {
        replace = minimum ? next < current : next > current;
        break;
      }
    }
  }
  if (replace) {
    for (int i = 0; i < 4; ++i) {
      *dst.words[i] = candidate.words[i];
    }
  }
}

template <bool minimum>
HOST DEVICE inline void merge_private(const Slots dst, const Partial src) {
  if (src.seen) {
    choose<minimum>(dst, src.total, *dst.seen != 0);
    *dst.seen = 1;
  }
}

// The only overlapping participant is another updater taking the same lock.
// Readers and source partials must be quiescent. Completed states have seen
// 0 (absent) or 1 (present); 2 is an internal, transient ownership token.
template <bool minimum>
HOST DEVICE inline void merge_shared(const Slots dst, const Partial src) {
  if (!src.seen) {
    return;
  }
  constexpr uint64_t busy = 2;
#ifdef __CUDA_ARCH__
  const unsigned participants = __activemask();
  cuda::atomic_ref<uint64_t, cuda::thread_scope_device> lock(*dst.seen);
  bool pending = true;
  do {
    if (pending) {
      const uint64_t prev = lock.exchange(busy, cuda::memory_order_acquire);
      if (prev != busy) {
        choose<minimum>(dst, src.total, prev != 0);
        lock.store(1, cuda::memory_order_release);
        pending = false;
      }
    }
    // A warp retries only after its winners release. No lane holding the
    // lock waits at a vote or a block barrier for another lane to acquire it.
  } while (__any_sync(participants, pending));
#else
  for (;;) {
#if defined(_MSC_VER) && !defined(__clang__)
    const auto prev =
        _InterlockedExchange64(reinterpret_cast<volatile __int64*>(dst.seen), busy);
#else
    const auto prev = __atomic_exchange_n(dst.seen, busy, __ATOMIC_ACQUIRE);
#endif
    if (prev != busy) {
      choose<minimum>(dst, src.total, prev != 0);
#if defined(_MSC_VER) && !defined(__clang__)
      _InterlockedExchange64(reinterpret_cast<volatile __int64*>(dst.seen), 1);
#else
      __atomic_store_n(dst.seen, uint64_t{1}, __ATOMIC_RELEASE);
#endif
      return;
    }
  }
#endif
}

template <bool minimum>
HOST DEVICE inline void merge_strided_shared(uint64_t* dst,
                                             const std::size_t dst_stride,
                                             const uint64_t* src,
                                             const std::size_t src_stride) {
  merge_shared<minimum>(
      {{dst, dst + dst_stride, dst + 2 * dst_stride, dst + 3 * dst_stride},
       dst + 4 * dst_stride},
      {{{src[0], src[src_stride], src[2 * src_stride], src[3 * src_stride]}},
       src[4 * src_stride]});
}

template <bool minimum>
inline Partial reduce_columns(const int64_t* const* columns, const std::size_t entries) {
  Partial out{};
  for (std::size_t i = 0; i < entries; ++i) {
    if (columns[4][i]) {
      merge_private<minimum>(wide_decimal_sum::slots(out),
                             {{{static_cast<uint64_t>(columns[0][i]),
                                static_cast<uint64_t>(columns[1][i]),
                                static_cast<uint64_t>(columns[2][i]),
                                static_cast<uint64_t>(columns[3][i])}},
                              1});
    }
  }
  return out;
}
}  // namespace wide_decimal_extrema
