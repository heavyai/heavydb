/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <stdexcept>
#include "GpuJoinSelectionKernels.h"

namespace gpu_join_selection {
namespace {
constexpr unsigned threads = 256;
unsigned blocks(size_t n) {
  return std::min<size_t>(65535, (n + threads - 1) / threads);
}

void check_launch() {
  auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

__global__ void mark_ids(uint32_t* mask, const int64_t* ids, size_t n, size_t entries) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    const uint64_t id = ids[i];
    if (id < entries)
      atomicOr(mask + (id >> 5), 1u << (id & 31));
  }
}

// Each fragment is local to a device. An out-of-range key invalidates
// the optimization, rather than silently dropping it from the DISTINCT.
__global__ void mark_keys(uint32_t* bits,
                          uint64_t base,
                          size_t range,
                          Slice input,
                          const uint32_t* mask,
                          size_t entries) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < input.rows;
       i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t id = input.values[i];
    if (id < entries && (mask[id >> 5] & (1u << (id & 31)))) {
      const uint64_t bit = uint64_t(input.keys[i]) - base;
      if (bit < range)
        atomicOr(bits + (bit >> 5), 1u << (bit & 31));
      else
        atomicExch(bits + ((range + 31) / 32), 1u);
    }
  }
}

__global__ void pack_positions(const uint32_t* bits,
                               size_t words,
                               uint32_t* out,
                               size_t capacity) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += size_t(gridDim.x) * blockDim.x) {
    auto w = bits[i];
    if (!w)
      continue;
    auto pos = atomicAdd(out, __popc(w));
    while (w && pos < capacity) {
      out[++pos] = i * 32 + __ffs(w) - 1;
      w &= w - 1;
    }
  }
}

// Each local bitmap is already distinct. Detect inter-device duplicates
// before exposing the concatenated positions as a normal SQL projection.
__global__ void publish_positions(uint32_t* bits,
                                  const uint32_t* positions,
                                  size_t n,
                                  uint32_t* duplicate) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    auto pos = positions[i];
    auto mask = 1u << (pos & 31);
    if (atomicOr(bits + (pos >> 5), mask) & mask)
      atomicExch(duplicate, 1u);
  }
}

__global__ void select_rows(const Slice* inputs,
                            const uint32_t* mask,
                            uint64_t lo,
                            uint64_t nbits,
                            int32_t lower,
                            int32_t upper,
                            uint32_t limit,
                            uint32_t* counts,
                            int64_t* ids) {
  const auto frag = blockIdx.y;
  const auto s = inputs[frag];
  const uint32_t lane = threadIdx.x & 31u;
  for (uint32_t base = blockIdx.x * blockDim.x + (threadIdx.x & ~31u); base < s.rows;
       base += blockDim.x * gridDim.x) {
    const auto i = base + lane;
    bool hit = false;
    if (i < s.rows) {
      const auto date = s.values[i];
      if (date >= lower && date < upper) {
        const uint64_t k = uint64_t(s.keys[i]) - lo;
        hit = k < nbits && ((mask[k >> 5] >> (k & 31)) & 1u);
      }
    }
    const auto hits = __ballot_sync(0xffffffffu, hit);
    if (hits) {
      uint32_t index = lane == 0 ? atomicAdd(counts + frag, __popc(hits)) : 0;
      index = __shfl_sync(0xffffffffu, index, 0);
      index += __popc(hits & ((1u << lane) - 1u));
      if (hit && index < limit) {
        ids[size_t(frag) * limit + index] = i;
      }
    }
  }
}

}  // namespace

void dictionaryMask(uint32_t* mask,
                    const int64_t* ids,
                    size_t n,
                    size_t entries,
                    CUstream stream) {
  mark_ids<<<blocks(n), threads, 0, stream>>>(mask, ids, n, entries);
  check_launch();
}

void distinctKeys(uint32_t* bits,
                  int64_t base,
                  size_t range,
                  Slice input,
                  const uint32_t* mask,
                  size_t entries,
                  CUstream stream) {
  mark_keys<<<blocks(input.rows), threads, 0, stream>>>(
      bits, base, range, input, mask, entries);
  check_launch();
}

void pack(const uint32_t* bits,
          size_t words,
          uint32_t* out,
          size_t capacity,
          CUstream stream) {
  pack_positions<<<blocks(words), threads, 0, stream>>>(bits, words, out, capacity);
  check_launch();
}

void publish(uint32_t* bits,
             const uint32_t* positions,
             size_t n,
             uint32_t* duplicate,
             CUstream stream) {
  publish_positions<<<blocks(n), threads, 0, stream>>>(bits, positions, n, duplicate);
  check_launch();
}

void selectRows(const Slice* inputs,
                uint32_t frags,
                const uint32_t* mask,
                uint64_t lo,
                uint64_t nbits,
                int32_t lower,
                int32_t upper,
                uint32_t limit,
                uint32_t* counts,
                int64_t* ids,
                CUstream stream) {
  select_rows<<<dim3(512, frags), 256, 0, stream>>>(
      inputs, mask, lo, nbits, lower, upper, limit, counts, ids);
  check_launch();
}
}  // namespace gpu_join_selection
