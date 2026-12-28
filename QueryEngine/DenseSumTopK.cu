// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include "DenseSumTopK.h"

namespace dense_sum_top_k {
namespace {
constexpr int block = 256;
constexpr int items = tile_rows / block;
static_assert(items * block == tile_rows && max_stride_words <= block);
struct Best {
  long long value;
  int row;
};
struct Greater {
  __device__ Best operator()(Best a, Best b) const {
    return a.value > b.value || (a.value == b.value && a.row < b.row) ? a : b;
  }
};
// Candidate tiles keep k+1 rows to detect a tie at the boundary.
__global__ void tile_winners(const long long* data,
                             int n,
                             int k,
                             int stride,
                             int offset,
                             long long* out) {
  long long scores[items];
  const int base = blockIdx.x * block * items + threadIdx.x;
  int invalid = 0;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    const int row = base + j * block;
    scores[j] = LLONG_MIN;
    if (row < n) {
      auto v = data + int64_t(row) * stride + offset;
      const long long x = v[0];
      const long long s = x < 0 ? -1 : 0;
      // Reject any NULL, non-sign-extended coefficient or padding sentinel.
      invalid |= v[4] != 1 || v[1] != s || v[2] != s || v[3] != s || x == LLONG_MIN;
      scores[j] = x;
    }
  }
  if (__syncthreads_or(invalid)) {
    if (threadIdx.x == 0) {
      atomicExch(reinterpret_cast<int*>(out), 1);
    }
    return;
  }
  using Reduce = cub::BlockReduce<Best, block>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ int winner;
  for (int i = 0; i < k; ++i) {
    Best best{LLONG_MIN, INT_MAX};
#pragma unroll
    for (int j = 0; j < items; ++j) {
      best = Greater{}(best, Best{scores[j], int(base + j * block)});
    }
    auto reduced = Reduce(temp).Reduce(best, Greater{});
    if (threadIdx.x == 0) {
      winner = reduced.value != LLONG_MIN ? reduced.row : -1;
    }
    __syncthreads();
    const int row = winner;
    long long* result = out + 1 + int64_t(blockIdx.x * k + i) * stride;
    if (threadIdx.x < stride) {
      result[threadIdx.x] =
          row < 0 ? LLONG_MIN : data[int64_t(row) * stride + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < items; ++j) {
      if (row == base + j * block) {
        scores[j] = LLONG_MIN;
      }
    }
    __syncthreads();
  }
}
}  // namespace

int shortlist(const int8_t* data,
              int n,
              int limit,
              int stride,
              int offset,
              int8_t* out,
              cudaStream_t stream) {
  if (!data || !out || n <= 0 || limit < 1 || limit > int(max_limit) || stride < 5 ||
      stride > int(max_stride_words) || offset < 0 || offset > stride - 5) {
    return cudaErrorInvalidValue;
  }
  const auto status = cudaMemsetAsync(out, 0, sizeof(long long), stream);
  if (status != cudaSuccess) {
    return status;
  }
  tile_winners<<<1 + (n - 1) / tile_rows, block, 0, stream>>>(
      reinterpret_cast<const long long*>(data),
      n,
      limit + 1,
      stride,
      offset,
      reinterpret_cast<long long*>(out));
  return cudaGetLastError();
}
}  // namespace dense_sum_top_k
