/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/ExecutorDeviceType.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace kernel_launch {

struct SlotRequest {
  size_t max;
  size_t min;
};

inline SlotRequest slotRequest(size_t kernels, size_t pool, bool reuse, bool stream) {
  // Even a streamed nonempty launch must obtain a grant.
  const auto slots = stream ? std::min(kernels, std::max(size_t(1), pool))
                            : (reuse ? std::min(kernels, pool) : kernels);
  return {slots, stream && slots ? size_t(1) : slots};
}

struct Policy {
  size_t batch_limit;
  bool use_gpu_grant;

  static Policy forDevice(ExecutorDeviceType device,
                          bool retry,
                          bool pipeline,
                          size_t retry_limit) {
    const bool gpu = device == ExecutorDeviceType::GPU;
    return {gpu && retry ? retry_limit : 0, gpu && (retry || pipeline)};
  }

  size_t launchThreads(size_t cpu_grant, size_t gpu_grant) const {
    return use_gpu_grant ? gpu_grant : cpu_grant;
  }
};

// The callback drains its batch before the next one can acquire resources.
template <typename T, typename Launch>
void launchBatches(std::vector<T>&& kernels, const size_t limit, Launch launch) {
  if (!limit || kernels.size() <= limit) {
    launch(std::move(kernels));
    return;
  }
  for (size_t begin = 0; begin < kernels.size();) {
    const auto count = std::min(limit, kernels.size() - begin);
    std::vector<T> batch;
    batch.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      batch.emplace_back(std::move(kernels[begin++]));
    }
    launch(std::move(batch));
  }
}

}  // namespace kernel_launch
