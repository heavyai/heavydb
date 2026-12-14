/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/enums.h"

#include <cstdint>

extern bool g_enable_gpu_oom_retry_policy;

namespace gpu_oom_retry {

struct FragmentFailure {
  int32_t error;
  bool restart_step_on_cpu;
};

inline FragmentFailure fragment_failure(const int32_t initial_error,
                                        const int32_t fragment_error,
                                        const bool reduced_guess,
                                        const bool enhanced,
                                        const bool allow_cpu,
                                        const bool allow_step_cpu) {
  using heavyai::ErrorCode;
  if (!enhanced) {
    return {fragment_error, false};
  }
  const bool slots = fragment_error < 0 ||
                     fragment_error == static_cast<int32_t>(ErrorCode::OUT_OF_SLOTS);
  const auto error = reduced_guess && slots ? initial_error : fragment_error;
  const bool memory = error == static_cast<int32_t>(ErrorCode::OUT_OF_GPU_MEM) ||
                      error == static_cast<int32_t>(ErrorCode::OUT_OF_CPU_MEM);
  return {error, memory && allow_cpu && allow_step_cpu};
}

}  // namespace gpu_oom_retry
