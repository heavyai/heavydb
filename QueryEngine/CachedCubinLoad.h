/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef HAVE_CUDA
#include <cstdint>

#include "CudaMgr/CudaShared.h"

namespace gpu_cubin_cache {

std::uint64_t executable_hit_count();

// Do not send cached-load failures through the fresh compiler's code-cache OOM retry.
class LoadOutOfMemory final : public CudaMgr_Namespace::CudaErrorException {
 public:
  explicit LoadOutOfMemory(const CudaErrorException& error) : CudaErrorException(error) {}
};

template <typename Load, typename Invalidate>
auto load_or_invalidate(Load load, Invalidate invalidate) -> decltype(load()) {
  try {
    return load();
  } catch (const CudaMgr_Namespace::CudaErrorException& error) {
    switch (error.getStatus()) {
      case CUDA_ERROR_INVALID_IMAGE:
      case CUDA_ERROR_NOT_FOUND:  // cuModuleGetFunction couldn't resolve the entry point.
        invalidate(error);
        return {};
      case CUDA_ERROR_OUT_OF_MEMORY:
        throw LoadOutOfMemory(error);
      default:
        throw;
    }
  }
}

}  // namespace gpu_cubin_cache
#endif
