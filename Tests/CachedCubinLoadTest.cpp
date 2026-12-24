/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/CachedCubinLoad.h"
#include "QueryEngine/NvidiaKernel.h"
#include "Shared/scope.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>

namespace {

using CudaMgr_Namespace::CudaErrorException;

struct CachedCubinLoad : ::testing::Test {
  template <class Load>
  int get(Load load) {
    if (auto cached = gpu_cubin_cache::load_or_invalidate(load, [&](const auto& e) {
          ++invalidations;
          status = e.getStatus();
        })) {
      return *cached;
    }
    ++compilations;
    return 42;
  }
  static auto driver_error(CUresult status) {
    return [status]() -> std::optional<int> { throw CudaErrorException(status); };
  }
  int invalidations{0};
  int compilations{0};
  CUresult status{CUDA_SUCCESS};
};

TEST_F(CachedCubinLoad, HitsDoNotRecompile) {
  EXPECT_EQ(17, get([] { return std::optional<int>{17}; }));
  EXPECT_EQ(0, invalidations);
  EXPECT_EQ(0, compilations);
}

TEST_F(CachedCubinLoad, InvalidImageAndMissingEntryPointFallBack) {
  for (auto error : {CUDA_ERROR_INVALID_IMAGE, CUDA_ERROR_NOT_FOUND}) {
    EXPECT_EQ(42, get(driver_error(error)));
    EXPECT_EQ(error, status);
  }
  EXPECT_EQ(2, invalidations);
  EXPECT_EQ(2, compilations);
}

TEST_F(CachedCubinLoad, TransientDriverErrorsRetainTheImage) {
  try {
    get(driver_error(CUDA_ERROR_OUT_OF_MEMORY));
    FAIL() << "expected cached-load OOM";
  } catch (const gpu_cubin_cache::LoadOutOfMemory& e) {
    EXPECT_EQ(CUDA_ERROR_OUT_OF_MEMORY, e.getStatus());
  }
  for (auto error : {CUDA_ERROR_CONTEXT_IS_DESTROYED,
                     CUDA_ERROR_DEINITIALIZED,
                     CUDA_ERROR_INVALID_CONTEXT,
                     CUDA_ERROR_UNKNOWN}) {
    try {
      get(driver_error(error));
      FAIL() << "expected driver error";
    } catch (const CudaErrorException& e) {
      EXPECT_EQ(error, e.getStatus());
    }
  }
  EXPECT_EQ(0, invalidations);
  EXPECT_EQ(0, compilations);
}

TEST_F(CachedCubinLoad, UnrelatedExceptionsPropagate) {
  EXPECT_THROW(get([]() -> std::optional<int> { throw std::bad_alloc{}; }),
               std::bad_alloc);
  EXPECT_THROW(get([]() -> std::optional<int> { throw std::logic_error("fixture"); }),
               std::logic_error);
  EXPECT_EQ(0, invalidations);
  EXPECT_EQ(0, compilations);
}

#if CUDA_VERSION >= 13000
TEST(CudaJitOptions, SplitCompileOnlyWhenRequested) {
  const auto saved = g_cuda_jit_max_parallel_threads;
  ScopeGuard restore = [&] { g_cuda_jit_max_parallel_threads = saved; };
  for (const unsigned threads : {1U, 0U, 2U}) {
    SCOPED_TRACE(threads);
    g_cuda_jit_max_parallel_threads = threads;
    const CubinResult result;
    ASSERT_EQ(result.option_keys.size(), result.option_values.size());
    EXPECT_EQ(CU_JIT_WALL_TIME, result.option_keys.at(result.jit_wall_time_idx));
    const auto& keys = result.option_keys;
    const auto it = std::find(keys.begin(), keys.end(), CU_JIT_SPLIT_COMPILE);
    if (threads == 1) {
      EXPECT_EQ(it, keys.end());
    } else {
      ASSERT_NE(it, keys.end());
      EXPECT_EQ(threads,
                reinterpret_cast<uintptr_t>(result.option_values.at(it - keys.begin())));
    }
  }
}
#endif

}  // namespace
