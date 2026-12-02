/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/CachedCubinLoad.h"

#include <gtest/gtest.h>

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

}  // namespace
