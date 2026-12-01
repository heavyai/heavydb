/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "CudaMgr/CudaShared.h"
#include "CudaMgr/JumpBufferTransferMgr.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <numeric>

extern size_t g_jump_buffer_size;
extern size_t g_jump_buffer_parallel_copy_threads;
extern bool g_enable_numa_local_jump_buffers;

namespace {
std::atomic<bool> fail_h2d{false};
std::atomic<bool> fail_d2h{false};
int numa_queries{};
}  // namespace

// Private to this executable. Only the host queue and its thread handoffs
// are under test; no addresses are passed to an actual CUDA driver.
CUresult CUDAAPI cuCtxSetCurrent(CUcontext) {
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxGetDevice(CUdevice* device) {
  *device = 0;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGetAttribute(int* value, CUdevice_attribute, CUdevice) {
  ++numa_queries;
  *value = -1;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGetErrorString(CUresult, const char** value) {
  *value = "injected copy error";
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemHostAlloc(void** buffer, size_t size, unsigned int) {
  *buffer = std::malloc(size);
  return *buffer ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult CUDAAPI cuMemFreeHost(void* buffer) {
  std::free(buffer);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoD(CUdeviceptr dst, const void* src, size_t size) {
  if (fail_h2d.exchange(false)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  std::memcpy(reinterpret_cast<void*>(dst), src, size);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoH(void* dst, CUdeviceptr src, size_t size) {
  if (fail_d2h.exchange(false)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  std::memcpy(dst, reinterpret_cast<const void*>(src), size);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr, const void*, size_t, CUstream) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult CUDAAPI cuMemcpyDtoHAsync(void*, CUdeviceptr, size_t, CUstream) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream) {
  return CUDA_ERROR_NOT_SUPPORTED;
}

namespace {
TEST(JumpBufferQueue, ShortFinalSegmentInBothDirections) {
  std::vector<CUcontext> contexts{nullptr};
  CudaMgr_Namespace::JumpBufferTransferMgr mgr(1, contexts);
  std::array<int8_t, 19> src, device, result;
  for (unsigned i = 0; i < 256; ++i) {
    SCOPED_TRACE(i);
    std::iota(src.begin(), src.end(), i);
    device.fill(0);
    result.fill(0);
    ASSERT_TRUE(mgr.copyHostToDevice(device.data(), src.data(), src.size(), 0, 0));
    ASSERT_EQ(device, src);
    ASSERT_TRUE(mgr.copyDeviceToHost(result.data(), device.data(), src.size(), 0, 0));
    ASSERT_EQ(result, src);
  }
}

TEST(JumpBufferQueue, WorkerErrorsReachCallerAndSlotCanBeReused) {
  std::vector<CUcontext> contexts{nullptr};
  CudaMgr_Namespace::JumpBufferTransferMgr mgr(1, contexts);
  std::array<int8_t, 19> src, device{}, result{};
  std::iota(src.begin(), src.end(), 1);
  auto upload = [&] {
    return mgr.copyHostToDevice(device.data(), src.data(), src.size(), 0, 0);
  };
  auto download = [&] {
    return mgr.copyDeviceToHost(result.data(), device.data(), result.size(), 0, 0);
  };
  fail_h2d = true;
  EXPECT_THROW(upload(), CudaMgr_Namespace::CudaErrorException);
  ASSERT_TRUE(upload());
  EXPECT_EQ(device, src);
  fail_d2h = true;
  EXPECT_THROW(download(), CudaMgr_Namespace::CudaErrorException);
  ASSERT_TRUE(download());
  EXPECT_EQ(result, src);
}

TEST(JumpBufferQueue, DoesNotProbeNumaPlacementByDefault) {
  std::vector<CUcontext> contexts{nullptr};
  numa_queries = 0;
  EXPECT_FALSE(g_enable_numa_local_jump_buffers);
  { CudaMgr_Namespace::JumpBufferTransferMgr mgr(1, contexts); }
  EXPECT_EQ(numa_queries, 0);
#if defined(__linux__) && CUDA_VERSION >= 12090
  g_enable_numa_local_jump_buffers = true;
  { CudaMgr_Namespace::JumpBufferTransferMgr mgr(1, contexts); }
  g_enable_numa_local_jump_buffers = false;
  EXPECT_EQ(numa_queries, 1);
#endif
}
}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  g_jump_buffer_size = 16;
  g_jump_buffer_parallel_copy_threads = 1;
  return RUN_ALL_TESTS();
}
