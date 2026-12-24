/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    CudaAllocator.h
 * @brief   Allocate GPU memory using GpuBuffers via DataMgr
 */

#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

#ifdef HAVE_CUDA
#include <cuda.h>
using CudaReadyEventHandle = CUevent;
#else
#include <Shared/nocuda.h>
using CudaReadyEventHandle = void*;
#endif

#include "DataMgr/Allocators/DeviceAllocator.h"

namespace Data_Namespace {
class AbstractBuffer;
class DataMgr;
}  // namespace Data_Namespace

class RenderAllocator;
class CudaReadyEventPool;

class CudaStreamReadyEvent {
 public:
  CudaStreamReadyEvent(std::shared_ptr<CudaReadyEventPool> event_pool, int device_id);
  ~CudaStreamReadyEvent();

  CudaStreamReadyEvent(const CudaStreamReadyEvent&) = delete;
  CudaStreamReadyEvent& operator=(const CudaStreamReadyEvent&) = delete;
  CudaStreamReadyEvent(CudaStreamReadyEvent&&) = delete;
  CudaStreamReadyEvent& operator=(CudaStreamReadyEvent&&) = delete;

  CudaReadyEventHandle event() const { return event_; }
  int deviceId() const { return device_id_; }

 private:
  std::shared_ptr<CudaReadyEventPool> event_pool_;
  int device_id_;
  CudaReadyEventHandle event_;
};

class CudaAllocator : public DeviceAllocator {
 public:
  CudaAllocator(Data_Namespace::DataMgr* data_mgr,
                const int device_id,
                CUstream cuda_stream);

  ~CudaAllocator() override;

  CudaAllocator(const CudaAllocator&) = delete;
  CudaAllocator& operator=(const CudaAllocator&) = delete;
  CudaAllocator(CudaAllocator&&) = delete;
  CudaAllocator& operator=(CudaAllocator&&) = delete;

  static Data_Namespace::AbstractBuffer* allocGpuAbstractBuffer(
      Data_Namespace::DataMgr* data_mgr,
      const size_t num_bytes,
      const int device_id);

  int8_t* alloc(const size_t num_bytes) override;

  void free(Data_Namespace::AbstractBuffer* ab) const override;

  void copyToDevice(void* device_dst,
                    const void* host_src,
                    const size_t num_bytes,
                    std::optional<std::string_view> tag) const override;

  void copyFromDevice(void* host_dst,
                      const void* device_src,
                      const size_t num_bytes,
                      std::optional<std::string_view> tag) const override;

  void zeroDeviceMem(int8_t* device_ptr, const size_t num_bytes) const override;

  void setDeviceMem(int8_t* device_ptr,
                    unsigned char uc,
                    const size_t num_bytes) const override;

  int getDeviceId() const { return device_id_; }

  Data_Namespace::DataMgr* getDataMgr() const { return data_mgr_; }

  CUstream getCudaStream() const { return cuda_stream_; }

  std::shared_ptr<CudaStreamReadyEvent> recordReadyEvent() const;

  void waitForReadyEvent(std::shared_ptr<CudaStreamReadyEvent> ready_event) const;

  // Pool-allocated scratch is tracked in owned_device_ptrs_ (populated only
  // under HAVE_CUDA), buffer-backed allocations in owned_buffers_ (populated
  // only without HAVE_CUDA); the checkpoint covers both so rollback can free
  // pool scratch allocated after it.
  size_t allocationCheckpoint() const {
    return owned_buffers_.size() + owned_device_ptrs_.size();
  }
  void rollbackAllocationsTo(size_t checkpoint) noexcept;

 private:
  std::vector<Data_Namespace::AbstractBuffer*> owned_buffers_;
  std::vector<int8_t*> owned_device_ptrs_;

  Data_Namespace::DataMgr* data_mgr_;
  int device_id_;
  CUstream cuda_stream_;
  mutable std::once_flag ready_event_pool_init_;
  mutable std::shared_ptr<CudaReadyEventPool> ready_event_pool_;
};
