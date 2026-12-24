/*
 * SPDX-FileCopyrightText: Copyright (c) 2014-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "DataMgr/BufferMgr/GpuCudaBufferMgr/GpuCudaBufferMgr.h"

#include "CudaMgr/CudaMgr.h"
#include "DataMgr/BufferMgr/CpuBufferMgr/CpuBufferMgr.h"
#include "DataMgr/BufferMgr/GpuCudaBufferMgr/GpuCudaBuffer.h"
#include "Logger/Logger.h"

extern bool g_enable_gpu_input_cpu_buffer_bypass;

namespace Buffer_Namespace {

void GpuCudaBufferMgr::fetchFromParent(const ChunkKey& key,
                                       AbstractBuffer* dest,
                                       size_t size) {
  if (g_enable_gpu_input_cpu_buffer_bypass) {
    if (auto* cpu = dynamic_cast<CpuBufferMgr*>(getParentMgr())) {
      cpu->fetchBufferBypassingCpuPool(key, dest, size);
      return;
    }
  }
  BufferMgr::fetchFromParent(key, dest, size);
}

void GpuCudaBufferMgr::fetchBatchFromParent(
    const std::vector<Data_Namespace::BufferFetchRequest>& requests,
    const std::vector<AbstractBuffer*>& destinations) {
  if (g_enable_gpu_input_cpu_buffer_bypass) {
    if (auto* cpu = dynamic_cast<CpuBufferMgr*>(getParentMgr())) {
      cpu->fetchBuffersBypassingCpuPool(requests, destinations);
      return;
    }
  }
  BufferMgr::fetchBatchFromParent(requests, destinations);
}

GpuCudaBufferMgr::GpuCudaBufferMgr(const int device_id,
                                   const size_t max_buffer_pool_size,
                                   CudaMgr_Namespace::CudaMgr* cuda_mgr,
                                   const size_t min_slab_size,
                                   const size_t max_slab_size,
                                   const size_t default_slab_size,
                                   const size_t page_size,
                                   AbstractBufferMgr* parent_mgr)
    : BufferMgr(device_id,
                max_buffer_pool_size,
                min_slab_size,
                max_slab_size,
                default_slab_size,
                page_size,
                parent_mgr)
    , cuda_mgr_(cuda_mgr) {}

GpuCudaBufferMgr::~GpuCudaBufferMgr() {
  try {
    if (!slabs_.empty()) {
      cuda_mgr_->synchronizeDevices();
      freeAllMem();
    }
#ifdef HAVE_CUDA
  } catch (const CudaMgr_Namespace::CudaErrorException& e) {
    if (e.getStatus() == CUDA_ERROR_DEINITIALIZED) {
      // TODO(adb / asuhan): Verify cuModuleUnload removes the context
      return;
    }
#endif
  } catch (const std::runtime_error& e) {
    LOG(ERROR) << "CUDA Error: " << e.what();
  }
}

void GpuCudaBufferMgr::addSlab(const size_t slab_size) {
  slabs_.resize(slabs_.size() + 1);
  try {
    slabs_.back() =
        cuda_mgr_->allocateDeviceMem(slab_size, device_id_, /* is_slab */ true);
  } catch (const std::exception& error) {
    slabs_.resize(slabs_.size() - 1);
    throw FailedToCreateSlab(slab_size);
  }
  slab_segments_.resize(slab_segments_.size() + 1);
  slab_segments_[slab_segments_.size() - 1].emplace_back(0, slab_size / page_size_);
}

void GpuCudaBufferMgr::freeAllMem() {
  for (auto buf_it = slabs_.begin(); buf_it != slabs_.end(); ++buf_it) {
    cuda_mgr_->freeDeviceMem(*buf_it);
  }
}

Buffer* GpuCudaBufferMgr::createBuffer(BufferList::iterator seg_it, size_t page_size) {
  return new GpuCudaBuffer(this, seg_it, device_id_, cuda_mgr_, page_size);
}

}  // namespace Buffer_Namespace
