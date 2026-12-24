/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "JumpBufferTransferMgr.h"

#include <optional>

#include "CudaMgr/CudaShared.h"
#include "Logger/Logger.h"

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

size_t g_jump_buffer_size{128 * 1024 * 1024};  // 128MB
size_t g_jump_buffer_parallel_copy_threads{4};
size_t g_jump_buffer_slots_per_device{1};
bool g_enable_lazy_jump_buffer_allocation{false};
bool g_enable_numa_local_jump_buffers{false};
bool g_enable_background_jump_buffer_allocation{false};

// We use a larger default minimum transfer size for D2H transfers because host memory
// copies from the pinned jump buffer are slower than copies to the pinned jump buffer
// and require larger transfers to amortize the overhead.
size_t g_jump_buffer_min_h2d_transfer_threshold{32 * 1024 * 1024};  // 32MB
size_t g_jump_buffer_min_d2h_transfer_threshold{64 * 1024 * 1024};  // 64MB

namespace CudaMgr_Namespace {
JumpBufferTransferMgr::JumpBufferTransferMgr(
    size_t device_count,
    const std::vector<CUcontext>& device_contexts)
    : device_count_(device_count), device_contexts_(device_contexts) {
  if (g_jump_buffer_size > 0) {
    CHECK_EQ(device_count_, device_contexts_.size());

    const auto slot_count = std::max<size_t>(g_jump_buffer_slots_per_device, 1);
    try {
      jump_buffers_.resize(device_count_);
      for (size_t device_num = 0; device_num < device_count_; device_num++) {
        VLOG(1) << "Initializing jump buffers: device=" << device_num
                << " slots=" << slot_count << " bytes_per_slot=" << g_jump_buffer_size
                << " lazy=" << g_enable_lazy_jump_buffer_allocation
                << " prefer_local_numa=" << g_enable_numa_local_jump_buffers;
        auto& device_jump_buffers = jump_buffers_[device_num];
        device_jump_buffers.reserve(slot_count);
        for (size_t slot_idx = 0; slot_idx < slot_count; ++slot_idx) {
          device_jump_buffers.emplace_back(std::make_unique<QueuedJumpBuffer>());
          device_jump_buffers.back()->size = g_jump_buffer_size;
          if (!g_enable_lazy_jump_buffer_allocation) {
            device_jump_buffers.back()->buffer =
                allocatePinnedHostMem(device_num, g_jump_buffer_size);
          }
        }
      }
    } catch (...) {
      for (size_t device_num = 0; device_num < jump_buffers_.size(); ++device_num) {
        for (auto& jump_buffer : jump_buffers_[device_num]) {
          if (!jump_buffer || !jump_buffer->buffer) {
            continue;
          }
          try {
            freePinnedHostMem(device_num, jump_buffer->buffer);
          } catch (const std::exception& error) {
            LOG(ERROR) << "Failed to roll back pinned jump-buffer allocation: device="
                       << device_num << " error=" << error.what();
          } catch (...) {
            LOG(ERROR) << "Failed to roll back pinned jump-buffer allocation: device="
                       << device_num << " with an unknown error";
          }
          jump_buffer->buffer = nullptr;
        }
      }
      throw;
    }
    CHECK_EQ(device_count_, jump_buffers_.size());
  }
}

JumpBufferTransferMgr::~JumpBufferTransferMgr() {
  joinBackgroundAllocationThreads();
  if (!jump_buffers_.empty()) {
    int32_t device_num{0};
    for (auto& device_jump_buffers : jump_buffers_) {
      for (auto& jump_buffer : device_jump_buffers) {
        if (!jump_buffer) {
          continue;
        }
        if (!jump_buffer->buffer) {
          continue;
        }
        try {
          freePinnedHostMem(device_num, jump_buffer->buffer);
        } catch (const CudaErrorException& e) {
          if (e.getStatus() == CUDA_ERROR_DEINITIALIZED) {
            // Skip further attempts to free pinned host memory if the CUDA driver is
            // shutting down.
            jump_buffers_.clear();
            return;
          }
          VLOG(1) << "CUDA error when attempting to free pinned host memory: "
                  << e.what();
        }
        jump_buffer->buffer = nullptr;
        jump_buffer->size = 0;
      }
      device_num++;
    }
    jump_buffers_.clear();
  }
}

bool JumpBufferTransferMgr::shouldUseForHostToDeviceTransfer(size_t num_bytes) const {
  return g_jump_buffer_size > 0 && num_bytes >= g_jump_buffer_min_h2d_transfer_threshold;
}

bool JumpBufferTransferMgr::shouldUseForDeviceToHostTransfer(size_t num_bytes) const {
  return g_jump_buffer_size > 0 && num_bytes >= g_jump_buffer_min_d2h_transfer_threshold;
}

void JumpBufferTransferMgr::startBackgroundAllocations() {
  if (jump_buffers_.empty() || !g_enable_lazy_jump_buffer_allocation ||
      !g_enable_background_jump_buffer_allocation) {
    return;
  }

  int32_t device_num{0};
  for (auto& device_jump_buffers : jump_buffers_) {
    for (auto& jump_buffer : device_jump_buffers) {
      if (!jump_buffer) {
        continue;
      }
      // startBackgroundAllocation arbitrates with synchronous allocation through the
      // atomic flag, then examines buffer and size while holding transfer_mutex.
      startBackgroundAllocation(*jump_buffer, device_num);
    }
    ++device_num;
  }
}

namespace {
#ifdef __linux__
class ScopedNumaPolicy {
 public:
  explicit ScopedNumaPolicy(const int numa_node) : previous_mask_(kNumaMaskWordCount, 0) {
    if (numa_node < 0 || static_cast<unsigned long>(numa_node) >= kMaxNumaNodes) {
      return;
    }
    if (syscall(SYS_get_mempolicy,
                &previous_mode_,
                previous_mask_.data(),
                kMaxNumaNodes,
                nullptr,
                0) != 0) {
      return;
    }

    std::vector<unsigned long> target_mask(kNumaMaskWordCount, 0);
    target_mask[static_cast<size_t>(numa_node) / kBitsPerMaskWord] |=
        1UL << (static_cast<size_t>(numa_node) % kBitsPerMaskWord);
    restore_ =
        syscall(SYS_set_mempolicy, MPOL_PREFERRED, target_mask.data(), kMaxNumaNodes) ==
        0;
  }

  ~ScopedNumaPolicy() {
    if (!restore_) {
      return;
    }
    const auto base_mode = previous_mode_ & ~MPOL_MODE_FLAGS;
    const bool has_node_mask = base_mode != MPOL_DEFAULT && base_mode != MPOL_LOCAL;
    if (syscall(SYS_set_mempolicy,
                previous_mode_,
                has_node_mask ? previous_mask_.data() : nullptr,
                has_node_mask ? kMaxNumaNodes : 0,
                nullptr,
                0) != 0) {
      LOG(WARNING) << "Failed to restore the host NUMA allocation policy";
    }
  }

 private:
  static constexpr unsigned long kMaxNumaNodes{1024};
  static constexpr size_t kBitsPerMaskWord{sizeof(unsigned long) * 8};
  static constexpr size_t kNumaMaskWordCount{(kMaxNumaNodes + kBitsPerMaskWord - 1) /
                                             kBitsPerMaskWord};

  int previous_mode_{MPOL_DEFAULT};
  std::vector<unsigned long> previous_mask_;
  bool restore_{false};
};
#endif

void parallel_copy_buffer(int8_t* dst, const int8_t* src, size_t buffer_size) {
  CHECK_GT(buffer_size, size_t(0));

  // Calculate number of threads based on segment size ratio
  const size_t segment_size = std::max(g_jump_buffer_size / 2, size_t(1));
  CHECK_GT(g_jump_buffer_parallel_copy_threads, size_t(0));
  const size_t bytes_per_thread =
      std::max(segment_size / g_jump_buffer_parallel_copy_threads, size_t(1));
  const size_t num_threads =
      std::min(size_t(1) + (buffer_size - size_t(1)) / bytes_per_thread,
               g_jump_buffer_parallel_copy_threads);
  CHECK_GT(num_threads, size_t(0));

  size_t base_chunk_size = buffer_size / num_threads;
  size_t remainder = buffer_size % num_threads;

  std::vector<std::thread> threads;
  threads.reserve(num_threads);

  size_t offset = 0;
  for (size_t i = 0; i < num_threads; ++i) {
    size_t thread_chunk_size = base_chunk_size;
    if (remainder > 0) {
      thread_chunk_size++;
      remainder--;
    }

    try {
      threads.emplace_back(
          [=]() { memcpy(dst + offset, src + offset, thread_chunk_size); });
    } catch (...) {
      for (auto& thread : threads) {
        thread.join();
      }
      throw;
    }

    offset += thread_chunk_size;
  }

  for (auto& thread : threads) {
    thread.join();
  }
}

constexpr size_t min_pipelined_segment_size = 16 * 1024 * 1024;  // 16MB

size_t get_segment_size(size_t num_bytes) {
  // Calculate dynamic segment size based on transfer size

  // Simply divide by 2 for double buffering
  size_t segment_size = num_bytes / 2 + num_bytes % 2;

  // Apply constraints
  segment_size = std::max(segment_size, min_pipelined_segment_size);
  segment_size = std::min(segment_size, g_jump_buffer_size / 2);

  return segment_size;
}

bool should_pipeline_pinned_producer_transfer(size_t num_bytes, size_t buffer_size) {
  return buffer_size >= min_pipelined_segment_size * 2 &&
         num_bytes > min_pipelined_segment_size;
}
}  // namespace

bool JumpBufferTransferMgr::copyHostToDevice(int8_t* device_ptr,
                                             const int8_t* host_ptr,
                                             size_t num_bytes,
                                             int32_t device_num,
                                             CUstream cuda_stream) {
  auto* jump_buffer = tryLockJumpBuffer(device_num);
  if (jump_buffer) {
    std::unique_lock<std::mutex> transfer_lock(jump_buffer->transfer_mutex,
                                               std::adopt_lock);
    if (!ensureJumpBufferAllocated(*jump_buffer, device_num)) {
      return false;
    }
    jump_buffer->segment_size = get_segment_size(num_bytes);

    resetTransferState(*jump_buffer);

    set_context(device_contexts_, device_num);

    std::thread producer;
    std::thread consumer;
    try {
      producer = createHostToDeviceProducer(*jump_buffer, host_ptr, num_bytes);
      consumer =
          createHostToDeviceConsumer(*jump_buffer, device_ptr, device_num, cuda_stream);
    } catch (...) {
      recordTransferError(*jump_buffer);
      jump_buffer->reader_cv.notify_all();
      jump_buffer->writer_cv.notify_all();
      if (producer.joinable()) {
        producer.join();
      }
      if (consumer.joinable()) {
        consumer.join();
      }
      throw;
    }

    producer.join();
    consumer.join();
    if (jump_buffer->transfer_exception) {
      std::rethrow_exception(jump_buffer->transfer_exception);
    }

    return true;
  } else {
    // Fall back to direct transfer if the transfer lock cannot be acquired
    return false;
  }
}

bool JumpBufferTransferMgr::copyHostToDeviceFromPinnedProducer(
    int8_t* device_ptr,
    size_t num_bytes,
    int32_t device_num,
    CUstream cuda_stream,
    const std::function<void(int8_t* host_ptr, size_t num_bytes, size_t offset)>&
        producer) {
  if (num_bytes == 0 || jump_buffers_.empty()) {
    return false;
  }

  auto* jump_buffer = tryLockJumpBuffer(device_num);
  if (!jump_buffer) {
    return false;
  }
  std::unique_lock<std::mutex> transfer_lock(jump_buffer->transfer_mutex,
                                             std::adopt_lock);
  if (!ensureJumpBufferAllocated(*jump_buffer, device_num)) {
    return false;
  }

  if (num_bytes <= jump_buffer->size &&
      !should_pipeline_pinned_producer_transfer(num_bytes, jump_buffer->size)) {
    producer(jump_buffer->buffer, num_bytes, 0);
    set_context(device_contexts_, device_num);
    if (cuda_stream) {
      check_error(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(device_ptr),
                                    jump_buffer->buffer,
                                    num_bytes,
                                    cuda_stream));
      check_error(cuStreamSynchronize(cuda_stream));
    } else {
      check_error(cuMemcpyHtoD(
          reinterpret_cast<CUdeviceptr>(device_ptr), jump_buffer->buffer, num_bytes));
    }
    return true;
  }

  jump_buffer->segment_size = get_segment_size(num_bytes);
  resetTransferState(*jump_buffer);

  set_context(device_contexts_, device_num);

  auto consumer_thread =
      createHostToDeviceConsumer(*jump_buffer, device_ptr, device_num, cuda_stream);
  try {
    runHostToDeviceProducer(*jump_buffer, num_bytes, producer);
  } catch (...) {
    recordTransferError(*jump_buffer);
    jump_buffer->reader_cv.notify_all();
    jump_buffer->writer_cv.notify_all();
    consumer_thread.join();
    throw;
  }
  consumer_thread.join();
  if (jump_buffer->transfer_exception) {
    std::rethrow_exception(jump_buffer->transfer_exception);
  }

  return true;
}

void JumpBufferTransferMgr::resetTransferState(QueuedJumpBuffer& jump_buffer) {
  std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
  jump_buffer.read_allowed[0] = false;
  jump_buffer.read_allowed[1] = false;
  // Start with segments available for writes
  jump_buffer.write_allowed[0] = true;
  jump_buffer.write_allowed[1] = true;
  jump_buffer.write_finished = false;
  jump_buffer.error_occurred = false;
  jump_buffer.transfer_exception = nullptr;
  jump_buffer.segment_buffer_size[0] = 0;
  jump_buffer.segment_buffer_size[1] = 0;
}

bool JumpBufferTransferMgr::ensureJumpBufferAllocated(QueuedJumpBuffer& jump_buffer,
                                                      int32_t device_num) {
  if (jump_buffer.buffer) {
    return true;
  }
  if (jump_buffer.size == 0 || g_jump_buffer_size == 0) {
    return false;
  }
  bool expected{false};
  if (!jump_buffer.allocation_in_progress.compare_exchange_strong(expected, true)) {
    return false;
  }

  try {
    jump_buffer.buffer = allocatePinnedHostMem(device_num, jump_buffer.size);
    jump_buffer.allocation_in_progress.store(false);
    return true;
  } catch (const CudaErrorException& e) {
    VLOG(1) << "Failed to allocate lazy pinned jump buffer of size " << jump_buffer.size
            << " bytes for device " << device_num << ": " << e.what();
    jump_buffer.size = 0;
    jump_buffer.allocation_in_progress.store(false);
    return false;
  } catch (...) {
    jump_buffer.allocation_in_progress.store(false);
    throw;
  }
}

void JumpBufferTransferMgr::recordTransferError(QueuedJumpBuffer& jump_buffer) {
  std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
  jump_buffer.error_occurred = true;
  if (!jump_buffer.transfer_exception) {
    jump_buffer.transfer_exception = std::current_exception();
  }
}

std::thread JumpBufferTransferMgr::createHostToDeviceProducer(
    QueuedJumpBuffer& jump_buffer,
    const int8_t* host_ptr,
    size_t num_bytes) {
  return std::thread([this, &jump_buffer, host_ptr, num_bytes]() {
    size_t bytes_remaining = num_bytes;
    size_t src_offset = 0;
    int32_t current_segment = 0;

    while (bytes_remaining > 0) {
      const size_t copy_size = std::min(bytes_remaining, jump_buffer.segment_size);

      // Wait for current segment to be available
      {
        std::unique_lock<std::mutex> lock(jump_buffer.queue_mutex);
        jump_buffer.writer_cv.wait(lock, [&]() {
          return jump_buffer.error_occurred || jump_buffer.write_allowed[current_segment];
        });
        if (jump_buffer.error_occurred) {
          return;
        }
        jump_buffer.write_allowed[current_segment] = false;
      }

      try {
        parallel_copy_buffer(
            jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
            host_ptr + src_offset,
            copy_size);
      } catch (...) {
        // Ensure consumer stops processing if an exception occurs.
        recordTransferError(jump_buffer);
        jump_buffer.reader_cv.notify_one();
        return;
      }

      // Mark segment as ready to be read and specify the segment buffer size
      {
        std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
        jump_buffer.read_allowed[current_segment] = true;
        jump_buffer.segment_buffer_size[current_segment] = copy_size;
      }
      jump_buffer.reader_cv.notify_one();

      bytes_remaining -= copy_size;
      src_offset += copy_size;
      current_segment = 1 - current_segment;
    }

    // Signal completion
    {
      std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
      jump_buffer.write_finished = true;
    }
    jump_buffer.reader_cv.notify_one();
  });
}

void JumpBufferTransferMgr::runHostToDeviceProducer(
    QueuedJumpBuffer& jump_buffer,
    size_t num_bytes,
    const std::function<void(int8_t* host_ptr, size_t num_bytes, size_t offset)>&
        producer) {
  size_t bytes_remaining = num_bytes;
  size_t src_offset = 0;
  int32_t current_segment = 0;

  while (bytes_remaining > 0) {
    const size_t copy_size = std::min(bytes_remaining, jump_buffer.segment_size);

    {
      std::unique_lock<std::mutex> lock(jump_buffer.queue_mutex);
      jump_buffer.writer_cv.wait(lock, [&]() {
        return jump_buffer.error_occurred || jump_buffer.write_allowed[current_segment];
      });
      if (jump_buffer.error_occurred) {
        return;
      }
      jump_buffer.write_allowed[current_segment] = false;
    }

    try {
      producer(jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
               copy_size,
               src_offset);
    } catch (...) {
      recordTransferError(jump_buffer);
      jump_buffer.reader_cv.notify_one();
      return;
    }

    {
      std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
      jump_buffer.read_allowed[current_segment] = true;
      jump_buffer.segment_buffer_size[current_segment] = copy_size;
    }
    jump_buffer.reader_cv.notify_one();

    bytes_remaining -= copy_size;
    src_offset += copy_size;
    current_segment = 1 - current_segment;
  }

  {
    std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
    jump_buffer.write_finished = true;
  }
  jump_buffer.reader_cv.notify_one();
}

std::thread JumpBufferTransferMgr::createHostToDeviceConsumer(
    QueuedJumpBuffer& jump_buffer,
    int8_t* device_ptr,
    int32_t device_num,
    CUstream cuda_stream) {
  return std::thread([this, &jump_buffer, device_ptr, device_num, cuda_stream]() {
    set_context(device_contexts_, device_num);

    int32_t current_segment = 0;
    size_t dst_offset = 0;

    bool continue_reading{true};
    while (continue_reading) {
      size_t copy_size;

      // Wait for the current segment to be ready for reads
      {
        std::unique_lock<std::mutex> lock(jump_buffer.queue_mutex);
        jump_buffer.reader_cv.wait(lock, [&]() {
          return jump_buffer.error_occurred ||
                 jump_buffer.read_allowed[current_segment] ||
                 (jump_buffer.write_finished && !jump_buffer.read_allowed[0] &&
                  !jump_buffer.read_allowed[1]);
        });

        if (jump_buffer.error_occurred) {
          return;
        }

        if (jump_buffer.read_allowed[current_segment]) {
          copy_size = jump_buffer.segment_buffer_size[current_segment];
          jump_buffer.read_allowed[current_segment] = false;
          continue_reading = true;
        } else {
          continue_reading = false;
        }
      }

      if (continue_reading) {
        try {
          if (cuda_stream) {
            check_error(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(device_ptr + dst_offset),
                jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
                copy_size,
                cuda_stream));
            check_error(cuStreamSynchronize(cuda_stream));
          } else {
            check_error(cuMemcpyHtoD(
                reinterpret_cast<CUdeviceptr>(device_ptr + dst_offset),
                jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
                copy_size));
          }
        } catch (...) {
          // Ensure producer stops processing if an exception occurs.
          recordTransferError(jump_buffer);
          jump_buffer.writer_cv.notify_one();
          return;
        }

        // Mark segment as available for writes
        {
          std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
          jump_buffer.write_allowed[current_segment] = true;
        }
        jump_buffer.writer_cv.notify_one();

        dst_offset += copy_size;
        current_segment = 1 - current_segment;
      }
    }
  });
}

bool JumpBufferTransferMgr::copyDeviceToHost(int8_t* host_ptr,
                                             const int8_t* device_ptr,
                                             size_t num_bytes,
                                             int32_t device_num,
                                             CUstream cuda_stream) {
  auto* jump_buffer = tryLockJumpBuffer(device_num);
  if (jump_buffer) {
    std::unique_lock<std::mutex> transfer_lock(jump_buffer->transfer_mutex,
                                               std::adopt_lock);
    if (!ensureJumpBufferAllocated(*jump_buffer, device_num)) {
      return false;
    }
    jump_buffer->segment_size = get_segment_size(num_bytes);

    resetTransferState(*jump_buffer);

    set_context(device_contexts_, device_num);

    std::thread producer;
    std::thread consumer;
    try {
      producer = createDeviceToHostProducer(
          *jump_buffer, device_ptr, device_num, cuda_stream, num_bytes);
      consumer = createDeviceToHostConsumer(*jump_buffer, host_ptr);
    } catch (...) {
      recordTransferError(*jump_buffer);
      jump_buffer->reader_cv.notify_all();
      jump_buffer->writer_cv.notify_all();
      if (producer.joinable()) {
        producer.join();
      }
      if (consumer.joinable()) {
        consumer.join();
      }
      throw;
    }

    producer.join();
    consumer.join();
    if (jump_buffer->transfer_exception) {
      std::rethrow_exception(jump_buffer->transfer_exception);
    }

    return true;
  } else {
    // Fall back to direct transfer if the transfer lock cannot be acquired
    return false;
  }
}

std::thread JumpBufferTransferMgr::createDeviceToHostProducer(
    QueuedJumpBuffer& jump_buffer,
    const int8_t* device_ptr,
    int32_t device_num,
    CUstream cuda_stream,
    size_t num_bytes) {
  return std::thread(
      [this, &jump_buffer, device_ptr, num_bytes, device_num, cuda_stream]() {
        set_context(device_contexts_, device_num);

        size_t bytes_remaining = num_bytes;
        size_t src_offset = 0;
        int32_t current_segment = 0;

        while (bytes_remaining > 0) {
          size_t copy_size = std::min(bytes_remaining, jump_buffer.segment_size);

          // Wait for current segment to be available
          {
            std::unique_lock<std::mutex> lock(jump_buffer.queue_mutex);
            jump_buffer.writer_cv.wait(lock, [&]() {
              return jump_buffer.error_occurred ||
                     jump_buffer.write_allowed[current_segment];
            });

            if (jump_buffer.error_occurred) {
              return;
            }

            jump_buffer.write_allowed[current_segment] = false;
          }

          try {
            // Copy from GPU to jump buffer
            if (cuda_stream) {
              check_error(cuMemcpyDtoHAsync(
                  jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
                  reinterpret_cast<CUdeviceptr>(device_ptr + src_offset),
                  copy_size,
                  cuda_stream));
              check_error(cuStreamSynchronize(cuda_stream));
            } else {
              check_error(cuMemcpyDtoH(
                  jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
                  reinterpret_cast<CUdeviceptr>(device_ptr + src_offset),
                  copy_size));
            }
          } catch (...) {
            // Ensure consumer stops processing if an exception occurs.
            recordTransferError(jump_buffer);
            jump_buffer.reader_cv.notify_one();
            return;
          }

          // Mark segment as ready for reads
          {
            std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
            jump_buffer.read_allowed[current_segment] = true;
            jump_buffer.segment_buffer_size[current_segment] = copy_size;
          }
          jump_buffer.reader_cv.notify_one();

          bytes_remaining -= copy_size;
          src_offset += copy_size;
          current_segment = 1 - current_segment;
        }

        // Signal completion
        {
          std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
          jump_buffer.write_finished = true;
        }
        jump_buffer.reader_cv.notify_one();
      });
}

std::thread JumpBufferTransferMgr::createDeviceToHostConsumer(
    QueuedJumpBuffer& jump_buffer,
    int8_t* host_ptr) {
  // Consumer thread - writes from jump buffer to host memory
  return std::thread([this, &jump_buffer, host_ptr]() {
    int32_t current_segment = 0;
    size_t dst_offset = 0;

    bool continue_reading{true};
    while (continue_reading) {
      size_t copy_size;

      // Wait for current segment to be ready for reads
      {
        std::unique_lock<std::mutex> lock(jump_buffer.queue_mutex);
        jump_buffer.reader_cv.wait(lock, [&]() {
          return jump_buffer.error_occurred ||
                 jump_buffer.read_allowed[current_segment] ||
                 (jump_buffer.write_finished && !jump_buffer.read_allowed[0] &&
                  !jump_buffer.read_allowed[1]);
        });

        if (jump_buffer.error_occurred) {
          return;
        }

        if (jump_buffer.read_allowed[current_segment]) {
          copy_size = jump_buffer.segment_buffer_size[current_segment];
          jump_buffer.read_allowed[current_segment] = false;
          continue_reading = true;
        } else {
          continue_reading = false;
        }
      }

      if (continue_reading) {
        try {
          // Copy from jump buffer to host memory
          parallel_copy_buffer(
              host_ptr + dst_offset,
              jump_buffer.buffer + (current_segment * jump_buffer.segment_size),
              copy_size);
        } catch (...) {
          // Ensure producer stops processing if an exception occurs.
          recordTransferError(jump_buffer);
          jump_buffer.writer_cv.notify_one();
          return;
        }

        // Mark segment as available
        {
          std::lock_guard<std::mutex> lock(jump_buffer.queue_mutex);
          jump_buffer.write_allowed[current_segment] = true;
        }
        jump_buffer.writer_cv.notify_one();

        dst_offset += copy_size;
        current_segment = 1 - current_segment;
      }
    }
  });
}

JumpBufferTransferMgr::QueuedJumpBuffer* JumpBufferTransferMgr::tryLockJumpBuffer(
    int32_t device_num) {
  CHECK_GE(device_num, 0);
  CHECK_LT(static_cast<size_t>(device_num), jump_buffers_.size());
  for (auto& jump_buffer : jump_buffers_[device_num]) {
    if (jump_buffer && !jump_buffer->allocation_in_progress.load() &&
        jump_buffer->transfer_mutex.try_lock()) {
      return jump_buffer.get();
    }
  }
  return nullptr;
}

int8_t* JumpBufferTransferMgr::allocatePinnedHostMem(int32_t device_num,
                                                     size_t num_bytes) {
  set_context(device_contexts_, device_num);

#if defined(__linux__) && CUDA_VERSION >= 12090
  std::optional<ScopedNumaPolicy> numa_policy;
  if (g_enable_numa_local_jump_buffers) {
    CUdevice device;
    check_error(cuCtxGetDevice(&device));
    int host_numa_id{-1};
    if (cuDeviceGetAttribute(&host_numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device) ==
        CUDA_SUCCESS) {
      numa_policy.emplace(host_numa_id);
    }
  }
#endif

  void* host_ptr;
  check_error(cuMemHostAlloc(&host_ptr, num_bytes, CU_MEMHOSTALLOC_PORTABLE));
  VLOG(1) << "Allocated pinned jump buffer: device=" << device_num
          << " bytes=" << num_bytes;
  return reinterpret_cast<int8_t*>(host_ptr);
}

void JumpBufferTransferMgr::freePinnedHostMem(int32_t device_num, int8_t* host_ptr) {
  if (!host_ptr) {
    return;
  }

  set_context(device_contexts_, device_num);
  check_error(cuMemFreeHost(host_ptr));
  VLOG(1) << "Freed pinned jump buffer: device=" << device_num;
}

void JumpBufferTransferMgr::startBackgroundAllocation(QueuedJumpBuffer& jump_buffer,
                                                      int32_t device_num) {
  bool expected{false};
  if (!jump_buffer.allocation_in_progress.compare_exchange_strong(expected, true)) {
    return;
  }
  try {
    allocation_threads_.emplace_back([this, &jump_buffer, device_num]() {
      std::lock_guard<std::mutex> transfer_lock(jump_buffer.transfer_mutex);
      if (jump_buffer.buffer || jump_buffer.size == 0) {
        jump_buffer.allocation_in_progress.store(false);
        return;
      }
      try {
        jump_buffer.buffer = allocatePinnedHostMem(device_num, jump_buffer.size);
      } catch (const CudaErrorException& e) {
        VLOG(1) << "Failed to allocate background pinned jump buffer of size "
                << jump_buffer.size << " bytes for device " << device_num << ": "
                << e.what();
        jump_buffer.size = 0;
      } catch (const std::exception& e) {
        VLOG(1) << "Unexpected error allocating background pinned jump buffer of size "
                << jump_buffer.size << " bytes for device " << device_num << ": "
                << e.what();
        jump_buffer.size = 0;
      } catch (...) {
        VLOG(1) << "Unexpected unknown error allocating background pinned jump buffer "
                   "of size "
                << jump_buffer.size << " bytes for device " << device_num;
        jump_buffer.size = 0;
      }
      jump_buffer.allocation_in_progress.store(false);
    });
  } catch (...) {
    jump_buffer.allocation_in_progress.store(false);
    throw;
  }
}

void JumpBufferTransferMgr::joinBackgroundAllocationThreads() {
  for (auto& thread : allocation_threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  allocation_threads_.clear();
}
}  // namespace CudaMgr_Namespace
