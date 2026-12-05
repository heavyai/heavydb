/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "DynamicWatchdog.h"
#include "ErrorHandling.h"
#include "Execute.h"

ScopeGuard Executor::registerCpuKernelInterrupt(bool runtime, bool watchdog) {
  if (!runtime && !watchdog) {
    return [] {};
  }
  std::lock_guard<std::mutex> lock(active_kernels_mutex_);
  if (interrupted_.load()) {
    throw QueryExecutionError(ErrorCode::INTERRUPTED);
  }
  ScopeGuard unregister = [this, runtime, watchdog] {
    std::lock_guard<std::mutex> lock(active_kernels_mutex_);
    active_cpu_runtime_kernels_ -= runtime;
    active_cpu_watchdog_kernels_ -= watchdog;
  };
  active_cpu_runtime_kernels_ += runtime;
  active_cpu_watchdog_kernels_ += watchdog;
  return unregister;
}

#ifdef HAVE_CUDA
namespace {
CUdeviceptr module_global(CUmodule module, const char* name, size_t expected_size) {
  CUdeviceptr ptr;
  size_t size;
  checkCudaErrors(cuModuleGetGlobal(&ptr, &size, module, name));
  CHECK_EQ(size, expected_size);
  return ptr;
}

auto restore_cuda_context() {
  CUcontext original;
  checkCudaErrors(cuCtxGetCurrent(&original));
  return ScopeGuard([original] {
    if (const auto status = cuCtxSetCurrent(original); status != CUDA_SUCCESS) {
      LOG(ERROR) << "Could not restore CUDA context: " << CudaErrorLog{status};
    }
  });
}
}  // namespace

void Executor::registerGpuKernelInterrupt(CUmodule module,
                                          int device_id,
                                          CUstream stream,
                                          bool runtime,
                                          unsigned watchdog_time_limit) const {
  std::lock_guard<std::mutex> lock(active_kernels_mutex_);
  // Do not clear an interrupt delivered while this launch was preparing or waiting.
  if (interrupted_.load()) {
    throw QueryExecutionError(ErrorCode::INTERRUPTED);
  }
  auto restore = restore_cuda_context();
  data_mgr_->getCudaMgr()->setContext(device_id);
  if (watchdog_time_limit) {
    const uint64_t budget = deviceCycles(device_id, watchdog_time_limit);
    const auto dst = module_global(module, "dw_cycle_budget", sizeof(budget));
    checkCudaErrors(cuMemcpyHtoDAsync(dst, &budget, sizeof(budget), stream));
    checkCudaErrors(cuStreamSynchronize(stream));
    CUdeviceptr starts;
    size_t bytes;
    checkCudaErrors(cuModuleGetGlobal(&starts, &bytes, module, "dw_sm_cycle_start"));
    CHECK_EQ(bytes % sizeof(uint32_t), size_t(0));
    checkCudaErrors(cuMemsetD32Async(starts, 0, bytes / sizeof(uint32_t), stream));
    checkCudaErrors(cuMemsetD32Async(
        module_global(module, "dw_abort", sizeof(uint32_t)), 0, 1, stream));
    VLOG(1) << "Dynamic Watchdog budget: GPU " << device_id << ": " << watchdog_time_limit
            << "ms, " << budget << " cycles";
  }
  if (runtime) {
    checkCudaErrors(cuMemsetD32Async(
        module_global(module, "runtime_interrupt_flag", sizeof(uint32_t)), 0, 1, stream));
  }
  checkCudaErrors(cuStreamSynchronize(stream));
  const auto inserted =
      gpu_active_kernel_module_
          .emplace(device_id, ActiveGpuKernel{module, runtime, watchdog_time_limit != 0})
          .second;
  CHECK(inserted);
}
#endif

void Executor::unregisterActiveModule(int device_id) const {
#ifdef HAVE_CUDA
  std::lock_guard<std::mutex> lock(active_kernels_mutex_);
  if (!gpu_active_kernel_module_.erase(device_id)) {
    LOG(WARNING) << "Executor-" << executor_id_ << ": No active GPU kernel on device "
                 << device_id << " to unregister";
  }
#endif
}

void Executor::interrupt(const std::string& query_session,
                         const std::string& interrupt_session) {
  const auto allow_interrupt =
      g_enable_runtime_query_interrupt || g_enable_non_kernel_time_query_interrupt;
  if (!allow_interrupt && !g_enable_dynamic_watchdog) {
    return;
  }
  heavyai::unique_lock<heavyai::shared_mutex> session_lock(executor_session_mutex_);
  if (allow_interrupt || !query_session.empty()) {
    if (!queries_session_map_.count(query_session)) {
      return;
    }
    // Several executors may be running submissions for this session. Signal each
    // owning executor even if another one has already marked the session.
    setQuerySessionAsInterrupted(query_session, session_lock);
    if (query_session != current_query_session_) {
      return;
    }
  }
  std::lock_guard<std::mutex> lock(active_kernels_mutex_);
  interrupted_.store(true);
  session_lock.unlock();

  // The absence of a registered GPU module does not imply a CPU kernel: the
  // query may still be fetching, reducing, or between launches.
  if (active_cpu_runtime_kernels_) {
    check_interrupt_init(static_cast<unsigned>(INT_ABORT));
    signalled_cpu_runtime_ = true;
  }
  if (active_cpu_watchdog_kernels_) {
    dynamic_watchdog_init(static_cast<unsigned>(DW_ABORT));
    signalled_cpu_watchdog_ = true;
  }
#ifdef HAVE_CUDA
  if (gpu_active_kernel_module_.empty()) {
    return;
  }
  auto restore = restore_cuda_context();
  for (const auto& [device_id, kernel] : gpu_active_kernel_module_) {
    data_mgr_->getCudaMgr()->setContext(device_id);
    CUstream stream;
    checkCudaErrors(cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, 1));
    ScopeGuard destroy = [stream] {
      if (const auto status = cuStreamDestroy(stream); status != CUDA_SUCCESS) {
        LOG(ERROR) << "Could not release interrupt stream: " << CudaErrorLog{status};
      }
    };
    const uint32_t abort = 1;
    const auto signal = [&](const char* name) {
      const auto flag = module_global(kernel.module, name, sizeof(abort));
      checkCudaErrors(cuMemcpyHtoDAsync(flag, &abort, sizeof(abort), stream));
    };
    if (kernel.watchdog) {
      signal("dw_abort");
    }
    if (kernel.runtime) {
      signal("runtime_interrupt_flag");
    }
    // Finish the writes before unregister can release the module for another launch.
    checkCudaErrors(cuStreamSynchronize(stream));
  }
#endif
}

void Executor::resetInterrupt() {
  std::lock_guard<std::mutex> lock(active_kernels_mutex_);
  if (signalled_cpu_runtime_) {
    check_interrupt_init(static_cast<unsigned>(INT_RESET));
    signalled_cpu_runtime_ = false;
  }
  if (signalled_cpu_watchdog_) {
    dynamic_watchdog_init(static_cast<unsigned>(DW_RESET));
    signalled_cpu_watchdog_ = false;
  }
  interrupted_.store(false);
}
