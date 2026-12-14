/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <thread>
#include <utility>

#include "CpuKernelInterrupt.h"
#include "DynamicWatchdog.h"
#include "Logger/Logger.h"
#include "RuntimeFunctions.h"
#include "Shared/funcannotations.h"

namespace {
thread_local CpuKernelInterruptScope::Binding cpu_kernel_interrupt{};
}

CpuKernelInterruptScope::CpuKernelInterruptScope(Binding binding)
    : previous_(std::exchange(cpu_kernel_interrupt, binding)) {}

CpuKernelInterruptScope::~CpuKernelInterruptScope() {
  cpu_kernel_interrupt = previous_;
}

CpuKernelInterruptScope::Binding CpuKernelInterruptScope::current() {
  return cpu_kernel_interrupt;
}

// Keep this entry point outside RuntimeFunctions.bc: even an inlined JIT
// caller must consult the host thread's binding, not a cloned module global.
extern "C" RUNTIME_EXPORT bool check_interrupt_init(unsigned command) {
  static std::atomic_bool legacy_abort{false};
  if (command == static_cast<unsigned>(INT_CHECK)) {
    return (cpu_kernel_interrupt.runtime ? *cpu_kernel_interrupt.runtime : legacy_abort)
        .load();
  }
  if (command == static_cast<unsigned>(INT_ABORT)) {
    legacy_abort.store(true);
  } else if (command == static_cast<unsigned>(INT_RESET)) {
    legacy_abort.store(false);
  }
  return false;
}

static FORCE_INLINE uint64_t read_cycle_counter(void) {
#if (defined(__x86_64__) || defined(__x86_64))
  unsigned hi, lo;
  __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
#else
  // Plug in other architectures' cycle counter reads, e.g. MRC on ARM
  return 0LL;
#endif
}

extern "C" RUNTIME_EXPORT uint64_t dynamic_watchdog_init(unsigned ms_budget) {
  static uint64_t dw_cycle_start = 0ULL;
  static uint64_t dw_cycle_budget = 0ULL;
  static std::atomic_bool dw_abort{false};

  if (ms_budget == static_cast<unsigned>(DW_DEADLINE)) {
    if ((cpu_kernel_interrupt.watchdog ? *cpu_kernel_interrupt.watchdog : dw_abort)
            .load()) {
      return 0LL;
    }
    return dw_cycle_start + dw_cycle_budget;
  }
  if (ms_budget == static_cast<unsigned>(DW_ABORT)) {
    dw_abort = true;
    return 0LL;
  }
  if (ms_budget == static_cast<unsigned>(DW_RESET)) {
    dw_abort = false;
    return 0LL;
  }

  // Init cycle start, measure freq, set and return cycle budget
  dw_cycle_start = read_cycle_counter();
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  auto freq_kHz = read_cycle_counter() - dw_cycle_start;
  dw_cycle_budget = freq_kHz * static_cast<uint64_t>(ms_budget);
  VLOG(1) << "INIT: thread " << std::this_thread::get_id() << ": ms_budget " << ms_budget
          << ", cycle_start " << dw_cycle_start << ", cycle_budget " << dw_cycle_budget
          << ", dw_deadline " << dw_cycle_start + dw_cycle_budget;
  return dw_cycle_budget;
}

// timeout detection
extern "C" RUNTIME_EXPORT bool dynamic_watchdog() {
  auto clock = read_cycle_counter();
  auto dw_deadline = dynamic_watchdog_init(static_cast<unsigned>(DW_DEADLINE));
  if (clock > dw_deadline) {
    LOG(INFO) << "TIMEOUT: thread " << std::this_thread::get_id() << ": clock " << clock
              << ", deadline " << dw_deadline;
    return true;
  }
  return false;
}
