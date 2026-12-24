/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>

// A compiled host kernel may be shared by several executors. Bind its polls
// on the invoking thread, and carry the binding into any parallel callbacks
// that poll. Native table functions should capture current() by value, create
// a scope from it in each polling worker, and join the workers before returning:
// the binding borrows the executor's flags. It also works for inline callbacks.
class CpuKernelInterruptScope {
 public:
  struct Binding {
    const std::atomic_bool* runtime;
    const std::atomic_bool* watchdog;
  };

  explicit CpuKernelInterruptScope(Binding binding);
  ~CpuKernelInterruptScope();
  CpuKernelInterruptScope(const CpuKernelInterruptScope&) = delete;
  CpuKernelInterruptScope& operator=(const CpuKernelInterruptScope&) = delete;
  static Binding current();

 private:
  Binding previous_;
};
