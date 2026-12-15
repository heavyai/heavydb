/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace heavyai {
using shared_mutex = std::shared_timed_mutex;
template <typename T>
using lock_guard = std::lock_guard<T>;
template <typename T>
using unique_lock = std::unique_lock<T>;
template <typename T>
using shared_lock = std::shared_lock<T>;

// A shared_mutex that additionally records per-thread hold depth, so a callee
// can detect when the calling thread already holds the lock. Used for locks
// whose acquisition order depends on caller context — e.g. a path that may
// take the lock only when it is not already held.
class TrackedSharedMutex {
 public:
  void lock() {
    impl_.lock();
    ++depth().unique;
  }
  void unlock() {
    --depth().unique;
    impl_.unlock();
  }
  bool try_lock() {
    if (!impl_.try_lock()) {
      return false;
    }
    ++depth().unique;
    return true;
  }
  void lock_shared() {
    impl_.lock_shared();
    ++depth().shared;
  }
  void unlock_shared() {
    --depth().shared;
    impl_.unlock_shared();
  }
  bool try_lock_shared() {
    if (!impl_.try_lock_shared()) {
      return false;
    }
    ++depth().shared;
    return true;
  }

  bool thread_holds() const { return thread_holds_unique() || thread_holds_shared(); }
  bool thread_holds_unique() const { return depth().unique > 0; }
  bool thread_holds_shared() const { return depth().shared > 0; }

 private:
  struct Depth {
    int unique{0};
    int shared{0};
  };
  Depth& depth() const {
    static thread_local std::unordered_map<const TrackedSharedMutex*, Depth> depths;
    return depths[this];
  }
  heavyai::shared_mutex impl_;
};
}  // namespace heavyai
