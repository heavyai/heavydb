/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

class ResultSet;
namespace concurrent_sum {
struct Signature;
struct RetrySeparateSum : std::runtime_error {
  RetrySeparateSum() : std::runtime_error("Scalar subquery must execute separately") {}
};

// QueryRunner dispatches on a worker thread. Count actual substitutions,
// not eligibility or kernel compilation, so tests can detect silent fallback.
inline std::atomic<size_t> substitutions{0};
}  // namespace concurrent_sum

// The first word is still reserved for TOTAL_MATCHED. The rest is private
// to this work unit. The independent scalar reduction sees each input product
// once, before grouping could change intermediate overflow behavior.
class ConcurrentSum {
 public:
  static constexpr int64_t stripes = 4096;
  static constexpr int64_t bound = INT32_MAX;
  static constexpr int64_t rejected = 1 + 2 * stripes;
  static constexpr int64_t slots = rejected + 1;

  struct Result {
    int64_t value;
    int64_t rows;
    size_t launches;
  };

  // One multifragment kernel per device. If IDs repeat, device ID cannot
  // identify a kernel uniquely and we must not use these contributions.
  void begin(const std::vector<int>& kernel_devices) {
    std::lock_guard<std::mutex> guard(mutex_);
    signature_.reset();
    produced_.reset();
    pending_ = std::set<int>(kernel_devices.begin(), kernel_devices.end());
    valid_ = !pending_.empty() && *pending_.begin() >= 0 &&
             pending_.size() == kernel_devices.size();
    launches_ = 0;
    rows_ = value_ = 0;
  }

  void merge(int device_id, const int64_t* data) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!valid_ || pending_.erase(device_id) != 1 || data[rejected]) {
      valid_ = false;
      return;
    }
    ++launches_;
    for (int64_t i = 0; i < stripes; ++i) {
      const auto n = data[1 + stripes + i];
      const auto sum = data[1 + i];
      if (n < 0 || n > INT64_MAX / bound - rows_ || sum < 0 || sum > n * bound) {
        valid_ = false;
        return;
      }
      rows_ += n;
      value_ += sum;
    }
  }

  std::optional<Result> result() const {
    std::lock_guard<std::mutex> guard(mutex_);
    if (valid_ && rows_ && pending_.empty()) {
      return Result{value_, rows_, launches_};
    }
    return std::nullopt;
  }

  // Bind the completed reduction to the actual result that survived retries.
  void finish(const std::shared_ptr<ResultSet>& output,
              std::shared_ptr<const concurrent_sum::Signature> signature) {
    std::lock_guard<std::mutex> guard(mutex_);
    produced_ = output;
    signature_ = std::move(signature);
  }

  std::shared_ptr<const concurrent_sum::Signature> signatureFor(
      const std::shared_ptr<ResultSet>& output) const {
    std::lock_guard<std::mutex> guard(mutex_);
    return output && produced_.lock() == output ? signature_ : nullptr;
  }

 private:
  mutable std::mutex mutex_;
  std::weak_ptr<ResultSet> produced_;
  std::shared_ptr<const concurrent_sum::Signature> signature_;
  std::set<int> pending_;
  bool valid_{false};
  int64_t rows_{0};
  int64_t value_{0};
  size_t launches_{0};
};
