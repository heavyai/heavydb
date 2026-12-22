/*
 * Copyright 2026 Heavy.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <condition_variable>
#include <mutex>
#include <unordered_set>

namespace import_export {

// Ordered commit gate for parallel import.
//
// The delimited driver splits the file into row-aligned buffers and parses
// each buffer on its own async task. Each task parses a contiguous slice of
// the file, then commits its import buffers to the fragmenter. Without
// coordination the commits land in thread-completion order, so the physical
// row order in the table is not the file order — which silently defeats
// sorted-file COPY as a clustering path (zone maps / fragment skipping are
// only selective when fragments are spatially or key-wise compact).
//
// The gate hands each buffer a dense sequence number at dispatch time and
// serializes the commit phase in that order. Parsing stays fully parallel;
// only the fragment append is ordered.
class OrderedCommitter {
 public:
  // Block until it is this batch's turn to commit — i.e. every batch with
  // a smaller sequence number has finished its turn (committed or
  // released). Returns false if the import was aborted while waiting.
  bool wait_turn(const size_t seq) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return aborted_ || seq == next_seq_; });
    return !aborted_;
  }

  // Mark this batch done and advance the queue past it and any batches
  // that already released early. Called exactly once per batch on every
  // exit path (commit, parse abort, interrupt, exception, empty batch) —
  // release may arrive before the batch's turn comes up, so it is
  // recorded rather than assumed to be the head of the queue.
  void finish_turn(const size_t seq) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_.insert(seq);
      while (finished_.erase(next_seq_)) {
        ++next_seq_;
      }
    }
    cv_.notify_all();
  }

  // Release all waiters without committing — for import-level aborts so
  // queued batches bail instead of appending rows of a failed import.
  void abort() {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  // Smallest sequence number whose batch has not finished. All smaller
  // numbers have called finish_turn().
  size_t next_seq_ = 0;
  // Batches that called finish_turn() before their turn came up;
  // bounded by the number of outstanding batches.
  std::unordered_set<size_t> finished_;
  bool aborted_ = false;
};

// RAII holder for a batch's commit turn: any exit path that never reaches
// the commit section still releases its sequence number, so an early return
// cannot stall the batches queued behind it.
struct OrderedCommitTicket {
  OrderedCommitter& committer;
  const size_t seq;
  OrderedCommitTicket(OrderedCommitter& c, const size_t s) : committer(c), seq(s) {}
  ~OrderedCommitTicket() { committer.finish_turn(seq); }
  bool wait() { return committer.wait_turn(seq); }
};

}  // namespace import_export
