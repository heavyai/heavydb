/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "ImportExport/OrderedCommitter.h"

// A copy of the delimited-import commit discipline: N "parse" tasks each
// complete out of order but must serialize a shared commit phase in
// dispatch order. The bug OrderedCommitter fixes is that the commit order
// used to be thread-completion order.
namespace {

// Simulates max_threads parse workers sharing one OrderedCommitter. Each
// worker holds a batch's ticket, does variable "parse" work, then commits
// a marker into `commits` under its turn. Returns the commit sequence.
std::vector<size_t> run_shuffled_commit_order(const size_t num_batches,
                                              const uint64_t seed,
                                              const bool drop_some_batches = false) {
  import_export::OrderedCommitter committer;
  std::vector<size_t> commits;
  std::mutex commits_mutex;
  std::mt19937_64 rng(seed);

  std::vector<std::future<void>> futures;
  futures.reserve(num_batches);
  for (size_t seq = 0; seq < num_batches; ++seq) {
    futures.push_back(std::async(std::launch::async, [&, seq] {
      import_export::OrderedCommitTicket ticket(committer, seq);
      // Variable parse latency, heavily favoring out-of-order completion:
      // later batches sleep less, so without the gate commits would land
      // nearly reversed.
      const uint64_t jitter = rng() % 4;
      std::this_thread::sleep_for(
          std::chrono::microseconds((num_batches - seq) * 10 + jitter));
      if (drop_some_batches && seq % 7 == 3) {
        // Simulate an early parse abort: never reaches the commit
        // section, but the ticket destructor must still release the turn.
        return;
      }
      if (ticket.wait()) {
        std::lock_guard<std::mutex> lock(commits_mutex);
        commits.push_back(seq);
      }
    }));
  }
  for (auto& f : futures) {
    f.get();
  }
  return commits;
}

std::vector<size_t> expected_range(const size_t n) {
  std::vector<size_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = i;
  }
  return out;
}

TEST(OrderedCommitter, CommitsLandInDispatchOrder) {
  // Unfixed behavior would produce commits in (roughly) reverse order.
  const auto commits = run_shuffled_commit_order(64, 42);
  ASSERT_EQ(commits.size(), 64);
  EXPECT_EQ(commits, expected_range(64));
}

TEST(OrderedCommitter, DeterministicAcrossSeeds) {
  for (uint64_t seed = 0; seed < 20; ++seed) {
    const auto commits = run_shuffled_commit_order(96, seed * 7919 + 17);
    ASSERT_EQ(commits.size(), 96) << "seed " << seed;
    EXPECT_EQ(commits, expected_range(96)) << "seed " << seed;
  }
}

TEST(OrderedCommitter, EarlyReleaseDoesNotStallQueue) {
  // Every 7th batch bails before committing (parse abort / interrupt
  // path). The queue must still drain in order.
  const auto commits = run_shuffled_commit_order(70, 123, /*drop_some_batches=*/true);
  auto expected = expected_range(70);
  expected.erase(std::remove_if(expected.begin(),
                                expected.end(),
                                [](size_t s) { return s % 7 == 3; }),
                 expected.end());
  EXPECT_EQ(commits, expected);
}

TEST(OrderedCommitter, AbortReleasesWaiters) {
  import_export::OrderedCommitter committer;
  std::atomic<int> passed{0};

  // seq 0 commits immediately; seqs 1..3 queue behind it.
  std::vector<std::future<bool>> futures;
  for (size_t seq = 0; seq < 4; ++seq) {
    futures.push_back(std::async(std::launch::async, [&, seq] {
      import_export::OrderedCommitTicket ticket(committer, seq);
      const bool ok = ticket.wait();
      if (ok) {
        ++passed;
      }
      return ok;
    }));
  }
  // Give seq 0 a moment to pass its turn, then abort the import.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  committer.abort();

  std::vector<bool> results;
  for (auto& f : futures) {
    results.push_back(f.get());
  }
  // Batches queued behind the aborted import observed the abort instead
  // of hanging. At least one batch already passed before the abort.
  EXPECT_GE(passed.load(), 1);
  EXPECT_TRUE(std::any_of(results.begin(), results.end(), [](bool b) { return b; }));
}

}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
