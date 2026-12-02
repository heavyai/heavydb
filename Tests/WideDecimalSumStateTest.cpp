/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "QueryEngine/WideDecimalExtremaRuntime.h"
#include "QueryEngine/WideDecimalSumRuntime.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <thread>

namespace {
using wide_decimal_sum::Partial;
using wide_decimal_sum::Result;

void merge(Partial& dst, const Partial& src) {
  auto& d = dst.total.words;
  const auto& s = src.total.words;
  merge_wide_decimal_sum_shared(
      d, d + 1, d + 2, d + 3, &dst.seen, s[0], s[1], s[2], s[3], src.seen);
}

TEST(WideDecimalSum, NullZeroAndLateNarrowing) {
  Partial p{};
  merge(p, Partial{});
  wide_decimal::Int128 out{{17, 19}};
  EXPECT_EQ(Result::Null, wide_decimal_sum::finalize(p, 0, 10, 0, out));
  EXPECT_EQ(17u, out.words[0]);
  EXPECT_EQ(19u, out.words[1]);
  wide_decimal_sum::update_shared(wide_decimal_sum::slots(p), {{0, 0}});
  EXPECT_EQ(Result::Value, wide_decimal_sum::finalize(p, 0, 10, 0, out));
  EXPECT_EQ(0u, out.words[0]);
  EXPECT_EQ(0u, out.words[1]);
  const auto million_squared = wide_decimal::multiply(1'000'000, 1'000'000);
  wide_decimal_sum::update_shared(wide_decimal_sum::slots(p), million_squared);
  EXPECT_EQ(Result::Overflow, wide_decimal_sum::finalize(p, 0, 10, 0, out));
  EXPECT_EQ(0u, out.words[0]);
  Partial neg{};
  wide_decimal_sum::update_shared(wide_decimal_sum::slots(neg),
                                  wide_decimal::multiply(-999'999, 1'000'000));
  merge(p, neg);
  EXPECT_EQ(Result::Value, wide_decimal_sum::finalize(p, 0, 10, 0, out));
  EXPECT_EQ(1'000'000u, out.words[0]);
  EXPECT_EQ(0u, out.words[1]);
}

TEST(WideDecimalSum, NonGroupedColumnReadbackAndStridedMerge) {
  std::array<std::array<int64_t, 3>, 5> storage{};
  std::array<const int64_t*, 5> columns;
  for (size_t i = 0; i < columns.size(); ++i) {
    columns[i] = storage[i].data();
  }
  // Two completed lanes carry 2^160 and 1-2^160; the unused lane stays NULL.
  storage[2][0] = int64_t{1} << 32;
  storage[4][0] = 1;
  storage[0][2] = 1;
  storage[2][2] = -(int64_t{1} << 32);
  storage[3][2] = -1;
  storage[4][2] = 1;
  const auto p = wide_decimal_sum::reduce_columns(columns.data(), 3);
  EXPECT_EQ(1u, p.seen);
  EXPECT_EQ(1u, p.total.words[0]);
  EXPECT_EQ(0u, p.total.words[1] | p.total.words[2] | p.total.words[3]);

  uint64_t src[15]{};
  uint64_t dst[10]{};
  src[0] = UINT64_MAX;
  src[12] = 1;
  wide_decimal_sum::merge_strided_shared(dst + 1, 2, src, 3);
  merge_wide_decimal_sum(dst + 1, dst + 3, dst + 5, dst + 7, dst + 9, 1, 0, 0, 0, 1);
  const uint64_t expected[] = {0, 0, 0, 1, 0, 0, 0, 0, 0, 1};
  EXPECT_TRUE(std::equal(std::begin(dst), std::end(dst), std::begin(expected)));
}

TEST(WideDecimalSum, SharedRowAndPartialCarries) {
  constexpr size_t nworkers = 4;
  constexpr size_t repeats = 513;
  // Each add is signed-128 MAX. The low and middle limbs both wrap.
  constexpr uint64_t lo = UINT64_MAX;
  constexpr uint64_t hi = uint64_t{INT64_MAX};
  std::array<std::array<uint64_t, 3>, 5> cols{};
  std::array<Partial, nworkers> parts{};
  std::array<std::thread, nworkers> workers;
  std::atomic<size_t> ready{0};
  Partial reduced{};
  for (size_t k = 0; k < nworkers; ++k) {
    workers[k] = std::thread([&, k] {
      ++ready;
      while (ready != nworkers) {
        std::this_thread::yield();
      }
      for (size_t i = 0; i < repeats; ++i) {
        agg_wide_decimal_sum_shared(
            &cols[0][1], &cols[1][1], &cols[2][1], &cols[3][1], &cols[4][1], lo, hi);
        wide_decimal_sum::update_shared(wide_decimal_sum::slots(parts[k]), {{lo, hi}});
      }
      merge(reduced, parts[k]);
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  // Even N times (2^127-1) = (N/2)*2^128 - N.
  constexpr uint64_t n = nworkers * repeats;
  constexpr std::array<uint64_t, 5> expected{
      {uint64_t{0} - n, UINT64_MAX, n / 2 - 1, 0, 1}};
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(expected[i], cols[i][1]);
    EXPECT_EQ(0u, cols[i][0]);
    EXPECT_EQ(0u, cols[i][2]);
  }
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(expected[i], reduced.total.words[i]);
  }
  EXPECT_EQ(1u, reduced.seen);
}

TEST(WideDecimalExtrema, SharedWinnersAreWholeSignedValues) {
  using Words = std::array<uint64_t, 4>;
  // Signed order; negative and positive winners beyond 38 digits, with ties
  // in higher limbs so replacing just one limb would give a mixed result.
  constexpr std::array<Words, 6> ordered{{
      {UINT64_MAX, 127, UINT64_MAX - 1, UINT64_MAX},
      {0, 128, UINT64_MAX - 1, UINT64_MAX},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX},
      {0, 0, 0, 0},
      {0, 0, uint64_t{1} << 28, 0},
      {UINT64_MAX, 0, uint64_t{1} << 28, 0},
  }};
  std::array<std::array<uint64_t, 4>, 5> cols{};
  const auto update = [&](const Words& w, uint64_t valid) {
    merge_wide_decimal_min_shared(&cols[0][1],
                                  &cols[1][1],
                                  &cols[2][1],
                                  &cols[3][1],
                                  &cols[4][1],
                                  w[0],
                                  w[1],
                                  w[2],
                                  w[3],
                                  valid);
    merge_wide_decimal_max_shared(&cols[0][2],
                                  &cols[1][2],
                                  &cols[2][2],
                                  &cols[3][2],
                                  &cols[4][2],
                                  w[0],
                                  w[1],
                                  w[2],
                                  w[3],
                                  valid);
  };
  update(ordered.back(), 0);
  EXPECT_EQ(0u, cols[4][1] | cols[4][2]);
  update(ordered[3], 1);
  EXPECT_EQ(1u, cols[4][1]);
  EXPECT_EQ(1u, cols[4][2]);
  std::array<std::thread, 4> writers;
  std::atomic<unsigned> ready{0};
  for (size_t k = 0; k < writers.size(); ++k) {
    writers[k] = std::thread([&, k] {
      ++ready;
      while (ready != writers.size()) {
        std::this_thread::yield();
      }
      for (size_t i = 0; i < 127; ++i) {
        update(ordered[(i + k) % ordered.size()], 1);
      }
    });
  }
  for (auto& w : writers) {
    w.join();
  }
  for (size_t j = 0; j < 4; ++j) {
    EXPECT_EQ(ordered.front()[j], cols[j][1]);
    EXPECT_EQ(ordered.back()[j], cols[j][2]);
  }
  for (const auto& col : cols) {
    EXPECT_EQ(0u, col[0] | col[3]);
  }
  EXPECT_EQ(1u, cols[4][1]);
  EXPECT_EQ(1u, cols[4][2]);
}

TEST(WideDecimalExtrema, ReadbackKeepsPrivateLaneValidity) {
  const int64_t limbs[5][4] = {
      {0, 1, 7, 5}, {0, -1, 5, -1}, {0, -1, 5, -1}, {0, -1, 5, -1}, {0, 1, 0, 1}};
  const int64_t* cols[] = {limbs[0], limbs[1], limbs[2], limbs[3], limbs[4]};
  for (bool minimum : {false, true}) {
    const auto result = minimum ? wide_decimal_extrema::reduce_columns<true>(cols, 4)
                                : wide_decimal_extrema::reduce_columns<false>(cols, 4);
    EXPECT_EQ(1u, result.seen);
    EXPECT_EQ(minimum ? 1u : 5u, result.total.words[0]);
    for (size_t j = 1; j < 4; ++j) {
      EXPECT_EQ(UINT64_MAX, result.total.words[j]);
    }
  }
  EXPECT_EQ(0u, wide_decimal_extrema::reduce_columns<true>(cols, 0).seen);
  EXPECT_EQ(0u, wide_decimal_extrema::reduce_columns<false>(cols, 1).seen);
}
}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
