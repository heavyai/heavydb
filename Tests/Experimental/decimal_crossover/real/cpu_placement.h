/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

#include <omp.h>
#include <sched.h>

// Untimed preflight. The launcher binds 16 distinct consecutive cores with numactl.
inline void verify_cpu_placement(int tiles, int rows_per_tile) {
  constexpr int workers = 16;
  int first = 80;  // Measured configuration; also the standalone default.
  if (const char* env = std::getenv("DECIMAL_BENCH_FIRST_CPU")) {
    std::string_view value(env);
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, first);
    if (parsed.ec != std::errc{} || parsed.ptr != end || first < 0 ||
        first > std::numeric_limits<int>::max() - (workers - 1)) {
      throw std::runtime_error("invalid DECIMAL_BENCH_FIRST_CPU");
    }
  }
  if (omp_get_max_threads() != workers) {
    throw std::runtime_error("expected 16 CPU threads");
  }
  std::array<int, workers> cpus;
  cpus.fill(-1);
#pragma omp parallel
  { cpus[omp_get_thread_num()] = sched_getcpu(); }
  std::sort(cpus.begin(), cpus.end());
  for (int i = 0; i < workers; ++i) {
    if (cpus[i] != first + i) {
      throw std::runtime_error("OpenMP workers do not occupy the requested 16 cores");
    }
  }
  std::fprintf(stderr,
               "CPU=%d..%d nthreads=16 tiles=%d rows_per_tile=%d\n",
               first,
               first + workers - 1,
               tiles,
               rows_per_tile);
}
