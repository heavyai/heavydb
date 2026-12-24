/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>

#include "QueryEngine/CachedCubinLoad.h"
#include "QueryEngine/QueryEngine.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/scope.h"

extern std::string g_gpu_cubin_cache_path;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_use_query_resultset_cache;

TEST(PersistentCubin, ExecutableValidatedHitReturnsGpuRows) {
  const auto qr = QueryRunner::QueryRunner::get();
  if (!qr->gpusPresent()) {
    GTEST_SKIP() << "CUDA device required";
  }
  char cache_dir[] = "cubin-test-XXXXXX";
  ASSERT_NE(nullptr, mkdtemp(cache_dir));
  const auto& code = QueryEngine::getInstance()->gpu_code_accessor;
  ScopeGuard restore = [&,
                        path = g_gpu_cubin_cache_path,
                        retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry,
                        reuse = g_use_query_resultset_cache] {
    code->clear();
    g_gpu_cubin_cache_path = path;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
    g_use_query_resultset_cache = reuse;
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);
    EXPECT_FALSE(ec) << ec.message();
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = g_use_query_resultset_cache = false;
  g_gpu_cubin_cache_path = std::filesystem::absolute(cache_dir).string();
  qr->runDDLStatement("CREATE TABLE cubin_test_keys (k BIGINT);");
  ScopeGuard drop = [&] { qr->runDDLStatement("DROP TABLE cubin_test_keys;"); };
  qr->runSQL("INSERT INTO cubin_test_keys VALUES (9),(21),(14);",
             ExecutorDeviceType::CPU);
  const auto start_hits = gpu_cubin_cache::executable_hit_count();
  for (bool warm : {false, true}) {
    SCOPED_TRACE(warm);
    code->clear();
    ASSERT_EQ(0U, code->getCacheSize());
    const auto result =
        qr->runSQL("SELECT k FROM cubin_test_keys ORDER BY k DESC LIMIT 2;",
                   ExecutorDeviceType::GPU);
    ASSERT_EQ(ExecutorDeviceType::GPU, result->getDeviceType());
    ASSERT_EQ(2U, result->rowCount());
    for (const int64_t expected : {21, 14}) {
      const auto row = result->getNextRow(true, false);
      ASSERT_EQ(1U, row.size());
      EXPECT_EQ(expected, boost::get<int64_t>(boost::get<ScalarTargetValue>(row[0])));
    }
    if (warm) {
      EXPECT_GT(gpu_cubin_cache::executable_hit_count(), start_hits);
    } else {
      EXPECT_EQ(start_hits, gpu_cubin_cache::executable_hit_count());
    }
  }
}
